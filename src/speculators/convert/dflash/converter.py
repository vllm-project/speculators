"""DFlash checkpoint converter.

Converts an external DFlash checkpoint (e.g. ``z-lab/*-DFlash``) to a Speculators
checkpoint that loads with ``DFlashDraftModel.from_pretrained(path)``.

The draft transformer body (``layers.*``, ``fc``, ``hidden_norm``, ``norm``) already
matches ``DFlashDraftModel`` so weights are copied as-is. The external checkpoint
borrows the verifier's embedding and LM head at runtime, so ``embed_tokens`` /
``lm_head`` / ``verifier_lm_head`` / ``verifier_norm`` are loaded from the verifier
before saving.
"""

from pathlib import Path

import torch
from loguru import logger
from transformers import PretrainedConfig

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.convert.utils import (
    ensure_checkpoint_is_local,
    load_checkpoint_config,
    load_checkpoint_weights,
)
from speculators.models.dflash import DFlashDraftModel, DFlashSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig

__all__ = ["DFlashConverter"]

# config.json keys that are not part of the draft transformer (Qwen3) config.
# ``is_causal`` is mapped to ``sliding_window_non_causal`` instead.
_NON_TRANSFORMER_KEYS = frozenset(
    {
        "architectures",
        "auto_map",
        "block_size",
        "dflash_config",
        "num_target_layers",
        "is_causal",
    }
)

# state dict keys that are filled from the verifier (not the source checkpoint), so
# their absence from the source weights is expected, not a conversion error
_VERIFIER_FILLED_KEYS = frozenset(
    {
        "embed_tokens.weight",
        "lm_head.weight",
        "verifier_lm_head.weight",
        "verifier_norm.weight",
        "t2d",
        "d2t",
    }
)


class DFlashConverter:
    """Convert an external DFlash checkpoint to speculators format.

    Copies the draft transformer body as-is and fills the embedding, LM head, and
    verifier norm from the verifier model so the saved checkpoint is self-contained.
    """

    def convert(
        self,
        input_path: str | Path,
        output_path: str | Path,
        base_model: str,
        validate: bool = True,
        aux_hidden_state_layer_ids: list[int] | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        logger.info(f"Converting DFlash checkpoint: {input_path}")

        local_checkpoint_path = ensure_checkpoint_is_local(input_path, cache_dir)
        source_config = load_checkpoint_config(local_checkpoint_path)
        weights = load_checkpoint_weights(local_checkpoint_path)
        logger.info(f"Loaded {len(weights)} weights")

        config = self._build_config(
            source_config, base_model, aux_hidden_state_layer_ids
        )
        saved_path = self._save(config, weights, output_path)
        logger.success(f"Saved to: {saved_path}")

        if validate:
            self._validate(saved_path)

    def _build_config(
        self,
        source_config: dict,
        base_model: str,
        aux_hidden_state_layer_ids: list[int] | None,
    ) -> DFlashSpeculatorConfig:
        dflash = source_config.get("dflash_config", {})
        # block_size lives at the top level in older checkpoints (Qwen3, LLaMA)
        # and inside dflash_config in newer ones (Qwen3.5+)
        block_size = source_config.get("block_size") or dflash.get("block_size")
        if block_size is None:
            raise ValueError(
                "Checkpoint config has no `block_size` (checked both top-level "
                "and `dflash_config`)"
            )
        transformer_config = {
            k: v for k, v in source_config.items() if k not in _NON_TRANSFORMER_KEYS
        }

        verifier_config_dict, _ = PretrainedConfig.get_config_dict(base_model)
        # Multimodal verifiers (e.g. Qwen3.5) nest the text model's dimensions
        verifier_text_config = (
            verifier_config_dict.get("text_config") or verifier_config_dict
        )
        source_hidden = transformer_config.get("hidden_size")
        target_hidden = verifier_text_config.get("hidden_size")
        if source_hidden and target_hidden and source_hidden != target_hidden:
            raise ValueError(
                f"Architecture mismatch: source DFlash checkpoint has "
                f"hidden_size={source_hidden} but base_model '{base_model}' has "
                f"hidden_size={target_hidden}. Dimensions must match."
            )

        if aux_hidden_state_layer_ids is None:
            target_layer_ids = dflash.get("target_layer_ids")
            if target_layer_ids is None:
                raise ValueError(
                    "Checkpoint config has no `dflash_config.target_layer_ids`; "
                    "pass `aux_hidden_state_layer_ids` explicitly."
                )
            # z-lab reads hidden_states[layer_id + 1] (index 0 is the embedding
            # output) while speculators uses the layer id directly.
            # Source: z-lab utils.extract_context_feature.
            # Exclude the last verifier layer — it is always included
            # implicitly by launch_vllm.py (--include-last-layer) and split
            # off as verifier_last_hidden_states during training.
            num_verifier_layers = verifier_text_config["num_hidden_layers"]
            aux_hidden_state_layer_ids = [
                i + 1 for i in target_layer_ids if i + 1 != num_verifier_layers
            ]

        speculators_config = SpeculatorsConfig(
            algorithm="dflash",
            proposal_methods=[
                GreedyTokenProposalConfig(
                    speculative_tokens=block_size - 1,
                )
            ],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path=base_model,
                architectures=verifier_config_dict.get("architectures", []),
            ),
        )

        return DFlashSpeculatorConfig(
            transformer_layer_config=transformer_config,  # type: ignore[arg-type]
            draft_vocab_size=transformer_config["vocab_size"],
            block_size=block_size,
            aux_hidden_state_layer_ids=aux_hidden_state_layer_ids,
            mask_token_id=dflash.get("mask_token_id"),
            sliding_window_non_causal=self._sliding_window_non_causal(
                source_config, transformer_config
            ),
            speculators_config=speculators_config,
        )

    def _layer_causality(
        self, source_config: dict, transformer_config: dict
    ) -> tuple[list[str], list[bool]]:
        """Resolve each draft layer's causality as vLLM serves the source checkpoint.

        Mirrors ``qwen3_dflash._dflash_layer_causal``: a top-level ``is_causal``,
        then ``dflash_config.causal``, then sliding layers causal and full-attention
        layers bidirectional.
        """
        override = source_config.get("is_causal")
        if override is None:
            override = source_config.get("dflash_config", {}).get("causal")
        layer_types = DFlashSpeculatorConfig.validate_transformer_config(
            dict(transformer_config)
        ).layer_types
        causal = [
            bool(override) if override is not None else lt == "sliding_attention"
            for lt in layer_types
        ]
        return layer_types, causal

    def _sliding_window_non_causal(
        self, source_config: dict, transformer_config: dict
    ) -> bool:
        """Map the source's per-layer causality onto ``sliding_window_non_causal``.

        Training always runs full-attention layers bidirectionally, so only sliding
        layers' causality is configurable.
        """
        layer_types, causal = self._layer_causality(source_config, transformer_config)
        if not any(causal):
            return True
        if not all(causal):
            logger.warning(
                "Converted head mixes bidirectional full-attention and causal "
                "sliding layers; vLLM serves it as trained only with "
                "vllm-project/vllm#61537. Older vLLM serves every layer causally."
            )
        if any(
            c and lt == "full_attention"
            for c, lt in zip(causal, layer_types, strict=True)
        ):
            raise ValueError(
                "Checkpoint marks full-attention draft layers causal, but "
                "DFlashDraftModel always runs them bidirectionally "
                f"(layer_types={layer_types})."
            )
        return False

    def _remap_weights(
        self,
        weights: dict[str, torch.Tensor],
        config: DFlashSpeculatorConfig,
        model: DFlashDraftModel,
    ) -> dict[str, torch.Tensor]:
        """Remap checkpoint weights to match DFlashDraftModel's state dict.

        Handles Laguna-style fused ``qkv_proj`` → separate ``q/k/v_proj``,
        drops ``g_proj`` and ``aux_hidden_norms`` (no DFlash equivalent), and
        slices ``fc.weight`` when the source has more target layers than needed.
        """
        has_fused_qkv = any("qkv_proj" in k for k in weights)
        if not has_fused_qkv:
            return weights

        tl = config.transformer_layer_config
        q_dim = tl.num_attention_heads * tl.head_dim
        kv_dim = tl.num_key_value_heads * tl.head_dim

        remapped: dict[str, torch.Tensor] = {}
        dropped: list[str] = []

        for key, tensor in weights.items():
            if "qkv_proj" in key:
                projection_keys = [
                    key.replace("qkv_proj", proj)
                    for proj in ("q_proj", "k_proj", "v_proj")
                ]
                conflicts = [pk for pk in projection_keys if pk in weights]
                if conflicts:
                    raise ValueError(
                        f"Checkpoint contains both fused qkv_proj and separate "
                        f"projection keys: {conflicts}"
                    )
                q, k, v = tensor.split([q_dim, kv_dim, kv_dim], dim=0)
                remapped[projection_keys[0]] = q
                remapped[projection_keys[1]] = k
                remapped[projection_keys[2]] = v
            elif ".g_proj." in key or key.startswith("aux_hidden_norms."):
                dropped.append(key)
            elif key == "fc.weight":
                model_fc_dim = model.backbone.fc.in_features
                if tensor.shape[1] > model_fc_dim:
                    logger.info(
                        f"Slicing fc.weight from {tensor.shape[1]} to {model_fc_dim}"
                    )
                    remapped[key] = tensor[:, :model_fc_dim]
                else:
                    remapped[key] = tensor
            else:
                remapped[key] = tensor

        if dropped:
            logger.info(f"Dropped {len(dropped)} incompatible keys: {dropped}")
        logger.info(
            f"Remapped {sum(1 for k in weights if 'qkv_proj' in k)} fused qkv_proj "
            f"→ separate q/k/v_proj"
        )
        return remapped

    def _save(
        self,
        config: DFlashSpeculatorConfig,
        weights: dict[str, torch.Tensor],
        output_path: str | Path,
    ) -> Path:
        model = DFlashDraftModel(config=config)

        body = {k: v for k, v in weights.items() if k not in ("t2d", "d2t")}
        body = self._remap_weights(body, config, model)
        missing, unexpected = model.load_state_dict(
            model.remap_checkpoint_keys_for_load(body), strict=False
        )
        if unexpected:
            raise ValueError(
                "Unexpected keys in checkpoint -- the structure does not match "
                f"DFlashDraftModel. Unexpected keys: {unexpected}"
            )
        critical_missing = [k for k in missing if k not in _VERIFIER_FILLED_KEYS]
        if critical_missing:
            raise ValueError(f"Draft weights missing after load: {critical_missing}")
        logger.debug(f"Keys loaded from verifier at save time: {missing}")

        # embed_tokens / lm_head / verifier_lm_head / verifier_norm come from the
        # verifier; without this they would be saved as NaN.
        model.load_verifier_weights()

        model.to(dtype=next(iter(body.values())).dtype)  # type: ignore[call-arg]
        model.save_pretrained(str(output_path))
        return Path(output_path)

    def _validate(self, output_path: Path) -> None:
        logger.info("Validating converted DFlash checkpoint...")
        try:
            model = DFlashDraftModel.from_pretrained(str(output_path))
        except (OSError, ValueError, RuntimeError) as exc:
            logger.error(f"Validation failed: {exc}")
            raise
        for name in ("backbone.fc.weight", "lm_head.weight", "embed_tokens.weight"):
            if torch.isnan(model.state_dict()[name]).any():
                raise ValueError(f"Converted checkpoint has NaN in {name}")
        logger.success("Validation succeeded")

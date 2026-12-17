"""DFlash-family checkpoint converters.

Converts an external DFlash (e.g. ``z-lab/*-DFlash``) or DFlash2
(e.g. ``RadixArk/*-Dflash2``) checkpoint to a Speculators checkpoint that loads
with ``DFlashDraftModel.from_pretrained(path)`` or
``DFlash2DraftModel.from_pretrained(path)``.

The draft transformer body (``layers.*``, ``fc``, ``hidden_norm``, ``norm``,
plus ``attention_conv`` / ``mlp_conv`` and ``candidate_selector`` for DFlash2)
already matches the Speculators model layout so weights are copied as-is. The
external checkpoint borrows the verifier's embedding and LM head at runtime, so
``embed_tokens`` / ``lm_head`` / ``verifier_lm_head`` / ``verifier_norm`` are
loaded from the verifier before saving.
"""

from pathlib import Path
from typing import ClassVar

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
from speculators.models.dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig

__all__ = ["DFlash2Converter", "DFlashConverter"]

# config.json keys that are not part of the draft transformer (Qwen3) config
_NON_TRANSFORMER_KEYS = frozenset(
    {"architectures", "auto_map", "block_size", "dflash_config", "num_target_layers"}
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

    algorithm: ClassVar[str] = "dflash"
    config_class: ClassVar[type[DFlashSpeculatorConfig]] = DFlashSpeculatorConfig
    model_class: ClassVar[type[DFlashDraftModel]] = DFlashDraftModel
    _non_transformer_keys: ClassVar[frozenset[str]] = _NON_TRANSFORMER_KEYS
    _validate_keys: ClassVar[tuple[str, ...]] = (
        "backbone.fc.weight",
        "lm_head.weight",
        "embed_tokens.weight",
    )

    def convert(
        self,
        input_path: str | Path,
        output_path: str | Path,
        base_model: str,
        validate: bool = True,
        aux_hidden_state_layer_ids: list[int] | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        logger.info(f"Converting {self.algorithm} checkpoint: {input_path}")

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
        dflash_raw = source_config.get("dflash_config")
        dflash = dflash_raw if isinstance(dflash_raw, dict) else {}
        # block_size lives at the top level in older checkpoints (Qwen3, LLaMA)
        # and inside dflash_config in newer ones (Qwen3.5+)
        block_size = source_config.get("block_size") or dflash.get("block_size")
        if block_size is None:
            raise ValueError(
                "Checkpoint config has no `block_size` (checked both top-level "
                "and `dflash_config`)"
            )
        transformer_config = {
            k: v
            for k, v in source_config.items()
            if k not in self._non_transformer_keys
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
                f"Architecture mismatch: source {self.algorithm} checkpoint has "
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
            algorithm=self.algorithm,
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

        return self.config_class(
            transformer_layer_config=transformer_config,  # type: ignore[arg-type]
            draft_vocab_size=transformer_config["vocab_size"],
            block_size=block_size,
            aux_hidden_state_layer_ids=aux_hidden_state_layer_ids,
            mask_token_id=dflash.get("mask_token_id"),
            speculators_config=speculators_config,
            **self._extra_config_kwargs(source_config, dflash),
        )

    def _extra_config_kwargs(
        self,
        source_config: dict,  # noqa: ARG002
        dflash_config: dict,  # noqa: ARG002
    ) -> dict:
        """Return algorithm-specific config kwargs for subclasses."""
        return {}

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
        model = self.model_class(config=config)

        body = {k: v for k, v in weights.items() if k not in ("t2d", "d2t")}
        body = self._remap_weights(body, config, model)
        missing, unexpected = model.load_state_dict(
            model.remap_checkpoint_keys_for_load(body), strict=False
        )
        if unexpected:
            raise ValueError(
                "Unexpected keys in checkpoint -- the structure does not match "
                f"{self.model_class.__name__}. Unexpected keys: {unexpected}"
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
        logger.info(f"Validating converted {self.algorithm} checkpoint...")
        try:
            model = self.model_class.from_pretrained(str(output_path))
        except (OSError, ValueError, RuntimeError) as exc:
            logger.error(f"Validation failed: {exc}")
            raise
        state_dict = model.state_dict()
        for name in self._validate_keys:
            if torch.isnan(state_dict[name]).any():
                raise ValueError(f"Converted checkpoint has NaN in {name}")
        logger.success("Validation succeeded")


class DFlash2Converter(DFlashConverter):
    """Convert an external DFlash2 checkpoint to speculators format.

    Reuses :class:`DFlashConverter` and carries over the DFlash2 local
    convolution and candidate selector settings from ``dflash_config`` (falling
    back to top-level keys when present).
    """

    algorithm: ClassVar[str] = "dflash2"
    config_class: ClassVar[type[DFlashSpeculatorConfig]] = DFlash2SpeculatorConfig
    model_class: ClassVar[type[DFlashDraftModel]] = DFlash2DraftModel
    CONFIG_KEYS: ClassVar[tuple[str, ...]] = (
        "conv_kernel_size",
        "conv_group_size",
        "selector_rank",
        "selector_top_k",
    )
    _non_transformer_keys: ClassVar[frozenset[str]] = _NON_TRANSFORMER_KEYS | frozenset(
        CONFIG_KEYS
    )
    _validate_keys: ClassVar[tuple[str, ...]] = (
        "backbone.fc.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
        "lm_head.weight",
        "embed_tokens.weight",
    )

    def _extra_config_kwargs(self, source_config: dict, dflash_config: dict) -> dict:
        extra = {}
        for name in self.CONFIG_KEYS:
            value = dflash_config.get(name)
            if value is None:
                value = source_config.get(name)
            if isinstance(value, bool):
                raise ValueError(
                    f"Invalid DFlash2 config value for `{name}`: "
                    f"{value!r} (expected int)."
                )
            if value is not None:
                extra[name] = value
        return extra

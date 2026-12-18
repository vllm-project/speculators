"""DNeo checkpoint converter.

Converts the DNeo reference release (e.g. ``J-sandler/Qwen3-4B-DNeo``) to a
Speculators checkpoint that loads with ``DNeoDraftModel.from_pretrained(path)``.
Only the release's shared MoFA router with the folded causal head is supported.
"""

from pathlib import Path

import torch
from loguru import logger
from transformers import PretrainedConfig, Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.convert.utils import (
    ensure_checkpoint_is_local,
    load_checkpoint_config,
    load_checkpoint_weights,
)
from speculators.models.dneo import DNeoDraftModel, DNeoSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig

__all__ = ["DNeoConverter"]

_ATTENTION_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")

_HEAD_MODULES = {
    "folded_token_embed": "markov_w1",
    "predecessor_codebook": "predecessor_codebook",
    "hidden_projection": "hidden_projection",
    "df2_latent_projection": "latent_projection",
    "folded_out_proj": "markov_w2",
}

# The release scales draft positions (block slots 1..B-1); ours index block slots.
# Slot 0, the anchor, is never sampled: it keeps the initial value.
_HEAD_SCALES = {
    "dspark_logit_scale": ("markov_scale", 1.0),
    "df2_logit_scale": ("context_scale", 0.0),
}

# Release tensors without a counterpart: the router's training state, and the
# rejection embeddings, which enter the release's forward multiplied by 0.
_UNUSED = frozenset(
    {
        "draft.rejection_source_embeddings",
        "conditioner.fixed_layer_indices",
        "conditioner.shared_mofa_candidate_mask",
        "conditioner.shared_mofa_router_dual",
        "conditioner.shared_mofa_router_dual_fixed",
    }
)

# Filled from the verifier, not the release.
_VERIFIER_FILLED_KEYS = frozenset(
    {
        "embed_tokens.weight",
        "lm_head.weight",
        "verifier_lm_head.weight",
        "verifier_norm.weight",
        "backbone.fc.input_norm_weight",
        "t2d",
        "d2t",
    }
)


def _remap_head(
    name: str, tensor: torch.Tensor, block_size: int
) -> tuple[str, torch.Tensor] | None:
    """The causal head's name and tensor for a release `ar_head` tensor."""
    module, _, rest = name.removeprefix("ar_head.").partition(".")
    if module in _HEAD_MODULES:
        return f"causal_head.{_HEAD_MODULES[module]}.{rest}", tensor
    if module in _HEAD_SCALES:
        ours, initial = _HEAD_SCALES[module]
        scale = torch.full((block_size,), initial, dtype=tensor.dtype)
        scale[1:] = tensor
        return f"causal_head.{ours}", scale
    return None


class DNeoConverter:
    """Convert the DNeo reference release to speculators format.

    Renames the release's tensors, and fills the embedding, LM head and the
    encoder's per-layer norm gains from the verifier.
    """

    def convert(
        self,
        input_path: str | Path,
        output_path: str | Path,
        base_model: str,
        validate: bool = True,
        cache_dir: str | Path | None = None,
    ) -> None:
        logger.info(f"Converting DNeo checkpoint: {input_path}")

        local_checkpoint_path = ensure_checkpoint_is_local(input_path, cache_dir)
        source_config = load_checkpoint_config(local_checkpoint_path)
        weights = load_checkpoint_weights(local_checkpoint_path)
        logger.info(f"Loaded {len(weights)} weights")

        config = self._build_config(source_config, base_model)
        weights = self._remap_weights(weights, config)
        saved_path = self._save(config, weights, output_path)
        logger.success(f"Saved to: {saved_path}")

        if validate:
            self._validate(saved_path)

    def _build_config(self, source: dict, base_model: str) -> DNeoSpeculatorConfig:
        if not source.get("shared_layer_mofa"):
            raise ValueError("Only the release with a shared MoFA router is supported")
        if source["folded_rank"] != source["head_rank"]:
            raise ValueError(
                f"The causal head's folded_rank ({source['folded_rank']}) must "
                f"equal its head_rank ({source['head_rank']})"
            )
        verifier_config, _ = PretrainedConfig.get_config_dict(base_model)
        if verifier_config["hidden_size"] != source["hidden_size"]:
            raise ValueError(
                f"Architecture mismatch: the checkpoint has hidden_size="
                f"{source['hidden_size']} but base_model '{base_model}' has "
                f"hidden_size={verifier_config['hidden_size']}"
            )

        transformer_config = Qwen3Config(
            vocab_size=source["vocab_size"],
            hidden_size=source["hidden_size"],
            intermediate_size=source["intermediate_size"],
            num_hidden_layers=source["num_hidden_layers"],
            num_attention_heads=source["num_attention_heads"],
            num_key_value_heads=source["num_key_value_heads"],
            head_dim=source["head_dim"],
            hidden_act=source["hidden_act"],
            rms_norm_eps=source["rms_norm_eps"],
            max_position_embeddings=source["max_position_embeddings"],
            rope_parameters={
                "rope_type": "default",
                "rope_theta": source["rope_theta"],
            },
        )
        block_size = source["block_size"]
        speculators_config = SpeculatorsConfig(
            algorithm="dneo",
            proposal_methods=[
                GreedyTokenProposalConfig(speculative_tokens=block_size - 1)
            ],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path=base_model,
                architectures=verifier_config.get("architectures", []),
            ),
        )
        return DNeoSpeculatorConfig(
            transformer_layer_config=transformer_config,  # type: ignore[arg-type]
            draft_vocab_size=source["vocab_size"],
            block_size=block_size,
            # the release's ids follow ours: id i is layer i's input
            aux_hidden_state_layer_ids=source["target_layer_ids"],
            mask_token_id=source["mask_token_id"],
            conv_group_size=source["conv_group_size"],
            causal_head_rank=source["head_rank"],
            rejection_memory=True,
            speculators_config=speculators_config,
        )

    def _remap_weights(
        self, weights: dict[str, torch.Tensor], config: DNeoSpeculatorConfig
    ) -> dict[str, torch.Tensor]:
        """Rename the release's tensors to DNeoDraftModel's state dict."""
        remapped: dict[str, torch.Tensor] = {}
        unmapped = []
        for name, tensor in weights.items():
            if name.startswith("draft.layers."):
                index, module, rest = name.removeprefix("draft.layers.").split(".", 2)
                if module in _ATTENTION_MODULES:
                    module = f"self_attn.{module}"
                remapped[f"layers.{index}.{module}.{rest}"] = tensor
            elif name == "draft.norm.weight":
                remapped["norm.weight"] = tensor
            elif name.startswith("ar_head."):
                head = _remap_head(name, tensor, config.block_size)
                if head is None:
                    unmapped.append(name)
                else:
                    remapped[head[0]] = head[1]
            elif name == "conditioner.router_logits":
                # the softmax over the candidate layers' logits
                ids = config.aux_hidden_state_layer_ids
                remapped["fc.layer_logits"] = tensor.reshape(-1)[ids]
            elif name not in _UNUSED:
                unmapped.append(name)
        if unmapped:
            raise ValueError(f"Unmapped tensors in the DNeo checkpoint: {unmapped}")
        return remapped

    def _save(
        self,
        config: DNeoSpeculatorConfig,
        weights: dict[str, torch.Tensor],
        output_path: str | Path,
    ) -> Path:
        model = DNeoDraftModel(config=config)
        missing, unexpected = model.load_state_dict(
            model.remap_checkpoint_keys_for_load(weights), strict=False
        )
        if unexpected:
            raise ValueError(f"Unexpected keys for DNeoDraftModel: {unexpected}")
        critical_missing = [k for k in missing if k not in _VERIFIER_FILLED_KEYS]
        if critical_missing:
            raise ValueError(f"Draft weights missing after load: {critical_missing}")
        model.load_verifier_weights()

        model.to(dtype=next(iter(weights.values())).dtype)  # type: ignore[call-arg]
        model.save_pretrained(str(output_path))
        return Path(output_path)

    def _validate(self, output_path: Path) -> None:
        logger.info("Validating converted DNeo checkpoint...")
        model = DNeoDraftModel.from_pretrained(str(output_path))
        for name, tensor in model.state_dict().items():
            if tensor.is_floating_point() and torch.isnan(tensor).any():
                raise ValueError(f"Converted checkpoint has NaN in {name}")
        logger.success("Validation succeeded")

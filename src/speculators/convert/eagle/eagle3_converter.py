"""
Eagle-3 checkpoint converter with loguru logging.
"""

from pathlib import Path

import torch
from loguru import logger
from transformers import LlamaConfig, PretrainedConfig

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.convert.eagle.eagle3_legacy_model import Eagle3Speculator
from speculators.convert.eagle.utils import (
    build_llama_config_dtype_kwarg,
    build_llama_config_rope_kwargs,
    find_vocab_size,
)
from speculators.convert.utils import (
    ensure_checkpoint_is_local,
    load_checkpoint_config,
    load_checkpoint_weights,
)
from speculators.models.eagle3 import Eagle3SpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig

# Known-optional rotary buffers that may be omitted from checkpoints or present
# in source checkpoints without a matching module on legacy Eagle3Speculator.
_OPTIONAL_ROTARY_BUFFERS: tuple[str, ...] = (
    "inv_freq",
    "original_inv_freq",
    "cos_cached",
    "sin_cached",
)


def _build_allowed_optional_buffers(num_hidden_layers: int) -> frozenset[str]:
    """Build the explicit allowlist of known-optional rotary buffer keys."""
    allowed = {f"rotary_emb.{buf}" for buf in _OPTIONAL_ROTARY_BUFFERS}
    allowed.update(
        f"layers.{layer_idx}.self_attn.rotary_emb.{buf}"
        for layer_idx in range(num_hidden_layers)
        for buf in _OPTIONAL_ROTARY_BUFFERS
    )
    return frozenset(allowed)


def _build_allowed_extra_layer_keys(
    model: Eagle3Speculator, num_hidden_layers: int
) -> frozenset[str]:
    """Build allowed extra-layer keys for multi-layer checkpoints.

    Legacy ``Eagle3Speculator`` only instantiates ``layers.0``, so weights for
    layers beyond ``len(model.layers)`` appear in ``unexpected_keys`` and are
    allowed only when within ``num_hidden_layers`` and matching ``layers.0``.
    """
    num_model_layers = len(model.layers)
    if num_hidden_layers <= num_model_layers or num_model_layers == 0:
        return frozenset()
    layer_subkeys = tuple(model.layers[0].state_dict().keys())
    return frozenset(
        f"layers.{layer_idx}.{subkey}"
        for layer_idx in range(num_model_layers, num_hidden_layers)
        for subkey in layer_subkeys
    )


def _validate_loaded_keys(
    model: Eagle3Speculator,
    config: Eagle3SpeculatorConfig,
    missing_keys: list[str],
    unexpected_keys: list[str],
) -> None:
    """Validate missing and unexpected keys against explicit allowlists."""
    num_model_layers = len(model.layers)
    raw_num_layers = getattr(config.transformer_layer_config, "num_hidden_layers", None)
    num_hidden_layers = (
        int(raw_num_layers) if raw_num_layers is not None else num_model_layers
    )
    allowed_optional_buffers = _build_allowed_optional_buffers(
        max(num_model_layers, num_hidden_layers)
    )
    allowed_unexpected_keys = (
        allowed_optional_buffers
        | _build_allowed_extra_layer_keys(model, num_hidden_layers)
    )

    ignored_missing = sorted(
        key for key in missing_keys if key in allowed_optional_buffers
    )
    required_missing = sorted(
        key for key in missing_keys if key not in allowed_optional_buffers
    )
    allowed_unexpected = sorted(
        key for key in unexpected_keys if key in allowed_unexpected_keys
    )
    disallowed_unexpected = sorted(
        key for key in unexpected_keys if key not in allowed_unexpected_keys
    )

    if ignored_missing:
        logger.debug(
            f"Ignoring allowed optional missing buffer keys: {ignored_missing}"
        )
    if allowed_unexpected:
        logger.warning(
            f"Ignoring allowed unexpected keys in checkpoint: {allowed_unexpected}"
        )

    if required_missing or disallowed_unexpected:
        errors: list[str] = []
        if required_missing:
            errors.append(
                "Missing required keys in checkpoint; refusing to save "
                f"uninitialized weights: {required_missing}"
            )
        if disallowed_unexpected:
            errors.append(f"Unexpected keys in checkpoint: {disallowed_unexpected}")
        raise ValueError("; ".join(errors))


class Eagle3Converter:
    """
    Converter for Eagle3 checkpoints to speculators format.

    Handles weight remapping, embeddings replacement, and vLLM compatibility fixes.
    Produces production-ready models with standardized speculators_config metadata.
    """

    def convert(
        self,
        input_path: str | Path,
        output_path: str | Path,
        base_model: str,
        validate: bool = True,
        norm_before_residual: bool = False,
        norm_before_fc: bool = False,
        fc_norm: bool = False,
        norm_output: bool = False,
        eagle_aux_hidden_state_layer_ids: list[int] | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        logger.info(f"Converting Eagle-3 checkpoint: {input_path}")

        local_checkpoint_path = ensure_checkpoint_is_local(input_path, cache_dir)

        eagle_config = load_checkpoint_config(local_checkpoint_path)
        weights = load_checkpoint_weights(local_checkpoint_path)
        logger.info(f"Loaded {len(weights)} weights")

        reduce_vocab_size = False
        # Get target_vocab_size from t2d tensor shape if available
        if "t2d" in weights:
            eagle_config["target_vocab_size"] = weights["t2d"].shape[0]
            logger.debug(
                f"Using target_vocab_size from t2d tensor: "
                f"{eagle_config['target_vocab_size']}"
            )
            reduce_vocab_size = True
        else:
            # fall back to target model config - search for vocab_size at any level
            target_config_dict, _ = PretrainedConfig.get_config_dict(base_model)
            vocab_size = find_vocab_size(target_config_dict)
            if vocab_size is None:
                raise ValueError(
                    "Could not determine vocab_size from target model config."
                )
            eagle_config["target_vocab_size"] = vocab_size
            logger.debug(
                f"Using target_vocab_size from config: "
                f"{eagle_config['target_vocab_size']}"
            )

        config = self._build_eagle3_speculator_config(
            eagle_config,
            base_model,
            norm_before_residual,
            norm_before_fc,
            fc_norm,
            norm_output,
            eagle_aux_hidden_state_layer_ids,
        )

        has_drafter_embedding = "embed_tokens.weight" in weights

        saved_path = self._save_converted_checkpoint(
            config,
            weights,
            output_path,
            reduce_vocab_size,
            has_drafter_embedding,
        )
        logger.success(f"Saved to: {saved_path}")

        if validate:
            self._validate_converted_checkpoint(saved_path, base_model)

    def _create_verifier_config(self, base_model: str) -> VerifierConfig:
        config_dict, _ = PretrainedConfig.get_config_dict(base_model)
        return VerifierConfig(
            name_or_path=base_model,
            architectures=config_dict.get("architectures", ["LlamaForCausalLM"]),
        )

    def _build_eagle3_speculator_config(
        self,
        eagle_config: dict,
        base_model: str,
        norm_before_residual: bool = False,
        norm_before_fc: bool = False,
        fc_norm: bool = False,
        norm_output: bool = False,
        eagle_aux_hidden_state_layer_ids: list[int] | None = None,
    ) -> Eagle3SpeculatorConfig:
        transformer_config = self._create_transformer_config_from_eagle(
            eagle_config, base_model
        )
        verifier_config = self._create_verifier_config(base_model)

        proposal_config = GreedyTokenProposalConfig(
            proposal_type="greedy",
            speculative_tokens=3,
        )

        speculators_config = SpeculatorsConfig(
            algorithm="eagle3",
            proposal_methods=[proposal_config],
            default_proposal_method="greedy",
            verifier=verifier_config,
        )

        return Eagle3SpeculatorConfig(
            transformer_layer_config=transformer_config,
            speculators_config=speculators_config,
            draft_vocab_size=eagle_config.get("draft_vocab_size", 32000),
            norm_before_residual=norm_before_residual,
            norm_before_fc=norm_before_fc or eagle_config.get("norm_before_fc", False),
            fc_norm=fc_norm or eagle_config.get("fc_norm", False),
            norm_output=norm_output or eagle_config.get("norm_output", False),
            target_hidden_size=eagle_config.get("target_hidden_size"),
            eagle_aux_hidden_state_layer_ids=eagle_aux_hidden_state_layer_ids,
        )

    def _create_transformer_config_from_eagle(
        self, eagle_config: dict, base_model: str
    ) -> LlamaConfig:
        # Load target model config for vLLM compatibility
        try:
            target_config_dict, _ = PretrainedConfig.get_config_dict(base_model)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load config for base model {base_model}: {e}"
            ) from e

        return LlamaConfig(
            vocab_size=eagle_config.get("target_vocab_size", 128000),
            hidden_size=eagle_config.get("hidden_size", 4096),
            intermediate_size=eagle_config.get("intermediate_size", 11008),
            num_hidden_layers=eagle_config.get("num_hidden_layers", 1),
            num_attention_heads=eagle_config.get("num_attention_heads", 32),
            num_key_value_heads=eagle_config.get("num_key_value_heads", 8),
            hidden_act=eagle_config.get("hidden_act", "silu"),
            # Ensure max_position_embeddings match between Eagle3 and target configs
            max_position_embeddings=max(
                eagle_config.get("max_position_embeddings", 4096),
                target_config_dict.get("max_position_embeddings", 4096),
            ),
            initializer_range=eagle_config.get("initializer_range", 0.02),
            rms_norm_eps=eagle_config.get("rms_norm_eps", 1e-6),
            use_cache=True,
            attention_bias=eagle_config.get("attention_bias", False),
            mlp_bias=eagle_config.get("mlp_bias", False),
            tie_word_embeddings=False,
            head_dim=eagle_config.get("head_dim"),
            **build_llama_config_rope_kwargs(
                rope_theta=eagle_config.get("rope_theta", 10000.0),
                rope_scaling=eagle_config.get("rope_scaling"),
            ),
            **build_llama_config_dtype_kwarg(
                eagle_config.get("torch_dtype") or eagle_config.get("dtype")
            ),
        )

    def _save_converted_checkpoint(
        self,
        config: Eagle3SpeculatorConfig,
        weights: dict[str, torch.Tensor],
        output_dir: str | Path,
        reduce_vocab_size: bool,
        has_drafter_embedding: bool,
    ) -> Path:
        model = Eagle3Speculator(  # type: ignore[abstract]
            config=config,
            verifier=None,
            verifier_attachment_mode="detached",
            reduce_vocab_size=reduce_vocab_size,
            has_drafter_embedding=has_drafter_embedding,
        )

        # Remap midlayer.* to layers.0.*
        remapped_weights: dict[str, torch.Tensor] = {}
        for key, value in weights.items():
            if key.startswith("midlayer."):
                target_key = f"layers.0.{key.removeprefix('midlayer.')}"
                logger.debug(f"Remapped weight key: {key} -> {target_key}")
            else:
                target_key = key
            if target_key in remapped_weights:
                raise ValueError(
                    f"Key remapping collision: '{key}' maps to '{target_key}', "
                    "which is already present in the checkpoint."
                )
            remapped_weights[target_key] = value

        missing_keys, unexpected_keys = model.load_state_dict(
            remapped_weights, strict=False
        )  # type: ignore[attr-defined]
        _validate_loaded_keys(model, config, missing_keys, unexpected_keys)

        tl_config = config.transformer_layer_config
        # transformers 5 keeps ``torch_dtype`` only as a deprecated alias.
        weights_dtype = getattr(tl_config, "dtype", None) or getattr(
            tl_config, "torch_dtype", None
        )
        # .to() wont convert d2t/t2d buffers as they are not fp tensors
        model.to(dtype=weights_dtype)  # type: ignore[call-arg]
        model.save_pretrained(str(output_dir))  # type: ignore[attr-defined]
        return Path(output_dir)

    def _validate_converted_checkpoint(
        self, checkpoint_path: Path, base_model: str
    ) -> None:
        logger.info("Validating converted Eagle-3 checkpoint...")
        try:
            Eagle3Speculator.from_pretrained(
                checkpoint_path,
                verifier=base_model,
                verifier_attachment_mode="detached",
            )
            logger.success("Validation succeeded")
        except (OSError, ValueError, RuntimeError) as e:
            logger.error(f"Validation failed: {e}")
            raise

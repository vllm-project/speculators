import logging
import warnings
from copy import deepcopy
from functools import cache, partial
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

logger = logging.getLogger(__name__)

# Verifier families whose final norm follows the Gemma convention
# `x_norm * (1 + w)` instead of the plain RMSNorm `x_norm * w`. Matched
# exactly against the verifier's effective `model_type` (after text_config
# extraction) — gemma3n and gemma4 dropped this convention, so prefix
# matching would over-include. Qwen3.5, Qwen3-Next, Step3.5 and MiniMax-M3 are
# in here because their transformers RMSNorm computes `output * (1.0 + weight)`
# and vLLM uses GemmaRMSNorm for them.
GEMMA_STYLE_FINAL_NORM_MODEL_TYPES = frozenset(
    (
        "gemma",
        "gemma2",
        "gemma3",
        "gemma3_text",
        "minimax_m3_vl",
        "minimax_m3_vl_text",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_next",
        "recurrent_gemma",
        "step3p5",
    )
)


@cache
def _verifier_model_type(name_or_path: str) -> str | None:
    """The verifier's effective model_type, or None when unresolvable.

    Prefer the Transformers config, with a raw JSON fallback when it cannot load.
    """
    try:
        verifier_config = get_verifier_config(name_or_path)
    except (KeyError, OSError, ValueError):
        verifier_config = None
    model_type = getattr(verifier_config, "model_type", None)
    if model_type:
        return str(model_type).lower()

    try:
        config_dict, _ = PretrainedConfig.get_config_dict(name_or_path)
    except (KeyError, OSError, ValueError) as err:
        logger.warning(
            "Could not read a config.json for verifier %s (%s): %s. Falling back to "
            "the plain final-norm convention (x * w); if this verifier's final norm "
            "is not x * w its reconstructed training targets will be mis-scaled.",
            name_or_path,
            type(err).__name__,
            err,
        )
        return None
    text_config = config_dict.get("text_config")
    if isinstance(text_config, dict) and text_config.get("model_type"):
        return str(text_config["model_type"]).lower()
    model_type = str(config_dict.get("model_type", "") or "").lower()
    if not model_type:
        logger.warning(
            "config.json for verifier %s declares no model_type. Falling back to "
            "the plain final-norm convention (x * w); if this verifier's final norm "
            "is not x * w its reconstructed training targets will be mis-scaled.",
            name_or_path,
        )
        return None
    return model_type


def uses_gemma_style_final_norm(config) -> bool:
    """Whether the verifier's final norm applies gain ``1 + w`` (not ``w``)."""
    verifier = getattr(getattr(config, "speculators_config", None), "verifier", None)
    name_or_path = getattr(verifier, "name_or_path", None)
    if not name_or_path:
        return False
    model_type = _verifier_model_type(name_or_path)
    return model_type is not None and model_type in GEMMA_STYLE_FINAL_NORM_MODEL_TYPES


def resolve_verifier_norm_class(config) -> type:
    """The RMSNorm class matching the verifier's final-norm weight convention.

    The frozen ``verifier_norm`` must apply the same gain convention the
    verifier was trained under (`x * (1 + w)` for the Gemma, Qwen3.5,
    Qwen3-Next and Step3.5 families, `x * w` otherwise), or the
    reconstructed verifier targets are silently mis-scaled.
    """
    if uses_gemma_style_final_norm(config):
        return Gemma3RMSNorm
    return Qwen3RMSNorm


def conditional_torch_compile(func=None, *args, **kwargs):
    if func is None:
        return partial(conditional_torch_compile, *args, **kwargs)
    if torch.cuda.is_available() and hasattr(torch, "compile"):
        return torch.compile(func, *args, **kwargs)
    return func


class _RawPretrainedConfig(PretrainedConfig):
    """PretrainedConfig preserving an instance ``model_type`` on serialization."""

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        if self.model_type:
            output["model_type"] = self.model_type
        return output


_DEFAULT_ROPE_THETA = 10000.0


def _normalize_raw_rope_parameters(raw_dict: dict[str, Any]) -> None:
    """Normalize legacy RoPE fields into ``rope_parameters`` in place."""
    # Pop rope_scaling before PretrainedConfig.from_dict: its @rope_scaling
    # setter clobbers self.rope_parameters (even when rope_scaling is None),
    # and __post_init__ crashes on missing self.max_position_embeddings when
    # both rope_scaling and rope_theta are present.
    rope_scaling = raw_dict.pop("rope_scaling", None)
    rope_parameters = raw_dict.get("rope_parameters")

    if isinstance(rope_parameters, dict) and rope_parameters:
        raw_dict["rope_parameters"] = deepcopy(rope_parameters)
        return

    rope_theta = raw_dict.get("rope_theta")
    if isinstance(rope_theta, bool):
        rope_theta = None
    has_rope_scaling = isinstance(rope_scaling, dict) and bool(rope_scaling)
    if not has_rope_scaling and rope_theta is None:
        raw_dict.pop("rope_parameters", None)
        return

    params: dict[str, Any] = dict(rope_scaling) if has_rope_scaling else {}
    legacy_type = params.pop("type", None)
    if not params.get("rope_type"):
        use_legacy_type = (
            isinstance(legacy_type, str) and legacy_type and legacy_type != "mrope"
        )
        params["rope_type"] = legacy_type if use_legacy_type else "default"
    if params.get("rope_theta") is None:
        params["rope_theta"] = (
            rope_theta if rope_theta is not None else _DEFAULT_ROPE_THETA
        )
    partial_rotary_factor = raw_dict.get("partial_rotary_factor")
    if (
        partial_rotary_factor is not None
        and params.get("partial_rotary_factor") is None
    ):
        params["partial_rotary_factor"] = partial_rotary_factor
    raw_dict["rope_parameters"] = params


def _config_from_raw_dict(config_dict: dict[str, Any]) -> PretrainedConfig:
    model_type = config_dict.get("model_type")
    if isinstance(model_type, str) and model_type in CONFIG_MAPPING:
        return CONFIG_MAPPING[model_type].from_dict(config_dict)
    raw_dict = dict(config_dict)
    _normalize_raw_rope_parameters(raw_dict)
    return _RawPretrainedConfig.from_dict(raw_dict)


def get_verifier_config(
    verifier_name_or_path: str | Path,
    trust_remote_code: bool = False,
) -> PretrainedConfig:
    try:
        verifier_config = AutoConfig.from_pretrained(
            verifier_name_or_path,
            trust_remote_code=trust_remote_code,
        )
    except ValueError as err:
        try:
            config_dict, _ = PretrainedConfig.get_config_dict(verifier_name_or_path)
        except (OSError, ValueError):
            raise err from None

        model_type = config_dict.get("model_type")
        has_remote_code = (
            isinstance(config_dict.get("auto_map"), dict)
            and "AutoConfig" in config_dict["auto_map"]
        )
        if (
            not isinstance(model_type, str)
            or not model_type
            or has_remote_code
            or model_type in CONFIG_MAPPING
        ):
            raise

        text_config = config_dict.get("text_config")
        if isinstance(text_config, dict) and text_config:
            target_dict = dict(text_config)
            if "tie_word_embeddings" not in target_dict and isinstance(
                config_dict.get("tie_word_embeddings"), bool
            ):
                target_dict["tie_word_embeddings"] = config_dict["tie_word_embeddings"]
            if not target_dict.get("model_type"):
                target_dict["model_type"] = model_type
        else:
            target_dict = dict(config_dict)

        logger.warning(
            "Transformers does not recognize model_type '%s' for verifier '%s'; "
            "falling back to raw config.json.",
            model_type,
            verifier_name_or_path,
        )
        return _config_from_raw_dict(target_dict)

    text_config = getattr(verifier_config, "text_config", None)
    if isinstance(text_config, dict):
        if text_config:
            return _config_from_raw_dict(text_config)
        return verifier_config
    if text_config is not None:
        return text_config
    return verifier_config


DEFAULT_TARGET_LAYER_IDS_WARNING = (
    "--target-layer-ids is not explicitly set. Setting target "
    "layers to {target_layer_ids}. If custom target layers were used "
    "when launching vllm datagen, please set them explicitly."
)


def resolve_target_layer_ids(
    target_layer_ids: list[int] | None,
    verifier_name_or_path: str,
    trust_remote_code: bool = False,
) -> list[int]:
    verifier_config = get_verifier_config(
        verifier_name_or_path,
        trust_remote_code=trust_remote_code,
    )
    # Looped Transformers configs expose logical depth separately.
    num_layers = (
        getattr(verifier_config, "total_num_hidden_layers", None)
        or verifier_config.num_hidden_layers
    )

    if target_layer_ids is None:
        explicit = False
        target_layer_ids = [2, num_layers // 2, num_layers - 3]
    else:
        explicit = True

    # Layer id ``num_layers`` (the final hidden state) is valid, matching the
    # ids scripts/launch_vllm.py emits with --include-last-layer.
    invalid = (
        not target_layer_ids
        or min(target_layer_ids) < 0
        or max(target_layer_ids) > num_layers
        or len(set(target_layer_ids)) != len(target_layer_ids)
    )
    if invalid:
        if explicit:
            raise ValueError(
                f"target_layer_ids must be distinct and within [0, {num_layers}] "
                f"for a verifier with capture depth {num_layers}, "
                f"got {target_layer_ids}"
            )
        raise ValueError(
            f"Default target layer ids {target_layer_ids} are invalid for a verifier "
            f"with capture depth {num_layers}. Pass --target-layer-ids explicitly."
        )

    if not explicit:
        warnings.warn(
            DEFAULT_TARGET_LAYER_IDS_WARNING.format(target_layer_ids=target_layer_ids),
            stacklevel=3,
        )
    return target_layer_ids


def flatten_rope_parameters(config: PretrainedConfig) -> PretrainedConfig:
    """Flatten nested per-layer-type ``rope_parameters`` for rotary embedding init.

    Models like Laguna store separate rope configs per layer type
    (``sliding_attention``, ``full_attention``). Rotary embedding classes expect
    a flat dict with ``rope_type``/``rope_theta`` at the top level. This helper
    selects the ``sliding_attention`` variant when nested parameters are detected
    and returns a deep-copied config; otherwise returns the original unchanged.
    """
    rope_params = getattr(config, "rope_parameters", None)
    if not rope_params or "sliding_attention" not in rope_params:
        return config
    config = deepcopy(config)
    config.rope_parameters = rope_params["sliding_attention"]
    return config


def resolve_draft_intermediate_size(verifier_config: PretrainedConfig) -> int:
    """Resolve a dense draft MLP ``intermediate_size`` from a verifier config.

    The draft is an independent small *dense* decoder, so its FFN width is a design
    choice rather than something to reconcile with the verifier's routed capacity:

    * Dense verifiers expose ``intermediate_size`` directly; the draft mirrors it.
    * MoE verifiers have no dense ``intermediate_size`` (their FFN is a routed set of
      small experts), so the draft falls back to the widely used ``3 * hidden_size``
      gated-MLP ratio -- the Qwen3 dense convention that the dflash draft decoder
      follows. Pass ``--draft-config`` to set it explicitly instead.

    :raises ValueError: when the verifier config exposes neither ``intermediate_size``
        nor ``hidden_size`` (degenerate config; pass ``--draft-config``).
    """
    dense = getattr(verifier_config, "intermediate_size", None)
    if dense is not None:
        return int(dense)

    hidden_size = getattr(verifier_config, "hidden_size", None)
    if hidden_size is None:
        raise ValueError(
            "Verifier config exposes neither `intermediate_size` nor `hidden_size`, "
            "so a draft intermediate_size cannot be inferred. Pass --draft-config to "
            "set the draft architecture explicitly."
        )

    intermediate_size = 3 * int(hidden_size)
    warnings.warn(
        "Verifier config has no dense intermediate_size (likely MoE); using draft "
        f"intermediate_size={intermediate_size} (3 x hidden_size = {hidden_size}). "
        "Pass --draft-config to override.",
        stacklevel=3,
    )
    return intermediate_size

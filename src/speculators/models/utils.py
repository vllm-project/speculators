import logging
import warnings
from copy import deepcopy
from functools import cache, partial
from typing import Any

import torch
from transformers import AutoConfig, PretrainedConfig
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


def get_verifier_config(
    verifier_name_or_path: str,
    trust_remote_code: bool = False,
) -> PretrainedConfig:
    verifier_config = AutoConfig.from_pretrained(
        verifier_name_or_path,
        trust_remote_code=trust_remote_code,
    )
    if hasattr(verifier_config, "text_config"):
        verifier_config = verifier_config.text_config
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


def mla_kwargs_from_verifier(verifier_config: Any) -> dict[str, Any]:
    """Copy dense MLA ranks/head dims from a GLM-5 / DeepSeek-style verifier.

    ``verifier_config`` is duck-typed (``PretrainedConfig`` or a namespace
    with the same attributes). Returns ``DeepseekV3Config`` kwargs;
    ``qk_head_dim`` is derived by the config.
    """
    required = (
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
    )
    missing = [
        name for name in required if getattr(verifier_config, name, None) is None
    ]
    if missing:
        raise ValueError(
            "--draft-arch glm5 requires verifier MLA fields "
            f"{missing}. Use a GLM-5 / DeepSeek-style verifier, "
            "or --draft-arch qwen3."
        )
    qk_nope = int(verifier_config.qk_nope_head_dim)
    qk_rope = int(verifier_config.qk_rope_head_dim)
    qk_head_dim = getattr(verifier_config, "qk_head_dim", None)
    if qk_head_dim is None:
        qk_head_dim = qk_nope + qk_rope
    else:
        qk_head_dim = int(qk_head_dim)
        # Some transformers versions (e.g. 5.5.x GlmMoe) clobber
        # ``qk_rope_head_dim`` with ``head_dim`` / ``qk_nope``. Recover from
        # the qk_head_dim invariant: qk_head = nope + rope.
        if qk_nope + qk_rope != qk_head_dim:
            qk_rope = qk_head_dim - qk_nope
    v_head_dim = getattr(verifier_config, "v_head_dim", None)
    if v_head_dim is None:
        v_head_dim = qk_head_dim
    return {
        "q_lora_rank": int(verifier_config.q_lora_rank),
        "kv_lora_rank": int(verifier_config.kv_lora_rank),
        "qk_nope_head_dim": qk_nope,
        "qk_rope_head_dim": qk_rope,
        "v_head_dim": int(v_head_dim),
        "rope_interleave": bool(getattr(verifier_config, "rope_interleave", True)),
    }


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

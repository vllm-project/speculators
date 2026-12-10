import logging
import warnings
from copy import deepcopy
from functools import cache, partial

import torch
from torch import nn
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

# Verifier families with no trailing RMSNorm before `lm_head`. Qwen4 terminates
# in a learned multi-stream `hyper_connection_mixer` (`[hc_count * H] -> [H]`)
# whose output feeds directly into `lm_head`. `verifier_norm` is therefore
# `nn.Identity`, assuming hidden states are extracted with
# `aux_hidden_state="block_input"` (set by `scripts/launch_vllm.py`) so the
# final-layer tap captures the post-mixer `sample_hidden_states` rather than
# the pre-mixer `hc_mean` stream average.
NO_FINAL_NORM_MODEL_TYPES = frozenset(
    (
        "qwen4",
        "qwen4_text",
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4_moe",
        "qwen4_moe_text",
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


def _config_verifier_model_type(config) -> str | None:
    verifier = getattr(getattr(config, "speculators_config", None), "verifier", None)
    name_or_path = getattr(verifier, "name_or_path", None)
    if not name_or_path:
        return None
    return _verifier_model_type(name_or_path)


def uses_gemma_style_final_norm(config) -> bool:
    """Whether the verifier's final norm applies gain ``1 + w`` (not ``w``)."""
    model_type = _config_verifier_model_type(config)
    return model_type is not None and model_type in GEMMA_STYLE_FINAL_NORM_MODEL_TYPES


def has_no_final_norm(config) -> bool:
    """Whether the verifier omits a final norm before ``lm_head``."""
    model_type = _config_verifier_model_type(config)
    return model_type is not None and model_type in NO_FINAL_NORM_MODEL_TYPES


def resolve_aux_hidden_state(config) -> str | None:
    """Return the vLLM ``aux_hidden_state`` tap mode required by the verifier.

    Qwen4 verifiers have no trailing RMSNorm and vLLM defaults their aux tap to
    ``"hc_mean"`` (pre-mixer stream average), so drafts trained against
    ``"block_input"`` extraction must record ``aux_hidden_state="block_input"``
    in the saved draft config for eval/serving parity. Non-Qwen4 verifiers
    return ``None`` so their saved configs remain unchanged.
    """
    return "block_input" if has_no_final_norm(config) else None


def resolve_verifier_norm_class(config) -> type:
    """The final-norm module class matching the verifier's convention.

    The frozen ``verifier_norm`` must match the verifier's terminal norm:
    ``nn.Identity`` for architectures with no trailing norm (Qwen4, whose
    ``hyper_connection_mixer`` output is captured via ``aux_hidden_state="block_input"``
    in ``scripts/launch_vllm.py``), ``Gemma3RMSNorm`` (``x * (1 + w)``) for the
    Gemma, Qwen3.5, Qwen3-Next, Step3.5 and MiniMax-M3 families, and
    ``Qwen3RMSNorm`` (``x * w``) otherwise, or the reconstructed verifier
    targets are silently mis-scaled.
    """
    if has_no_final_norm(config):
        return nn.Identity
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

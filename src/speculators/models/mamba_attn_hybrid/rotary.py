from copy import deepcopy
from typing import cast

from torch import nn
from transformers import PretrainedConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3RotaryEmbedding


def attention_rope(config: PretrainedConfig, layer_ids: list[int]) -> list[dict]:
    """Use the source layer's frequencies even when the draft uses a shorter window."""
    params = getattr(config, "rope_parameters", None) or {}
    layer_types = getattr(config, "layer_types", None)
    result = []
    for idx in layer_ids:
        layer_type = layer_types[idx] if layer_types else "full_attention"
        rope = dict(params.get(layer_type, params))
        if "full_attention" in rope or "sliding_attention" in rope:
            raise ValueError(
                f"Missing rotary parameters for layer {idx} ({layer_type})"
            )
        # Text tokens have the same position on all three MRoPE axes.
        rope.pop("mrope_section", None)
        rope.pop("mrope_interleaved", None)
        rope.setdefault("rope_type", "default")
        rope.setdefault("rope_theta", getattr(config, "rope_theta", 10000.0))
        if getattr(config, "partial_rotary_factor", None) is not None:
            rope.setdefault("partial_rotary_factor", config.partial_rotary_factor)
        result.append({"layer_type": layer_type, "rope_parameters": rope})
    return result


def build_rotary_embedding(
    config: PretrainedConfig, params: dict
) -> Qwen3RotaryEmbedding:
    # Qwen3 builds its frequency table from head_dim. Keep the projection width
    # unchanged and apply the partial factor only once, on a private config.
    rotary = cast("Qwen3Config", deepcopy(config))
    rope = params.copy()
    factor = rope.pop("partial_rotary_factor", 1.0)
    if "rope_dim" not in rope and not 0 < factor <= 1:
        raise ValueError(f"Invalid partial_rotary_factor {factor}")
    dim = rope.pop("rope_dim", int(config.head_dim * factor))
    if not 0 < dim <= config.head_dim or dim % 2:
        raise ValueError(
            f"Invalid rotary dimension {dim} for head size {config.head_dim}"
        )
    rotary.head_dim = dim
    rotary.rope_parameters = rope
    return Qwen3RotaryEmbedding(rotary)


def build_rotary_tables(
    config: PretrainedConfig, entries: list[dict]
) -> tuple[nn.ModuleList, list[int]]:
    """Share position embeddings between layers with the same frequencies."""
    params: list[dict] = []
    indices = []
    for entry in entries:
        rope = entry["rope_parameters"]
        if rope not in params:
            params.append(rope)
        indices.append(params.index(rope))
    tables = nn.ModuleList(build_rotary_embedding(config, rope) for rope in params)
    return tables, indices

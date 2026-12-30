"""Helpers for released deploy-format DFlash-family draft checkpoints.

Released draft directories use a flat vLLM deploy ``config.json`` with an
additional ``dflash_config`` or ``dspark_config`` section and no
``speculators_config``.  This module parses that layout into a normalised
description that the loader and tests can consume without duplicating the
merge rules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = ["read_released_draft_config"]


def read_released_draft_config(released_dir: str | Path) -> dict[str, Any]:
    """Parse and normalise a released deploy-format ``config.json``.

    The released files duplicate some keys across the top level, the
    ``dflash_config`` section and (DSpark) the ``dspark_config`` section; the
    top level wins, then ``dflash_config``, then ``dspark_config``.  The
    returned dict is flat and architecture-neutral so callers never have to
    re-implement the merge order.

    ``target_layer_ids`` is returned in released/z-lab convention (unshifted).
    Callers converting it to speculators auxiliary hidden-state layer ids must
    apply the same +1 shift as ``DFlashConverter``.
    """
    path = Path(released_dir)
    config_path = path / "config.json"
    if not config_path.is_file():
        raise ValueError(
            f"--from-released: '{path}' has no config.json; a released "
            "deploy-format checkpoint directory is required (flat qwen3-style "
            "config.json + model.safetensors)"
        )
    top = json.loads(config_path.read_text())
    if not isinstance(top, dict):
        raise ValueError(
            f"--from-released: '{config_path}' does not contain a JSON object"
        )
    dflash_cfg = top.get("dflash_config") or {}
    dspark_cfg = top.get("dspark_config") or {}
    if not isinstance(dflash_cfg, dict) or not isinstance(dspark_cfg, dict):
        raise ValueError(
            f"--from-released: 'dflash_config'/'dspark_config' in "
            f"'{config_path}' must be JSON objects"
        )
    merged: dict[str, Any] = {**dspark_cfg, **dflash_cfg, **top}

    required = (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "target_layer_ids",
    )
    missing = [key for key in required if merged.get(key) is None]
    if missing:
        raise ValueError(
            f"--from-released: '{config_path}' is missing required draft "
            f"dimensions: {missing}"
        )

    target_layer_ids = merged["target_layer_ids"]
    if not isinstance(target_layer_ids, list) or not target_layer_ids:
        raise ValueError(
            "--from-released: released 'target_layer_ids' must be a non-empty "
            "list of auxiliary hidden-state layer ids"
        )

    rope_parameters = merged.get("rope_parameters")
    rope_theta = merged.get("rope_theta")
    if rope_theta is None and isinstance(rope_parameters, dict):
        rope_theta = rope_parameters.get("rope_theta")
    if rope_theta is None:
        rope_theta = 10000.0

    def value_or_default(key: str, default: Any) -> Any:
        value = merged.get(key)
        return default if value is None else value

    def int_or_default(key: str, default: int) -> int:
        return int(value_or_default(key, default))

    return {
        # Decoder dimensions.
        "vocab_size": int(merged["vocab_size"]),
        "hidden_size": int(merged["hidden_size"]),
        "intermediate_size": int(merged["intermediate_size"]),
        "num_hidden_layers": int(merged["num_hidden_layers"]),
        "num_attention_heads": int(merged["num_attention_heads"]),
        "num_key_value_heads": int(merged["num_key_value_heads"]),
        "head_dim": merged.get("head_dim"),
        "hidden_act": value_or_default("hidden_act", "silu"),
        "max_position_embeddings": value_or_default("max_position_embeddings", 4096),
        "initializer_range": value_or_default("initializer_range", 0.02),
        "rms_norm_eps": value_or_default("rms_norm_eps", 1e-5),
        "sliding_window": value_or_default("sliding_window", 2048),
        "layer_types": list(merged.get("layer_types") or []),
        "rope_theta": rope_theta,
        "rope_parameters": rope_parameters,
        "is_causal": value_or_default("is_causal", None),
        # Speculator-level fields (dflash_config / dspark_config / top level).
        "draft_vocab_size": int_or_default(
            "draft_vocab_size", int(merged["vocab_size"])
        ),
        "block_size": int_or_default("block_size", 8),
        "mask_token_id": merged.get("mask_token_id"),
        # Released/z-lab convention (unshifted); see docstring.
        "target_layer_ids": [int(i) for i in target_layer_ids],
        # DSpark extras.
        "markov_rank": int_or_default("markov_rank", 256),
        "markov_head_type": value_or_default("markov_head_type", "vanilla"),
        "enable_confidence_head": bool(
            value_or_default("enable_confidence_head", True)
        ),
        "confidence_head_with_markov": bool(
            value_or_default("confidence_head_with_markov", True)
        ),
        # DFlash2 extras.
        "conv_kernel_size": int_or_default("conv_kernel_size", 2),
        "conv_group_size": int_or_default("conv_group_size", 16),
        "selector_rank": int_or_default("selector_rank", 256),
        "selector_top_k": int_or_default("selector_top_k", 16),
    }

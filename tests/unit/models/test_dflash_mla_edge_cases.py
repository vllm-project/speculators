"""Edge-case unit tests for DFlash dense MLA attention."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config

from speculators.models.dflash.mla import DFlashMLAAttention, _apply_mla_rope


def _rope_cache(kv_len: int, rope_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    angles = torch.randn(1, kv_len, rope_dim // 2)
    return (
        torch.cat([angles.cos(), angles.cos()], dim=-1),
        torch.cat([angles.sin(), angles.sin()], dim=-1),
    )


def _tiny_mla_config(**overrides) -> DeepseekV3Config:
    kwargs: dict[str, Any] = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "q_lora_rank": 16,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4,
        "v_head_dim": 8,
        "rope_interleave": True,
        "layer_types": ["full_attention"],
        "_attn_implementation": "eager",
    }
    kwargs.update(overrides)
    return DeepseekV3Config(n_routed_experts=0, first_k_dense_replace=1, **kwargs)


@pytest.mark.parametrize("interleave", [True, False])
@pytest.mark.parametrize("kv_len", [5, 0])
def test_apply_mla_rope_empty_query_preserves_shape_and_rotates_k(
    interleave: bool, kv_len: int
):
    rope_dim = 4
    q_rot = torch.randn(1, 2, 0, rope_dim)
    k_rot = torch.randn(1, 1, kv_len, rope_dim)
    cos, sin = _rope_cache(kv_len, rope_dim)

    q_out, k_out = _apply_mla_rope(interleave, q_rot, k_rot, cos, sin)

    assert q_out.shape == q_rot.shape
    assert k_out.shape == k_rot.shape
    if kv_len > 0:
        ref_k = k_rot.clone()
        _, expected_k = _apply_mla_rope(interleave, ref_k, ref_k, cos, sin)
        torch.testing.assert_close(k_out, expected_k)


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
@pytest.mark.parametrize("rope_interleave", [True, False])
def test_mla_attention_forward_empty_query(attn_impl: str, rope_interleave: bool):
    cfg = _tiny_mla_config(
        rope_interleave=rope_interleave, _attn_implementation=attn_impl
    )
    attn = DFlashMLAAttention(cfg, layer_idx=0)
    hidden = torch.randn(1, 0, cfg.hidden_size)
    target = torch.randn(1, 4, cfg.hidden_size)
    cos, sin = _rope_cache(4, cfg.qk_rope_head_dim)

    out, _ = attn(hidden, target, (cos, sin), attention_mask=None)

    assert out.shape == (1, 0, cfg.hidden_size)


@pytest.mark.parametrize("mutate_after_init", [False, True])
def test_mla_attention_rejects_v_head_dim_exceeding_qk_head_dim(
    mutate_after_init: bool,
):
    if mutate_after_init:
        cfg = _tiny_mla_config(v_head_dim=8)
        attn = DFlashMLAAttention(cfg, layer_idx=0)
        attn.v_head_dim = attn.qk_head_dim + 4
    else:
        cfg = _tiny_mla_config(v_head_dim=16)
        attn = DFlashMLAAttention(cfg, layer_idx=0)

    hidden = torch.randn(1, 2, cfg.hidden_size)
    target = torch.randn(1, 4, cfg.hidden_size)
    cos, sin = _rope_cache(6, cfg.qk_rope_head_dim)

    with pytest.raises(ValueError, match="v_head_dim"):
        attn(hidden, target, (cos, sin), attention_mask=None)

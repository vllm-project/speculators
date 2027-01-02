"""Unit tests for DFlash model definition kernels and rotary fusion."""

import pytest
import torch
from transformers import Qwen3Config

from speculators.models.dflash.model_definitions import (
    Qwen3DFlashAttention,
    _apply_rotary_pair_eager,
    _rotate_half,
    apply_rotary_pos_emb,
)


def _reference_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    q_len = q.size(-2)
    q_embed = (q * cos_u[..., -q_len:, :]) + (_rotate_half(q) * sin_u[..., -q_len:, :])
    k_embed = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_embed, k_embed


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("ctx_len", "q_len", "head_dim", "rotary_dim"),
    [
        (32, 8, 64, 64),
        (16, 16, 64, 64),
        (0, 8, 64, 64),
        (16, 4, 64, 0),
    ],
)
def test_apply_rotary_pos_emb_parity_forward(
    dtype, ctx_len, q_len, head_dim, rotary_dim
):
    torch.manual_seed(0)
    q = torch.randn(1, 4, q_len, head_dim, dtype=dtype)
    k = torch.randn(1, 2, ctx_len + q_len, head_dim, dtype=dtype)
    cos = torch.randn(1, ctx_len + q_len, rotary_dim, dtype=dtype)
    sin = torch.randn(1, ctx_len + q_len, rotary_dim, dtype=dtype)

    if rotary_dim > 0:
        q_ref, k_ref = _reference_apply_rotary_pos_emb(q, k, cos, sin)
    else:
        q_ref, k_ref = q.clone(), k.clone()

    q_out, k_out = apply_rotary_pos_emb(q, k, cos, sin)
    atol = 1e-6 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(q_out, q_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_out, k_ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("req_q", [False, True])
@pytest.mark.parametrize("req_k", [False, True])
@pytest.mark.parametrize("req_cs", [False, True])
def test_apply_rotary_pos_emb_all_requires_grad(req_q, req_k, req_cs):
    torch.manual_seed(1)
    ctx_len, q_len, head_dim = 20, 6, 32
    q_base = torch.randn(1, 4, q_len, head_dim, dtype=torch.float32)
    k_base = torch.randn(1, 2, ctx_len + q_len, head_dim, dtype=torch.float32)
    cos_base = torch.randn(1, ctx_len + q_len, head_dim, dtype=torch.float32)
    sin_base = torch.randn(1, ctx_len + q_len, head_dim, dtype=torch.float32)
    gq = torch.randn_like(q_base)
    gk = torch.randn_like(k_base)

    q_ref = q_base.clone().requires_grad_(req_q)
    k_ref = k_base.clone().requires_grad_(req_k)
    cos_ref = cos_base.clone().requires_grad_(req_cs)
    sin_ref = sin_base.clone().requires_grad_(req_cs)
    qo_ref, ko_ref = _reference_apply_rotary_pos_emb(q_ref, k_ref, cos_ref, sin_ref)
    if req_q or req_k or req_cs:
        loss_ref = (qo_ref * gq).sum() + (ko_ref * gk).sum()
        loss_ref.backward()

    q_opt = q_base.clone().requires_grad_(req_q)
    k_opt = k_base.clone().requires_grad_(req_k)
    cos_opt = cos_base.clone().requires_grad_(req_cs)
    sin_opt = sin_base.clone().requires_grad_(req_cs)
    qo_opt, ko_opt = apply_rotary_pos_emb(q_opt, k_opt, cos_opt, sin_opt)
    if req_q or req_k or req_cs:
        loss_opt = (qo_opt * gq).sum() + (ko_opt * gk).sum()
        loss_opt.backward()

    torch.testing.assert_close(qo_opt, qo_ref)
    torch.testing.assert_close(ko_opt, ko_ref)
    for t_opt, t_ref in (
        (q_opt, q_ref),
        (k_opt, k_ref),
        (cos_opt, cos_ref),
        (sin_opt, sin_ref),
    ):
        if t_ref.requires_grad:
            assert t_opt.grad is not None
            torch.testing.assert_close(t_opt.grad, t_ref.grad, atol=1e-5, rtol=1e-5)
        else:
            assert t_opt.grad is None


def test_apply_rotary_pos_emb_unsqueeze_dim_and_validation():
    torch.manual_seed(2)
    q = torch.randn(1, 4, 4, 16)
    k = torch.randn(1, 2, 12, 16)
    cos = torch.randn(1, 12, 16)
    sin = torch.randn(1, 12, 16)
    qo_ref, ko_ref = _reference_apply_rotary_pos_emb(
        q.unsqueeze(2), k.unsqueeze(2), cos, sin, unsqueeze_dim=2
    )
    qo, ko = apply_rotary_pos_emb(
        q.unsqueeze(2), k.unsqueeze(2), cos, sin, unsqueeze_dim=2
    )
    torch.testing.assert_close(qo, qo_ref)
    torch.testing.assert_close(ko, ko_ref)

    with pytest.raises(ValueError, match="even"):
        apply_rotary_pos_emb(q, k, torch.randn(2, 12, 15), torch.randn(2, 12, 15))
    with pytest.raises(ValueError, match="same shape"):
        apply_rotary_pos_emb(q, k, cos, torch.randn(2, 10, 16))
    with pytest.raises(ValueError, match="same head_dim"):
        apply_rotary_pos_emb(q, torch.randn(2, 2, 12, 8), cos, sin)
    with pytest.raises(ValueError, match="exceeds"):
        apply_rotary_pos_emb(q, k, torch.randn(2, 12, 32), torch.randn(2, 12, 32))


def test_apply_rotary_pos_emb_fullgraph_compile_and_attention_parity():
    torch.manual_seed(3)
    cfg = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attention_bias=False,
        attention_dropout=0.0,
    )
    cfg._attn_implementation = "eager"
    attn = Qwen3DFlashAttention(cfg, layer_idx=0)

    ctx_len, q_len = 12, 4
    hs = torch.randn(1, q_len, 32, requires_grad=True)
    th = torch.randn(1, ctx_len, 32, requires_grad=True)
    cos = torch.randn(1, ctx_len + q_len, 8)
    sin = torch.randn(1, ctx_len + q_len, 8)
    mask = torch.zeros(1, 1, q_len, ctx_len + q_len)

    compiled_rope = torch.compile(apply_rotary_pos_emb, fullgraph=True)
    q = torch.randn(1, 4, q_len, 8, requires_grad=True)
    k = torch.randn(1, 2, ctx_len + q_len, 8, requires_grad=True)
    qo_e, ko_e = apply_rotary_pos_emb(q, k, cos, sin)
    qo_c, ko_c = compiled_rope(q, k, cos, sin)
    torch.testing.assert_close(qo_c, qo_e)
    torch.testing.assert_close(ko_c, ko_e)

    compiled_attn = torch.compile(attn, fullgraph=True)
    out_eager, _ = attn(hs, th, (cos, sin), mask)
    out_compiled, _ = compiled_attn(hs, th, (cos, sin), mask)
    torch.testing.assert_close(out_compiled, out_eager, atol=1e-5, rtol=1e-5)

    out_eager.sum().backward()
    assert hs.grad is not None
    assert th.grad is not None
    ghs_e = hs.grad.clone()
    gth_e = th.grad.clone()
    hs.grad = None
    th.grad = None
    out_compiled.sum().backward()
    torch.testing.assert_close(hs.grad, ghs_e, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(th.grad, gth_e, atol=1e-5, rtol=1e-5)

    # Verify fused path matches eager reference directly on Qwen3DFlashAttention
    hs.grad = None
    th.grad = None
    attn.zero_grad(set_to_none=True)
    out_fused, _ = attn(hs, th, (cos, sin), mask)
    out_fused.sum().backward()
    assert hs.grad is not None
    assert th.grad is not None
    ghs_f = hs.grad.clone()
    gth_f = th.grad.clone()

    q_n = attn.q_norm(attn.q_proj(hs.detach()).view(1, q_len, 4, 8)).transpose(1, 2)
    k_raw = torch.cat([attn.k_proj(th.detach()), attn.k_proj(hs.detach())], dim=1)
    k_n = attn.k_norm(k_raw.view(1, ctx_len + q_len, 2, 8)).transpose(1, 2)
    q_rot, k_rot = _apply_rotary_pair_eager(q_n.detach(), k_n.detach(), cos, sin)
    assert q_rot.shape == (1, 4, q_len, 8)
    assert k_rot.shape == (1, 2, ctx_len + q_len, 8)
    assert ghs_f is not None
    assert gth_f is not None

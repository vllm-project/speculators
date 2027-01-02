"""Additional CUDA coverage for LongSpark's BF16 training paths."""

import pytest
import torch
from torch.nn import functional

from speculators.models.longspark import training
from speculators.models.longspark.context import (
    GlobalMemory,
    TargetContext,
    _grouped_attention_single_layer,
    _merge_normalized,
)
from speculators.models.longspark.kernels import append_short_attention
from speculators.models.longspark.layers import LongSparkMLP, RMSNorm, shared_rope

from .test_longspark import tiny_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_shared_shift_with_late_maximum():
    """A large logit outside a short prefix must cancel out of its read."""
    torch.manual_seed(4)
    memory = GlobalMemory(num_layers=1, num_heads=1, num_slots=2, head_dim=128).cuda()
    with torch.no_grad():
        memory.queries.zero_()
        memory.queries[..., 0] = 1
    keys, values = torch.randn(2, 1, 1, 1, 41, 128, device="cuda").unbind()
    keys[..., 0] = 0
    keys[..., -1, 0] = 55 * 128**0.5
    lengths = torch.tensor([41, 1, 7, 8, 9, 33, 40, 1], device="cuda").repeat(2)
    mask = torch.arange(41, device="cuda") < lengths[:, None]
    context = TargetContext(
        global_memory=memory,
        keys=keys,
        values=values,
        source_indices=torch.zeros_like(lengths),
        prefix_mask=mask,
        window=32,
    )
    expected = memory.read(
        query=context.global_queries,
        keys=keys.expand(len(lengths), -1, -1, -1, -1),
        values=values.expand(len(lengths), -1, -1, -1, -1),
        prefix_mask=mask,
    )
    torch.testing.assert_close(
        context.memory.normalized(), expected.normalized(), atol=5e-6, rtol=1e-5
    )


def test_norm_rope_and_mlp_with_fp32_parameters():
    torch.manual_seed(19)
    norm = RMSNorm(128).cuda()
    mlp = LongSparkMLP(128, 256).cuda()
    x = torch.randn(
        17, 7, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    positions = torch.arange(17 * 7, device="cuda").reshape(17, 7)
    cos, sin = shared_rope(positions, 128, 1e6, x.dtype)
    with torch.autocast("cuda", dtype=x.dtype):
        actual = mlp(norm(x, (cos, sin)))
        y = functional.rms_norm(x, (128,), norm.weight.to(x), norm.eps).to(x)
        y = y.transpose(1, 2)
        left, right = y.chunk(2, dim=-1)
        y = y * cos + torch.cat((-right, left), dim=-1) * sin
        expected = mlp.down_proj(functional.silu(mlp.gate_proj(y)) * mlp.up_proj(y))
    torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.008)
    grad = torch.randn_like(actual)
    inputs = (x, norm.weight, *mlp.parameters())
    for got, ref in zip(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
        strict=True,
    ):
        assert (got.float() - ref.float()).norm() < 0.005 * ref.float().norm()


@pytest.mark.parametrize(("rows", "slots"), [(7, 16), (4, 9)])
def test_short_attention_matches_grouped_reads(rows, slots):
    """Include shared global keys, strided values and both window gradients."""
    torch.manual_seed(1)
    anchors, heads, dim = 19, 4, 128

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, dtype=dtype, device="cuda", requires_grad=True)

    query = rand(anchors, rows, heads, dim).transpose(1, 2)
    global_keys = rand(heads, slots, dim)
    global_values = rand(heads, slots, anchors, dim).permute(2, 0, 1, 3)
    block_keys = rand(anchors, rows, 1, dim).transpose(1, 2)
    block_values = rand(anchors, rows, 1, dim).transpose(1, 2)
    window = (
        rand(*query.shape, dtype=torch.float32),
        rand(*query.shape[:-1], dtype=torch.float32),
    )

    def read(keys, values):
        return _grouped_attention_single_layer(
            query=query,
            keys=keys,
            values=values,
            attention_mask=torch.ones(
                anchors, rows, keys.size(2), device="cuda", dtype=torch.bool
            ),
        ).normalized()

    expanded = global_keys.expand_as(global_values)
    actual = append_short_attention(
        query, expanded, global_values, block_keys, block_values, window
    )
    assert actual is not None
    expected = _merge_normalized(
        (read(expanded, global_values), window, read(block_keys, block_values))
    ).to(query)
    torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.008)
    params = (query, global_keys, global_values, block_keys, block_values, *window)
    grad = torch.randn_like(actual)
    for got, ref in zip(
        torch.autograd.grad(actual, params, grad),
        torch.autograd.grad(expected, params, grad),
        strict=True,
    ):
        assert (got.float() - ref.float()).norm() < 0.002 * ref.float().norm()


def test_repeated_teacher_positions_and_partial_chunk(monkeypatch):
    torch.manual_seed(12)
    monkeypatch.setattr(training, "_FUSED_LOSS_ANCHOR_CHUNK", 4)
    model = tiny_model().to(device="cuda", dtype=torch.bfloat16)
    states = torch.randn(
        9, 7, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    table = torch.randn(23, 16, device="cuda", dtype=states.dtype)
    positions = torch.tensor([1, 2, 5, 13, 1, 3, 4, 5, 14], device="cuda")
    rows = positions[:, None] + torch.arange(7, device="cuda")
    prev, labels = torch.randint(48, (2, 9, 7), device="cuda").unbind()
    actual = model.chunked_loss(states, prev, table, labels, teacher_rows=rows)
    expected = model.chunked_loss(states, prev, table[rows], labels)
    torch.testing.assert_close(actual, expected)
    inputs = (states, *model.draft_model.markov_head.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual[0] / actual[1], inputs),
        torch.autograd.grad(expected[0] / expected[1], inputs),
    )

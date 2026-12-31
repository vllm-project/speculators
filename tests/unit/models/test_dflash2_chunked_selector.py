"""DFlash2 chunked candidate selection against dense references (CPU)."""

import pytest
import torch

from speculators.models.dflash2.chunked_selector import (
    _candidates,
    _gather_logits,
    candidate_ids_and_target_logits,
    gather_logits,
)

ROWS, HIDDEN, VOCAB, TOP_K = 10, 6, 37, 4


def _operands(shared: bool = False):
    gen = torch.Generator().manual_seed(0)
    hidden = torch.randn(1, ROWS, HIDDEN, generator=gen)
    weight = torch.randn(VOCAB, HIDDEN, generator=gen)
    verifier_hidden = torch.randn(1, ROWS, HIDDEN, generator=gen)
    target_weight = weight if shared else torch.randn(VOCAB, HIDDEN, generator=gen)
    return hidden, weight, verifier_hidden, target_weight


@pytest.mark.parametrize("chunk_rows", [3, None])  # 3: uneven final chunk
@pytest.mark.parametrize("shared", [False, True])
def test_candidates_match_dense(chunk_rows, shared):
    hidden, weight, verifier_hidden, target_weight = _operands(shared)
    ids, target_logits, log_normalizer = candidate_ids_and_target_logits(
        hidden, weight, verifier_hidden, target_weight, TOP_K, chunk_rows
    )
    targets = verifier_hidden @ target_weight.T
    expected_ids = (hidden @ weight.T).topk(TOP_K, dim=-1).indices
    assert ids.shape == (1, ROWS, TOP_K)
    torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(target_logits, targets.gather(-1, expected_ids))
    torch.testing.assert_close(log_normalizer, torch.logsumexp(targets, dim=-1))


@pytest.mark.parametrize("chunk_rows", [3, None])
def test_gather_logits_matches_dense_values_and_hidden_grad(chunk_rows):
    hidden, weight, _, _ = _operands()
    ids = torch.randint(0, VOCAB, (1, ROWS, TOP_K), generator=torch.Generator())
    grad = torch.randn(1, ROWS, TOP_K)

    leaf = hidden.clone().requires_grad_()
    values = gather_logits(leaf, weight, ids, chunk_rows)
    (values * grad).sum().backward()

    dense_leaf = hidden.clone().requires_grad_()
    expected = (dense_leaf @ weight.T).gather(-1, ids)
    (expected * grad).sum().backward()

    torch.testing.assert_close(values, expected)
    torch.testing.assert_close(leaf.grad, dense_leaf.grad)
    assert weight.grad is None


def test_gather_logits_rejects_a_trainable_head():
    hidden, weight, _, _ = _operands()
    ids = torch.zeros(1, ROWS, TOP_K, dtype=torch.long)
    with pytest.raises(ValueError, match="frozen"):
        gather_logits(hidden, weight.requires_grad_(), ids)


def test_autocast_fp32_hidden_with_bf16_head():
    """The trainer's bf16 autocast with fp32 activations and a precast bf16
    head: the values match the bf16 lm_head output and the gradient reaching
    the fp32 hidden states stays fp32."""
    hidden, weight, verifier_hidden, _ = _operands()
    weight = weight.bfloat16()
    ids = torch.randint(0, VOCAB, (1, ROWS, TOP_K), generator=torch.Generator())
    leaf = hidden.clone().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        values = gather_logits(leaf, weight, ids, chunk_rows=3)
        candidates = candidate_ids_and_target_logits(
            hidden, weight, verifier_hidden, weight, TOP_K, chunk_rows=3
        )
    values.float().sum().backward()

    dense = (hidden.bfloat16() @ weight.T).gather(-1, ids)
    assert values.dtype == torch.bfloat16
    torch.testing.assert_close(values, dense)
    assert leaf.grad is not None
    assert leaf.grad.dtype == torch.float32
    assert candidates[1].dtype == torch.float32


def test_ops_pass_opcheck():
    """Schema, fake (meta) kernels and autograd registration, as torch.compile
    needs them."""
    hidden, weight, verifier_hidden, target_weight = _operands()
    flat = hidden.view(ROWS, HIDDEN)
    torch.library.opcheck(
        _candidates,
        (flat, weight, verifier_hidden.view(ROWS, HIDDEN), target_weight, TOP_K, 3),
    )
    ids = torch.randint(0, VOCAB, (ROWS, TOP_K), generator=torch.Generator())
    torch.library.opcheck(
        _gather_logits, (flat.clone().requires_grad_(), weight, ids, 3)
    )


def test_compiles_as_one_graph():
    hidden, weight, verifier_hidden, target_weight = _operands()

    def selector(hidden):
        ids, _, _ = candidate_ids_and_target_logits(
            hidden, weight, verifier_hidden, target_weight, TOP_K, chunk_rows=3
        )
        return gather_logits(hidden, weight, ids, chunk_rows=3)

    compiled = torch.compile(selector, backend="aot_eager", fullgraph=True)
    torch.testing.assert_close(compiled(hidden), selector(hidden))

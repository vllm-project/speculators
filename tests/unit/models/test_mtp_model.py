"""Unit tests for MTPDraftModel forward pass."""

import math

import pytest
import torch
from safetensors import safe_open

import speculators.models.mtp.core as mtp_core
from speculators.models.mtp.core import _prepare_mtp_position_ids

BATCH = 1
SEQ_LEN = 10


def test_qwen35_position_ids_are_expanded_for_new_transformers():
    position_ids = torch.arange(8).unsqueeze(0)

    text_position_ids, rotary_position_ids = _prepare_mtp_position_ids(
        position_ids, valid_len=6, model_type="qwen3_5_text"
    )

    assert text_position_ids.shape == (1, 6)
    assert rotary_position_ids.shape == (3, 1, 6)
    assert torch.equal(rotary_position_ids[0], text_position_ids)
    assert torch.equal(rotary_position_ids[1], text_position_ids)
    assert torch.equal(rotary_position_ids[2], text_position_ids)


def test_qwen35_position_ids_accept_existing_mrope_layout():
    position_ids = torch.arange(24).reshape(3, 2, 4)

    text_position_ids, rotary_position_ids = _prepare_mtp_position_ids(
        position_ids, valid_len=3, model_type="qwen3_5_moe_text"
    )

    assert torch.equal(text_position_ids, position_ids[0, :, :3])
    assert torch.equal(rotary_position_ids, position_ids[:, :, :3])


def test_non_qwen35_position_ids_remain_2d():
    position_ids = torch.arange(8).unsqueeze(0)

    text_position_ids, rotary_position_ids = _prepare_mtp_position_ids(
        position_ids, valid_len=6, model_type="qwen3"
    )

    assert torch.equal(text_position_ids, position_ids[:, :6])
    assert torch.equal(rotary_position_ids, position_ids[:, :6])


# ===== Forward output structure =====


def test_forward_output_structure(mtp_model, seed):
    """Verify draft-token shapes, loss, and per-step metrics in one forward pass."""
    num_steps = mtp_model.config.num_speculative_steps
    hidden_size = mtp_model.config.hidden_size
    vocab_size = mtp_model.config.vocab_size
    input_ids = torch.randint(0, vocab_size, (BATCH, SEQ_LEN))
    hidden_states = torch.randn(BATCH, SEQ_LEN, hidden_size)
    with torch.no_grad():
        draft_tokens, total_loss, metrics = mtp_model(
            input_ids=input_ids,
            hidden_states=hidden_states,
            document_ids=torch.zeros_like(input_ids),
        )

    assert len(draft_tokens) == num_steps
    for step in range(num_steps):
        # greedy predictions at the supervised positions: every anchor whose
        # step target (t + step + 2) is still inside the sequence
        assert draft_tokens[step].shape == (SEQ_LEN - step - 2,)

    assert total_loss.dim() == 0
    assert torch.isfinite(total_loss)
    assert total_loss >= 0
    torch.testing.assert_close(metrics["loss_sum"], total_loss)
    assert metrics["loss_total"].item() == sum(t.numel() for t in draft_tokens)

    expected_keys = {f"loss_step_{k}" for k in range(num_steps)} | {
        "loss_sum",
        "loss_total",
    }
    for k in range(1, num_steps + 1):
        expected_keys |= {
            f"accept_pos_{k}_sum",
            f"accept_pos_{k}_total",
            f"step_{k}_acc_sum",
            f"step_{k}_acc_total",
        }
    assert set(metrics.keys()) == expected_keys
    for key in expected_keys:
        assert math.isfinite(metrics[key])
    # accept at position k requires steps 1..k all correct
    for k in range(1, num_steps):
        assert metrics[f"accept_pos_{k + 1}_sum"] <= metrics[f"accept_pos_{k}_sum"]


# ===== Loss masking =====


class TestLossMasking:
    def test_zero_mask_ignores_all_targets(self, mtp_model, seed):
        """An all-zero loss mask contributes zero loss and zero predictions."""
        hidden_size = mtp_model.config.hidden_size
        vocab_size = mtp_model.config.vocab_size
        input_ids = torch.randint(0, vocab_size, (BATCH, SEQ_LEN))
        hidden_states = torch.randn(BATCH, SEQ_LEN, hidden_size)
        loss_mask = torch.zeros(BATCH, SEQ_LEN)
        with torch.no_grad():
            _, total_loss, metrics = mtp_model(
                input_ids=input_ids,
                hidden_states=hidden_states,
                document_ids=torch.zeros_like(input_ids),
                loss_mask=loss_mask,
            )
        assert total_loss == 0.0
        assert metrics["loss_total"].item() == 0

    def test_partial_mask_changes_loss(self, mtp_model, seed):
        """Masking some positions should change the loss vs no mask."""
        hidden_size = mtp_model.config.hidden_size
        vocab_size = mtp_model.config.vocab_size
        input_ids = torch.randint(0, vocab_size, (BATCH, SEQ_LEN))
        hidden_states = torch.randn(BATCH, SEQ_LEN, hidden_size)
        document_ids = torch.zeros_like(input_ids)
        with torch.no_grad():
            _, loss_no_mask, _ = mtp_model(
                input_ids=input_ids,
                hidden_states=hidden_states,
                document_ids=document_ids,
            )
            mask = torch.ones(BATCH, SEQ_LEN)
            mask[:, -3:] = 0
            _, loss_partial_mask, _ = mtp_model(
                input_ids=input_ids,
                hidden_states=hidden_states,
                document_ids=document_ids,
                loss_mask=mask,
            )
        assert loss_no_mask != loss_partial_mask


# ===== Step weights =====


class TestStepWeights:
    def test_zero_weight_zeroes_step_loss(self, mtp_model, seed):
        hidden_size = mtp_model.config.hidden_size
        vocab_size = mtp_model.config.vocab_size
        input_ids = torch.randint(0, vocab_size, (BATCH, SEQ_LEN))
        hidden_states = torch.randn(BATCH, SEQ_LEN, hidden_size)
        with torch.no_grad():
            _, _, metrics = mtp_model(
                input_ids=input_ids,
                hidden_states=hidden_states,
                document_ids=torch.zeros_like(input_ids),
                step_weights=[1.0, 0.0, 0.0],
            )
        assert metrics["loss_step_0"] > 0
        assert metrics["loss_step_1"] == 0.0
        assert metrics["loss_step_2"] == 0.0


# ===== Short sequence truncation =====


@pytest.mark.parametrize("short_len", [2, 3])
def test_short_sequence_fewer_steps(mtp_model, seed, short_len):
    num_steps = mtp_model.config.num_speculative_steps
    hidden_size = mtp_model.config.hidden_size
    vocab_size = mtp_model.config.vocab_size
    input_ids = torch.randint(0, vocab_size, (BATCH, short_len))
    hidden_states = torch.randn(BATCH, short_len, hidden_size)
    with torch.no_grad():
        draft_tokens, _, metrics = mtp_model(
            input_ids=input_ids,
            hidden_states=hidden_states,
            document_ids=torch.zeros_like(input_ids),
        )
    assert len(draft_tokens) == short_len - 2
    assert metrics["loss_total"].item() == sum(t.numel() for t in draft_tokens)
    for step in range(len(draft_tokens), num_steps):
        assert metrics[f"loss_step_{step}"].is_floating_point()
        assert metrics[f"loss_step_{step}"].item() == 0
        for key in (f"accept_pos_{step + 1}", f"step_{step + 1}_acc"):
            for suffix in ("sum", "total"):
                value = metrics[f"{key}_{suffix}"]
                assert value.dtype == torch.int64
                assert value.item() == 0


# ===== vLLM-aligned (TTT) forward =====


def test_ttt_forward_is_document_local(mtp_model, seed):
    """Changing one packed document must not change the other's predictions."""
    num_steps = mtp_model.config.num_speculative_steps
    first, second = 4, 4
    n = first + second
    seq_len = n + num_steps + 1
    position_ids = torch.zeros(1, seq_len, dtype=torch.long)
    position_ids[0, :n] = torch.cat([torch.arange(first), torch.arange(second)])
    # two packed documents, then padding
    document_ids = torch.full((1, seq_len), -1, dtype=torch.long)
    document_ids[0, :n] = torch.cat(
        [torch.zeros(first, dtype=torch.long), torch.ones(second, dtype=torch.long)]
    )
    input_ids = torch.randint(0, mtp_model.config.vocab_size, (1, seq_len))
    hidden_states = torch.randn(1, seq_len, mtp_model.config.hidden_size)

    def run(ids, hs):
        with torch.no_grad():
            tokens, _, _ = mtp_model(
                input_ids=ids,
                hidden_states=hs,
                document_ids=document_ids,
                position_ids=position_ids,
            )
        return tokens

    base = run(input_ids, hidden_states)
    ids2, hs2 = input_ids.clone(), hidden_states.clone()
    ids2[0, first + 2 :] = (ids2[0, first + 2 :] + 1) % mtp_model.config.vocab_size
    hs2[0, first:] = torch.randn_like(hs2[0, first:])
    changed = run(ids2, hs2)
    for step in range(num_steps):
        # anchors whose step target (t + step + 2) is in the first document come
        # first; no anchor's target may cross into the second document
        keep = first - step - 2
        assert torch.equal(base[step][:keep], changed[step][:keep])
        assert base[step].shape[0] == keep + (second - step - 2)


def test_forward_applies_frozen_verifier_norm(mtp_model, seed):
    """Hidden states go through the verifier's final norm, as vLLM feeds them."""
    assert not mtp_model.verifier_norm.weight.requires_grad
    input_ids = torch.randint(0, mtp_model.config.vocab_size, (BATCH, SEQ_LEN))
    hidden_states = torch.randn(BATCH, SEQ_LEN, mtp_model.config.hidden_size)

    def loss():
        with torch.no_grad():
            return mtp_model(
                input_ids=input_ids,
                hidden_states=hidden_states,
                document_ids=torch.zeros_like(input_ids),
            )[1]

    before = loss()
    # non-uniform: the MTP layer re-normalizes its hidden input, which would
    # cancel a uniform gain
    with torch.no_grad():
        mtp_model.verifier_norm.weight.copy_(
            torch.randn_like(mtp_model.verifier_norm.weight)
        )
    assert loss() != before


def test_verifier_norm_is_not_saved(mtp_model, tmp_path):
    mtp_model.save_pretrained(tmp_path)
    keys = set()
    for path in tmp_path.glob("*.safetensors"):
        with safe_open(path, framework="pt") as f:
            keys |= set(f.keys())
    assert keys
    assert "verifier_norm.weight" not in keys


# ===== Chunked LM head + CE =====


def test_head_ce_chunking_matches_single_chunk(mtp_model, seed, monkeypatch):
    """Chunked, checkpointed LM head + CE gives the same loss, predictions and
    grads as one unchunked pass."""
    num_positions = 7
    hidden = torch.randn(num_positions, mtp_model.config.hidden_size)
    targets = torch.randint(0, mtp_model.config.vocab_size, (num_positions,))

    def run(chunk):
        monkeypatch.setattr(mtp_core, "_HEAD_CE_CHUNK", chunk)
        h = hidden.clone().requires_grad_()
        mtp_model.zero_grad()
        loss, pred = mtp_model._head_ce_chunked(h, targets)
        loss.sum().backward()
        return loss.detach(), pred, h.grad, mtp_model.lm_head.weight.grad.clone()

    mtp_model.lm_head.weight.requires_grad_(True)
    full = run(num_positions)
    chunked = run(3)  # uneven last chunk
    for a, b in zip(chunked, full, strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("weight_requires_grad", [True, False])
def test_head_ce_chunking_matches_baseline_bf16_and_nograd(
    mtp_model, seed, monkeypatch, weight_requires_grad
):
    """Fused chunked LM head + CE matches baseline checkpointed CE in bf16 and eval."""
    num_positions = 11
    mtp_model.lm_head.to(torch.bfloat16)
    hidden = torch.randn(
        num_positions, mtp_model.config.hidden_size, dtype=torch.bfloat16
    )
    targets = torch.randint(0, mtp_model.config.vocab_size, (num_positions,))
    mtp_model.lm_head.weight.requires_grad_(weight_requires_grad)

    def run_baseline(chunk, grad_enabled):
        monkeypatch.setattr(mtp_core, "_HEAD_CE_CHUNK", chunk)
        h = hidden.clone().requires_grad_(grad_enabled)
        mtp_model.zero_grad()
        losses, preds = [], []
        for start in range(0, num_positions, chunk):
            h_c = h[start : start + chunk]
            t_c = targets[start : start + chunk]
            if grad_enabled:
                l_c, p_c = torch.utils.checkpoint.checkpoint(
                    mtp_model._head_ce, h_c, t_c, use_reentrant=False
                )
            else:
                l_c, p_c = mtp_model._head_ce(h_c, t_c)
            losses.append(l_c)
            preds.append(p_c)
        loss = torch.cat(losses)
        pred = torch.cat(preds)
        if grad_enabled:
            loss.sum().backward()
        w_grad = (
            mtp_model.lm_head.weight.grad.clone()
            if (grad_enabled and weight_requires_grad)
            else None
        )
        return loss.detach(), pred, h.grad, w_grad

    def run_opt(chunk, grad_enabled):
        monkeypatch.setattr(mtp_core, "_HEAD_CE_CHUNK", chunk)
        h = hidden.clone().requires_grad_(grad_enabled)
        mtp_model.zero_grad()
        with torch.set_grad_enabled(grad_enabled):
            loss, pred = mtp_model._head_ce_chunked(h, targets)
            if grad_enabled:
                loss.sum().backward()
        w_grad = (
            mtp_model.lm_head.weight.grad.clone()
            if (grad_enabled and weight_requires_grad)
            else None
        )
        return loss.detach(), pred, h.grad, w_grad

    ref = run_baseline(num_positions, grad_enabled=True)
    opt = run_opt(4, grad_enabled=True)
    torch.testing.assert_close(opt[0], ref[0], atol=1e-4, rtol=1e-4)
    assert torch.equal(opt[1], ref[1])
    assert opt[2] is not None
    assert ref[2] is not None
    torch.testing.assert_close(opt[2], ref[2], atol=5e-2, rtol=1e-2)
    if weight_requires_grad:
        assert opt[3] is not None
        assert ref[3] is not None
        torch.testing.assert_close(opt[3], ref[3], atol=5e-2, rtol=1e-2)
    else:
        assert opt[3] is None

    ref_eval = run_baseline(4, grad_enabled=False)
    opt_eval = run_opt(4, grad_enabled=False)
    torch.testing.assert_close(opt_eval[0], ref_eval[0], atol=1e-4, rtol=1e-4)
    assert torch.equal(opt_eval[1], ref_eval[1])


def test_head_ce_chunking_non_uniform_upstream_weights(mtp_model, seed, monkeypatch):
    """Non-uniform per-token upstream loss weights match exact single-chunk grads."""
    num_positions = 9
    hidden = torch.randn(num_positions, mtp_model.config.hidden_size)
    targets = torch.randint(0, mtp_model.config.vocab_size, (num_positions,))
    token_weights = torch.linspace(0.5, 2.0, num_positions)
    mtp_model.lm_head.weight.requires_grad_(True)

    def run(chunk):
        monkeypatch.setattr(mtp_core, "_HEAD_CE_CHUNK", chunk)
        h = hidden.clone().requires_grad_()
        mtp_model.zero_grad()
        loss, pred = mtp_model._head_ce_chunked(h, targets)
        (loss * token_weights).sum().backward()
        assert h.grad is not None
        assert mtp_model.lm_head.weight.grad is not None
        return (
            loss.detach(),
            pred,
            h.grad.clone(),
            mtp_model.lm_head.weight.grad.clone(),
        )

    ref = run(num_positions)
    opt = run(4)
    for a, b in zip(opt, ref, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_head_ce_chunking_empty_positions_preserves_graph(mtp_model, seed):
    """Zero supervised positions keep a differentiable zero loss for backward/DDP."""
    hidden = torch.randn(0, mtp_model.config.hidden_size, requires_grad=True)
    targets = torch.empty(0, dtype=torch.long)
    mtp_model.lm_head.weight.requires_grad_(True)

    loss, pred = mtp_model._head_ce_chunked(hidden, targets)
    assert loss.shape == (0,)
    assert pred.shape == (0,)
    assert loss.requires_grad
    loss.sum().backward()
    assert hidden.grad is not None
    assert hidden.grad.shape == (0, mtp_model.config.hidden_size)

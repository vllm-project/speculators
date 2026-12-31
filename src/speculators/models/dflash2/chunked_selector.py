"""Candidate selection for DFlash2 without ``[N, V]`` logits (``fused_linear``).

Beyond what the fused_linear unary loss pass returns (losses, both argmaxes),
the selector needs:

- the draft top-k ids, and for the candidate-mass metric the target logits at
  those ids plus the full-vocab target log-normalizer. One chunk loop over the
  draft and target logit tiles gives all three
  (``candidate_ids_and_target_logits``);
- the differentiable draft logits at the training candidate ids, which may
  differ from the top-k ids where the ``"replace"`` miss policy injected the
  target. That needs no tile: each value is ``hidden . weight[id]``
  (``gather_logits``). Backward is the same contraction against the incoming
  gradient; the head is frozen and gets none.

Both loops are ``torch.library.custom_op``s, as in ``losses.fused_linear``:
traced, they would unroll per chunk count and recompile when the row count
changes. Operands are cast to the autocast dtype first and the ops run with
autocast off, so the tiles match the materialized ``lm_head`` outputs.
"""

import os

import torch

__all__ = ["candidate_ids_and_target_logits", "gather_logits"]

# Same budget variable as losses.fused_linear (not imported: that module
# requires Triton at import time, these ops do not).
_BUDGET_ENV = "SPECULATORS_FUSED_LINEAR_BUDGET_MIB"
_DEFAULT_BUDGET_MIB = 4096
_MIN_CHUNK_ROWS = 64
_MAX_CHUNK_ROWS = 2048


def _chunk_rows(bytes_per_row: int, rows: int) -> int:
    budget = int(os.environ.get(_BUDGET_ENV, _DEFAULT_BUDGET_MIB)) * 1024**2
    fit = max(budget // bytes_per_row, 1)
    chunk = max(1 << (fit.bit_length() - 1), _MIN_CHUNK_ROWS)
    return min(chunk, _MAX_CHUNK_ROWS, max(rows, 1))


def _chunks(rows: int, chunk_rows: int):
    for start in range(0, rows, chunk_rows):
        yield start, min(start + chunk_rows, rows)


def _autocast_operands(*tensors: torch.Tensor) -> list[torch.Tensor]:
    device_type = tensors[0].device.type
    if not torch.is_autocast_enabled(device_type):
        return list(tensors)
    dtype = torch.get_autocast_dtype(device_type)
    return [tensor.to(dtype) for tensor in tensors]


@torch.library.custom_op("speculators::dflash2_candidates", mutates_args=())
def _candidates(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    verifier_hidden: torch.Tensor,
    target_weight: torch.Tensor,
    top_k: int,
    chunk_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = hidden.shape[0]
    ids = hidden.new_empty((rows, top_k), dtype=torch.int64)
    target_logits = hidden.new_empty((rows, top_k), dtype=torch.float32)
    log_normalizer = hidden.new_empty((rows,), dtype=torch.float32)
    with torch.autocast(hidden.device.type, enabled=False):
        for start, end in _chunks(rows, chunk_rows):
            chunk_ids = (hidden[start:end] @ weight.t()).topk(top_k, dim=-1).indices
            targets = verifier_hidden[start:end] @ target_weight.t()
            ids[start:end] = chunk_ids
            target_logits[start:end] = targets.gather(-1, chunk_ids).float()
            torch.logsumexp(targets.float(), dim=-1, out=log_normalizer[start:end])
            del targets
    return ids, target_logits, log_normalizer


@_candidates.register_fake
def _(hidden, weight, verifier_hidden, target_weight, top_k, chunk_rows):
    del weight, verifier_hidden, target_weight, chunk_rows
    rows = hidden.shape[0]
    return (
        hidden.new_empty((rows, top_k), dtype=torch.int64),
        hidden.new_empty((rows, top_k), dtype=torch.float32),
        hidden.new_empty((rows,), dtype=torch.float32),
    )


@torch.no_grad()
def candidate_ids_and_target_logits(
    hidden: torch.Tensor,  # [..., H] post-norm draft hidden states
    weight: torch.Tensor,  # [V, H] draft lm_head weight
    verifier_hidden: torch.Tensor,  # [..., H_t] post-norm verifier hidden states
    target_weight: torch.Tensor,  # [V, H_t] verifier lm_head weight
    top_k: int,
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draft top-k ids, the fp32 target logits at them and the fp32 target
    log-normalizer, with ``hidden``'s leading shape."""
    lead = hidden.shape[:-1]
    vocab = weight.shape[0]
    if target_weight.shape[0] != vocab:
        raise ValueError("draft and verifier heads must share the vocabulary")
    shared = target_weight is weight
    hidden, weight, verifier_hidden = _autocast_operands(
        hidden.reshape(-1, hidden.shape[-1]).contiguous(),
        weight,
        verifier_hidden.reshape(-1, verifier_hidden.shape[-1]).contiguous(),
    )
    # a shared head is cast once
    target_weight = weight if shared else _autocast_operands(target_weight)[0]
    if chunk_rows is None:
        # draft and target tiles, plus logsumexp's fp32 copy and exp workspace
        per_row = vocab * (2 * hidden.element_size() + 8)
        chunk_rows = _chunk_rows(per_row, hidden.shape[0])
    ids, target_logits, log_normalizer = _candidates(
        hidden, weight, verifier_hidden, target_weight, top_k, chunk_rows
    )
    return (
        ids.view(*lead, top_k),
        target_logits.view(*lead, top_k),
        log_normalizer.view(lead),
    )


@torch.library.custom_op("speculators::dflash2_gather_logits", mutates_args=())
def _gather_logits(
    hidden: torch.Tensor, weight: torch.Tensor, ids: torch.Tensor, chunk_rows: int
) -> torch.Tensor:
    out = hidden.new_empty(ids.shape)
    with torch.autocast(hidden.device.type, enabled=False):
        for start, end in _chunks(hidden.shape[0], chunk_rows):
            torch.bmm(
                weight[ids[start:end]],
                hidden[start:end, :, None],
                out=out[start:end, :, None],
            )
    return out


@_gather_logits.register_fake
def _(hidden, weight, ids, chunk_rows):
    del weight, chunk_rows
    return hidden.new_empty(ids.shape)


@torch.library.custom_op("speculators::dflash2_gather_logits_bwd", mutates_args=())
def _gather_logits_bwd(
    grad: torch.Tensor, weight: torch.Tensor, ids: torch.Tensor, chunk_rows: int
) -> torch.Tensor:
    d_hidden = grad.new_empty((ids.shape[0], weight.shape[1]))
    with torch.autocast(grad.device.type, enabled=False):
        for start, end in _chunks(ids.shape[0], chunk_rows):
            torch.bmm(
                grad[start:end, None, :],
                weight[ids[start:end]],
                out=d_hidden[start:end, None, :],
            )
    return d_hidden


@_gather_logits_bwd.register_fake
def _(grad, weight, ids, chunk_rows):
    del chunk_rows
    return grad.new_empty((ids.shape[0], weight.shape[1]))


def _gather_setup_context(ctx, inputs, output):
    del output
    _, weight, ids, chunk_rows = inputs
    ctx.chunk_rows = chunk_rows
    ctx.save_for_backward(weight, ids)


def _gather_backward(ctx, grad):
    if not ctx.needs_input_grad[0]:
        return None, None, None, None
    weight, ids = ctx.saved_tensors
    d_hidden = _gather_logits_bwd(grad.contiguous(), weight, ids, ctx.chunk_rows)
    return d_hidden, None, None, None


_gather_logits.register_autograd(_gather_backward, setup_context=_gather_setup_context)


def gather_logits(
    hidden: torch.Tensor,  # [..., H] post-norm draft hidden states
    weight: torch.Tensor,  # [V, H] frozen draft lm_head weight
    ids: torch.Tensor,  # [..., k]
    chunk_rows: int | None = None,
) -> torch.Tensor:
    """``(hidden @ weight.T).gather(-1, ids)`` without the ``[N, V]`` logits;
    differentiable with respect to ``hidden`` only."""
    if weight.requires_grad:
        raise ValueError("gather_logits supports a frozen lm_head weight only")
    top_k = ids.shape[-1]
    flat_hidden, weight = _autocast_operands(
        hidden.reshape(-1, hidden.shape[-1]).contiguous(), weight
    )
    flat_ids = ids.reshape(-1, top_k).contiguous()
    if chunk_rows is None:
        # the gathered weight rows, the only scratch
        per_row = top_k * weight.shape[1] * weight.element_size()
        chunk_rows = _chunk_rows(per_row, flat_hidden.shape[0])
    return _gather_logits(flat_hidden, weight, flat_ids, chunk_rows).view(ids.shape)

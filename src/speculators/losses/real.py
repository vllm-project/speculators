"""REAL (Real Expected Acceptance Length) block-structured training loss.

Implements the unbiased branch estimator (with Rao-Blackwellization,
``use_rb=True``) and path estimator (without Rao-Blackwellization,
``use_rb=False``) for stochastic rejection sampling over a fixed draft window:

    b_i = min(1, q(y_i | h_i) / p(y_i | h_i))       # path weight on y_i ~ p
    W_0 = 1,  W_k = prod_{i=1}^k b_i                # prefix survival weight
    a_k = sum_v min(p(v | h_k), q(v | h_k))         # per-slot overlap (1 - TV)

    J_branch = sum_{k=1}^gamma W_{k-1} * a_k        # REAL (use_rb=True)
    J_path   = sum_{k=1}^gamma W_k                  # REAL w/o RB (use_rb=False)

The per-block loss is returned as a token-scale sum ``sum_b (m_b - J_b)`` over
valid blocks (where ``m_b`` is the number of valid prediction slots in block
``b``), matching Speculators' token-sum loss reduction so ``{"ce": 0.1,
"real": 0.9}`` combines cleanly across batches and ranks while keeping exact
fixed-gamma gradient weighting ``-grad(J_b)`` per block.
"""

from dataclasses import dataclass

import torch

from speculators.losses import eager

__all__ = [
    "RealContext",
    "RealLossOutput",
    "compute_real_loss",
]


@dataclass(frozen=True)
class RealContext:
    """Block-level trajectory inputs required to compute the REAL loss."""

    token_ids: torch.Tensor
    """Target-sampled token IDs aligned to each block slot, shape ``[B, T]``."""
    block_size: int
    """Number of slots per speculative block."""
    sample_from_anchor: bool = False
    """Whether slot 0 is a prediction (DSpark) or an untrained anchor (DFlash)."""
    use_rb: bool = True
    """Use Rao-Blackwellization (branch estimator); False uses the path estimator."""
    slot_mask: torch.Tensor | None = None
    """Optional pre-aligned per-slot validity mask ``[B, T]`` (already incorporating
    document boundaries and padded blocks). Falls back to ``loss_mask`` when None."""
    document_ids: torch.Tensor | None = None
    """Optional per-slot document IDs ``[B, T]`` for direct callers that did not
    pre-mask document boundaries into ``slot_mask``."""


@dataclass(frozen=True)
class RealLossOutput:
    """Outputs of ``compute_real_loss``."""

    loss: torch.Tensor
    """Differentiable scalar sum ``sum_b (valid_len_b - J_b)`` over valid blocks."""
    accept_len_sum: torch.Tensor
    """Detached sum of ``J_b + 1`` (including the verifier bonus token) across
    valid blocks."""
    valid_blocks: torch.Tensor
    """Detached count of blocks with at least one valid prediction slot."""
    valid_mask: torch.Tensor
    """Boolean prefix-contiguous trajectory mask ``[B, T]`` (slot 0 is False when
    ``sample_from_anchor=False``)."""


@torch.library.custom_op("speculators::real_block_logp", mutates_args=())
def _real_block_logp_op(
    logits: torch.Tensor,
    block_token_ids: torch.Tensor,
    block_size: int,
    start_pos: int,
    end_pos: int,
    chunk_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked ``log_softmax(logits)[block_token_ids]`` over ``[start_pos:end_pos]``.

    Returns ``(logp, lse)``, each with shape ``[num_blocks, end_pos - start_pos]``.
    """
    vocab_size = logits.shape[-1]
    logits_blocks = logits.reshape(-1, block_size, vocab_size)
    num_blocks = logits_blocks.shape[0]
    width = end_pos - start_pos
    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32

    logp = torch.empty((num_blocks, width), device=logits.device, dtype=compute_dtype)
    lse = torch.empty((num_blocks, width), device=logits.device, dtype=compute_dtype)
    if num_blocks == 0 or width == 0:
        return logp, lse

    chunk_blocks = max(1, chunk_rows // width)
    for block_start in range(0, num_blocks, chunk_blocks):
        block_end = min(block_start + chunk_blocks, num_blocks)
        logits_chunk = logits_blocks[block_start:block_end, start_pos:end_pos].to(
            compute_dtype
        )
        lse_chunk = logits_chunk.logsumexp(dim=-1)
        token_ids_chunk = block_token_ids[block_start:block_end].unsqueeze(-1)
        token_logits = logits_chunk.gather(-1, token_ids_chunk).squeeze(-1)
        logp[block_start:block_end] = token_logits - lse_chunk
        lse[block_start:block_end] = lse_chunk
    return logp, lse


@_real_block_logp_op.register_fake
def _real_block_logp_fake(
    logits: torch.Tensor,
    block_token_ids: torch.Tensor,
    block_size: int,  # noqa: ARG001
    start_pos: int,
    end_pos: int,
    chunk_rows: int,  # noqa: ARG001
) -> tuple[torch.Tensor, torch.Tensor]:
    num_blocks = block_token_ids.shape[0]
    width = end_pos - start_pos
    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    return (
        logits.new_empty((num_blocks, width), dtype=compute_dtype),
        logits.new_empty((num_blocks, width), dtype=compute_dtype),
    )


@torch.library.custom_op("speculators::real_block_logp_bwd", mutates_args=())
def _real_block_logp_bwd_op(
    grad_logp: torch.Tensor,
    logits: torch.Tensor,
    block_token_ids: torch.Tensor,
    lse: torch.Tensor,
    block_size: int,
    start_pos: int,
    end_pos: int,
    chunk_rows: int,
) -> torch.Tensor:
    """Backward for ``_real_block_logp_op`` using one ``[B, T, V]`` buffer."""
    grad_logits = logits.new_zeros(logits.shape)
    num_blocks = lse.shape[0]
    width = end_pos - start_pos
    if num_blocks == 0 or width == 0:
        return grad_logits

    vocab_size = logits.shape[-1]
    compute_dtype = lse.dtype
    logits_blocks = logits.reshape(-1, block_size, vocab_size)
    grad_blocks = grad_logits.view(-1, block_size, vocab_size)
    chunk_blocks = max(1, chunk_rows // width)
    for block_start in range(0, num_blocks, chunk_blocks):
        block_end = min(block_start + chunk_blocks, num_blocks)
        grad_chunk = grad_logp[block_start:block_end].to(compute_dtype).unsqueeze(-1)
        logits_chunk = logits_blocks[block_start:block_end, start_pos:end_pos].to(
            compute_dtype
        )
        # d/dz [z_y - lse(z)] = 1[v == y] - softmax(z)
        probs = (logits_chunk - lse[block_start:block_end].unsqueeze(-1)).exp()
        chunk_grad = -grad_chunk * probs
        token_ids_chunk = block_token_ids[block_start:block_end].unsqueeze(-1)
        chunk_grad.scatter_add_(-1, token_ids_chunk, grad_chunk)
        grad_blocks[block_start:block_end, start_pos:end_pos] = chunk_grad.to(
            logits.dtype
        )
    return grad_logits


@_real_block_logp_bwd_op.register_fake
def _real_block_logp_bwd_fake(
    grad_logp: torch.Tensor,  # noqa: ARG001
    logits: torch.Tensor,
    block_token_ids: torch.Tensor,  # noqa: ARG001
    lse: torch.Tensor,  # noqa: ARG001
    block_size: int,  # noqa: ARG001
    start_pos: int,  # noqa: ARG001
    end_pos: int,  # noqa: ARG001
    chunk_rows: int,  # noqa: ARG001
) -> torch.Tensor:
    return logits.new_empty(logits.shape)


def _real_block_logp_setup_context(ctx, inputs, output) -> None:
    logits, block_token_ids, block_size, start_pos, end_pos, chunk_rows = inputs
    _logp, lse = output
    ctx.save_for_backward(logits, block_token_ids, lse)
    ctx.meta = (block_size, start_pos, end_pos, chunk_rows)


def _real_block_logp_backward(ctx, grad_logp: torch.Tensor, _grad_lse: torch.Tensor):
    logits, block_token_ids, lse = ctx.saved_tensors
    block_size, start_pos, end_pos, chunk_rows = ctx.meta
    grad_logits = _real_block_logp_bwd_op(
        grad_logp,
        logits,
        block_token_ids,
        lse,
        block_size,
        start_pos,
        end_pos,
        chunk_rows,
    )
    return grad_logits, None, None, None, None, None


_real_block_logp_op.register_autograd(
    _real_block_logp_backward, setup_context=_real_block_logp_setup_context
)


def _gather_block_logp(
    logits: torch.Tensor,  # [B, num_blocks_per_b * block_size, V]
    token_ids: torch.Tensor,  # [B, num_blocks_per_b * block_size]
    *,
    block_size: int,
    start_pos: int,
    end_pos: int,
    chunk_rows: int = 1024,
) -> torch.Tensor:  # [num_blocks, end_pos - start_pos]
    """Gather ``log_softmax(logits)[token_ids]`` over ``[start_pos:end_pos]`` per block.

    Streams ``logits`` in chunks of up to ``chunk_rows`` rows so full-vocab
    fp32 softmax temporaries stay bounded in memory, writes backward gradients
    directly into a single ``[B, T, V]`` buffer without per-chunk
    ``SliceBackward`` allocations, and traces cleanly through ``torch.compile``
    without graph breaks via ``torch.library.custom_op``.
    """
    block_token_ids = token_ids.reshape(-1, block_size)[:, start_pos:end_pos].to(
        torch.long
    )
    logp, _ = _real_block_logp_op(
        logits, block_token_ids, block_size, start_pos, end_pos, chunk_rows
    )
    return logp


def _compute_log_path_weights(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    block_size: int,
    start_pos: int,
    end_pos: int,
    chunk_rows: int,
) -> torch.Tensor:
    """Compute ``log b_i = min(0, log q(y_i | h_i) - log p(y_i | h_i))``."""
    draft_logp = _gather_block_logp(
        logits,
        token_ids,
        block_size=block_size,
        start_pos=start_pos,
        end_pos=end_pos,
        chunk_rows=chunk_rows,
    )
    with torch.no_grad():
        target_logp = _gather_block_logp(
            targets,
            token_ids,
            block_size=block_size,
            start_pos=start_pos,
            end_pos=end_pos,
            chunk_rows=chunk_rows,
        )
    return torch.where(
        valid_mask, draft_logp - target_logp, torch.zeros_like(draft_logp)
    ).clamp(max=0.0)


def _compute_tv(
    logits: torch.Tensor, targets: torch.Tensor, implementation: str
) -> torch.Tensor:
    if implementation == "eager":
        return eager.tv_loss(logits, targets)
    if implementation == "fused":
        from speculators.losses.utils import tv_loss  # noqa: PLC0415

        return tv_loss(logits, targets)
    raise ValueError(
        f"Unknown loss implementation '{implementation}'; expected 'fused' or 'eager'."
    )


def _validate_real_inputs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    start_pos: int,
    sample_from_anchor: bool,
    document_ids: torch.Tensor | None,
    tv: torch.Tensor | None,
    chunk_rows: int,
) -> None:
    if block_size <= 0 or not 0 <= start_pos < block_size:
        raise ValueError(
            f"block_size ({block_size}) must leave at least one prediction slot "
            f"(sample_from_anchor={sample_from_anchor})."
        )
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be positive, got {chunk_rows}")
    if logits.shape != targets.shape:
        raise ValueError(
            "REAL loss requires equal target and draft vocabularies and shapes; "
            f"got logits {tuple(logits.shape)} and targets {tuple(targets.shape)}."
        )
    if logits.shape[-2] % block_size != 0:
        raise ValueError(
            f"Sequence length ({logits.shape[-2]}) must be divisible by "
            f"block_size ({block_size})."
        )
    if token_ids.shape != loss_mask.shape or token_ids.shape != logits.shape[:-1]:
        raise ValueError(
            "token_ids and loss_mask must match logits.shape[:-1]; got "
            f"token_ids={tuple(token_ids.shape)}, loss_mask={tuple(loss_mask.shape)}, "
            f"logits={tuple(logits.shape)}."
        )
    if document_ids is not None and document_ids.shape != token_ids.shape:
        raise ValueError(
            f"document_ids must match token_ids shape {tuple(token_ids.shape)}, "
            f"got {tuple(document_ids.shape)}."
        )
    if tv is not None and tv.shape != logits.shape[:-1]:
        raise ValueError(
            f"tv must match logits.shape[:-1] {tuple(logits.shape[:-1])}, "
            f"got {tuple(tv.shape)}."
        )
    if not torch.compiler.is_compiling() and token_ids.numel() > 0:
        vocab_size = logits.shape[-1]
        if int(token_ids.min()) < 0 or int(token_ids.max()) >= vocab_size:
            raise ValueError(
                f"token_ids must index the shared vocabulary [0, {vocab_size})."
            )


def compute_real_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    *,
    sample_from_anchor: bool = False,
    use_rb: bool = True,
    document_ids: torch.Tensor | None = None,
    tv: torch.Tensor | None = None,
    implementation: str = "fused",
    chunk_rows: int = 1024,
) -> RealLossOutput:
    """Compute the REAL (or REAL w/o RB) loss on block-aligned draft logits.

    Args:
        logits: Draft logits ``[B, T, V]`` with ``T`` divisible by ``block_size``.
        targets: Target verifier logits ``[B, T, V]`` over the same vocabulary.
        token_ids: Target-sampled token IDs ``[B, T]`` predicted at each slot.
        loss_mask: Binary/boolean mask ``[B, T]`` of eligible slots.
        block_size: Number of slots per block.
        sample_from_anchor: False skips slot 0 (anchor); True predicts all slots.
        use_rb: True uses Rao-Blackwellization (branch estimator); False uses
            the sampled-path estimator.
        document_ids: Optional ``[B, T]`` per-slot document IDs; if given, slots
            whose document differs from slot 0 of their block terminate the
            trajectory.
        tv: Optional precomputed per-slot TV distance ``[B, T]`` (differentiable
            when ``use_rb=True``). Computed from ``logits``/``targets`` if None.
        implementation: ``"fused"`` or ``"eager"`` when computing ``tv`` locally.
        chunk_rows: Row chunk size for memory-bounded log-probability gathering.
    """
    start_pos = 0 if sample_from_anchor else 1
    _validate_real_inputs(
        logits,
        targets,
        token_ids,
        loss_mask,
        block_size,
        start_pos,
        sample_from_anchor,
        document_ids,
        tv,
        chunk_rows,
    )

    prediction_length = block_size - start_pos
    slot_valid = loss_mask.reshape(-1, block_size)[:, start_pos:].bool()
    if document_ids is not None:
        doc_blocks = document_ids.reshape(-1, block_size)
        within_doc = (doc_blocks == doc_blocks[:, :1])[:, start_pos:]
        slot_valid = slot_valid & within_doc

    # Cast to float32 before cumprod for accelerator compatibility (e.g. NPU).
    valid = slot_valid.to(torch.float32).cumprod(dim=-1).bool()

    if start_pos > 0:
        full_valid = torch.cat(
            [torch.zeros_like(valid[:, :start_pos]), valid], dim=-1
        ).reshape_as(loss_mask)
    else:
        full_valid = valid.reshape_as(loss_mask)

    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32

    if logits.shape[-2] == 0:
        zero_scalar = logits.sum().to(compute_dtype) * 0.0
        return RealLossOutput(
            loss=zero_scalar,
            accept_len_sum=torch.zeros((), device=logits.device, dtype=compute_dtype),
            valid_blocks=torch.zeros((), device=logits.device, dtype=torch.int64),
            valid_mask=full_valid,
        )

    if use_rb:
        if tv is None:
            tv = _compute_tv(logits, targets, implementation)
        tv_slots = tv.reshape(-1, block_size)[:, start_pos:].to(compute_dtype)
        overlap = torch.where(valid, 1.0 - tv_slots, torch.zeros_like(tv_slots))
        if prediction_length == 1:
            block_eal = overlap.sum(dim=-1)
        else:
            # Rao-Blackwellization marginalizes the final step of each prefix
            # term, so path weights b_i are only needed on the first gamma - 1
            # prediction slots.
            log_b = _compute_log_path_weights(
                logits,
                targets,
                token_ids,
                valid[:, :-1],
                block_size=block_size,
                start_pos=start_pos,
                end_pos=block_size - 1,
                chunk_rows=chunk_rows,
            )
            log_prefix_prev = torch.cat(
                [torch.zeros_like(log_b[:, :1]), log_b.cumsum(dim=-1)], dim=-1
            )
            log_prefix_prev = torch.where(
                valid, log_prefix_prev, torch.zeros_like(log_prefix_prev)
            )
            block_eal = (log_prefix_prev.exp() * overlap).sum(dim=-1)
    else:
        log_b = _compute_log_path_weights(
            logits,
            targets,
            token_ids,
            valid,
            block_size=block_size,
            start_pos=start_pos,
            end_pos=block_size,
            chunk_rows=chunk_rows,
        )
        log_prefix = torch.where(valid, log_b.cumsum(dim=-1), torch.zeros_like(log_b))
        block_eal = (log_prefix.exp() * valid.to(log_prefix.dtype)).sum(dim=-1)

    valid_len = valid.to(block_eal.dtype).sum(dim=-1)
    block_valid = valid.any(dim=-1)
    block_valid_mask = block_valid.to(block_eal.dtype)
    loss = ((valid_len - block_eal) * block_valid_mask).sum()
    accept_len_sum = ((block_eal.detach() + 1.0) * block_valid_mask).sum()
    valid_blocks = block_valid.sum()

    return RealLossOutput(
        loss=loss,
        accept_len_sum=accept_len_sum,
        valid_blocks=valid_blocks,
        valid_mask=full_valid,
    )

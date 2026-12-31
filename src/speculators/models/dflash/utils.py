"""Utility functions for DFlash draft model."""

from functools import partial

import torch

from speculators.losses import (
    dflash_loss_decay,
    dpace_loss_decay,
    resolve_first_predicted_slot,
)


def get_base_indices_for_anchored_blocks(
    anchor_positions: torch.Tensor,  # shape: [1, num_anchors]
    block_size: int,
) -> torch.Tensor:  # shape: [num_anchors*block_size]
    anchor_positions = anchor_positions.to(dtype=torch.long).view(-1)
    # dtype: long, shape: [num_anchors]

    offsets = torch.arange(block_size, device=anchor_positions.device, dtype=torch.long)
    idx = (
        anchor_positions[:, None] + offsets[None, :]
    )  # shape: [num_anchors, block_size]

    return idx.reshape(-1)


def _in_same_document(document_ids: torch.Tensor, offset: int) -> torch.Tensor:
    seq_len = document_ids.shape[1]
    shifted = torch.full_like(document_ids, -1)
    lo, hi = max(0, -offset), min(seq_len, seq_len - offset)
    if lo < hi:
        shifted[:, lo:hi] = document_ids[:, lo + offset : hi + offset]
    return (document_ids == shifted) & (document_ids != -1)


def _eligible_anchors(
    loss_mask: torch.Tensor,
    block_size: int,
    document_ids: torch.Tensor | None,
    min_anchor_offset: int,
    known_prefix_slots: int,
) -> torch.Tensor:
    valid_mask = loss_mask.bool().clone()
    valid_mask[:, -block_size:] = False
    if min_anchor_offset > 0:
        valid_mask[:, :min_anchor_offset] = False
        if document_ids is not None:
            valid_mask &= _in_same_document(document_ids, -min_anchor_offset)
    if document_ids is not None:
        for offset in range(1, known_prefix_slots):
            valid_mask &= _in_same_document(document_ids, offset)
    return valid_mask


def select_anchors(
    loss_mask: torch.Tensor,  # shape: [1, total_seq_len]
    num_anchors: int,
    block_size: int,
    *,
    document_ids: torch.Tensor | None = None,
    min_anchor_offset: int = 0,
    known_prefix_slots: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly select anchor positions from valid tokens in sequence.

    Args:
        loss_mask: Binary mask indicating valid positions [1, total_seq_len]
        num_anchors: Number of anchors to select
        block_size: Block size (last block_size positions excluded)
        document_ids: Packed-document id per position (-1 for padding). When
            given, the positions implied by ``min_anchor_offset`` and
            ``known_prefix_slots`` must share the anchor's document.
        min_anchor_offset: Anchors need ``anchor - min_anchor_offset`` in range,
            e.g. 1 when the draft reads the hidden state before the anchor.
        known_prefix_slots: Leading known tokens per block (the anchor, plus
            teacher-forced ones such as ``T1`` in ``[A, T1, MASK, ...]``).

    Returns:
        tuple: (anchors, anchor_valid)
            - anchors: Selected anchor indices [num_anchors]
            - anchor_valid: Boolean mask for valid anchors [num_anchors]
    """
    if loss_mask.ndim != 2:  # noqa: PLR2004
        raise ValueError(f"Expected [B, T], got {loss_mask.shape}")

    if block_size <= 0:
        raise ValueError(f"Expected block size > 0, got {block_size}")

    if min_anchor_offset < 0:
        raise ValueError(f"Expected min_anchor_offset >= 0, got {min_anchor_offset}")

    if known_prefix_slots < 1:
        raise ValueError(f"Expected known_prefix_slots >= 1, got {known_prefix_slots}")

    if known_prefix_slots > 1 and known_prefix_slots >= block_size:
        raise ValueError(
            f"Expected known_prefix_slots ({known_prefix_slots}) < "
            f"block_size ({block_size})"
        )

    if document_ids is not None and document_ids.shape != loss_mask.shape:
        raise ValueError(
            f"Expected document_ids shape {tuple(loss_mask.shape)}, "
            f"got {tuple(document_ids.shape)}"
        )

    valid_mask = _eligible_anchors(
        loss_mask, block_size, document_ids, min_anchor_offset, known_prefix_slots
    )
    valid_indices = torch.nonzero(valid_mask.squeeze(0), as_tuple=False).squeeze(
        -1
    )  # shape: [num_non_zero]

    device = loss_mask.device
    anchors = torch.zeros(num_anchors, dtype=torch.long, device=device)
    anchor_valid = torch.zeros(num_anchors, dtype=torch.bool, device=device)

    k = min(num_anchors, valid_indices.numel())

    # Constrain value of k for torch dynamo
    torch._check(k <= valid_indices.numel())  # noqa: SLF001
    torch._check(k >= 0)  # noqa: SLF001

    perm = torch.randperm(valid_indices.numel(), device=loss_mask.device)
    # Contiguous anchors let flex attention use dense (fast) blocks instead of
    # scattered all-partial (slow) ones; the order never affects the loss.
    anchors[:k] = torch.sort(torch.gather(valid_indices, 0, perm[:k])).values
    anchor_valid[:k] = True

    return anchors, anchor_valid
    # shape: [num_anchors], [num_anchors]


def rename_checkpoint_key(key: str, prefixes: dict[str, str]) -> str:
    for source, target in prefixes.items():
        prefix = f"{source}."
        if key.startswith(prefix):
            return f"{target}.{key.removeprefix(prefix)}"
    return key


def block_positions_and_loss_decay(
    loss_mask: torch.Tensor,
    block_size: int,
    *,
    gamma: float,
    per_position_loss_weight: str,
    dpace_alpha: float,
    sample_from_anchor: bool,
    first_predicted_slot: int | None = None,
):
    """Build slot indices and the configured loss-decay function."""
    start_slot = resolve_first_predicted_slot(
        sample_from_anchor, first_predicted_slot, block_size=block_size
    )
    pos_idx = (
        torch.arange(loss_mask.shape[1], device=loss_mask.device) % block_size
    ).unsqueeze(0)
    if per_position_loss_weight == "dpace":
        decay_fn = partial(
            dpace_loss_decay,
            loss_mask=loss_mask,
            block_size=block_size,
            dpace_alpha=dpace_alpha,
        )
    else:
        decay_fn = partial(
            dflash_loss_decay,
            gamma=gamma,
            sample_from_anchor=sample_from_anchor,
            first_predicted_slot=start_slot,
        )
    return pos_idx, decay_fn

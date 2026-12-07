"""Utility functions for DFlash draft model."""

from functools import partial

import torch

from speculators.losses import dflash_loss_decay, dpace_loss_decay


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


def select_anchors(
    loss_mask: torch.Tensor,  # shape: [1, total_seq_len]
    num_anchors: int,
    block_size: int,
    min_followups_supervised: int = 0,
    min_position: int = 0,
    document_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly select anchor positions from valid tokens in sequence.

    Args:
        loss_mask: Binary mask indicating valid positions [1, total_seq_len]
        n: Number of anchors to select per batch item
        block_size: Block size (last block_size positions excluded)
        min_followups_supervised: Require the next N positions after the
            anchor to be supervised too (D-MTP layouts require T1 and T2 so
            each sampled block carries both a real fused T1 and at least one
            trained slot, matching the official SpecForge anchor validity).
        min_position: Smallest admissible anchor index. D-MTP layouts pass 1
            so the T1-predicting MTP hidden at ``anchor - 1`` never clamps to
            a misaligned row 0.
        document_ids: Packed document IDs. When supplied, the MTP predictor
            and the entire sampled draft block must belong to one document.

    Returns:
        tuple: (anchors, anchor_valid)
            - anchors: Selected anchor indices [num_anchors]
            - anchor_valid: Boolean mask for valid anchors [num_anchors]
    """
    if loss_mask.ndim != 2:  # noqa: PLR2004
        raise ValueError(f"Expected [B, T], got {loss_mask.shape}")

    if block_size <= 0:
        raise ValueError(f"Expected block size > 0, got {block_size}")

    valid_mask = loss_mask.bool().clone()
    valid_mask[:, -block_size:] = False
    for offset in range(1, min_followups_supervised + 1):
        valid_mask[:, :-offset] &= loss_mask.bool()[:, offset:]
    if min_position > 0:
        valid_mask[:, :min_position] = False
    if document_ids is not None:
        # Document IDs are contiguous. Check both endpoints of [A-1, A+B-1].
        same_doc = document_ids[:, :-block_size] == document_ids[:, block_size:]
        valid_mask[:, 1 : 1 + same_doc.size(1)] &= same_doc
        valid_mask &= document_ids >= 0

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
    first_pred_slot: int = 1,
):
    """Build slot indices and the configured loss-decay function."""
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
            first_pred_slot=first_pred_slot,
        )
    return pos_idx, decay_fn

"""Tensor contracts for anchored block drafts."""

from typing import NamedTuple

import torch
from torch.nn.attention.flex_attention import BlockMask


class BlockLayout(NamedTuple):
    """Alignment of flattened draft slots with the original packed sequence.

    ``block_positions`` indexes source tokens, not rotary position IDs. Padded
    blocks have zero ``loss_mask``. With
    ``sample_from_anchor``, slot k predicts source token p+k+1; otherwise it
    predicts p+k and slot zero is an untrained anchor.
    """

    anchor_positions: torch.Tensor  # [num_blocks]
    block_positions: torch.Tensor  # [num_blocks * block_size]
    loss_mask: torch.Tensor  # [1, num_blocks * block_size]
    block_size: int
    sample_from_anchor: bool

    def predecessor_ids(
        self,
        input_ids: torch.Tensor,  # [1, total_seq_len]
    ) -> torch.Tensor:  # [num_blocks, block_size]
        """Teacher-forced predecessors with the anchor repeated in slot zero.

        Objectives such as XPress that need the token before the anchor must
        explicitly supply that document-aware predecessor instead.
        """
        tokens = input_ids[0, self.block_positions].reshape(-1, self.block_size)
        if self.sample_from_anchor:
            return tokens
        # Repeat the anchor and shift right: [a, b, c, d] -> [a, a, b, c].
        return torch.cat([tokens[:, :1], tokens[:, :-1]], dim=1)

    def for_real(
        self,
        input_ids: torch.Tensor,  # [1, total_seq_len]
        seq_loss_mask: torch.Tensor,  # [1, total_seq_len]
        document_ids: torch.Tensor,  # [1, total_seq_len]
    ) -> tuple["BlockLayout", torch.Tensor]:
        """Return a document-safe, prefix-truncated layout and target token IDs."""
        shift = int(self.sample_from_anchor)
        total_seq_len = input_ids.shape[1]
        raw_target_idx = self.block_positions + shift
        in_bounds = raw_target_idx < total_seq_len
        target_idx = raw_target_idx.clamp(max=total_seq_len - 1)
        token_ids = input_ids[:, target_idx]

        block_active = (
            self.loss_mask.view(-1, self.block_size)
            .any(dim=-1)
            .repeat_interleave(self.block_size)
            .unsqueeze(0)
        )
        anchor_doc = document_ids[:, self.anchor_positions].repeat_interleave(
            self.block_size, dim=1
        )
        slot_mask = (
            seq_loss_mask[:, target_idx].bool()
            & in_bounds.unsqueeze(0)
            & (document_ids[:, target_idx] == anchor_doc)
            & block_active
        )
        start_pos = 0 if self.sample_from_anchor else 1
        valid = (
            slot_mask.reshape(-1, self.block_size)[:, start_pos:]
            .to(torch.float32)
            .cumprod(dim=-1)
            .bool()
        )
        if start_pos > 0:
            valid = torch.cat([torch.zeros_like(valid[:, :start_pos]), valid], dim=-1)
        truncated_mask = valid.reshape_as(self.loss_mask).to(self.loss_mask.dtype)
        # Construct directly rather than via NamedTuple._replace, which can
        # produce a malformed tuple across a TorchDynamo resume boundary.
        return (
            BlockLayout(
                self.anchor_positions,
                self.block_positions,
                truncated_mask,
                self.block_size,
                self.sample_from_anchor,
            ),
            token_ids,
        )


class BackboneInputs(NamedTuple):
    """Inputs in DFlashBackbone.forward argument order."""

    token_embeddings: torch.Tensor
    target_hidden: torch.Tensor
    position_ids: torch.Tensor
    sliding_window_attn_mask: torch.Tensor | BlockMask | None
    full_attn_mask: torch.Tensor | BlockMask | None


class BackboneOutput(NamedTuple):
    """Normalized draft slots and requested intermediates on their original axes."""

    hidden: torch.Tensor  # [1, num_blocks * block_size, hidden_size]
    aux: dict[str, torch.Tensor]

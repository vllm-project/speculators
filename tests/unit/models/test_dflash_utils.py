"""Unit tests for get_base_indices_for_anchored_blocks and select_anchors."""

import torch

from speculators.models.dflash.utils import (
    get_base_indices_for_anchored_blocks,
    select_anchors,
)


class TestGetBaseIndicesForAnchoredBlocks:
    def test_single_anchor(self):
        anchor_positions = torch.tensor([[3]])
        result = get_base_indices_for_anchored_blocks(anchor_positions, block_size=4)
        expected = torch.tensor([3, 4, 5, 6])
        assert torch.equal(result, expected)

    def test_multiple_anchors(self):
        anchor_positions = torch.tensor([[0, 5, 10]])
        result = get_base_indices_for_anchored_blocks(anchor_positions, block_size=3)
        expected = torch.tensor([0, 1, 2, 5, 6, 7, 10, 11, 12])
        assert torch.equal(result, expected)

    def test_block_size_one(self):
        anchor_positions = torch.tensor([[2, 7, 9]])
        result = get_base_indices_for_anchored_blocks(anchor_positions, block_size=1)
        expected = torch.tensor([2, 7, 9])
        assert torch.equal(result, expected)

    def test_1d_input(self):
        anchor_positions = torch.tensor([1, 4])
        result = get_base_indices_for_anchored_blocks(anchor_positions, block_size=2)
        expected = torch.tensor([1, 2, 4, 5])
        assert torch.equal(result, expected)

    def test_output_shape(self):
        num_anchors = 5
        block_size = 4
        anchor_positions = torch.tensor([[0, 3, 6, 9, 12]])
        result = get_base_indices_for_anchored_blocks(
            anchor_positions, block_size=block_size
        )
        assert result.shape == (num_anchors * block_size,)

    def test_output_dtype_is_long(self):
        anchor_positions = torch.tensor([[2.0, 5.0]])
        result = get_base_indices_for_anchored_blocks(anchor_positions, block_size=2)
        assert result.dtype == torch.long


class TestSelectAnchors:
    def test_sampled_anchors_are_sorted(self):
        # Anchors are returned sorted by position so the draft blocks form
        # contiguous flex-attention blocks (fast path) instead of scattered ones.
        torch.manual_seed(0)
        loss_mask = torch.ones(1, 64)
        anchors, anchor_valid = select_anchors(loss_mask, num_anchors=8, block_size=4)
        selected = anchors[anchor_valid]
        assert torch.equal(selected, torch.sort(selected).values)

    def test_min_followups_supervised_requires_consecutive_mask(self):
        # D-MTP anchors need supervised T1 and T2 (official SpecForge
        # validity): positions whose next two slots are unsupervised are
        # excluded.
        torch.manual_seed(0)
        loss_mask = torch.ones(1, 12)
        loss_mask[0, 4] = 0  # breaks followups for anchors 2 and 3
        anchors, anchor_valid = select_anchors(
            loss_mask,
            num_anchors=64,
            block_size=4,
            min_followups_supervised=2,
            min_position=1,
        )
        chosen = set(anchors[anchor_valid].tolist())
        expected = {
            p
            for p in range(1, 8)  # block_size excludes the last 4 positions
            if loss_mask[0, p] and loss_mask[0, p + 1] and loss_mask[0, p + 2]
        }
        assert chosen == expected

    def test_min_position_excludes_leading_anchor(self):
        # Anchor 0 would clamp the T1-predicting MTP hidden at index -1 to a
        # misaligned row 0; min_position=1 excludes it.
        torch.manual_seed(0)
        anchors, anchor_valid = select_anchors(
            torch.ones(1, 12),
            num_anchors=64,
            block_size=4,
            min_followups_supervised=2,
            min_position=1,
        )
        chosen = set(anchors[anchor_valid].tolist())
        assert 0 not in chosen
        assert chosen == set(range(1, 8))

    def test_defaults_keep_dflash_behavior(self):
        # Without the D-MTP constraints every maskable position is admissible,
        # including position 0.
        torch.manual_seed(0)
        anchors, anchor_valid = select_anchors(
            torch.ones(1, 12), num_anchors=64, block_size=4
        )
        assert set(anchors[anchor_valid].tolist()) == set(range(8))

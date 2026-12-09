"""Unit tests for get_base_indices_for_anchored_blocks and select_anchors."""

import torch

from speculators.models.dflash.utils import (
    first_mismatch_loss_mask,
    get_base_indices_for_anchored_blocks,
    select_anchors,
)


class TestFirstMismatchLossMask:
    def test_selects_only_first_mismatch(self):
        pred_ids = torch.tensor([[0, 1, 3, 1, 4, 1, 0, 0]])
        target_ids = torch.tensor([[0, 1, 2, 1, 2, 1, 2, 3]])
        loss_mask = torch.ones_like(pred_ids)

        mask = first_mismatch_loss_mask(
            pred_ids,
            target_ids,
            loss_mask,
            block_size=8,
        )

        torch.testing.assert_close(
            mask,
            torch.tensor([[False, False, True, False, False, False, False, False]]),
        )

    def test_handles_each_block_and_ignores_masked_mismatches(self):
        pred_ids = torch.tensor([[1, 0, 2, 3, 1, 0, 0, 3, 0, 1, 2, 3]])
        target_ids = torch.tensor([[0, 0, 1, 2, 0, 0, 0, 2, 0, 1, 2, 3]])
        loss_mask = torch.tensor([[0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]])

        mask = first_mismatch_loss_mask(
            pred_ids,
            target_ids,
            loss_mask,
            block_size=4,
        )

        # Block 0 skips the masked mismatch at slot 0 and selects slot 2;
        # block 1 selects slot 3; block 2 is all correct.
        expected = torch.tensor(
            [
                [
                    False,
                    False,
                    True,
                    False,
                    False,
                    False,
                    False,
                    True,
                    False,
                    False,
                    False,
                    False,
                ]
            ]
        )
        torch.testing.assert_close(mask, expected)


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

"""Unit tests for anchored block indexing, anchor selection, and BlockLayout."""

import pytest
import torch

from speculators.models.components import BlockLayout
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

    _DOCUMENT_IDS = torch.tensor([[0] * 5 + [1] * 5 + [-1] * 2 + [2] * 4])

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, list(range(13))),
            ({"min_anchor_offset": 1}, list(range(1, 13))),
            ({"known_prefix_slots": 2}, list(range(13))),
            (
                {"document_ids": _DOCUMENT_IDS, "min_anchor_offset": 1},
                [1, 2, 3, 4, 6, 7, 8, 9],
            ),
            (
                {"document_ids": _DOCUMENT_IDS, "known_prefix_slots": 2},
                [0, 1, 2, 3, 5, 6, 7, 8, 12],
            ),
            (
                {
                    "document_ids": _DOCUMENT_IDS,
                    "min_anchor_offset": 1,
                    "known_prefix_slots": 2,
                },
                [1, 2, 3, 6, 7, 8],
            ),
        ],
    )
    def test_anchor_eligibility(self, kwargs, expected):
        loss_mask = torch.ones(1, 16)
        anchors, anchor_valid = select_anchors(
            loss_mask, num_anchors=16, block_size=3, **kwargs
        )
        assert anchors[anchor_valid].tolist() == expected

    def test_offsets_beyond_sequence_select_nothing(self):
        _, anchor_valid = select_anchors(
            torch.ones(1, 3),
            num_anchors=2,
            block_size=4,
            document_ids=torch.zeros(1, 3, dtype=torch.long),
            min_anchor_offset=5,
            known_prefix_slots=2,
        )
        assert not anchor_valid.any()

    def test_single_slot_blocks_keep_default_prefix(self):
        _, anchor_valid = select_anchors(torch.ones(1, 8), num_anchors=4, block_size=1)
        assert anchor_valid.all()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"min_anchor_offset": -1},
            {"known_prefix_slots": 0},
            {"known_prefix_slots": 4},
            {"document_ids": torch.zeros(1, 15, dtype=torch.long)},
        ],
    )
    def test_rejects_invalid_arguments(self, kwargs):
        with pytest.raises(ValueError):
            select_anchors(torch.ones(1, 16), num_anchors=4, block_size=4, **kwargs)


class TestBlockLayout:
    @staticmethod
    def _layout(sample_from_anchor, first_predicted_slot=None, block_size=4):
        return BlockLayout(
            torch.tensor([2]),
            torch.arange(2, 2 + block_size),
            torch.ones(1, block_size),
            block_size,
            sample_from_anchor,
            first_predicted_slot,
        )

    @pytest.mark.parametrize(
        ("sample_from_anchor", "first_predicted_slot", "expected"),
        [(False, None, 1), (True, None, 0), (False, 2, 2), (True, 0, 0)],
    )
    def test_start_slot(self, sample_from_anchor, first_predicted_slot, expected):
        layout = self._layout(sample_from_anchor, first_predicted_slot)
        assert layout.start_slot == expected

    @pytest.mark.parametrize(
        ("sample_from_anchor", "first_predicted_slot"),
        [(False, -1), (False, 0), (True, 2), (False, 4)],
    )
    def test_start_slot_rejects_illegal_layouts(
        self, sample_from_anchor, first_predicted_slot
    ):
        layout = self._layout(sample_from_anchor, first_predicted_slot)
        with pytest.raises(ValueError):
            _ = layout.start_slot

    def test_dual_anchor_predecessors_are_teacher_forced(self):
        input_ids = torch.arange(10, 20).unsqueeze(0)
        anchor_a, t1, t2 = 12, 13, 14
        layout = self._layout(sample_from_anchor=False, first_predicted_slot=2)
        assert layout.predecessor_ids(input_ids).tolist() == [
            [anchor_a, anchor_a, t1, t2]
        ]

"""Tests for speculators.train.vocab_mapping."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from speculators.train.vocab_mapping import (
    build_vocab_mappings_from_distribution,
    combine_token_frequency_distributions,
    get_reserved_token_ids,
    save_token_frequency_distribution,
)


class _FakeDataset:
    """Minimal iterable stub exposing input_ids/loss_mask items."""

    def __init__(self, items):
        self._items = items

    def __iter__(self):
        return iter(self._items)


def test_build_vocab_mappings_ranks_by_frequency():
    token_freq = {5: 10, 3: 20, 7: 5}

    draft_to_target, target_to_draft = build_vocab_mappings_from_distribution(
        token_freq, draft_vocab_size=2, target_vocab_size=10
    )

    # top-2 by frequency are tokens 3 and 5; offsets encode
    # target_id = draft_idx + draft_to_target[draft_idx]
    assert draft_to_target.tolist() == [3, 4]
    for draft_idx, offset in enumerate(draft_to_target.tolist()):
        assert draft_idx + offset in (3, 5)
    assert target_to_draft.dtype == torch.bool
    assert target_to_draft.tolist() == [
        False,
        False,
        False,
        True,
        False,
        True,
        False,
        False,
        False,
        False,
    ]


def test_build_vocab_mappings_pads_with_smallest_missing_ids():
    token_freq = {2: 5}

    draft_to_target, target_to_draft = build_vocab_mappings_from_distribution(
        token_freq, draft_vocab_size=4, target_vocab_size=8
    )

    # only token 2 observed: pad with 0, 1, 3 -> sorted [0, 1, 2, 3]
    assert draft_to_target.tolist() == [0, 0, 0, 0]
    for draft_idx, offset in enumerate(draft_to_target.tolist()):
        assert draft_idx + offset in (0, 1, 2, 3)
    assert target_to_draft.sum().item() == 4


def test_combine_token_frequency_distributions(tmp_path):
    first = tmp_path / "freq1.pt"
    second = tmp_path / "freq2.pt"
    out = tmp_path / "combined.pt"
    torch.save({1: 2, 2: 3}, first)
    torch.save({2: 4, 3: 5}, second)

    combine_token_frequency_distributions([first, second], out)

    assert torch.load(out, weights_only=True) == {1: 2, 2: 7, 3: 5}


def test_save_token_frequency_distribution_returns_path(tmp_path):
    dataset = _FakeDataset(
        [
            {
                "input_ids": torch.tensor([1, 2, 2, 3]),
                "loss_mask": torch.tensor([1, 1, 0, 1]),
            },
            {
                "input_ids": torch.tensor([2, 3, 3]),
                "loss_mask": torch.tensor([0, 1, 1]),
            },
        ]
    )
    out = tmp_path / "freq.pt"

    result = save_token_frequency_distribution(dataset, out)

    assert result == out
    assert torch.load(out, weights_only=True) == {1: 1, 2: 1, 3: 3}


def test_save_token_frequency_distribution_reuses_existing_file(tmp_path):
    out = tmp_path / "freq.pt"
    torch.save({9: 9}, out)

    result = save_token_frequency_distribution(_FakeDataset([]), out)

    assert result == out
    assert torch.load(out, weights_only=True) == {9: 9}


def test_build_vocab_mappings_preserves_reserved_tokens():
    token_freq = {1: 100, 2: 80, 3: 60, 4: 40}

    draft_to_target, target_to_draft = build_vocab_mappings_from_distribution(
        token_freq,
        draft_vocab_size=3,
        target_vocab_size=12,
        reserved_token_ids=[9, 10, 9],
    )

    # Reserved IDs 9 and 10 take 2 slots; remaining 1 slot goes to top freq ID 1.
    selected = (torch.arange(3, dtype=torch.long) + draft_to_target).tolist()
    assert selected == [1, 9, 10]
    assert target_to_draft.nonzero().squeeze(1).tolist() == [1, 9, 10]


def test_build_vocab_mappings_reserved_overlapping_freq_does_not_duplicate():
    token_freq = {1: 100, 2: 80, 3: 60}

    draft_to_target, target_to_draft = build_vocab_mappings_from_distribution(
        token_freq,
        draft_vocab_size=3,
        target_vocab_size=10,
        reserved_token_ids=[1, 8],
    )

    selected = (torch.arange(3, dtype=torch.long) + draft_to_target).tolist()
    assert selected == [1, 2, 8]
    assert target_to_draft.nonzero().squeeze(1).tolist() == [1, 2, 8]


def test_build_vocab_mappings_reserved_with_sparse_padding():
    draft_to_target, target_to_draft = build_vocab_mappings_from_distribution(
        {},
        draft_vocab_size=3,
        target_vocab_size=10,
        reserved_token_ids=[9],
    )

    selected = (torch.arange(3, dtype=torch.long) + draft_to_target).tolist()
    assert selected == [0, 1, 9]
    assert target_to_draft.nonzero().squeeze(1).tolist() == [0, 1, 9]


@pytest.mark.parametrize(
    ("reserved", "match"),
    [
        ([-1], "outside"),
        ([10], "outside"),
        ([True], "outside"),
        ([0, 1, 2], "exceeds draft_vocab_size"),
    ],
)
def test_build_vocab_mappings_rejects_invalid_reserved_tokens(reserved, match):
    with pytest.raises(ValueError, match=match):
        build_vocab_mappings_from_distribution(
            {3: 10},
            draft_vocab_size=2,
            target_vocab_size=10,
            reserved_token_ids=reserved,
        )


def test_get_reserved_token_ids_collects_special_and_chat_template_tokens():
    tokenizer = SimpleNamespace(
        all_special_ids=[151643, 151645, 999999],
        chat_template="<|im_start|>assistant\n<tool_call>{}</tool_call><|im_end|>",
        added_tokens_decoder={
            151644: SimpleNamespace(content="<|im_start|>", special=True),
            151657: SimpleNamespace(content="<tool_call>", special=False),
            151658: SimpleNamespace(content="</tool_call>", special=False),
            151659: SimpleNamespace(content="\n", special=False),
            151661: SimpleNamespace(content="{", special=False),
            151660: SimpleNamespace(content="<|reserved_placeholder_0|>", special=True),
            200000: SimpleNamespace(content="<tool_call>", special=False),
        },
    )

    assert get_reserved_token_ids(tokenizer, target_vocab_size=151936) == [
        151643,
        151644,
        151645,
        151657,
        151658,
    ]


def test_get_reserved_token_ids_handles_dict_and_list_chat_templates():
    dict_tok = SimpleNamespace(
        all_special_ids=[1],
        chat_template={"default": "<|call|>", "tool": "<|return|>"},
        added_tokens_decoder={
            5: SimpleNamespace(content="<|call|>", special=True),
            6: SimpleNamespace(content="<|return|>", special=True),
            7: SimpleNamespace(content="<|unused|>", special=True),
        },
    )
    list_tok = SimpleNamespace(
        all_special_ids=[],
        chat_template=[{"name": "default", "template": "<think></think>"}],
        added_tokens_decoder={
            8: SimpleNamespace(content="<think>", special=False),
            9: SimpleNamespace(content="</think>", special=False),
        },
    )
    minimal_tok = SimpleNamespace()

    assert get_reserved_token_ids(dict_tok, target_vocab_size=16) == [1, 5, 6]
    assert get_reserved_token_ids(list_tok, target_vocab_size=16) == [8, 9]
    assert get_reserved_token_ids(minimal_tok, target_vocab_size=16) == []


def test_reserved_token_ids_accepts_numpy_integrals_and_excludes_booleans():
    tokenizer = SimpleNamespace(
        all_special_ids=np.array([1, 5], dtype=np.int64),
        chat_template="<tool_call>",
        added_tokens_decoder={
            np.int64(7): SimpleNamespace(content="<tool_call>", special=False),
            True: SimpleNamespace(content="<tool_call>", special=False),
        },
    )

    reserved = get_reserved_token_ids(tokenizer, target_vocab_size=10)
    assert reserved == [1, 5, 7]
    assert all(type(tid) is int for tid in reserved)

    d2t, t2d = build_vocab_mappings_from_distribution(
        {0: 50, 2: 40, 3: 30},
        draft_vocab_size=4,
        target_vocab_size=10,
        reserved_token_ids=[np.int64(1), np.int64(7)],
    )
    selected = (torch.arange(4, dtype=torch.long) + d2t).tolist()
    assert selected == [0, 1, 2, 7]
    assert t2d[7].item() is True

    with pytest.raises(ValueError, match="outside"):
        build_vocab_mappings_from_distribution(
            {0: 10},
            draft_vocab_size=2,
            target_vocab_size=10,
            reserved_token_ids=[np.bool_(True)],  # type: ignore[list-item]
        )

"""Tests for speculators.train.vocab_mapping."""

import pytest
import torch

from speculators.train.vocab_mapping import (
    build_vocab_mappings_from_distribution,
    build_vocab_mappings_with_language_shares,
    combine_token_frequency_distributions,
    language_token_coverage,
    save_token_frequency_distribution,
    select_tokens_with_language_shares,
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


# English dominates the pooled counts; Japanese tokens 20-23 are rare overall.
_EN = {i: 1000 - i for i in range(10)}
_JA = {20: 9, 21: 8, 22: 7, 23: 6}


def test_global_top_k_drops_minority_language():
    d2t, t2d = build_vocab_mappings_from_distribution(
        {**_EN, **_JA}, draft_vocab_size=6, target_vocab_size=30
    )
    assert not t2d[20:24].any()


def test_language_shares_keep_minority_tokens():
    selected = select_tokens_with_language_shares(
        {"en": _EN, "ja": _JA}, draft_vocab_size=6, reserved_fraction=1.0
    )
    # 3 reserved per language: en keeps 0, 1, 2 and ja keeps 20, 21, 22
    assert selected == [0, 1, 2, 20, 21, 22]


def test_reserved_tokens_override_even_split():
    selected = select_tokens_with_language_shares(
        {"en": _EN, "ja": _JA},
        draft_vocab_size=6,
        reserved_fraction=0.0,
        reserved_tokens={"ja": 4},
    )
    assert selected == [0, 1, 20, 21, 22, 23]


@pytest.mark.parametrize("reserved_fraction", [0.0, 0.25, 1.0])
def test_single_language_matches_global_rule(reserved_fraction):
    expected = build_vocab_mappings_from_distribution(
        _EN, draft_vocab_size=4, target_vocab_size=30
    )
    got = build_vocab_mappings_with_language_shares(
        {"en": _EN},
        draft_vocab_size=4,
        target_vocab_size=30,
        reserved_fraction=reserved_fraction,
    )
    assert torch.equal(got[0], expected[0])
    assert torch.equal(got[1], expected[1])


def test_zero_share_matches_global_rule_on_pooled_counts():
    expected = build_vocab_mappings_from_distribution(
        {**_EN, **_JA}, draft_vocab_size=6, target_vocab_size=30
    )
    got = build_vocab_mappings_with_language_shares(
        {"en": _EN, "ja": _JA},
        draft_vocab_size=6,
        target_vocab_size=30,
        reserved_fraction=0.0,
    )
    assert torch.equal(got[0], expected[0])
    assert torch.equal(got[1], expected[1])


def test_language_shares_pad_like_global_rule():
    d2t, t2d = build_vocab_mappings_with_language_shares(
        {"ja": {5: 3}}, draft_vocab_size=3, target_vocab_size=10
    )
    assert t2d.nonzero().squeeze(1).tolist() == [0, 1, 5]
    assert (torch.arange(3) + d2t).tolist() == [0, 1, 5]


def test_language_shares_reject_bad_arguments():
    with pytest.raises(ValueError, match="reserved_fraction"):
        select_tokens_with_language_shares({"en": _EN}, 4, reserved_fraction=1.5)
    with pytest.raises(ValueError, match="unknown languages"):
        select_tokens_with_language_shares({"en": _EN}, 4, reserved_tokens={"ja": 1})
    with pytest.raises(ValueError, match="exceed"):
        select_tokens_with_language_shares({"en": _EN}, 4, reserved_tokens={"en": 5})
    with pytest.raises(ValueError, match="must be >= 0"):
        select_tokens_with_language_shares(
            {"en": _EN, "ja": _JA}, 4, reserved_tokens={"en": 6, "ja": -2}
        )
    with pytest.raises(ValueError, match="must be >= 0"):
        select_tokens_with_language_shares({"en": _EN}, 4, reserved_tokens={"en": -1})


def test_language_token_coverage():
    _, t2d = build_vocab_mappings_from_distribution(
        {**_EN, **_JA}, draft_vocab_size=6, target_vocab_size=30
    )
    coverage = language_token_coverage({"en": _EN, "ja": _JA}, t2d)
    assert coverage["ja"] == 0.0
    covered_en = sum(_EN[i] for i in range(6))
    assert coverage["en"] == pytest.approx(covered_en / sum(_EN.values()))

"""Tests for speculators.train.vocab_mapping."""

from collections import Counter

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import torch
from datasets import Dataset as HFDataset
from datasets import concatenate_datasets, load_from_disk

from speculators.train.vocab_mapping import (
    _MAX_DENSE_VOCAB,
    build_vocab_mappings_from_distribution,
    combine_token_frequency_distributions,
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


def _reference_count(rows: list[tuple[list[int], list[int]]]) -> dict[int, int]:
    counts: Counter[int] = Counter()
    for ids, mask in rows:
        t_ids = torch.tensor(ids, dtype=torch.long)
        t_mask = torch.tensor(mask, dtype=torch.long)
        masked = t_ids[t_mask.to(torch.bool)]
        if masked.numel() == 0:
            continue
        u, c = masked.unique(return_counts=True)
        counts.update(dict(zip(u.tolist(), c.tolist(), strict=True)))
    return dict(counts)


def test_save_token_frequency_hf_dataset_matches_reference_and_preserves_format(
    tmp_path,
):
    rng = np.random.default_rng(7)
    n_samples = 200
    input_ids = [
        rng.integers(0, 1000, size=int(rng.integers(0, 32))).tolist()
        for _ in range(n_samples)
    ]
    loss_mask = [
        rng.integers(0, 3, size=len(ids)).tolist()  # non-0/1 ints (0, 1, 2)
        for ids in input_ids
    ]
    rows = list(zip(input_ids, loss_mask, strict=True))
    expected = _reference_count(rows)

    ds = HFDataset.from_dict({"input_ids": input_ids, "loss_mask": loss_mask})
    ds.set_format(type="torch")
    out = tmp_path / "hf_freq.pt"

    result = save_token_frequency_distribution(ds, out)

    assert result == out
    assert ds.format["type"] == "torch"
    loaded = torch.load(out, weights_only=True)
    assert loaded == expected
    assert all(type(k) is int and type(v) is int for k, v in loaded.items())


def test_save_token_frequency_hf_dataset_shuffle_select_concat_and_disk(tmp_path):
    ds_a = HFDataset.from_dict(
        {
            "input_ids": [[1, 2, 3], [4, 5], [], [6, 6, 6]],
            "loss_mask": [[1, 0, 1], [0, 0], [], [1, 1, 1]],
        }
    )
    ds_b = HFDataset.from_dict(
        {
            "input_ids": [[2, 7], [8, 9, 10]],
            "loss_mask": [[1, 1], [1, 0, 1]],
        }
    )
    combined = concatenate_datasets([ds_a, ds_b]).shuffle(seed=42).select(range(5))
    disk_dir = tmp_path / "arrow_ds"
    combined.save_to_disk(str(disk_dir))
    reloaded = load_from_disk(str(disk_dir))

    rows = [
        (combined[i]["input_ids"], [int(x) for x in combined[i]["loss_mask"]])
        for i in range(len(combined))
    ]
    expected = _reference_count(rows)
    out = tmp_path / "shuffled.pt"

    save_token_frequency_distribution(reloaded, out)

    assert torch.load(out, weights_only=True) == expected


def test_save_token_frequency_empty_and_all_zero_mask(tmp_path):
    empty_ds = HFDataset.from_dict({"input_ids": [], "loss_mask": []})
    out_empty = tmp_path / "empty.pt"
    save_token_frequency_distribution(empty_ds, out_empty)
    assert torch.load(out_empty, weights_only=True) == {}

    zero_ds = HFDataset.from_dict(
        {"input_ids": [[1, 2, 3], [4, 5]], "loss_mask": [[0, 0, 0], [0, 0]]}
    )
    out_zero = tmp_path / "zero.pt"
    save_token_frequency_distribution(zero_ds, out_zero)
    assert torch.load(out_zero, weights_only=True) == {}

    zero_iter = _FakeDataset(
        [
            {
                "input_ids": torch.tensor([1, 2]),
                "loss_mask": torch.tensor([0, 0]),
            }
        ]
    )
    out_zero_iter = tmp_path / "zero_iter.pt"
    save_token_frequency_distribution(zero_iter, out_zero_iter)
    assert torch.load(out_zero_iter, weights_only=True) == {}


def test_save_token_frequency_negative_and_huge_sparse_ids(tmp_path):
    huge = _MAX_DENSE_VOCAB + 12345
    ds = HFDataset.from_dict(
        {
            "input_ids": [
                [-5, 0, 1, huge, -5, huge],
                [-1, 1, _MAX_DENSE_VOCAB],
            ],
            "loss_mask": [
                [1, 1, 0, 1, 1, 1],
                [1, 1, 1],
            ],
        }
    )
    out = tmp_path / "sparse.pt"
    save_token_frequency_distribution(ds, out)

    loaded = torch.load(out, weights_only=True)
    assert loaded == {-5: 2, -1: 1, 0: 1, 1: 1, huge: 2, _MAX_DENSE_VOCAB: 1}

    # Unsigned 64-bit values above int64 max must not wrap negative.
    huge_u64 = (1 << 63) + 7
    pa_u64 = pa.table(
        {
            "input_ids": pa.array([[0, huge_u64, 3]], type=pa.list_(pa.uint64())),
            "loss_mask": pa.array([[1, 1, 1]], type=pa.list_(pa.int8())),
        }
    )
    out_u64 = tmp_path / "u64.pt"
    save_token_frequency_distribution(HFDataset(pa_u64), out_u64)
    assert torch.load(out_u64, weights_only=True) == {0: 1, 3: 1, huge_u64: 1}


def test_save_token_frequency_fixed_size_list_fallback(tmp_path):
    pa_fixed = pa.table(
        {
            "input_ids": pa.array([[1, 2, 3], [2, 4, 5]], type=pa.list_(pa.int64(), 3)),
            "loss_mask": pa.array([[1, 0, 1], [1, 1, 0]], type=pa.list_(pa.int64(), 3)),
        }
    )
    out_fixed = tmp_path / "fixed.pt"
    save_token_frequency_distribution(HFDataset(pa_fixed), out_fixed)
    assert torch.load(out_fixed, weights_only=True) == {1: 1, 2: 1, 3: 1, 4: 1}


def test_save_token_frequency_iterable_batches_numpy_and_tensors(tmp_path):
    rng = np.random.default_rng(11)
    items = [
        {
            "input_ids": torch.from_numpy(rng.integers(0, 500, size=64)),
            "loss_mask": torch.from_numpy(rng.integers(0, 2, size=64)),
        }
        for _ in range(5000)
    ]
    expected = _reference_count(
        [(item["input_ids"].tolist(), item["loss_mask"].tolist()) for item in items]
    )
    out = tmp_path / "iter_batched.pt"
    save_token_frequency_distribution(items, out)
    assert torch.load(out, weights_only=True) == expected

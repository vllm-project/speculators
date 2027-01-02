"""Balance and partition guarantees for MultipackDistributedBatchSamplerV2."""

import numpy as np
import pytest

import speculators.train.distributed_batch_sampler as sampler_mod
from speculators.train.distributed_batch_sampler import (
    MultipackDistributedBatchSamplerV2,
    _assign_to_packed_batches,
    _lpt_packed_batch,
)

MAX_LEN = 8192


def _skewed_lengths(n: int = 4000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(rng.lognormal(mean=7.6, sigma=0.9, size=n).astype(int), 64, MAX_LEN)


def _shards(lengths: np.ndarray, replicas: int) -> list[list[np.ndarray]]:
    return [
        list(
            iter(
                MultipackDistributedBatchSamplerV2(
                    batch_max_length=MAX_LEN,
                    lengths=lengths,
                    num_replicas=replicas,
                    rank=rank,
                )
            )
        )
        for rank in range(replicas)
    ]


@pytest.mark.parametrize("replicas", [2, 3, 4, 8])
def test_sample_counts_are_balanced_across_ranks(replicas):
    lengths = _skewed_lengths()
    counts = [sum(len(b) for b in batches) for batches in _shards(lengths, replicas)]

    assert min(counts) > 0
    assert max(counts) / min(counts) < 1.15, f"sample counts unbalanced: {counts}"


@pytest.mark.parametrize("replicas", [2, 3, 4, 8])
def test_token_counts_stay_balanced_across_ranks(replicas):
    lengths = _skewed_lengths()
    tokens = [
        sum(int(lengths[b].sum()) for b in batches)
        for batches in _shards(lengths, replicas)
    ]

    assert max(tokens) / min(tokens) < 1.15, f"token counts unbalanced: {tokens}"


@pytest.mark.parametrize("replicas", [2, 3, 4, 8])
def test_ranks_form_a_disjoint_partition(replicas):
    lengths = _skewed_lengths()
    shards = _shards(lengths, replicas)

    seen: list[set[int]] = []
    for batches in shards:
        idxs = [int(i) for b in batches for i in b]
        assert len(idxs) == len(set(idxs)), "duplicate index within a single rank"
        seen.append(set(idxs))

    for i in range(replicas):
        for j in range(i + 1, replicas):
            assert not (seen[i] & seen[j]), f"ranks {i}/{j} share samples"


@pytest.mark.parametrize("replicas", [2, 3, 4, 8])
def test_equal_batch_count_per_rank(replicas):
    counts = {len(batches) for batches in _shards(_skewed_lengths(), replicas)}
    assert len(counts) == 1, f"ranks disagree on batch count: {counts}"


@pytest.mark.parametrize("replicas", [2, 3])
def test_batches_respect_token_budget(replicas):
    lengths = _skewed_lengths()
    for batches in _shards(lengths, replicas):
        for b in batches:
            assert int(lengths[b].sum()) <= MAX_LEN


def test_rotation_actually_moves_the_largest_sample_off_rank_zero():
    lengths = _skewed_lengths()
    replicas = 3
    shards = _shards(lengths, replicas)
    nbatches = len(shards[0])

    owners = set()
    for i in range(min(nbatches, 30)):
        best_rank, best_len = None, -1
        for rank in range(replicas):
            if len(shards[rank][i]) == 0:
                continue
            m = int(lengths[shards[rank][i]].max())
            if m > best_len:
                best_rank, best_len = rank, m
        owners.add(best_rank)

    assert len(owners) > 1, "largest sample always lands on the same rank"


def test_max_batches_limits_prefetchable_batches():
    sampler = MultipackDistributedBatchSamplerV2(
        batch_max_length=MAX_LEN,
        lengths=_skewed_lengths(),
        num_replicas=4,
        rank=0,
        max_batches=7,
    )

    assert len(sampler) == 7
    assert len(list(sampler)) == 7


def test_max_batches_stops_packing_early(monkeypatch):
    calls = 0
    orig = sampler_mod._lpt_packed_indices

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(sampler_mod, "_lpt_packed_indices", counted)
    sampler = MultipackDistributedBatchSamplerV2(
        batch_max_length=MAX_LEN,
        lengths=_skewed_lengths(n=4000),
        num_replicas=4,
        rank=0,
        max_batches=2,
    )

    batches = list(sampler)
    assert len(batches) == 2
    assert calls < 20


def test_zero_max_batches_yields_empty_epoch():
    sampler = MultipackDistributedBatchSamplerV2(
        batch_max_length=MAX_LEN,
        lengths=_skewed_lengths(n=200),
        num_replicas=4,
        rank=0,
        max_batches=0,
    )

    assert len(sampler) == 0
    assert list(sampler) == []


def test_int32_lengths_do_not_overflow_cumsum():
    # 300k * 8000 = 2.4e9 > int32 max (2.147e9); must pack every sample cleanly.
    lengths = np.full(300_000, 8000, dtype=np.int32)
    batches = _assign_to_packed_batches(lengths, max_len=MAX_LEN, rank=0, replicas=4)

    assert len(batches) == 75_000
    assert sum(len(b) for b in batches) == 75_000


def test_assign_rejects_oversized_and_negative_samples():
    with pytest.raises(ValueError, match="exceeds max_len"):
        _assign_to_packed_batches(
            np.array([100, MAX_LEN + 1, 200, 300]), max_len=MAX_LEN, rank=0, replicas=2
        )

    with pytest.raises(ValueError, match="non-negative"):
        _assign_to_packed_batches(
            np.array([-1, 100, 200, 300]), max_len=MAX_LEN, rank=0, replicas=2
        )


def test_sampler_clamps_negative_lengths():
    lengths = np.array([-5, 0, 512, 1024, 2048, 4096, 8192, 128], dtype=np.int64)
    with pytest.warns(UserWarning, match="negative sample lengths"):
        sampler = MultipackDistributedBatchSamplerV2(
            batch_max_length=MAX_LEN,
            lengths=lengths,
            num_replicas=2,
            rank=0,
        )
    batches = list(sampler)
    assert batches
    assert all(int(sampler.lengths[b].sum()) <= MAX_LEN for b in batches)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"batch_max_length": MAX_LEN, "num_replicas": 0, "rank": 0}, "num_replicas"),
        ({"batch_max_length": MAX_LEN, "num_replicas": 2, "rank": -1}, "rank"),
        ({"batch_max_length": MAX_LEN, "num_replicas": 2, "rank": 2}, "rank"),
        ({"batch_max_length": -1, "num_replicas": 2, "rank": 0}, "batch_max_length"),
    ],
)
def test_invalid_sampler_arguments_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MultipackDistributedBatchSamplerV2(lengths=np.array([10, 20]), **kwargs)


def test_single_replica_empty_and_short_inputs():
    assert _assign_to_packed_batches(np.array([], dtype=np.int64), MAX_LEN, 0, 4) == []
    assert _assign_to_packed_batches(np.array([10, 20]), MAX_LEN, 0, 4) == []

    lengths = np.array([1000, 2000, 3000, 4000, 5000], dtype=np.int64)
    batches = _assign_to_packed_batches(lengths, max_len=9000, rank=0, replicas=1)
    assert len(batches) == 2
    assert sorted(batches[0] + batches[1]) == [0, 1, 2, 3, 4]
    assert all(int(lengths[b].sum()) <= 9000 for b in batches)


def test_lpt_packed_batch_direct_partition_and_overflow():
    overflow = np.array([5000, 5000, 5000], dtype=np.int64)
    assert (
        _lpt_packed_batch(
            overflow, MAX_LEN, num_replicas=2, start_index=10, rank=0, rotation=0
        )
        is None
    )
    lengths = np.array([4000, 3000, 2500, 2000], dtype=np.int64)
    b0 = _lpt_packed_batch(
        lengths, MAX_LEN, num_replicas=2, start_index=10, rank=0, rotation=0
    )
    b1 = _lpt_packed_batch(
        lengths, MAX_LEN, num_replicas=2, start_index=10, rank=1, rotation=0
    )
    assert b0 is not None
    assert b1 is not None
    assert set(b0).isdisjoint(b1)
    assert sorted(b0 + b1) == [10, 11, 12, 13]

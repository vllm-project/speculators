"""Tests for NoPackDistributedBatchSampler and its dataloader gate."""

from unittest.mock import Mock

import numpy as np
import pytest

from speculators.train import dataloader
from speculators.train.distributed_batch_sampler import (
    MultipackDistributedBatchSamplerV2,
    NoPackDistributedBatchSampler,
)


def _batches(lengths, replicas, rank, **kwargs):
    return list(
        NoPackDistributedBatchSampler(
            lengths=lengths,
            num_replicas=replicas,
            rank=rank,
            **kwargs,
        )
    )


@pytest.mark.parametrize("replicas", [2, 3, 4, 8])
def test_emits_one_sample_per_batch_and_balances_ranks(replicas):
    shards = [_batches(np.arange(97), replicas, rank) for rank in range(replicas)]

    assert all(len(batch) == 1 for shard in shards for batch in shard)
    assert len({len(shard) for shard in shards}) == 1
    assert sum(len(shard) for shard in shards) == (97 // replicas) * replicas


def test_ranks_form_a_disjoint_partition_of_the_common_prefix():
    replicas = 4
    shards = [_batches(np.arange(31), replicas, rank) for rank in range(replicas)]
    seen = [{int(batch[0]) for batch in shard} for shard in shards]

    assert sum(len(indices) for indices in seen) == 28
    for i in range(replicas):
        for j in range(i + 1, replicas):
            assert not (seen[i] & seen[j])


def test_set_epoch_repermutes_without_changing_batch_count():
    sampler = NoPackDistributedBatchSampler(
        lengths=np.arange(100), num_replicas=4, rank=0, seed=7
    )
    first = [int(batch[0]) for batch in sampler]
    sampler.set_epoch(1)
    second = [int(batch[0]) for batch in sampler]

    assert first != second
    assert len(first) == len(second) == 25
    assert len(set(first)) == len(first)
    assert len(set(second)) == len(second)


def test_max_batches_limits_exposed_batches():
    sampler = NoPackDistributedBatchSampler(
        lengths=np.arange(20), num_replicas=2, rank=0, max_batches=3
    )

    assert len(sampler) == 3
    assert len(list(sampler)) == 3


def test_same_seed_and_epoch_are_deterministic():
    kwargs = {"lengths": np.arange(40), "num_replicas": 2, "rank": 1, "seed": 11}
    first = [int(batch[0]) for batch in NoPackDistributedBatchSampler(**kwargs)]
    second = [int(batch[0]) for batch in NoPackDistributedBatchSampler(**kwargs)]

    assert first == second


def test_dataloader_uses_no_pack_sampler_when_env_is_set(monkeypatch):
    monkeypatch.setenv("SPECULATORS_MTP_NO_PACK", "1")
    monkeypatch.setattr(dataloader, "get_dp_size", lambda: 2)
    monkeypatch.setattr(dataloader, "get_dp_rank", lambda: 0)

    loader = dataloader._setup_dataloader(
        Mock(approx_lengths=[4, 4, 4, 4]),
        total_seq_len=8,
        num_workers=0,
    )

    assert isinstance(loader.batch_sampler, NoPackDistributedBatchSampler)


def test_dataloader_keeps_packing_by_default(monkeypatch):
    monkeypatch.delenv("SPECULATORS_MTP_NO_PACK", raising=False)
    monkeypatch.setattr(dataloader, "get_dp_size", lambda: 2)
    monkeypatch.setattr(dataloader, "get_dp_rank", lambda: 0)

    loader = dataloader._setup_dataloader(
        Mock(approx_lengths=[4, 4, 4, 4]),
        total_seq_len=8,
        num_workers=0,
    )

    assert isinstance(loader.batch_sampler, MultipackDistributedBatchSamplerV2)

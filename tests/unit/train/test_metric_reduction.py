import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from speculators.train.trainer import _all_reduce_metrics
from speculators.train.utils import normalize_counted_metrics


def _reduce_metrics_worker(rank, init_file):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=3
    )
    try:
        count = (2**24, 1, 0)[rank]
        metrics = {
            "loss_sum": torch.tensor([2.0 * count]),
            "loss_total": torch.tensor(count),
            "correct_sum": torch.tensor(count),
            "correct_total": torch.tensor(count),
        }
        if rank == 1:
            metrics = dict(reversed(list(metrics.items())))
        reduced = _all_reduce_metrics(metrics)
        assert reduced["loss_sum"].dtype == torch.float32
        assert reduced["loss_total"].dtype == torch.int64
        assert reduced["loss_total"].item() == 2**24 + 1
        assert reduced["correct_sum"].item() == 2**24 + 1
        normalized = normalize_counted_metrics(
            {key: value.item() for key, value in reduced.items()}
        )
        assert normalized == pytest.approx({"correct": 1.0, "loss": 2.0})
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
def test_metric_reduction_preserves_integer_counts(tmp_path):
    mp.spawn(
        _reduce_metrics_worker,
        args=(str(tmp_path / "gloo-init"),),
        nprocs=3,
        join=True,
    )

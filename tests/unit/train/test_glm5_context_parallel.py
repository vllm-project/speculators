"""CPU checks for the same layout and differentiable exchange used on NPU."""

import importlib.util
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Load the primitive directly so this CPU test needs no GLM NPU model package.
_path = (
    Path(__file__).resolve().parents[3]
    / "src/speculators/models/mtp/glm5_context_parallel.py"
)
_spec = importlib.util.spec_from_file_location("glm5_context_parallel_cpu", _path)
assert _spec is not None
assert _spec.loader is not None
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


def _check_exchange(rank: int, store: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        sizes = cp.context_shard_sizes(5, 2)
        length = sizes[rank]
        start = sum(sizes[:rank])
        full = torch.arange(40, dtype=torch.float64).reshape(1, 4, 5, 2)
        local = full[:, :, start : start + length].clone().requires_grad_()
        group = dist.group.WORLD

        heads = cp.sequence_to_heads(local, sizes, group)
        torch.testing.assert_close(heads, full[:, 2 * rank : 2 * rank + 2])
        restored = cp.heads_to_sequence(heads, sizes, rank, group)
        torch.testing.assert_close(
            restored, local.transpose(1, 2).reshape(1, length, 8)
        )

        # A full-context operation makes every local input contribute to every
        # output position of the same head. A round trip alone can miss bad gradients.
        attended = heads + heads.mean(dim=2, keepdim=True)
        output = cp.heads_to_sequence(attended, sizes, rank, group)
        output.square().sum().backward()
        reference = full.clone().requires_grad_()
        dense = reference + reference.mean(dim=2, keepdim=True)
        dense.square().sum().backward()
        torch.testing.assert_close(
            output,
            dense[:, :, start : start + length].transpose(1, 2).reshape(1, length, 8),
        )
        assert reference.grad is not None
        torch.testing.assert_close(
            local.grad, reference.grad[:, :, start : start + length]
        )
    finally:
        dist.destroy_process_group()


def test_cp8_document_partition() -> None:
    assert cp.context_shard_sizes(131072 - 5 - 1, 8) == [16384] * 2 + [16383] * 6


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires distributed Gloo")
def test_uneven_context_exchange_matches_unsharded_reference(tmp_path: Path) -> None:
    mp.spawn(
        _check_exchange, args=((tmp_path / "store").as_uri(),), nprocs=2, join=True
    )

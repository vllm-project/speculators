"""Test that the whole-matrix Muon steps FSDP2 shards exactly as torch's Muon steps
unsharded matrices, on CPU with gloo."""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from speculators.train.whole_matrix_muon import Muon

# Rows that split unevenly, leaving some ranks none; the last matrix stays unsharded.
SHAPES = [(5, 8), (7, 5), (3, 7), (2, 3), (4, 6)]
STEPS = 3


def _model() -> torch.nn.Sequential:
    torch.manual_seed(0)
    return torch.nn.Sequential(
        *[torch.nn.Linear(cols, rows, bias=False) for rows, cols in SHAPES]
    )


def _gradients(step: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(100 + step)
    return [torch.randn(shape, generator=generator) for shape in SHAPES]


def _step_both_worker(rank, world_size, init_file, nesterov):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        torch.set_num_threads(1)
        options = {"lr": 0.02, "nesterov": nesterov, "adjust_lr_fn": "match_rms_adamw"}
        whole, sharded = _model(), _model()
        # Without a mesh, fully_shard puts the shards on the host's GPUs, which gloo
        # can't exchange.
        mesh = init_device_mesh("cpu", (world_size,))
        for layer in list(sharded)[:-1]:
            fully_shard(layer, mesh=mesh)
        reference = torch.optim.Muon(whole.parameters(), **options)
        optimizer = Muon(sharded.parameters(), **options)
        for step in range(STEPS):
            for whole_param, param, grad in zip(
                whole.parameters(), sharded.parameters(), _gradients(step), strict=True
            ):
                whole_param.grad = grad.clone()
                param.grad = (
                    distribute_tensor(grad, param.device_mesh, [Shard(0)])
                    if isinstance(param, DTensor)
                    else grad.clone()
                )
            reference.step()
            optimizer.step()
        for whole_param, param in zip(
            whole.parameters(), sharded.parameters(), strict=True
        ):
            full = param.full_tensor() if isinstance(param, DTensor) else param
            assert torch.equal(full, whole_param)
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.parametrize(("world_size", "nesterov"), [(3, True), (5, False)])
def test_sharded_matrices_step_as_torch_muon_on_whole_ones(
    tmp_path, world_size, nesterov
):
    """Match torch's Muon bit for bit over several rounds and with idle owners."""
    mp.spawn(
        _step_both_worker,
        args=(world_size, str(tmp_path / "gloo-init"), nesterov),
        nprocs=world_size,
        join=True,
    )

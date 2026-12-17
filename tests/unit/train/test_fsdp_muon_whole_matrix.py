"""Test that the whole-matrix Muon steps FSDP2 shards as unsharded Muon does."""

import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from speculators.train import muon, whole_matrix_muon
from speculators.train.whole_matrix_muon import Muon

# Rows that split unevenly, leaving some ranks none; the last matrix stays unsharded.
SHAPES = [(5, 8), (7, 5), (3, 7), (2, 3), (4, 6)]
SYMMETRIC_SHAPES = [(256, 512), (512, 256)]
STEPS = 3

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused Triton kernels need CUDA"
)


def _model(shapes: list[tuple[int, int]] = SHAPES) -> torch.nn.Sequential:
    torch.manual_seed(0)
    return torch.nn.Sequential(
        *[torch.nn.Linear(cols, rows, bias=False) for rows, cols in shapes]
    )


def _gradients(step: int, shapes: list[tuple[int, int]] = SHAPES) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(100 + step)
    return [torch.randn(shape, generator=generator) for shape in shapes]


def _step_both_worker(rank, world_size, init_file, nesterov, symmetric=False):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    shapes = SYMMETRIC_SHAPES if symmetric else SHAPES
    orig_min_rows, orig_ref = muon._MIN_SYMMETRIC_ROWS, muon._zeropower_via_newtonschulz
    fallbacks: list[tuple[int, ...]] = []
    try:
        torch.set_num_threads(1)
        if symmetric:
            muon._MIN_SYMMETRIC_ROWS = 256

            def counting_ref(grad, *args, **kwargs):
                fallbacks.append(tuple(grad.shape))
                return orig_ref(grad, *args, **kwargs)

            muon._zeropower_via_newtonschulz = counting_ref

        options: dict[str, Any] = {
            "lr": 0.02,
            "nesterov": nesterov,
            "adjust_lr_fn": "match_rms_adamw",
        }
        whole, sharded = _model(shapes), _model(shapes)
        # Without a mesh, fully_shard puts the shards on the host's GPUs, which gloo
        # can't exchange.
        mesh = init_device_mesh("cpu", (world_size,))
        for layer in sharded if symmetric else list(sharded)[:-1]:
            fully_shard(layer, mesh=mesh)
        ref_cls = muon.Muon if symmetric else torch.optim.Muon
        reference = ref_cls(whole.parameters(), **options)
        optimizer = Muon(sharded.parameters(), **options)
        for step in range(2 if symmetric else STEPS):
            for whole_param, param, grad in zip(
                whole.parameters(),
                sharded.parameters(),
                _gradients(step, shapes),
                strict=True,
            ):
                whole_param.grad = grad.clone()
                param.grad = (
                    distribute_tensor(grad, param.device_mesh, [Shard(0)])
                    if isinstance(param, DTensor)
                    else grad.clone()
                )
            reference.step()
            optimizer.step()
        assert not fallbacks, f"unexpected fallback to dense NS: {fallbacks}"
        for whole_param, param in zip(
            whole.parameters(), sharded.parameters(), strict=True
        ):
            full = param.full_tensor() if isinstance(param, DTensor) else param
            assert torch.equal(full, whole_param)
    finally:
        muon._MIN_SYMMETRIC_ROWS = orig_min_rows
        muon._zeropower_via_newtonschulz = orig_ref
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("world_size", "nesterov", "symmetric"),
    [(3, True, False), (5, False, False), (2, True, True)],
)
def test_sharded_matrices_step_as_unsharded_muon(
    tmp_path, world_size, nesterov, symmetric
):
    """Match unsharded Muon bit for bit, on both reference and symmetric-Gram paths."""
    mp.spawn(
        _step_both_worker,
        args=(world_size, str(tmp_path / "gloo-init"), nesterov, symmetric),
        nprocs=world_size,
        join=True,
    )


@requires_cuda
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("shape", [(2048, 4096), (4096, 2048)])
def test_sharded_muon_uses_fused_kernels_on_cuda(shape, nesterov, monkeypatch):
    """Local shards above 4M elements use both fused Triton kernels bit-identically."""
    mesh = SimpleNamespace(
        size=lambda: 1, get_local_rank=lambda: 0, get_group=lambda: None
    )
    monkeypatch.setattr(whole_matrix_muon, "_all_to_all", lambda s, *_: s.clone())
    torch.manual_seed(0)
    weight = torch.randn(*shape, device="cuda") * 0.02
    ours, buf = weight.clone(), torch.zeros_like(weight)
    ref = torch.nn.Parameter(weight.clone())
    ref_opt = torch.optim.Muon(
        [ref], lr=1e-3, nesterov=nesterov, adjust_lr_fn="match_rms_adamw"
    )
    with (
        patch.object(
            whole_matrix_muon,
            "_momentum_update",
            wraps=whole_matrix_muon._momentum_update,
        ) as mom,
        patch.object(
            whole_matrix_muon, "_apply_update", wraps=whole_matrix_muon._apply_update
        ) as app,
    ):
        for _ in range(2):
            grad = torch.randn_like(weight) * 0.05
            ref.grad = grad.clone()
            whole_matrix_muon._sharded_muon(
                mesh,  # type: ignore[arg-type]
                [torch.Size(shape)],
                [ours],
                [grad.clone()],
                [buf],
                ref_opt.param_groups[0],
            )
            ref_opt.step()

    assert mom.call_count == app.call_count == 2
    torch.testing.assert_close(
        buf, ref_opt.state[ref]["momentum_buffer"], atol=0, rtol=0
    )
    torch.testing.assert_close(ours, ref, atol=0, rtol=0)


@requires_cuda
def test_unsharded_rest_params_use_fused_kernels_on_cuda():
    """Unsharded params in ``whole_matrix_muon.Muon`` route through ``_step_group``."""
    param = torch.nn.Parameter(torch.randn(2048, 4096, device="cuda") * 0.02)
    param.grad = torch.randn_like(param)
    with patch.object(muon, "_momentum_update", wraps=muon._momentum_update) as mom:
        Muon([param], lr=1e-3).step()
    assert mom.call_count == 1

"""CPU parity and checkpoint tests for replicated Muon."""

import os
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from speculators.train import ddp_muon
from speculators.train.config import TrainConfig
from speculators.train.optimizers import build_optimizers
from speculators.train.trainer import TrainerConfig

# More than one pipeline window, both orientations and a group with idle ranks.
_SHAPES = [(4, 7), (9, 3), (6, 6), (2, 8)] * 3


def _groups(params):
    return [
        {"params": params[:-1], "lr": 0.02, "adjust_lr_fn": "match_rms_adamw"},
        {"params": params[-1:], "weight_decay": 0.05, "ns_steps": 3},
    ]


def _compare(group, nesterov, dtype):
    torch.manual_seed(17)
    params = [torch.randn(shape, dtype=dtype) for shape in _SHAPES]
    expected = [p.clone() for p in params]
    reference = torch.optim.Muon(_groups(expected), nesterov=nesterov)
    optimizer = ddp_muon.Muon(_groups(params), process_group=group, nesterov=nesterov)
    for step in range(4):
        if step == 1:
            optimizer.load_state_dict(deepcopy(reference.state_dict()))
        if step == 3:
            reference.load_state_dict(deepcopy(optimizer.state_dict()))
        for i, (p, ref) in enumerate(zip(params, expected, strict=True)):
            grad = None if step == 1 and i == 0 else torch.randn_like(p)
            p.grad = ref.grad = grad
        reference.step()
        optimizer.step()
        for p, ref in zip(params, expected, strict=True):
            assert torch.equal(p, ref)
            assert torch.equal(
                optimizer.state[p]["momentum_buffer"],
                reference.state[ref]["momentum_buffer"],
            )


def _worker(rank, world_size, init_file):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        # Group rank zero is global rank one. Rank zero sits out the whole test.
        group = dist.new_group([1, 2])
        if rank == 0:
            return
        for nesterov in (True, False):
            for dtype in (torch.float32, torch.bfloat16):
                _compare(group, nesterov, dtype)

        model = DistributedDataParallel(
            torch.nn.Sequential(*[torch.nn.Linear(4, 4) for _ in range(3)]),
            process_group=group,
        )
        config = TrainerConfig(
            lr=0.001,
            num_epochs=1,
            save_path="",
            optimizer="muon",
            muon_ddp_distributed=True,
        )
        optimizer, adamw = build_optimizers(model, config)
        assert isinstance(optimizer, ddp_muon.Muon)
        assert isinstance(adamw, torch.optim.AdamW)
        loss = model(torch.full((2, 4), float(rank))).sum()
        loss.backward()
        with patch.object(
            ddp_muon,
            "_zeropower_via_newtonschulz",
            wraps=ddp_muon._zeropower_via_newtonschulz,
        ) as ns:
            assert optimizer.step(lambda: loss) is loss
            # Each matrix is orthogonalized exactly once across both ranks.
            assert ns.call_count == (2 if rank == 1 else 1)
        for param in model.parameters():
            other = param.detach().clone()
            dist.broadcast(other, src=1, group=group)
            assert torch.equal(param, other)

        if rank == 1:
            model.module[0].weight.grad = None
        with pytest.raises(RuntimeError, match="gradient presence"):
            optimizer.step()
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
def test_ddp_muon(tmp_path):
    mp.spawn(_worker, args=(3, str(tmp_path / "gloo")), nprocs=3, join=True)


@pytest.mark.parametrize(
    "flags", [["--fsdp-shard"], ["--muon-fsdp-whole-matrix"], ["--optimizer", "adamw"]]
)
def test_invalid_ddp_options(flags, capsys):
    with pytest.raises(SystemExit):
        TrainConfig.resolve(
            ["--verifier-name-or-path", "dummy", "--muon-ddp-distributed", *flags]
        )
    assert "--muon-ddp-distributed requires" in capsys.readouterr().err


def test_single_process_uses_native_muon():
    config = TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            "dummy",
            "--optimizer",
            "muon",
            "--muon-ddp-distributed",
        ]
    )
    assert config.flatten()["muon_ddp_distributed"]
    optimizer, _ = build_optimizers(torch.nn.Linear(4, 4), config.optimizer)
    assert type(optimizer) is torch.optim.Muon

"""CPU EP routing, gradient normalization and optimizer parity."""

import importlib
import sys
from datetime import timedelta
from pathlib import Path
from types import ModuleType

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

# Load the two production modules without the vendor model and NPU runtime.
_package = ModuleType("glm5_parallel_cpu")
_package.__path__ = [
    str(Path(__file__).resolve().parents[3] / "src/speculators/models/mtp")
]
sys.modules[_package.__name__] = _package
ep = importlib.import_module("glm5_parallel_cpu.glm5_expert_parallel")

WORLD_SIZE = 4
NUM_EXPERTS = 8


class ExpertGroup(nn.Module):
    def __init__(self, start: int, stop: int) -> None:
        super().__init__()
        self.experts = nn.ModuleDict(
            {
                str(index): nn.Linear(4, 4, bias=False, dtype=torch.float64)
                for index in range(start, stop)
            }
        )
        with torch.no_grad():
            for name, expert in self.experts.items():
                generator = torch.Generator().manual_seed(int(name))
                expert.weight.copy_(torch.randn(4, 4, generator=generator) * 0.1)

    def forward(self, tokens, *, expert_counts):
        return torch.cat(
            [
                expert(section)
                for expert, section in zip(
                    self.experts.values(), tokens.split(expert_counts), strict=True
                )
            ]
        )


def make_inputs(rank, scenario):
    generator = torch.Generator().manual_seed(500 + rank)
    count = [3, 5, 0, 7][rank] if scenario == "empty_rank" else 3 + rank
    tokens = torch.randn(count, 4, generator=generator, dtype=torch.float64)
    logits = torch.randn(count, 2, generator=generator, dtype=torch.float64)
    selected = (
        torch.zeros((count, 2), dtype=torch.long)
        if scenario == "one_owner"
        else torch.randint(NUM_EXPERTS, (count, 2), generator=generator)
    )
    return tokens.requires_grad_(), logits.requires_grad_(), selected


def dense_reference(group, tokens, weights, selected):
    result = torch.zeros_like(tokens)
    for name, expert in group.experts.items():
        token, slot = torch.where(selected == int(name))
        values = expert(tokens[token]) * weights[token, slot, None]
        result = result.index_add(0, token, values)
    return result


def ep_groups(rank, ep_size):
    owners = replicas = None
    for first in range(0, WORLD_SIZE, ep_size):
        ranks = list(range(first, first + ep_size))
        pg = dist.new_group(ranks)
        if rank in ranks:
            owners = pg
    for owner in range(ep_size):
        ranks = list(range(owner, WORLD_SIZE, ep_size))
        pg = dist.new_group(ranks)
        if rank in ranks:
            replicas = pg
    return owners, replicas


def check_scenario(rank, ep_size, owners, replicas, scenario, recompute):
    start, stop = ep.expert_partition(NUM_EXPERTS, ep_size, rank % ep_size, 1)
    group, reference = ExpertGroup(start, stop), ExpertGroup(0, NUM_EXPERTS)
    tokens, logits, selected = make_inputs(rank, scenario)
    output = ep.dispatch_experts(
        tokens, logits.softmax(-1), selected, [group], NUM_EXPERTS, owners, recompute
    )
    output.square().sum().backward()

    for peer in range(WORLD_SIZE):
        ref_tokens, ref_logits, ref_routes = make_inputs(peer, scenario)
        expected = dense_reference(
            reference, ref_tokens, ref_logits.softmax(-1), ref_routes
        )
        (expected.square().sum() / WORLD_SIZE).backward()
        if peer == rank:
            torch.testing.assert_close(output, expected)
            torch.testing.assert_close(tokens.grad, ref_tokens.grad * WORLD_SIZE)
            torch.testing.assert_close(logits.grad, ref_logits.grad * WORLD_SIZE)

    # Emulate FSDP's replica-group average with independent Gloo collectives.
    for parameter in group.parameters():
        dist.all_reduce(parameter.grad, group=replicas)
        parameter.grad.div_(dist.get_world_size(replicas))
    ep.normalize_expert_gradients_(group.parameters(), ep_size)
    ref_parameters = dict(reference.named_parameters())
    for name, parameter in group.named_parameters():
        torch.testing.assert_close(parameter.grad, ref_parameters[name].grad)
    torch.optim.AdamW(group.parameters(), lr=1e-4).step()
    torch.optim.AdamW(reference.parameters(), lr=1e-4).step()
    for name, parameter in group.named_parameters():
        torch.testing.assert_close(parameter, ref_parameters[name])


def check_worker(rank: int, store: str, ep_size: int) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=store,
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=60),
    )
    try:
        owners, replicas = ep_groups(rank, ep_size)
        for scenario in ("ordinary", "empty_rank", "one_owner"):
            for recompute in (False, True):
                check_scenario(rank, ep_size, owners, replicas, scenario, recompute)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires distributed Gloo")
@pytest.mark.parametrize("ep_size", [2, 4])
def test_ep_matches_unpartitioned_reference(tmp_path: Path, ep_size: int) -> None:
    mp.spawn(
        check_worker,
        args=((tmp_path / "ep-store").as_uri(), ep_size),
        nprocs=WORLD_SIZE,
        join=True,
    )

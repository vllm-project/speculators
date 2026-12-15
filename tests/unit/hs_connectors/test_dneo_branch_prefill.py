"""Branch prefill positions and mask equal seongyun1104's reference masked
prefill (``masked_prefill_inputs``, vendored unchanged)."""

import random

import pytest
import torch

pytest.importorskip("vllm")

from hs_connectors.plugins.dneo.branch_prefill import _branch_allowed, _layout

from tests.unit.hs_connectors._replay_reference import Branch, masked_prefill_inputs


def test_branch_prefill_matches_the_reference_masked_prefill():
    rng = random.Random(0)
    for _ in range(200):
        committed = rng.randint(2, 60)
        sequence = [rng.randrange(100) for _ in range(committed)]
        branches = [
            Branch(
                r,
                rng.randint(1, committed),
                tuple(rng.randrange(100) for _ in range(rng.randint(1, 6))),
            )
            for r in range(rng.randint(1, 8))
        ]
        ids, positions, dense = masked_prefill_inputs(sequence, branches, torch.float32)
        n = ids.shape[1]
        layout = _layout(n, [[b.fork, len(b.token_ids)] for b in branches])
        assert layout[0].tolist() == positions[0].tolist()
        q, kv = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        allowed = _branch_allowed(
            torch.from_numpy(layout[1]).long(),
            torch.from_numpy(layout[2]).long(),
            q,
            kv,
        )
        assert torch.equal(allowed & (kv <= q), dense[0, 0] == 0)


def test_forks_past_the_committed_tokens_are_rejected():
    _layout(8, [[5, 2], [5, 1]])  # 5 committed tokens
    with pytest.raises(ValueError, match="bad branches"):
        _layout(8, [[5, 2], [7, 1]])  # fork 7 would read the first branch

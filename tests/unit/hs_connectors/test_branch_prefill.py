"""Branch prefill positions and mask equal seongyun1104's reference."""

import random
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from hs_connectors.branch_prefill import (
    _branch_mask_mod,
    _Branches,
)

from tests.unit.hs_connectors._replay_reference import Branch, masked_prefill_inputs


def test_branch_prefill_matches_the_reference_masked_prefill():
    """Positions and mask (the mask_mod ANDed with the causal mask) equal
    seongyun1104's dense reference on random layouts."""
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
        layout = _Branches(n, [[b.fork, len(b.token_ids)] for b in branches])
        assert layout.positions.tolist() == positions[0].tolist()

        # one request in prompt order: physical == logical indices
        metadata = SimpleNamespace(
            doc_ids=torch.zeros(n, dtype=torch.long),
            _convert_physical_to_logical=lambda doc_ids, q, kv, n=n: (kv < n, q, kv),
        )
        mask_mod = _branch_mask_mod(
            metadata,
            torch.from_numpy(layout.fork_of)[None].long(),
            torch.from_numpy(layout.branch_of)[None].long(),
        )
        q, kv = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        assert torch.equal(mask_mod(0, 0, q, kv) & (kv <= q), dense[0, 0] == 0)

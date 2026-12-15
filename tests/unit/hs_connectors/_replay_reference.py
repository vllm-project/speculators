"""The masked prefill of seongyun1104/dneo-rejection-memory, vendored unchanged as
the reference for the branch prefill mask.

Source: https://github.com/seongyun1104/dneo-rejection-memory
``replay.py`` at b737df5cad41adac8bccc58c74c370ad2614ead6 (``Branch``,
``masked_prefill_inputs``), by seongyun1104, used with permission.
"""

# ruff: noqa: E501
# fmt: off
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Branch:
    round: int
    fork: int
    token_ids: tuple[int, ...]

    @property
    def positions(self) -> range:
        return range(self.fork, self.fork + len(self.token_ids))


def masked_prefill_inputs(sequence, branches, dtype):
    """Committed tokens followed by every branch; each branch sees only committed[:fork] and itself."""
    committed = len(sequence)
    ids, positions, owners = list(sequence), list(range(committed)), [(-1, 0)] * committed
    for slot, branch in enumerate(branches):
        if branch.fork > committed:
            raise ValueError(f"branch of round {branch.round} forks after the committed sequence")
        ids += branch.token_ids
        positions += branch.positions
        owners += [(slot, branch.fork)] * len(branch.token_ids)
    total = len(ids)
    position = torch.tensor(positions)
    owner = torch.tensor([o for o, _ in owners])
    fork = torch.tensor([f for _, f in owners])
    index = torch.arange(total)
    key_committed = index[None] < committed
    same_branch = (owner[:, None] == owner[None]) & (owner[:, None] >= 0)
    causal_in_row = index[None] <= index[:, None]
    allowed = torch.where(
        (owner >= 0)[:, None],
        (key_committed & (index[None] < fork[:, None])) | (same_branch & causal_in_row),
        key_committed & causal_in_row,
    )
    mask = torch.zeros(total, total, dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min)
    return torch.tensor(ids)[None], position[None], mask[None, None]

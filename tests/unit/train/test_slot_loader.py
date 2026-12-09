"""Unit tests for packing hidden states into pinned shared-memory slots."""

import torch

from speculators.train.data import _pad_samples
from speculators.train.slot_loader import SlotPool

MAX_LEN = 8
HIDDEN = 4


def _samples() -> list[dict[str, torch.Tensor]]:
    samples = []
    for seq_len in (3, 4):
        samples.append(
            {
                "hidden_states": torch.randn(seq_len, 2 * HIDDEN),
                "verifier_last_hidden_states": torch.randn(seq_len, HIDDEN),
                "input_ids": torch.randint(0, 100, (seq_len,)),
                "lengths": torch.tensor([seq_len]),
            }
        )
    return samples


def test_pad_samples_into_buffers_matches_stock():
    samples = _samples()
    stock = _pad_samples(samples, MAX_LEN, torch.bfloat16)
    # Stale rows from a previous batch must not leak into the padding.
    buffers = {
        "hidden_states": torch.ones(MAX_LEN, 2 * HIDDEN, dtype=torch.bfloat16),
        "verifier_last_hidden_states": torch.ones(
            MAX_LEN, HIDDEN, dtype=torch.bfloat16
        ),
    }

    slotted = _pad_samples(samples, MAX_LEN, torch.bfloat16, buffers)

    assert set(slotted) == set(stock) - set(buffers)
    for key, buffer in buffers.items():
        assert torch.equal(buffer, stock[key][0])
    for key in slotted:
        assert torch.equal(slotted[key], stock[key])


def test_slot_pool_hands_out_each_slot_once():
    pool = SlotPool(2, {"hidden_states": (MAX_LEN, HIDDEN)}, torch.bfloat16)

    first = pool.acquire()
    second = pool.acquire()
    assert {first, second} == {0, 1}
    assert pool.buffers(first)["hidden_states"].is_shared()

    pool.release(first)
    assert pool.acquire() == first

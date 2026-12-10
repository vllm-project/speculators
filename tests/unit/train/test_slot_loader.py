"""Unit tests for the DataLoader that packs into pinned shared-memory slots."""

from itertools import islice
from pathlib import Path

import datasets
import torch

from speculators.train.data import ArrowDataset, SpeculatorsDataset
from speculators.train.dataloader import _slot_pool, identity_fn
from speculators.train.hidden_states_source import OfflineHiddenStatesSource
from speculators.train.slot_loader import SlotDataLoader, SlotPool

SOME_SHAPE = (8, 4)


def test_slot_pool_hands_out_each_slot_once():
    pool = SlotPool(num_slots=2, shapes={"my-tensor": SOME_SHAPE}, dtype=torch.bfloat16)

    first = pool.acquire()
    second = pool.acquire()
    assert {first, second} == {0, 1}
    assert pool.buffers(first)["my-tensor"].is_shared()

    pool.release(first)
    assert pool.acquire() == first


def test_slots_return_when_epochs_stop_early(tmp_path: Path):
    """Batches left in flight by a consumer that stops early keep no slot."""
    max_len, hidden_size = SOME_SHAPE
    pool = _slot_pool(
        num_slots=2,
        num_workers=1,
        max_len=max_len,
        hidden_size=hidden_size,
        num_target_layers=1,
        dtype=torch.bfloat16,
    )
    assert pool is not None
    dataset = _speculators_dataset(tmp_path, num_records=8, slot_pool=pool)
    loader = SlotDataLoader(
        dataset,
        pool,
        batch_size=1,
        collate_fn=identity_fn,
        num_workers=1,
        prefetch_factor=2,
        persistent_workers=True,
        timeout=60,  # a leaked pool blocks the worker, fail instead of hanging
    )

    for _ in range(3):
        assert len(list(islice(loader, 2))) == 2


def _speculators_dataset(
    tmp_path: Path, num_records: int, slot_pool: SlotPool
) -> SpeculatorsDataset:
    """Records of 3 tokens, with hidden states of 1 target layer from a cache."""
    records = datasets.Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3]] * num_records,
            "loss_mask": [[1, 1, 1]] * num_records,
            "seq_len": [3] * num_records,
        }
    )
    records.save_to_disk(str(tmp_path / "data"))
    arrow = ArrowDataset(datapath=str(tmp_path / "data"))
    arrow.data.set_format(type="torch")
    source = OfflineHiddenStatesSource(transfer=_Cache(), on_missing="raise")  # type: ignore[arg-type]
    return SpeculatorsDataset(
        max_len=SOME_SHAPE[0],
        records=arrow,
        hidden_states=source,
        hidden_size=SOME_SHAPE[1],
        num_target_layers=1,
        slot_pool=slot_pool,
    )


class _Cache:
    """Hidden-states transfer whose cache holds every sample."""

    def get_cached(self, file_index: int) -> dict[str, torch.Tensor]:
        return {
            "hidden_states": torch.ones(3, 2, SOME_SHAPE[1], dtype=torch.bfloat16),
            "token_ids": torch.tensor([1, 2, 3]),
        }

"""Unit tests for data processing in speculators.train.data."""

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from datasets import Dataset

import speculators.train.hidden_states_source as source_module
from speculators.models.eagle3.data import shift_batch
from speculators.train.data import (
    ArrowDataset,
    SpeculatorsDataset,
    _add_document_ids,
    _pad_samples,
)
from speculators.train.data_types import DatasetRecord
from speculators.train.recovery import (
    RECOVERY_METADATA_KEY,
    RecoveryMetadata,
    SampleUnavailable,
)


def test_shift_batch():
    """Test shift_batch function."""
    batch = {
        "input_ids": torch.tensor([0, 1, 2, 3, 4], dtype=torch.long),
        "hidden_states": torch.tensor(
            [
                [0.0, 0.1, 0.2],
                [1.0, 1.1, 1.2],
                [2.0, 2.1, 2.2],
                [3.0, 3.1, 3.2],
                [4.0, 4.1, 4.2],
            ]
        ),
        "verifier_last_hidden_states": torch.tensor(
            [[10.0], [11.0], [12.0], [13.0], [14.0]]
        ),
        "loss_mask": torch.tensor([0, 0, 1, 1, 1], dtype=torch.long),
        "lengths": torch.tensor([5], dtype=torch.long),
        "position_ids": torch.tensor([0, 1, 2, 3, 4], dtype=torch.long),
    }

    expected_output = {
        "input_ids": torch.tensor([1, 2, 3, 4], dtype=torch.long),
        "hidden_states": torch.tensor(
            [[0.0, 0.1, 0.2], [1.0, 1.1, 1.2], [2.0, 2.1, 2.2], [3.0, 3.1, 3.2]]
        ),
        "verifier_last_hidden_states": torch.tensor([[11.0], [12.0], [13.0], [14.0]]),
        "loss_mask": torch.tensor([0, 1, 1, 1], dtype=torch.long),
        "lengths": torch.tensor([4], dtype=torch.long),
        "position_ids": torch.tensor([1, 2, 3, 4], dtype=torch.long),
    }

    shifted = shift_batch(batch)

    for key, value in shifted.items():
        assert torch.allclose(value, expected_output[key])


def test_pad_samples_basic():
    """Test padding and document-ID construction."""
    max_len = 10

    batch = [
        {
            "input_ids": torch.tensor([0, 1], dtype=torch.long),
            "hidden_states": torch.tensor([[0.0, 0.1, 0.2], [1.0, 1.1, 1.2]]),
            "verifier_last_hidden_states": torch.tensor([[2.0], [3.0]]),
            "loss_mask": torch.tensor([0, 1], dtype=torch.long),
            "lengths": torch.tensor([2], dtype=torch.long),
            "position_ids": torch.tensor([0, 1], dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([2, 3, 4, 5, 6, 7], dtype=torch.long),
            "hidden_states": torch.tensor(
                [
                    [4.0, 4.1, 4.2],
                    [5.0, 5.1, 5.2],
                    [6.0, 6.1, 6.2],
                    [7.0, 7.1, 7.2],
                    [8.0, 8.1, 8.2],
                    [9.0, 9.1, 9.2],
                ]
            ),
            "verifier_last_hidden_states": torch.tensor(
                [[10.0], [11.0], [12.0], [13.0], [14.0], [15.0]]
            ),
            "loss_mask": torch.tensor([0, 0, 1, 0, 1, 1], dtype=torch.long),
            "lengths": torch.tensor([6], dtype=torch.long),
            "position_ids": torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long),
        },
    ]

    expected_output = {
        "input_ids": torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, -1, -1]], dtype=torch.long),
        "hidden_states": torch.tensor(
            [
                [
                    [0.0, 0.1, 0.2],
                    [1.0, 1.1, 1.2],
                    [4.0, 4.1, 4.2],
                    [5.0, 5.1, 5.2],
                    [6.0, 6.1, 6.2],
                    [7.0, 7.1, 7.2],
                    [8.0, 8.1, 8.2],
                    [9.0, 9.1, 9.2],
                    [-1, -1, -1],
                    [-1, -1, -1],
                ]
            ]
        ),
        "verifier_last_hidden_states": torch.tensor(
            [[[2.0], [3.0], [10.0], [11.0], [12.0], [13.0], [14.0], [15.0], [-1], [-1]]]
        ),
        "loss_mask": torch.tensor([[0, 1, 0, 0, 1, 0, 1, 1, -1, -1]], dtype=torch.long),
        "document_ids": torch.tensor(
            [[0, 0, 1, 1, 1, 1, 1, 1, -1, -1]], dtype=torch.long
        ),
        "position_ids": torch.tensor(
            [[0, 1, 0, 1, 2, 3, 4, 5, -1, -1]], dtype=torch.long
        ),
    }

    collated = _pad_samples(batch, max_len, torch.float32)
    _add_document_ids(collated, max_len)

    for key, value in collated.items():
        if isinstance(value, torch.Tensor):
            assert isinstance(expected_output[key], torch.Tensor)
            assert value.shape == expected_output[key].shape  # type: ignore[attr-defined]

            is_masking = expected_output[key] == -1
            assert torch.all(
                torch.isclose(value[~is_masking], expected_output[key][~is_masking])  # type: ignore[index]
            )

        else:
            assert value == expected_output[key]


def test_pad_samples_casts_hidden_states_dtype():
    """Test that hidden-states keys are cast to the target dtype during padding."""
    batch = [
        {
            "input_ids": torch.tensor([0], dtype=torch.long),
            "hidden_states": torch.ones(1, 3, dtype=torch.float32),
            "verifier_last_hidden_states": torch.ones(1, 1, dtype=torch.float32),
            "loss_mask": torch.ones(1, dtype=torch.long),
            "lengths": torch.tensor([1], dtype=torch.long),
            "position_ids": torch.tensor([0], dtype=torch.long),
        }
    ]

    collated = _pad_samples(batch, 4, torch.bfloat16)

    assert collated["hidden_states"].dtype == torch.bfloat16
    assert collated["verifier_last_hidden_states"].dtype == torch.bfloat16
    assert collated["input_ids"].dtype == torch.long


def test_pad_samples_length_truncation():
    """Test that lengths are truncated when they exceed max_len."""
    max_len = 11
    hidden_size = 8
    num_target_layers = 3

    batch = [
        {
            "input_ids": torch.arange(5, dtype=torch.long),
            "hidden_states": torch.randn(5, num_target_layers * hidden_size),
            "verifier_last_hidden_states": torch.randn(5, hidden_size),
            "loss_mask": torch.ones(5, dtype=torch.long),
            "lengths": torch.tensor([5], dtype=torch.long),
            "position_ids": torch.arange(5, dtype=torch.long),
        },
        {
            "input_ids": torch.arange(7, dtype=torch.long),
            "hidden_states": torch.randn(7, num_target_layers * hidden_size),
            "verifier_last_hidden_states": torch.randn(7, hidden_size),
            "loss_mask": torch.ones(7, dtype=torch.long),
            "lengths": torch.tensor([7], dtype=torch.long),
            "position_ids": torch.arange(7, dtype=torch.long),
        },
    ]

    collated = _pad_samples(batch, max_len, torch.float32)
    _add_document_ids(collated, max_len)

    # document_ids: doc 0 has length 5, doc 1 truncated to length 6, rest is padding
    expected_document_ids = torch.tensor(
        [[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long
    )
    assert torch.equal(collated["document_ids"], expected_document_ids)
    assert "lengths" not in collated

    for key in [
        "input_ids",
        "hidden_states",
        "verifier_last_hidden_states",
        "loss_mask",
        "position_ids",
    ]:
        assert collated[key].shape[0] == 1
        assert collated[key].shape[1] == max_len


def test_arrow_dataset_default_train_ratio_does_not_crash(tmp_path: Path):
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3]],
            "loss_mask": [[1, 1, 1]],
            "seq_len": [3],
        }
    )
    ds.save_to_disk(str(tmp_path / "data"))
    (tmp_path / "data" / "hidden_states").mkdir()

    arrow_ds = ArrowDataset(
        datapath=str(tmp_path / "data"),
    )

    # Should not raise AttributeError
    assert arrow_ds._map_to_storage_index(0) == 0
    assert arrow_ds._map_to_storage_index(5) == 5


class _SequenceTransfer:
    """Minimal transfer fake which returns or raises queued generated results."""

    def __init__(self, generated_results):
        self.generated_results = list(generated_results)
        self.deleted: list[str] = []

    def setup(self):
        return None

    def get_cached(self, _file_idx):
        return None

    def get_generated(self, _hs_transfer_params):
        result = self.generated_results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def delete(self, handle):
        self.deleted.append(handle)


class _QueuedAsyncOpenAI:
    """Fake AsyncOpenAI client which returns queued handles in request order."""

    def __init__(self, handles):
        self.handles = iter(handles)
        self.requests: list[list[int]] = []
        self.active_requests = 0
        self.max_active_requests = 0
        self.completions = self

    async def create(self, *, prompt, **_kwargs):
        self.requests.append(prompt)
        self.active_requests += 1
        self.max_active_requests = max(self.max_active_requests, self.active_requests)
        await asyncio.sleep(0)
        self.active_requests -= 1
        handle = next(self.handles)
        return SimpleNamespace(
            prompt_token_ids=prompt,
            kv_transfer_params={"handle": handle},
        )

    async def close(self):
        return None


def _make_generation_dataset(
    tmp_path: Path,
    transfer: _SequenceTransfer,
    num_records: int = 1,
    **kwargs,
) -> SpeculatorsDataset:
    handles = kwargs.pop("handles", ())
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3]] * num_records,
            "loss_mask": [[1, 1, 1]] * num_records,
            "seq_len": [3] * num_records,
        }
    )
    ds.save_to_disk(str(tmp_path / "data"))
    records = ArrowDataset(
        datapath=str(tmp_path / "data"),
    )
    records.data.set_format(type="torch")
    source = source_module.VllmHiddenStatesSource(
        transfer=transfer,  # type: ignore[arg-type]
        model="model",
        generation_validation_retries=kwargs.pop("generation_validation_retries", 2),
        max_consecutive_generation_failures=kwargs.pop(
            "max_consecutive_generation_failures", 20
        ),
    )
    dataset = SpeculatorsDataset(
        records=records,
        max_len=8,
        hidden_states=source,
        hidden_size=4,
        num_target_layers=kwargs.pop("num_target_layers", 1),
    )
    source.client = _QueuedAsyncOpenAI(handles)  # type: ignore[assignment]
    return dataset


def test_arrow_dataset_builds_explicit_dataset_record(tmp_path):
    dataset = _make_generation_dataset(tmp_path, _SequenceTransfer([]))

    record = dataset.records[0]

    assert torch.equal(record.input_ids, torch.tensor([1, 2, 3]))
    assert torch.equal(record.loss_mask, torch.tensor([1, 1, 1]))
    assert record.seq_len == 3
    assert record.storage_index == 0
    assert record.messages is None


def test_arrow_dataset_getitems_preserves_order_and_storage_indices(tmp_path):
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2], [3, 4], [5, 6]],
            "loss_mask": [[1, 1], [1, 0], [0, 1]],
            "seq_len": [2, 2, 2],
        }
    )
    ds.save_to_disk(str(tmp_path / "data"))
    records = ArrowDataset(datapath=str(tmp_path / "data"))
    records.data.set_format(type="torch")

    loaded = records.__getitems__([2, 0])

    assert [record.storage_index for record in loaded] == [2, 0]
    assert [record.input_ids.tolist() for record in loaded] == [[5, 6], [1, 2]]


def _valid_generated_sample() -> dict[str, torch.Tensor]:
    return {
        "hidden_states": torch.ones(3, 2, 4, dtype=torch.bfloat16),
        "token_ids": torch.tensor([1, 2, 3], dtype=torch.long),
    }


def _generated_sample(num_layers: int, hidden_size: int = 4) -> dict[str, torch.Tensor]:
    """Build a payload whose layer values make truncation observable."""
    capture = torch.arange(1, num_layers + 1, dtype=torch.bfloat16)
    return {
        "hidden_states": capture.view(1, -1, 1).expand(3, num_layers, hidden_size),
        "token_ids": torch.tensor([1, 2, 3], dtype=torch.long),
    }


def test_vllm_source_workers_overlap_requests():
    source = source_module.VllmHiddenStatesSource(
        transfer=_SequenceTransfer(  # type: ignore[arg-type]
            [_valid_generated_sample()] * 2
        ),
        model="model",
        generation_validation_retries=0,
    )
    client = _QueuedAsyncOpenAI(["0", "1"])
    source.client = client  # type: ignore[assignment]
    records = [
        DatasetRecord(
            input_ids=torch.tensor([1, 2, 3]),
            loss_mask=torch.ones(3, dtype=torch.bool),
            seq_len=3,
            storage_index=index,
        )
        for index in range(2)
    ]

    source.get_batch(records)
    source.close()

    assert client.max_active_requests == 2


def test_speculators_dataset_getitems_builds_collated_batch(tmp_path):
    transfer = _SequenceTransfer([_valid_generated_sample()])
    dataset = _make_generation_dataset(tmp_path, transfer, handles=["handle"])

    batch = dataset.__getitems__([0])

    assert batch["input_ids"].shape == (1, 8)
    assert batch["hidden_states"].shape == (1, 8, 4)
    assert batch["document_ids"].shape == (1, 8)
    assert batch["error_records"] == 0


def test_offline_hidden_states_source_loads_cached_sample():
    cached = _valid_generated_sample()

    class CachedTransfer:
        def __init__(self):
            self.requested_indices = []

        def get_cached(self, file_index):
            self.requested_indices.append(file_index)
            return cached

    transfer = CachedTransfer()
    source = source_module.OfflineHiddenStatesSource(
        transfer=transfer,  # type: ignore[arg-type]
        on_missing="raise",
    )

    record = DatasetRecord(
        input_ids=torch.tensor([1, 2, 3]),
        loss_mask=torch.ones(3, dtype=torch.bool),
        seq_len=3,
        storage_index=17,
    )
    assert source.get_one(record) is cached
    assert transfer.requested_indices == [17]

    batch = source.get_batch([record, record])
    assert batch[0] is cached
    assert batch[1] is cached
    assert transfer.requested_indices == [17, 17, 17]


@pytest.mark.parametrize("on_missing", ["skip", "warn"])
def test_offline_hidden_states_source_handles_cache_miss(on_missing):
    class MissingTransfer:
        def get_cached(self, _storage_index):
            return None

    record = DatasetRecord(
        input_ids=torch.tensor([1, 2, 3]),
        loss_mask=torch.ones(3, dtype=torch.bool),
        seq_len=3,
        storage_index=17,
    )
    source = source_module.OfflineHiddenStatesSource(
        transfer=MissingTransfer(),  # type: ignore[arg-type]
        on_missing=on_missing,
    )

    if on_missing == "warn":
        with pytest.warns(UserWarning, match="sample 17"):
            result = source.get_one(record)
    else:
        result = source.get_one(record)

    assert isinstance(result, SampleUnavailable)


def test_offline_hidden_states_source_raises_on_cache_miss():
    class MissingTransfer:
        def get_cached(self, _storage_index):
            return None

    record = DatasetRecord(
        input_ids=torch.tensor([1, 2, 3]),
        loss_mask=torch.ones(3, dtype=torch.bool),
        seq_len=3,
        storage_index=17,
    )
    source = source_module.OfflineHiddenStatesSource(
        transfer=MissingTransfer(),  # type: ignore[arg-type]
        on_missing="raise",
    )

    with pytest.raises(RuntimeError, match="sample 17"):
        source.get_one(record)


def test_vllm_hidden_states_source_close_is_idempotent():
    class CloseableClient:
        def __init__(self):
            self.close_calls = 0

        async def close(self):
            self.close_calls += 1

    source = source_module.VllmHiddenStatesSource(
        transfer=object(),  # type: ignore[arg-type]
        model="model",
    )
    client = CloseableClient()
    source.client = client  # type: ignore[assignment]

    source.close()
    source.close()

    assert client.close_calls == 1
    assert source.client is None


def test_arrow_dataset_retries_nonfinite_read_then_recovers(tmp_path, caplog):
    corrupt = _valid_generated_sample()
    corrupt["hidden_states"][1, 0, 0] = float("nan")
    transfer = _SequenceTransfer([corrupt, _valid_generated_sample()])
    arrow_ds = _make_generation_dataset(
        tmp_path,
        transfer,
        generation_validation_retries=1,
        handles=["bad-handle", "good-handle"],
    )

    with caplog.at_level(logging.WARNING, logger="speculators"):
        item = arrow_ds[0]

    assert isinstance(item, dict)
    assert "non-finite" in caplog.text
    assert item["hidden_states"].shape == (3, 4)
    assert torch.isfinite(item["hidden_states"]).all()
    assert transfer.deleted == ["bad-handle", "good-handle"]
    assert isinstance(arrow_ds.hidden_states, source_module.VllmHiddenStatesSource)
    assert arrow_ds.hidden_states.generation_recovery.consecutive_failures == 0
    client = arrow_ds.hidden_states.client
    assert isinstance(client, _QueuedAsyncOpenAI)
    assert client.requests == [[1, 2, 3], [1, 2, 3]]


def test_arrow_dataset_payload_matching_target_layers_feeds_all_entries(
    tmp_path,
):
    num_target_layers = 3
    hidden_size = 4
    sample = _generated_sample(num_target_layers, hidden_size)
    transfer = _SequenceTransfer([sample])
    arrow_ds = _make_generation_dataset(
        tmp_path,
        transfer,
        num_target_layers=num_target_layers,
        handles=["handle-0"],
    )

    item = arrow_ds[0]

    assert isinstance(item, dict)
    assert item["hidden_states"].shape == (3, num_target_layers * hidden_size)
    assert torch.equal(item["hidden_states"], sample["hidden_states"].flatten(1))
    assert torch.equal(
        item["verifier_last_hidden_states"], sample["hidden_states"][:, -1]
    )


def test_arrow_dataset_payload_one_past_target_layers_drops_trailing(
    tmp_path,
):
    num_target_layers = 3
    hidden_size = 4
    sample = _generated_sample(num_target_layers + 1, hidden_size)
    transfer = _SequenceTransfer([sample])
    arrow_ds = _make_generation_dataset(
        tmp_path,
        transfer,
        num_target_layers=num_target_layers,
        handles=["handle-0"],
    )

    item = arrow_ds[0]

    assert isinstance(item, dict)
    assert item["hidden_states"].shape == (3, num_target_layers * hidden_size)
    assert torch.equal(
        item["hidden_states"], sample["hidden_states"][:, :-1].flatten(1)
    )
    assert torch.equal(
        item["verifier_last_hidden_states"], sample["hidden_states"][:, -1]
    )


def test_exhausted_generation_produces_locally_empty_zero_loss_batch(tmp_path, caplog):
    transfer = _SequenceTransfer(
        [ValueError("checksum mismatch"), ValueError("checksum mismatch")]
    )
    arrow_ds = _make_generation_dataset(
        tmp_path,
        transfer,
        generation_validation_retries=1,
        max_consecutive_generation_failures=10,
        handles=["bad-1", "bad-2"],
    )

    with caplog.at_level(logging.WARNING, logger="speculators"):
        collated = arrow_ds.__getitems__([0])

    assert "checksum mismatch" in caplog.text
    assert collated["error_records"] == 1
    metadata = collated[RECOVERY_METADATA_KEY]
    assert isinstance(metadata, RecoveryMetadata)
    assert metadata.locally_empty
    assert metadata.failure_count == 1
    assert not metadata.fatal
    assert not collated["loss_mask"].bool().any()
    assert torch.equal(collated["document_ids"], torch.full((1, 8), -1))
    assert collated["hidden_states"].shape == (1, 8, 4)
    assert collated["hidden_states"].dtype == torch.bfloat16


def test_consecutive_generation_failures_trip_circuit_breaker(tmp_path, caplog):
    transfer = _SequenceTransfer(
        [
            ValueError("bad read 1"),
            ValueError("bad read 2"),
            ValueError("bad read 3"),
            ValueError("bad read 4"),
        ]
    )
    arrow_ds = _make_generation_dataset(
        tmp_path,
        transfer,
        generation_validation_retries=1,
        max_consecutive_generation_failures=2,
        handles=["bad-1", "bad-2", "bad-3", "bad-4"],
    )

    with caplog.at_level(logging.WARNING, logger="speculators"):
        first_batch = arrow_ds.__getitems__([0])
        collated = arrow_ds.__getitems__([0])

    assert "consecutive failures=2/2" in caplog.text
    first_metadata = first_batch[RECOVERY_METADATA_KEY]
    assert isinstance(first_metadata, RecoveryMetadata)
    assert not first_metadata.fatal
    metadata = collated[RECOVERY_METADATA_KEY]
    assert isinstance(metadata, RecoveryMetadata)
    assert metadata.fatal
    assert "bad read 4" in metadata.error


def test_getitems_keeps_valid_samples_when_one_generation_fails(tmp_path):
    transfer = _SequenceTransfer(
        [ValueError("transient read"), _valid_generated_sample()]
    )
    dataset = _make_generation_dataset(
        tmp_path,
        transfer,
        num_records=2,
        generation_validation_retries=0,
        handles=["bad", "good"],
    )

    collated = dataset.__getitems__([0, 1])

    assert collated["error_records"] == 1
    metadata = collated[RECOVERY_METADATA_KEY]
    assert isinstance(metadata, RecoveryMetadata)
    assert not metadata.locally_empty
    assert metadata.failure_count == 1
    assert collated["loss_mask"].sum() == 3
    assert torch.equal(collated["input_ids"][0, :3], torch.tensor([1, 2, 3]))
    source = cast("source_module.VllmHiddenStatesSource", dataset.hidden_states)
    client = source.client
    assert isinstance(client, _QueuedAsyncOpenAI)
    assert client.requests == [[1, 2, 3], [1, 2, 3]]


class _StaticRecords:
    def __init__(self, records: list[DatasetRecord]):
        self._records = records
        self.approx_lengths = [r.seq_len for r in records]

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> DatasetRecord:
        return self._records[index]

    def __getitems__(self, indices: list[int]) -> list[DatasetRecord]:
        return [self._records[i] for i in indices]


class _StaticSource:
    def __init__(self, samples: list[dict[str, torch.Tensor]]):
        self._samples = samples

    def get_one(self, record: DatasetRecord) -> dict[str, torch.Tensor]:
        return self._samples[record.storage_index]

    def get_batch(self, records: list[DatasetRecord]) -> list[dict[str, torch.Tensor]]:
        return [self._samples[r.storage_index] for r in records]

    def close(self) -> None:
        pass


@pytest.mark.parametrize("num_payload_layers", [3, 4, 5])
@pytest.mark.parametrize(
    ("src_dtype", "dst_dtype"),
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
)
def test_getitems_zero_copy_collate_matches_per_sample_pad_path(
    num_payload_layers, src_dtype, dst_dtype
):
    torch.manual_seed(0)
    max_len = 10
    hidden_size = 4
    num_target_layers = 3

    records = [
        DatasetRecord(
            input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
            loss_mask=torch.tensor([0, 1, 1, 0], dtype=torch.bool),
            seq_len=4,
            storage_index=0,
        ),
        DatasetRecord(
            input_ids=torch.tensor([5, 6, 7], dtype=torch.long),
            loss_mask=torch.tensor([1, 1, 1], dtype=torch.bool),
            seq_len=3,
            storage_index=1,
        ),
        DatasetRecord(
            input_ids=torch.tensor([8, 9, 10, 11, 12], dtype=torch.long),
            loss_mask=torch.tensor([1, 0, 1, 0, 1], dtype=torch.bool),
            seq_len=5,
            storage_index=2,
        ),
    ]
    samples = [
        {
            "hidden_states": torch.randn(
                r.seq_len, num_payload_layers, hidden_size, dtype=src_dtype
            ),
            "token_ids": r.input_ids.clone(),
        }
        for r in records
    ]
    dataset = SpeculatorsDataset(
        max_len=max_len,
        records=cast("ArrowDataset", _StaticRecords(records)),
        hidden_states=cast("source_module.HiddenStatesSource", _StaticSource(samples)),
        hidden_size=hidden_size,
        hidden_states_dtype=dst_dtype,
        num_target_layers=num_target_layers,
    )

    batch = dataset.__getitems__([0, 1, 2])

    # Reference via _build_sample + _pad_samples + _add_document_ids
    ref_samples = [dataset._build_sample(i, records[i], samples[i]) for i in range(3)]
    ref_batch = _pad_samples(ref_samples, max_len, dst_dtype)  # type: ignore[arg-type]
    _add_document_ids(ref_batch, max_len)

    assert batch["hidden_states"].is_contiguous()
    assert batch["verifier_last_hidden_states"].is_contiguous()
    for key, ref_val in ref_batch.items():
        assert torch.equal(batch[key], ref_val), f"mismatch on {key}"


def test_getitems_zero_copy_collate_handles_exact_max_len_and_mismatch():
    max_len = 6
    hidden_size = 2
    num_target_layers = 2
    r0 = DatasetRecord(
        input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
        loss_mask=torch.ones(4, dtype=torch.bool),
        seq_len=4,
        storage_index=0,
    )
    r1 = DatasetRecord(
        input_ids=torch.tensor([5, 6, 7], dtype=torch.long),
        loss_mask=torch.ones(3, dtype=torch.bool),
        seq_len=3,
        storage_index=1,
    )
    # Truncated sample at boundary (4 + 2 = 6) plus a dropped sample beyond max_len.
    r2 = DatasetRecord(
        input_ids=torch.tensor([8, 9], dtype=torch.long),
        loss_mask=torch.ones(2, dtype=torch.bool),
        seq_len=2,
        storage_index=2,
    )
    s0 = {
        "hidden_states": torch.arange(4 * 3 * 2, dtype=torch.float32).view(4, 3, 2),
        "token_ids": r0.input_ids.clone(),
    }
    s1_bad = {
        "hidden_states": torch.zeros(3, 3, 2, dtype=torch.float32),
        "token_ids": torch.tensor([9, 9, 9], dtype=torch.long),
    }
    s2 = {
        "hidden_states": torch.arange(2 * 3 * 2, dtype=torch.float32).view(2, 3, 2)
        + 50,
        "token_ids": r2.input_ids.clone(),
    }
    dataset = SpeculatorsDataset(
        max_len=max_len,
        records=cast("ArrowDataset", _StaticRecords([r0, r1, r2])),
        hidden_states=cast(
            "source_module.HiddenStatesSource",
            _StaticSource([s0, s1_bad, s2]),
        ),
        hidden_size=hidden_size,
        hidden_states_dtype=torch.float32,
        num_target_layers=num_target_layers,
    )

    with pytest.warns(UserWarning, match="index 1"):
        batch = dataset.__getitems__([0, 1, 2])

    assert batch["error_records"] == 1
    assert torch.equal(
        batch["document_ids"], torch.tensor([[0, 0, 0, 0, 1, 1]], dtype=torch.long)
    )
    assert torch.equal(batch["input_ids"], torch.tensor([[1, 2, 3, 4, 8, 9]]))
    assert torch.equal(
        batch["position_ids"], torch.tensor([[0, 1, 2, 3, 0, 1]], dtype=torch.long)
    )
    assert torch.equal(
        batch["hidden_states"][0, :4], s0["hidden_states"][:, :-1].flatten(1)
    )
    assert torch.equal(
        batch["hidden_states"][0, 4:6], s2["hidden_states"][:, :-1].flatten(1)
    )
    assert torch.equal(
        batch["verifier_last_hidden_states"][0, :4], s0["hidden_states"][:, -1]
    )
    assert torch.equal(
        batch["verifier_last_hidden_states"][0, 4:6], s2["hidden_states"][:, -1]
    )


def test_getitems_with_custom_preprocess_preserves_shift_semantics():
    max_len = 6
    hidden_size = 4
    num_target_layers = 2
    records = [
        DatasetRecord(
            input_ids=torch.tensor([10, 11, 12, 13], dtype=torch.long),
            loss_mask=torch.tensor([0, 1, 1, 1], dtype=torch.bool),
            seq_len=4,
            storage_index=0,
        ),
        DatasetRecord(
            input_ids=torch.tensor([20, 21, 22], dtype=torch.long),
            loss_mask=torch.tensor([0, 1, 1], dtype=torch.bool),
            seq_len=3,
            storage_index=1,
        ),
    ]
    samples = [
        {
            "hidden_states": torch.arange(r.seq_len * 3 * 4, dtype=torch.float32).view(
                r.seq_len, 3, 4
            ),
            "token_ids": r.input_ids.clone(),
        }
        for r in records
    ]
    dataset = SpeculatorsDataset(
        max_len=max_len,
        records=cast("ArrowDataset", _StaticRecords(records)),
        hidden_states=cast("source_module.HiddenStatesSource", _StaticSource(samples)),
        hidden_size=hidden_size,
        hidden_states_dtype=torch.bfloat16,
        num_target_layers=num_target_layers,
        preprocess=shift_batch,
    )

    batch = dataset.__getitems__([0, 1])

    # shift_batch drops position 0 of each sample -> lengths 3 and 2, 1 padding row.
    assert batch["hidden_states"].dtype == torch.bfloat16
    assert batch["hidden_states"].shape == (1, max_len, num_target_layers * hidden_size)
    assert torch.equal(
        batch["document_ids"], torch.tensor([[0, 0, 0, 1, 1, -1]], dtype=torch.long)
    )
    assert torch.equal(batch["input_ids"], torch.tensor([[11, 12, 13, 21, 22, 0]]))
    assert torch.equal(batch["position_ids"], torch.tensor([[1, 2, 3, 1, 2, 0]]))
    assert torch.count_nonzero(batch["hidden_states"][0, 5]) == 0
    assert torch.count_nonzero(batch["verifier_last_hidden_states"][0, 5]) == 0

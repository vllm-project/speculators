from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

import functools
import os

import torch
from torch.utils.data import DataLoader

from hs_connectors import FileTransfer, HiddenStatesTransfer
from speculators.data_generation.vllm_client import validate_vllm_model
from speculators.train.data import (
    ArrowDataset,
    SpeculatorsDataset,
)
from speculators.train.distributed import get_dp_rank, get_dp_size
from speculators.train.distributed_batch_sampler import (
    MultipackDistributedBatchSamplerV2,
)
from speculators.train.hidden_states_source import (
    HiddenStatesSource,
    OfflineHiddenStatesSource,
    VllmHiddenStatesSource,
)
from speculators.train.slot_loader import SlotDataLoader, SlotPool

logger = logging.getLogger(__name__)

BatchType = dict[str, Any]
# Validation runs once per epoch, a few slots keep its loader busy.
MAX_VAL_LOADER_SLOTS = 4
# Packing a batch is one large copy per tensor: a few threads per worker make it
# several times faster, and only the workers holding a slot pack at the same time.
SLOT_PACK_THREADS = 4


def _limit_worker_threads() -> None:
    """Limit per-worker thread pools to avoid thread exhaustion.

    With ``multiprocessing_context='spawn'``, each worker is a full process
    that re-imports numpy (OpenBLAS) and torch, each creating thread pools
    sized to the core count.  DataLoader workers only do I/O and tensor
    slicing — they don't benefit from intra-op parallelism.

    The env vars must be set before numpy/torch are imported to take effect
    on OpenBLAS/OMP.  Call this at the top of the training entry point,
    before DataLoader construction.
    """
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


def _worker_init_fn(
    worker_id: int,  # noqa: ARG001
    pin_device: bool = True,
    num_threads: int = 1,
) -> None:
    """Initialize a DataLoader worker.

    ``pin_device`` binds the worker to its rank's accelerator so backends that
    use the device in workers (e.g. Mooncake) don't all land on device 0.
    Selecting a non-zero device creates a context (~0.5 GiB) in the worker, so
    backends that only load to CPU skip it.
    """
    torch.set_num_threads(num_threads)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if pin_device and torch.accelerator.is_available():
        torch.accelerator.set_device_index(local_rank)


def identity_fn(x):
    return x


def _setup_dataloader(
    dataset: SpeculatorsDataset,
    total_seq_len: int,
    num_workers: int = 12,
    prefetch_factor: int | None = 4,
    max_batches: int | None = None,
    seed: int = 0,
    pin_device: bool = True,
) -> DataLoader:
    """Build the loader. If the dataset has a slot pool, batches arrive in its
    pinned shared-memory slots, see :mod:`speculators.train.slot_loader`."""
    batch_sampler = MultipackDistributedBatchSamplerV2(
        batch_max_length=total_seq_len,
        lengths=dataset.approx_lengths,
        num_replicas=get_dp_size(),
        rank=get_dp_rank(),
        seed=seed,
        max_batches=max_batches,
    )
    use_workers = num_workers > 0
    slot_pool = dataset.slot_pool
    num_threads = SLOT_PACK_THREADS if slot_pool else 1
    loader_kwargs: dict[str, Any] = {
        "batch_sampler": batch_sampler,
        "num_workers": num_workers,
        "prefetch_factor": prefetch_factor if use_workers else None,
        "collate_fn": identity_fn,
        "persistent_workers": use_workers,
        "multiprocessing_context": "spawn" if use_workers else None,
        "worker_init_fn": (
            functools.partial(
                _worker_init_fn, pin_device=pin_device, num_threads=num_threads
            )
            if use_workers
            else None
        ),
    }
    if slot_pool:
        return SlotDataLoader(dataset, **loader_kwargs)
    return DataLoader(dataset, pin_memory=True, **loader_kwargs)


def new_slot_pool(
    num_slots: int,
    num_workers: int,
    max_len: int,
    hidden_size: int,
    num_target_layers: int,
    dtype: torch.dtype,
) -> SlotPool | None:
    """Slots for the per-batch hidden-state tensors built by ``_build_sample``.
    Workers pack into them, so there are none without workers."""
    if num_slots == 0 or num_workers == 0:
        return None
    shapes: dict[str, tuple[int, ...]] = {
        "hidden_states": (max_len, num_target_layers * hidden_size),
        "verifier_last_hidden_states": (max_len, hidden_size),
    }
    return SlotPool(num_slots, shapes, dtype)


def create_train_val_loaders(
    *,
    data_path: str,
    total_seq_len: int,
    hidden_states_dtype: torch.dtype,
    transfer: HiddenStatesTransfer | None = None,
    vllm_endpoint: str,
    on_missing: Literal["generate", "skip", "warn", "raise"],
    verifier_name_or_path: str,
    request_timeout: float | None,
    max_retries: int,
    generation_validation_retries: int,
    max_consecutive_generation_failures: int,
    hidden_size: int,
    num_target_layers: int,
    num_workers: int,
    prefetch_factor: int,
    preprocess: Callable[[BatchType], BatchType] | None,
    train_data_ratio: float = 0.9,
    max_train_batches: int | None = None,
    seed: int = 0,
    max_transfer_workers: int = 1,
    loader_slots: int = 4,
) -> tuple[DataLoader, DataLoader]:
    """Create training and validation DataLoaders.

    Non-data SP ranks get lightweight loaders with no workers (they receive
    batches via scatter).  Reads DP/SP topology from
    :mod:`speculators.train.distributed`.

    ``seed`` sets the training packing order and must be the same on every
    rank. Validation keeps a fixed order, so runs with different seeds are
    validated on the same packed batches.
    """
    _limit_worker_threads()

    if not (0.0 < train_data_ratio < 1.0):
        raise ValueError(f"train_data_ratio must be in (0, 1), got {train_data_ratio}")

    train_records = ArrowDataset(
        datapath=data_path,
        train_ratio=train_data_ratio,
        split="train",
    )
    val_records = ArrowDataset(
        datapath=data_path,
        train_ratio=train_data_ratio,
        split="val",
    )

    # ``on_missing=generate`` is retained as the backwards-compatible switch
    # for the vLLM source. The other values select offline loading and define
    # what happens when a cached sample is absent.
    source_transfer = transfer or FileTransfer(train_records.datapath / "hidden_states")
    hidden_states_source: HiddenStatesSource
    if on_missing == "generate":
        validate_vllm_model(vllm_endpoint, verifier_name_or_path)
        hidden_states_source = VllmHiddenStatesSource(
            transfer=source_transfer,
            vllm_endpoint=vllm_endpoint,
            model=verifier_name_or_path,
            request_timeout=request_timeout,
            max_retries=max_retries,
            generation_validation_retries=generation_validation_retries,
            max_consecutive_generation_failures=max_consecutive_generation_failures,
            max_transfer_workers=max_transfer_workers,
        )
    else:
        hidden_states_source = OfflineHiddenStatesSource(
            transfer=source_transfer,
            on_missing=on_missing,
        )

    # One pool per loader: the train batches packed ahead of validation keep their
    # slots until the next epoch, and could otherwise leave validation none.
    make_slot_pool = functools.partial(
        new_slot_pool,
        num_slots=loader_slots,
        num_workers=num_workers,
        max_len=total_seq_len,
        hidden_size=hidden_size,
        num_target_layers=num_target_layers,
        dtype=hidden_states_dtype,
    )
    train_dataset = SpeculatorsDataset(
        records=train_records,
        max_len=total_seq_len,
        hidden_states=hidden_states_source,
        hidden_size=hidden_size,
        hidden_states_dtype=hidden_states_dtype,
        num_target_layers=num_target_layers,
        preprocess=preprocess,
        slot_pool=make_slot_pool(),
    )
    val_dataset = SpeculatorsDataset(
        records=val_records,
        max_len=total_seq_len,
        hidden_states=hidden_states_source,
        hidden_size=hidden_size,
        hidden_states_dtype=hidden_states_dtype,
        num_target_layers=num_target_layers,
        preprocess=preprocess,
        slot_pool=make_slot_pool(num_slots=min(loader_slots, MAX_VAL_LOADER_SLOTS)),
    )

    # FileTransfer workers load hidden states to CPU only.
    pin_device = not isinstance(source_transfer, FileTransfer)
    train_loader = _setup_dataloader(
        train_dataset,
        total_seq_len,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        max_batches=max_train_batches,
        seed=seed,
        pin_device=pin_device,
    )
    val_loader = _setup_dataloader(
        val_dataset,
        total_seq_len,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_device=pin_device,
    )

    return train_loader, val_loader

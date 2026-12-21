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
from speculators.train.streaming_dataloader import StreamingDataLoader

# Use file_system sharing to avoid /dev/shm exhaustion (64GB limit in
# Docker). Must be set at module import time so both the main process
# and spawned DataLoader workers pick it up.
torch.multiprocessing.set_sharing_strategy("file_system")

logger = logging.getLogger(__name__)

BatchType = dict[str, Any]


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


def _configure_sharing_strategy() -> None:
    """Use file_system sharing to avoid /dev/shm exhaustion."""
    torch.multiprocessing.set_sharing_strategy("file_system")


def _worker_init_fn(worker_id: int, pin_device: bool = True) -> None:  # noqa: ARG001
    """Initialize a DataLoader worker.

    ``pin_device`` binds the worker to its rank's accelerator so backends that
    use the device in workers (e.g. Mooncake) don't all land on device 0.
    Selecting a non-zero device creates a context (~0.5 GiB) in the worker, so
    backends that only load to CPU skip it.
    """
    torch.set_num_threads(1)
    # Must be set inside each spawned worker process: spawn does not
    # inherit the parent's sharing strategy, and the default
    # file_descriptor strategy exhausts /dev/shm (64GB in Docker).
    torch.multiprocessing.set_sharing_strategy("file_system")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if pin_device and torch.accelerator.is_available():
        torch.accelerator.set_device_index(local_rank)


def identity_fn(x):
    return x


class ThreadedPrefetchLoader:
    """TRAIN_PREFETCH=1: overlap next-batch host fetch with current compute.

    The single-worker dataloader path (vLLM generation wait + mooncake get +
    IPC decode) is pure host work with no NPU ops, so it can run on a
    background thread while the main thread performs H2D / fwd / bwd / opt of
    the current batch. This hides the generation+fetch latency (~40-90s/step
    at 128k) behind the compute phase instead of serializing it (2026-11-18
    PHASE timing analysis: gen+fetch ~90s vs fwd+bwd ~81s, fully serial).

    Queue depth is 1: at most one extra batch resides in host RAM
    (+~7.5G/rank for a 128k single-sample pack, +2x with PACK_SEQ_LENGTH
    doubling). No extra process is spawned (unlike num_workers>0, which
    re-imports torch/CANN per worker and re-runs mooncake setup -- measured
    ~25-30G/worker, unaffordable at 12 ranks on a 1005G host).

    Errors raised inside the pump thread are re-raised in the main thread on
    the next ``next()``.
    """

    def __init__(self, loader: DataLoader):
        import queue
        import threading

        self._loader = loader
        # TRAIN_PREFETCH_DEPTH: batches buffered ahead (default 1). Depth 2
        # rides out generation tail spikes at +~7.5G/rank host RAM each.
        self._queue: "queue.Queue" = queue.Queue(
            maxsize=int(os.environ.get("TRAIN_PREFETCH_DEPTH", "1"))
        )
        self._thread: threading.Thread | None = None
        self._exc: BaseException | None = None

    def _pump(self) -> None:
        try:
            for item in self._loader:
                self._queue.put(item)
        except BaseException as exc:  # noqa: BLE001 - re-raised in main thread
            self._exc = exc
        finally:
            self._queue.put(None)  # sentinel: iteration finished

    def __len__(self) -> int:
        return len(self._loader)

    def __iter__(self):
        import threading

        self._exc = None
        self._thread = threading.Thread(
            target=self._pump, name="batch-prefetch", daemon=True
        )
        self._thread.start()
        while True:
            item = self._queue.get()
            if item is None:
                if self._exc is not None:
                    raise self._exc
                return
            yield item


def _setup_dataloader(
    dataset: SpeculatorsDataset,
    total_seq_len: int,
    num_workers: int = 12,
    prefetch_factor: int | None = 4,
    max_batches: int | None = None,
    seed: int = 0,
    pin_device: bool = True,
) -> DataLoader:
    _cp = max(int(os.environ.get("CP_SIZE", "1") or "1"), 1)
    batch_sampler = MultipackDistributedBatchSamplerV2(
        batch_max_length=total_seq_len,
        lengths=dataset.approx_lengths,
        num_replicas=max(get_dp_size() // _cp, 1),
        rank=get_dp_rank() // _cp,
        seed=seed,
        max_batches=max_batches,
    )
    use_workers = num_workers > 0
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if use_workers else None,
        # TRAIN_PIN_MEMORY=0 disables pinning (each rank would otherwise pin a
        # full sample via aclrtMallocHostWithCfg, which is NUMA-local and
        # exhausts host RAM when the fabric pool already reserves hundreds of
        # GB — 3node 128k smoke #4 rank7 host OOM, 2026-11-17).
        pin_memory=os.environ.get("TRAIN_PIN_MEMORY", "1") == "1",
        collate_fn=identity_fn,
        persistent_workers=use_workers,
        multiprocessing_context="spawn" if use_workers else None,
        worker_init_fn=(
            functools.partial(_worker_init_fn, pin_device=pin_device)
            if use_workers
            else None
        ),
    )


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
    dataloader: Literal["torch", "streaming"] = "torch",
    max_queued_batches: int = 4,
) -> tuple[DataLoader | StreamingDataLoader, DataLoader]:
    """Create training and validation DataLoaders.

    Non-data SP ranks get lightweight loaders with no workers (they receive
    batches via scatter).  Reads DP/SP topology from
    :mod:`speculators.train.distributed`.

    ``seed`` sets the training packing order and must be the same on every
    rank. Validation keeps a fixed order, so runs with different seeds are
    validated on the same packed batches.
    """
    _limit_worker_threads()
    _configure_sharing_strategy()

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

    # ``on_missing=generate`` is the backwards-compatible switch for the
    # vLLM source; streaming always needs the vLLM source (every sample is
    # generated at runtime), so it selects it regardless of the failure
    # policy ``on_missing`` then describes. The other values select offline
    # loading and define what happens when a cached sample is absent.
    source_transfer = transfer or FileTransfer(train_records.datapath / "hidden_states")
    hidden_states_source: HiddenStatesSource
    if on_missing == "generate" or dataloader == "streaming":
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

    train_dataset = SpeculatorsDataset(
        records=train_records,
        max_len=total_seq_len,
        hidden_states=hidden_states_source,
        hidden_size=hidden_size,
        hidden_states_dtype=hidden_states_dtype,
        num_target_layers=num_target_layers,
        preprocess=preprocess,
    )
    val_dataset = SpeculatorsDataset(
        records=val_records,
        max_len=total_seq_len,
        hidden_states=hidden_states_source,
        hidden_size=hidden_size,
        hidden_states_dtype=hidden_states_dtype,
        num_target_layers=num_target_layers,
        preprocess=preprocess,
    )

    # FileTransfer workers load hidden states to CPU only.
    pin_device = not isinstance(source_transfer, FileTransfer)
    train_loader: DataLoader | StreamingDataLoader
    if dataloader == "streaming":
        if not isinstance(hidden_states_source, VllmHiddenStatesSource):
            raise ValueError(
                "--dataloader streaming requires the vLLM generation source "
                "(the online workflow)"
            )
        # For the streaming loader every sample is generated at runtime, so
        # on_missing selects the failure policy (generate = regenerate with
        # the baseline retry budget and circuit breaker, skip/warn = degrade,
        # raise = abort) instead of the torch path's data-acquisition mode.
        train_loader = StreamingDataLoader(
            train_dataset,
            hidden_states_source,
            batch_max_length=total_seq_len,
            rank=get_dp_rank() // max(int(os.environ.get("CP_SIZE", "1") or "1"), 1),
            world_size=max(
                get_dp_size() // max(int(os.environ.get("CP_SIZE", "1") or "1"), 1), 1
            ),
            max_queued_batches=max_queued_batches,
            fetch_workers=max(max_transfer_workers, 1),
            # The CLI prefetch factor feeds both streaming prefetch
            # surfaces: outstanding send batches (co-batch gate) and the
            # assembled-batch yield queue.
            in_flight_batches=prefetch_factor,
            yield_queue_depth=prefetch_factor,
            on_missing=on_missing,
            seed=seed,
            max_batches=max_train_batches,
        )
    else:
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

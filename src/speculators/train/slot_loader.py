"""DataLoader that packs hidden states straight into pinned shared-memory slots.

With the stock ``DataLoader(pin_memory=True)``, every packed batch is copied three
times on the CPU after packing: the worker allocates and zero-fills a fresh buffer,
torch moves that buffer into a new shared-memory segment to send it to the main
process, and one pin-memory thread in the main process copies it into page-locked
memory. For DFlash-style batches (~3 GiB of hidden states per step) that thread
caps the loader at about one batch per second, independent of the worker count.

Here the main process allocates a few shared-memory slots once and page-locks them
(``cudaHostRegister``). Workers pack the hidden-state tensors directly into a free
slot and send back only its index, and a slot returns to the pool once its copy to
the device has finished.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import threading
import weakref
from typing import TYPE_CHECKING, Any

import torch
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import _MultiProcessingDataLoaderIter

if TYPE_CHECKING:
    from collections.abc import Iterator

    from speculators.train.data import BatchType, SpeculatorsDataset

logger = logging.getLogger(__name__)

SLOT_KEY = "slot_index"
# How often a worker waiting for a slot checks whether the pool was closed.
ACQUIRE_POLL_S = 0.2


class SlotPoolClosedError(Exception):
    """The loader stops its workers, so no slot will become free."""


class SlotPool:
    """Shared-memory buffers for the per-batch hidden-state tensors.

    Created in the main process before the DataLoader workers start. Workers receive
    it with the dataset, take a free slot with :meth:`acquire`, and write into
    :meth:`buffers`. The main process returns slots with :meth:`release`.
    """

    def __init__(
        self, num_slots: int, shapes: dict[str, tuple[int, ...]], dtype: torch.dtype
    ):
        self.buffers_by_slot = [
            {key: _pinned_shared(shape, dtype) for key, shape in shapes.items()}
            for _ in range(num_slots)
        ]
        # Unpin before the memory is freed. Otherwise the driver keeps the range
        # pinned, and later memory at the same addresses fails to copy.
        tensors = [t for buffers in self.buffers_by_slot for t in buffers.values()]
        pinned = [t.data_ptr() for t in tensors if t.is_pinned()]
        weakref.finalize(self, _unpin, pinned).atexit = False
        ctx = mp.get_context("spawn")
        self.free: mp.Queue = ctx.Queue()
        for slot in range(num_slots):
            self.free.put(slot)
        # Set while the loader stops its workers, so none keeps waiting for a slot.
        self.closed = ctx.Event()

    def acquire(self) -> int:
        while True:
            try:
                return self.free.get(timeout=ACQUIRE_POLL_S)
            except queue.Empty:
                if self.closed.is_set():
                    raise SlotPoolClosedError from None

    def release(self, slot: int) -> None:
        self.free.put(slot)

    def buffers(self, slot: int) -> dict[str, torch.Tensor]:
        return self.buffers_by_slot[slot]


class SlotDataLoader(DataLoader):
    """DataLoader for a dataset that packs into a SlotPool, same batch layout.

    Batches are yielded in completion order (``in_order=False``), so a worker
    waiting for a free slot never blocks batches that other workers finished.
    The batch order is therefore not deterministic, and a mid-epoch resume does not
    skip exactly the batches trained before (runs started with ``--loader-slots 0``
    do).

    A batch's hidden states live in its slot, which is reused once the consumer
    asks for the next batch: copy them to the device before that, and don't read
    the CPU tensors afterwards.
    """

    def __init__(self, dataset: SpeculatorsDataset, **loader_kwargs):
        super().__init__(dataset, pin_memory=False, in_order=False, **loader_kwargs)
        if dataset.slot_pool is None:
            raise ValueError("SlotDataLoader needs a dataset with a slot_pool")
        self.pool = dataset.slot_pool
        self._copied: queue.Queue = queue.Queue()
        # The thread must not reference the loader, so a dropped loader is freed.
        args = (self._copied, self.pool)
        threading.Thread(target=_release_copied, args=args, daemon=True).start()
        weakref.finalize(self, self._copied.put, None)

    def __iter__(self) -> Iterator[BatchType]:  # type: ignore[override]
        self._release_in_flight()
        for batch in super().__iter__():
            item = batch.pop(SLOT_KEY, None)
            if item is None:  # e.g. an empty placeholder batch, nothing to release
                yield batch
                continue
            slot, written = item
            buffers = self.pool.buffers(slot)
            try:
                yield {**batch, **{k: buffers[k].unsqueeze(0) for k in written}}
            finally:
                # The consumer asks for the next batch (or drops the iterator) only
                # after queueing this batch's copy to the device, so an event
                # recorded now completes once the slot is no longer read.
                self._copied.put((_record_event(), slot))

    def _get_iterator(self) -> Any:
        if self.num_workers == 0:
            return super()._get_iterator()
        self.pool.closed.clear()
        return _SlotLoaderIter(self)

    def _release_in_flight(self) -> None:
        """Release the slots of the batches the previous epoch left in flight.

        A consumer that stops early (e.g. ``islice``) leaves batches in flight, and
        persistent workers drop those when the next epoch starts, so their slots
        would never return to the pool. Only these batches are read, no new ones
        are requested.
        """
        it: Any = self._iterator  # torch's _MultiProcessingDataLoaderIter
        if it is None:
            return
        while it._tasks_outstanding > 0:  # noqa: SLF001
            _, batch = it._get_data()  # noqa: SLF001
            it._tasks_outstanding -= 1  # noqa: SLF001
            if isinstance(batch, dict) and SLOT_KEY in batch:
                self.pool.release(batch[SLOT_KEY][0])


class _SlotLoaderIter(_MultiProcessingDataLoaderIter):
    """Closes the pool before stopping the workers. Otherwise a worker waiting for
    a slot ignores the stop, and torch waits 5 s for each one before killing it."""

    def __init__(self, loader: SlotDataLoader):
        self._slot_pool = loader.pool
        super().__init__(loader)

    def _shutdown_workers(self) -> None:
        if not self._shutdown:
            self._slot_pool.closed.set()
        super()._shutdown_workers()


def _release_copied(copied: queue.Queue, pool: SlotPool) -> None:
    """Return each slot to the pool once its copy to the device has finished."""
    while (item := copied.get()) is not None:
        event, slot = item
        if event is not None:
            event.synchronize()
        pool.release(slot)


def _record_event() -> torch.cuda.Event | None:
    if not torch.cuda.is_available():
        return None
    event = torch.cuda.Event()
    event.record()
    return event


def _pinned_shared(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Shared-memory tensor, page-locked in this process when CUDA is available."""
    tensor = torch.empty(shape, dtype=dtype).share_memory_()
    if torch.cuda.is_available():
        nbytes = tensor.numel() * tensor.element_size()
        err = torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), nbytes, 0)
        if int(err) != 0:
            logger.warning("cudaHostRegister failed (%s), slot stays pageable", err)
    return tensor


def _unpin(ptrs: list[int]) -> None:
    for ptr in ptrs:
        torch.cuda.cudart().cudaHostUnregister(ptr)

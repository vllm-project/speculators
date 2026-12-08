"""Read-only host-memory census probe for long-context OOM localization.

When ``SPECULATORS_HOST_CENSUS`` is enabled, the probe samples node-leader
ranks (local rank 0) every five global steps. It reports resident, anonymous,
and private-dirty memory alongside the CPU tensors, storages, and NumPy arrays
visible to Python's garbage collector.

That split distinguishes a Python reference leak (GC-visible bytes grow with
resident memory) from native retention such as transfer buffers, host staging,
pinned memory, or allocator arenas (GC-visible bytes stay flat while resident
memory grows). The probe is disabled by default, never raises, and never
mutates trainer state.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import NamedTuple

_ENABLE_ENV = "SPECULATORS_HOST_CENSUS"
_SMAPS_ROLLUP_MIN_FIELDS = 3
_SAMPLE_INTERVAL = 5
_TOP_OBJECT_TYPES = 12


class GcCensus(NamedTuple):
    tensor_count: int
    tensor_mb: float
    storage_count: int
    storage_mb: float
    numpy_count: int
    numpy_mb: float
    top_types: list[tuple[str, int]]


def _read_smaps_rollup() -> dict[str, str]:
    rollup: dict[str, str] = {}
    try:
        with Path("/proc/self/smaps_rollup").open() as smaps:
            for line in smaps:
                fields = line.split()
                if len(fields) >= _SMAPS_ROLLUP_MIN_FIELDS:
                    rollup[fields[0].rstrip(":")] = fields[1]
    except OSError:
        pass
    return rollup


def _collect_gc_census() -> GcCensus:
    import numpy as np
    import torch

    tensor_count = 0
    tensor_bytes = 0
    storage_count = 0
    storage_bytes = 0
    numpy_count = 0
    numpy_bytes = 0
    type_counts: dict[str, int] = {}

    for obj in gc.get_objects():
        try:
            cls = type(obj)
            name = cls.__name__
            type_counts[name] = type_counts.get(name, 0) + 1
            if cls is torch.Tensor:
                if obj.device.type == "cpu":
                    tensor_count += 1
                    tensor_bytes += obj.numel() * obj.element_size()
            elif cls is torch.UntypedStorage:
                storage_count += 1
                storage_bytes += obj.nbytes()
            elif isinstance(obj, np.ndarray):
                numpy_count += 1
                numpy_bytes += obj.nbytes
        except Exception:  # noqa: BLE001, S110
            pass

    top_types = sorted(type_counts.items(), key=lambda item: -item[1])[
        :_TOP_OBJECT_TYPES
    ]
    return GcCensus(
        tensor_count=tensor_count,
        tensor_mb=tensor_bytes / 1e6,
        storage_count=storage_count,
        storage_mb=storage_bytes / 1e6,
        numpy_count=numpy_count,
        numpy_mb=numpy_bytes / 1e6,
        top_types=top_types,
    )


def _format_census(step: int, rollup: dict[str, str], census: GcCensus) -> str:
    return (
        f"[HOSTCENSUS] step={step} rss_kb={rollup.get('Rss', '-1')} "
        f"anon_kb={rollup.get('Anonymous', '-1')} "
        f"privdirty_kb={rollup.get('Private_Dirty', '-1')} "
        f"tensors={census.tensor_count} tensor_mb={census.tensor_mb:.1f} "
        f"storages={census.storage_count} storage_mb={census.storage_mb:.1f} "
        f"numpy={census.numpy_count} numpy_mb={census.numpy_mb:.1f} "
        f"top_types={census.top_types}"
    )


def host_census_probe(trainer: object, step: int) -> None:
    """Print one host-memory snapshot on node-leader ranks every five steps."""
    try:
        if os.environ.get(_ENABLE_ENV, "").strip().lower() not in {
            "1",
            "true",
            "yes",
            "on",
        }:
            return
        if getattr(trainer, "local_rank", 0) != 0:
            return
        if step % _SAMPLE_INTERVAL != 1:
            return
        census = _format_census(step, _read_smaps_rollup(), _collect_gc_census())
        print(census, flush=True)  # noqa: T201
    except Exception as error:  # noqa: BLE001
        print(f"[HOSTCENSUS] probe error: {error}", flush=True)  # noqa: T201

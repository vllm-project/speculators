"""Direct H2D and Mooncake staging lease tests.

Covers the default ``get_into`` staging path, the ``get_buffer`` zero-copy path,
the 256 MiB direct-H2D threshold, and lease lifetime across asynchronous
host-to-device copies.
"""

import asyncio
import ctypes
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

pytest.importorskip("hs_connectors.mooncake_store")

from hs_connectors import mooncake_store  # noqa: E402
from hs_connectors.device import ensure_thread_context  # noqa: E402
from hs_connectors.mooncake_store import (  # noqa: E402
    VERSION,
    MooncakeHiddenStatesStore,
    MooncakeIntegrityError,
    MooncakeStoreConfig,
)
from speculators.train.data_types import DatasetRecord, GenerationReceipt  # noqa: E402
import speculators.train.hidden_states_source as hidden_states_source  # noqa: E402
from speculators.train.hidden_states_source import VllmHiddenStatesSource  # noqa: E402


class _BufferHandle:
    def __init__(self, array: ctypes.Array):
        self._array = array

    def ptr(self) -> int:
        return ctypes.addressof(self._array)

    def size(self) -> int:
        return len(self._array)


class _FakeMooncakeStore:
    """In-memory stand-in for MooncakeDistributedStore's pointer-based API."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.registered: dict[int, int] = {}
        self._zero_copy: dict[str, ctypes.Array] = {}
        self.get_into_calls = 0
        self.get_buffer_calls = 0

    def register_buffer(self, ptr: int, size: int) -> int:
        self.registered[ptr] = size
        return 0

    def unregister_buffer(self, ptr: int) -> int:
        return 0 if self.registered.pop(ptr, None) is not None else -1

    def put(self, key: str, value: bytes) -> int:
        self.objects[key] = bytes(value)
        return 0

    def put_from(self, key: str, ptr: int, size: int) -> int:
        assert any(
            base <= ptr and ptr + size <= base + length
            for base, length in self.registered.items()
        ), "transfer from unregistered memory"
        return self.put(key, ctypes.string_at(ptr, size))

    def is_exist(self, key: str) -> int:
        return int(key in self.objects)

    def get_size(self, key: str) -> int:
        return len(self.objects[key]) if key in self.objects else -704

    def get_into(self, key: str, ptr: int, size: int) -> int:
        self.get_into_calls += 1
        data = self.objects.get(key)
        if data is None:
            return -704
        if len(data) > size:
            return -600
        ctypes.memmove(ptr, data, len(data))
        return len(data)

    def get_buffer(self, key: str):
        self.get_buffer_calls += 1
        data = self.objects.get(key)
        if data is None:
            return None
        # The handle owns the backing buffer; do not keep an extra reference
        # here so tests can verify the lease retains the handle.
        array = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
        return _BufferHandle(array)


def _make_store() -> MooncakeHiddenStatesStore:
    store = MooncakeHiddenStatesStore(MooncakeStoreConfig())
    store._store = _FakeMooncakeStore()  # type: ignore[assignment]
    return store


def _manifest(key: str, tensors: dict[str, torch.Tensor]) -> dict:
    specs, total_bytes = mooncake_store.packed_layout(
        {name: (tuple(t.shape), t.dtype) for name, t in tensors.items()}
    )
    return {
        "handle": key,
        "version": VERSION,
        "tensors": specs,
        "metadata": {"total_aligned_bytes": total_bytes},
    }


def test_default_staging_path_uses_get_into_and_releases_lease(monkeypatch):
    """With default env (MOONCAKE_ZERO_COPY_GET=0), get_sample must work."""
    monkeypatch.delenv("MOONCAKE_ZERO_COPY_GET", raising=False)
    store = _make_store()
    tensors = {
        "hidden_states": torch.arange(16, dtype=torch.float32).reshape(4, 4),
        "token_ids": torch.arange(4, dtype=torch.int64),
    }
    manifest = _manifest("default-key", tensors)
    store.put_sample(manifest, tensors)

    released = []
    orig_release = mooncake_store._StagingLease.release

    def _track_release(self):
        released.append(self.ptr)
        orig_release(self)

    monkeypatch.setattr(mooncake_store._StagingLease, "release", _track_release)
    out = store.get_sample(manifest, timeout=1.0)

    assert store._store.get_into_calls == 1
    assert store._store.get_buffer_calls == 0
    assert len(released) == 1
    for name, expected in tensors.items():
        assert torch.equal(out[name], expected)


def test_default_staging_error_marker_path(monkeypatch):
    """The producer error marker must also decode via the default staging path."""
    monkeypatch.delenv("MOONCAKE_ZERO_COPY_GET", raising=False)
    store = _make_store()
    manifest = _manifest("error-key", {"hidden_states": torch.zeros(4)})
    store.put_error(manifest, "producer found NaN")

    with pytest.raises(MooncakeIntegrityError, match="producer found NaN"):
        store.get_sample(manifest, timeout=1.0)


def test_zero_copy_get_buffer_path_and_diagnostics(monkeypatch):
    """MOONCAKE_ZERO_COPY_GET=1 uses get_buffer and exercises RSS logging."""
    monkeypatch.setenv("MOONCAKE_ZERO_COPY_GET", "1")
    monkeypatch.setenv("TRAIN_PHASE_RSS_LOG", "1")
    store = _make_store()
    tensors = {"hidden_states": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
    manifest = _manifest("zero-key", tensors)
    store.put_sample(manifest, tensors)

    out = store.get_sample(manifest, timeout=1.0)

    assert store._store.get_buffer_calls == 1
    assert store._store.get_into_calls == 0
    assert torch.equal(out["hidden_states"], tensors["hidden_states"])


def test_zero_copy_falls_back_when_handle_shape_is_invalid(monkeypatch):
    """A get_buffer handle without ptr/size should fall back to get_into."""
    monkeypatch.setenv("MOONCAKE_ZERO_COPY_GET", "1")
    store = _make_store()
    tensors = {"hidden_states": torch.arange(16, dtype=torch.float32)}
    manifest = _manifest("req-bad-handle", tensors)
    store.put_sample(manifest, tensors)

    class _BadHandle:
        pass

    def bad_get_buffer(key):
        store._store.get_buffer_calls += 1
        assert key in store._store.objects
        return _BadHandle()

    store._store.get_buffer = bad_get_buffer

    out = store.get_sample(manifest)

    assert store._store.get_buffer_calls == 1
    assert store._store.get_into_calls == 1
    assert torch.equal(out["hidden_states"], tensors["hidden_states"])


def test_zero_copy_lease_retains_handle_until_release(monkeypatch):
    """Zero-copy reads must keep the Mooncake handle alive for the view."""
    monkeypatch.setenv("MOONCAKE_ZERO_COPY_GET", "1")
    store = _make_store()
    tensors = {"hidden_states": torch.arange(16, dtype=torch.float32)}
    manifest = _manifest("req-handle-lifetime", tensors)
    store.put_sample(manifest, tensors)

    seen_handles = []
    real_get_buffer = store._store.get_buffer

    def tracked_get_buffer(key):
        handle = real_get_buffer(key)
        seen_handles.append(handle)
        return handle

    store._store.get_buffer = tracked_get_buffer

    leases = []
    handle_at_release = []
    real_read = store._read_from_store

    def wrapped_read(*args, **kwargs):
        view, lease = real_read(*args, **kwargs)
        leases.append(lease)
        real_release = lease.release

        def wrapped_release():
            handle_at_release.append(lease._handle)
            return real_release()

        lease.release = wrapped_release
        return view, lease

    monkeypatch.setattr(store, "_read_from_store", wrapped_read)

    out = store.get_sample(manifest)

    assert torch.equal(out["hidden_states"], tensors["hidden_states"])
    assert len(seen_handles) == 1
    assert len(leases) == 1
    # The Mooncake handle must stay alive until the lease is released.
    assert handle_at_release == [seen_handles[0]]
    assert leases[0]._released is True
    assert leases[0]._handle is None


def test_direct_h2d_threshold_boundary(monkeypatch):
    """Only tensors >= 256 MiB (production constant) take the direct-H2D path."""
    assert mooncake_store._H2D_DIRECT_MIN_BYTES == 256 * 1024 * 1024
    monkeypatch.setattr(mooncake_store, "_H2D_DIRECT_MIN_BYTES", 128)
    monkeypatch.setenv("MOONCAKE_ZERO_COPY_GET", "1")

    direct_calls = []
    orig_record = MooncakeHiddenStatesStore._record_h2d_event

    def _track_record(tensor):
        direct_calls.append(tensor)
        return orig_record(tensor)

    # 32 float32 values = 128 bytes == threshold; 16 values = 64 bytes < threshold.
    threshold_tensor = torch.arange(32, dtype=torch.float32)
    small_tensor = torch.arange(16, dtype=torch.float32)
    store = _make_store()
    monkeypatch.setattr(store, "_record_h2d_event", _track_record)
    manifest = _manifest(
        "threshold-key", {"big": threshold_tensor, "small": small_tensor}
    )
    store.put_sample(manifest, {"big": threshold_tensor, "small": small_tensor})

    out = store.get_sample(manifest, timeout=1.0, device="cpu")

    assert len(direct_calls) == 1
    assert torch.equal(out["big"], threshold_tensor)
    assert torch.equal(out["small"], small_tensor)


def test_direct_h2d_waits_for_event_before_lease_release(monkeypatch):
    """A direct-H2D copy's stream event is synchronized before lease.release()."""
    monkeypatch.setattr(mooncake_store, "_H2D_DIRECT_MIN_BYTES", 64)
    monkeypatch.setenv("MOONCAKE_ZERO_COPY_GET", "1")

    order: list[str] = []
    orig_release = mooncake_store._StagingLease.release

    class _FakeEvent:
        def synchronize(self):
            order.append("event_synced")

    def _track_release(self):
        orig_release(self)
        order.append("lease_released")

    monkeypatch.setattr(mooncake_store._StagingLease, "release", _track_release)

    tensor = torch.arange(32, dtype=torch.float32)
    store = _make_store()
    monkeypatch.setattr(store, "_record_h2d_event", lambda _tensor: _FakeEvent())
    manifest = _manifest("lease-key", {"big": tensor})
    store.put_sample(manifest, {"big": tensor})

    out = store.get_sample(manifest, timeout=1.0, device="cpu")

    assert torch.equal(out["big"], tensor)
    assert order == ["event_synced", "lease_released"]


def test_record_h2d_event_uses_device_stream(monkeypatch):
    """On a non-CPU device, record an event on the copy stream."""
    recorded: list[object] = []

    class _FakeEvent:
        def record(self, stream):
            recorded.append(stream)

    class _FakeDeviceModule:
        @staticmethod
        def current_stream(device):
            return ("stream", device)

        Event = _FakeEvent

    monkeypatch.setattr(torch, "get_device_module", lambda _type: _FakeDeviceModule)

    class _FakeTensor:
        device = torch.device("cuda", 1)

    event = MooncakeHiddenStatesStore._record_h2d_event(
        _FakeTensor()  # type: ignore[arg-type]
    )
    assert isinstance(event, _FakeEvent)
    assert recorded == [("stream", torch.device("cuda", 1))]


def test_h2d_device_resolution_is_accelerator_agnostic(monkeypatch):
    """Device type comes from the active accelerator, not a hardcoded NPU."""
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setattr(
        torch.accelerator,
        "current_accelerator",
        lambda: torch.device("cuda", 0),
    )
    assert VllmHiddenStatesSource._h2d_device() == torch.device("cuda", 2)

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr(
        torch.accelerator,
        "current_accelerator",
        lambda: torch.device("xpu", 0),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 1)
    assert VllmHiddenStatesSource._h2d_device() == torch.device("xpu", 1)

    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: None)
    with pytest.raises(RuntimeError, match="requires an available accelerator"):
        VllmHiddenStatesSource._h2d_device()


def test_load_generated_passes_generic_device_and_thread_context(monkeypatch):
    """VllmHiddenStatesSource forwards the resolved device to the transfer."""
    monkeypatch.setenv("MOONCAKE_H2D_DIRECT", "1")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(
        torch.accelerator,
        "current_accelerator",
        lambda: torch.device("cuda", 0),
    )
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)

    seen = {}

    class _FakeTransfer:
        def setup(self):
            return None

        def get_generated(self, transfer_params, *, device=None):
            seen["device"] = device
            return {
                "token_ids": torch.tensor([1, 2, 3]),
                "hidden_states": torch.zeros(3, 4),
            }

        def delete(self, handle):
            seen["deleted"] = handle

    source = VllmHiddenStatesSource(
        transfer=_FakeTransfer(),  # type: ignore[arg-type]
        model="model",
    )
    record = DatasetRecord(
        input_ids=torch.tensor([1, 2, 3]),
        storage_index=0,
        loss_mask=torch.tensor([1, 1, 1]),
        seq_len=3,
    )
    receipt = GenerationReceipt("handle-1", {"handle": "handle-1"})

    source._setup()
    assert source._transfer_executor is not None
    out = source.load_generated(record, receipt)
    assert seen["device"] == torch.device("cuda", 3)
    assert seen["deleted"] == "handle-1"
    assert out["hidden_states"].shape == (3, 4)
    source.close()


def test_load_generated_default_keeps_transfer_signature(monkeypatch):
    """With direct H2D disabled, no device kwarg is added to get_generated."""
    monkeypatch.delenv("MOONCAKE_H2D_DIRECT", raising=False)

    class _LegacyTransfer:
        def setup(self):
            return None

        def get_generated(self, transfer_params):
            return {
                "token_ids": torch.tensor([1, 2, 3]),
                "hidden_states": torch.zeros(3, 4),
            }

        def delete(self, handle):
            return None

    source = VllmHiddenStatesSource(
        transfer=_LegacyTransfer(),  # type: ignore[arg-type]
        model="model",
    )
    record = DatasetRecord(
        input_ids=torch.tensor([1, 2, 3]),
        storage_index=0,
        loss_mask=torch.tensor([1, 1, 1]),
        seq_len=3,
    )
    receipt = GenerationReceipt("handle-2", {"handle": "handle-2"})

    out = source.load_generated(record, receipt)
    assert out["hidden_states"].shape == (3, 4)


def test_worker_submits_renamed_load_generated(monkeypatch):
    """generate_and_transfer must submit the renamed load_generated method."""
    monkeypatch.delenv("MOONCAKE_H2D_DIRECT", raising=False)

    async def _fake_generate(*_args, **_kwargs):
        return "handle-3", {"handle": "handle-3"}

    monkeypatch.setattr(
        hidden_states_source, "generate_hidden_states_async", _fake_generate
    )
    monkeypatch.setattr(hidden_states_source, "build_client_item", lambda _record: {})

    class _Transfer:
        def get_generated(self, transfer_params):
            return {
                "token_ids": torch.tensor([1, 2, 3]),
                "hidden_states": torch.zeros(3, 4),
            }

        def delete(self, handle):
            return None

    source = VllmHiddenStatesSource(
        transfer=_Transfer(),  # type: ignore[arg-type]
        model="model",
    )
    record = DatasetRecord(
        input_ids=torch.tensor([1, 2, 3]),
        storage_index=3,
        loss_mask=torch.tensor([1, 1, 1]),
        seq_len=3,
    )

    with ThreadPoolExecutor(max_workers=1) as executor:
        out = asyncio.Runner().run(source._worker(None, record, executor))

    assert out["hidden_states"].shape == (3, 4)


def test_ensure_thread_context_importable_and_safe_without_accelerator(monkeypatch):
    """The worker initializer exists and is a no-op on CPU-only hosts."""
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: None)
    ensure_thread_context(None)
    ensure_thread_context(0)

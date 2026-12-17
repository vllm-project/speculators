"""Mooncake-backed store for hidden states, keyed by request id.

The file backend (``ExampleHiddenStatesConnector``) needs the vLLM target and
the trainer to share a filesystem. This backend stores the tensor payload as a
raw packed Mooncake object instead, while the versioned transfer manifest
(tensor shapes, dtypes, and byte offsets) travels separately in the vLLM
response so the two sides can run on different nodes.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from math import prod
from typing import Any

import torch

from hs_connectors.device import ensure_accelerator_context

logger = logging.getLogger(__name__)


VERSION = 1

_TENSOR_ALIGN = 64
_STAGING_GRANULE = 64 << 20
_OBJECT_NOT_FOUND = -704
_MIN_POLL_INTERVAL = 0.001


class MooncakeIntegrityError(RuntimeError):
    """A Mooncake object was present but failed an integrity check."""


class NonFiniteTensorError(MooncakeIntegrityError):
    """A producer attempted to publish a tensor containing NaN or infinity."""


def assert_finite(name: str, tensor: torch.Tensor) -> None:
    """Raise ``NonFiniteTensorError`` if ``tensor`` holds NaN or infinity.

    ``amin``/``amax`` propagate NaN and surface either infinity, so the whole
    tensor is screened in two reductions with no full-size boolean temporary.
    Call this while the data is still on the accelerator: on the host it is an
    extra pass over the whole sample on the critical path of a producer write.
    """
    if not tensor.is_floating_point() or tensor.numel() == 0:
        return

    bounds = torch.stack((tensor.amin(), tensor.amax()))
    if bool(torch.isfinite(bounds).all()):
        return

    # Only pay for the exact counts once we already know the sample is bad.
    nan_count = int(torch.isnan(tensor).sum().item())
    inf_count = int(torch.isinf(tensor).sum().item())
    raise NonFiniteTensorError(
        f"Non-finite producer tensor {name!r}: shape={tuple(tensor.shape)}, "
        f"dtype={tensor.dtype}, nan_count={nan_count}, inf_count={inf_count}"
    )


def _check_store_result(operation: str, key: str, result: Any) -> None:
    """Mooncake's Python API returns negative status codes for failures."""
    if not isinstance(result, int) or result < 0:
        raise RuntimeError(
            f"Mooncake {operation} failed for key={key} with status={result}"
        )


def _align(offset: int) -> int:
    return -(-offset // _TENSOR_ALIGN) * _TENSOR_ALIGN


def packed_layout(
    tensors: dict[str, tuple[tuple[int, ...], torch.dtype]],
) -> tuple[dict[str, Any], int]:
    """Assign aligned offsets; return the tensor spec and total size"""
    specs: dict[str, dict[str, Any]] = {}
    offset = 0
    for name, tensor_metadata in tensors.items():
        shape, dtype = tensor_metadata
        nbytes = prod(shape) * torch.empty((), dtype=dtype).element_size()
        specs[name] = {
            "shape": shape,
            "dtype": str(dtype),
            "nbytes": nbytes,
            "offset": offset,  # byte offset in packed tensor
        }
        offset = _align(offset + nbytes)
    return specs, offset


def _parse_dtype(key: str, name: str, value: Any) -> torch.dtype:
    dtype = getattr(torch, str(value).removeprefix("torch."), None)
    if not isinstance(dtype, torch.dtype):
        raise MooncakeIntegrityError(f"Unknown dtype for key={key}:{name}: {value!r}")
    return dtype


def _empty_host(nbytes: int, pin: bool) -> torch.Tensor:
    if pin:
        try:
            return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        except Exception:  # noqa: BLE001 - accelerator without pinned memory
            logger.warning("Pinned host memory unavailable; using pageable memory")
    return torch.empty(nbytes, dtype=torch.uint8)


@dataclass
class MooncakeStoreConfig:
    """Connection settings, passed straight to ``MooncakeDistributedStore.setup``."""

    local_hostname: str = "localhost"
    metadata_server: str = "P2PHANDSHAKE"
    master_server_address: str = "127.0.0.1:50051"
    global_segment_size: int = 4 * 1024 * 1024 * 1024
    local_buffer_size: int = 2 * 1024 * 1024 * 1024
    protocol: str = "tcp"
    device_name: str = ""
    num_writer_threads: int = 4

    @classmethod
    def from_dict(cls, d: dict | None) -> MooncakeStoreConfig:
        d = d or {}
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        unknown = set(d) - known
        if unknown:
            logger.warning("Unknown MooncakeStoreConfig keys ignored: %s", unknown)
        return cls(**{k: v for k, v in d.items() if k in known})


class MooncakeHiddenStatesStore:
    """Stores/loads tensor dicts in a Mooncake store.

    Each sample is one raw object containing 64-byte-aligned tensor bytes. The
    versioned transfer manifest is supplied separately and describes the layout
    of those bytes. A Mooncake put becomes visible atomically, so the object's
    presence marks the sample complete. Per-thread staging buffers are
    registered with Mooncake once, allowing ``put_from``/``get_into`` to use
    those buffers directly without an additional Mooncake client-side bounce
    buffer.
    """

    def __init__(self, config: MooncakeStoreConfig):
        self.config = config
        self._store = None
        self._staging: dict[tuple[int, str], torch.Tensor] = {}

    @property
    def is_setup(self):
        return self._store is not None

    def setup(self) -> MooncakeHiddenStatesStore:
        if self._store is not None:
            return self
        try:
            from mooncake.store import (  # type: ignore[import-not-found]  # noqa: PLC0415
                MooncakeDistributedStore,
            )
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError(
                "Mooncake is required for the Mooncake hidden-states backend. "
                "Install it with `pip install 'mooncake-transfer-engine>=0.3.12'`, "
                "`pip install 'mooncake-transfer-engine-cuda13>=0.3.12'`, or "
                "`pip install 'mooncake-transfer-engine-npu>=0.3.12'` for Ascend."
            ) from e

        store = MooncakeDistributedStore()
        ensure_accelerator_context()
        result = store.setup(
            self.config.local_hostname,
            self.config.metadata_server,
            self.config.global_segment_size,
            self.config.local_buffer_size,
            self.config.protocol,
            self.config.device_name,
            self.config.master_server_address,
        )
        _check_store_result("setup", self.config.local_hostname, result)
        self._store = store
        return self

    def _require_store(self) -> Any:
        if self._store is None:
            raise RuntimeError("call setup() first")
        return self._store

    def _staging_buffer(self, role: str, nbytes: int) -> torch.Tensor:
        """This thread's registered buffer for ``role``, grown to ``nbytes``."""
        store = self._require_store()
        slot = (threading.get_ident(), role)
        buffer = self._staging.get(slot)
        if buffer is not None and buffer.numel() >= nbytes:
            return buffer
        if buffer is not None:
            del self._staging[slot]
            result = store.unregister_buffer(buffer.data_ptr())
            if result != 0:
                logger.warning("Mooncake unregister_buffer returned %s", result)
        capacity = -(-max(nbytes, 1) // _STAGING_GRANULE) * _STAGING_GRANULE
        want_pin = role == "put"
        buffer = _empty_host(capacity, pin=want_pin)
        result = store.register_buffer(buffer.data_ptr(), capacity)
        if result != 0 and want_pin:
            # Some accelerators hand out pinned host memory the RDMA provider
            # cannot register: on Ascend, torch_npu pins via aclrtMallocHost and
            # the high-address pages fail ibv_reg_mr with EINVAL, so
            # register_buffer reports an error even though pin_memory succeeded.
            # The _empty_host fallback only covers pin_memory itself failing.
            # Retry with pageable memory (always registrable) instead of
            # crashing the transfer; platforms where pinned registration works
            # are unaffected.
            logger.warning(
                "Mooncake register_buffer failed (%s) for pinned %s staging; "
                "retrying with pageable memory",
                result,
                role,
            )
            buffer = _empty_host(capacity, pin=False)
            result = store.register_buffer(buffer.data_ptr(), capacity)
        _check_store_result("register_buffer", f"<{role} staging>", result)
        self._staging[slot] = buffer
        return buffer

    def put_sample(
        self, transfer_manifest: dict[str, Any], tensors: dict[str, torch.Tensor]
    ) -> None:
        """Publish ``tensors``, which may live on the accelerator.

        The transfer manifest supplies the packed byte layout shared with the
        consumer.

        Device tensors are copied into the pinned staging buffer on the current
        stream, so callers can pick the stream the DtoH copy runs on.
        """
        tensor_spec = transfer_manifest["tensors"]
        total_bytes = transfer_manifest["metadata"]["total_aligned_bytes"]

        expected_names = set(tensor_spec)
        actual_names = set(tensors)
        if actual_names != expected_names:
            raise MooncakeIntegrityError(
                "Producer tensor names do not match manifest: "
                f"expected={sorted(expected_names)}, actual={sorted(actual_names)}"
            )

        for name, spec in tensor_spec.items():
            tensor = tensors[name]
            expected_shape = tuple(spec["shape"])
            if tuple(tensor.shape) != expected_shape:
                raise MooncakeIntegrityError(
                    f"Producer tensor {name!r} shape {tuple(tensor.shape)} does not "
                    f"match manifest shape {expected_shape}"
                )

            expected_dtype = _parse_dtype(
                transfer_manifest["handle"], name, spec["dtype"]
            )
            if tensor.dtype != expected_dtype:
                raise MooncakeIntegrityError(
                    f"Producer tensor {name!r} dtype {tensor.dtype} does not "
                    f"match manifest dtype {expected_dtype}"
                )

            actual_nbytes = tensor.numel() * tensor.element_size()
            if actual_nbytes != spec["nbytes"]:
                raise MooncakeIntegrityError(
                    f"Producer tensor {name!r} has {actual_nbytes} bytes, but the "
                    f"manifest reserves {spec['nbytes']}"
                )

        store = self._require_store()
        staging = self._staging_buffer("put", total_bytes)

        for name, spec in tensor_spec.items():
            tensor = tensors[name]
            region = staging[spec["offset"] : spec["offset"] + spec["nbytes"]]
            region.view(tensor.dtype).view(tensor.shape).copy_(tensor)

        handle = transfer_manifest["handle"]
        result = store.put_from(handle, staging.data_ptr(), total_bytes)
        _check_store_result("put_from", handle, result)

    def put_error(self, transfer_manifest: dict[str, Any], error: str) -> None:
        """Publish a small terminal marker so consumers fail fast and can retry."""
        store = self._require_store()
        error_dict = {
            "error": error[:4096],
        }
        error_handle = transfer_manifest["handle"] + ":error"

        _check_store_result(
            "put",
            error_handle,
            store.put(error_handle, json.dumps(error_dict).encode("utf-8")),
        )

    def delete_sample(self, key: str) -> None:
        """Remove the data and error objects for a sample.

        A missing object is not an error.
        """
        error_handle = key + ":error"

        for k in (key, error_handle):
            result = self._require_store().remove(k, force=True)
            if result != _OBJECT_NOT_FOUND:
                _check_store_result("remove", k, result)

    def get_sample(
        self,
        transfer_manifest: dict[str, Any],
        timeout: float = 120.0,
        poll_interval: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        """Wait for and decode a sample described by ``transfer_manifest``.

        Mooncake contains only the packed tensor bytes. The manifest returned
        by vLLM supplies the layout needed to reconstruct each tensor.
        """

        if (manifest_version := transfer_manifest.get("version", 0)) != VERSION:
            raise MooncakeIntegrityError(
                f"Mooncake manifest version {manifest_version} didn't match "
                f"local version {VERSION}"
                f"Transfer manifest: {transfer_manifest}\n"
            )

        self._wait_for(transfer_manifest, timeout, poll_interval)

        handle = transfer_manifest["handle"]
        tensor_specs = transfer_manifest["tensors"]
        expected_payload_size = transfer_manifest["metadata"]["total_aligned_bytes"]
        staging_tensor, lease = self._read_from_store(handle, expected_payload_size)

        try:
            return {
                name: self._extract_tensor(
                    handle, name, staging_tensor, spec, device=device
                )
                for name, spec in tensor_specs.items()
            }
        finally:
            lease.release()

    def _read_from_store(self, key, expected_payload_size: int = 0):
        """Read one raw Mooncake object into a staging lease via ``get_into``.

        Returns ``(tensor, lease)``; the view is invalid after ``lease.release()``.
        """
        store = self._require_store()
        size = store.get_size(key)
        if not isinstance(size, int) or size < 0:
            raise MooncakeIntegrityError(
                f"Mooncake value unavailable for key={key} (status={size})"
            )
        if expected_payload_size > 0 and size != expected_payload_size:
            raise MooncakeIntegrityError(
                f"Mooncake payload size {size} doesn't match expected payload "
                f"size {expected_payload_size}"
            )

        # Zero-copy lease (2026-11-17, reg4 probe verification): get_buffer returns an object handle in the engine
        # pre-registered memory; zero heap allocation throughout; register_buffer consistently returns -600 for
        # foreign memory, so this is the only zero-copy path. The handle is only a descriptor and needs no
        # lifetime retention; fall back to the BufferPool staging path when it is None or size mismatches.
        if os.environ.get("MOONCAKE_ZERO_COPY_GET", "0") == "1":
            get_buffer = getattr(store, "get_buffer", None)
            if get_buffer is not None:
                try:
                    handle = get_buffer(key)
                except Exception:
                    handle = None
                if handle is not None:
                    _ptr = handle.ptr() if callable(handle.ptr) else handle.ptr
                    _n = handle.size() if callable(handle.size) else handle.size
                    if isinstance(_ptr, int) and _ptr != 0 and _n == size:
                        _dbg = os.environ.get("TRAIN_PHASE_RSS_LOG") == "1"
                        if _dbg:
                            logger.info(
                                "[PHASE] mooncake_get_zero key=%s len=%d ptr=%#x rss=%.2fG pid=%d tid=%d",
                                key, _n, _ptr, _host_rss_gib(), os.getpid(), threading.get_ident(),
                            )
                        view = torch.frombuffer(
                            (ctypes.c_ubyte * _n).from_address(_ptr),
                            dtype=torch.uint8,
                        )

                        class _NoopLease:
                            """The engine buffer lifetime is managed by the key; no explicit release needed."""

                            ptr = _ptr

                            def release(self) -> None:
                                pass

                        return view, _NoopLease()

        lease = self._staging_pool().acquire(size)
        try:
            received = store.get_into(key, lease.ptr, size)
            if received != size:
                raise MooncakeIntegrityError(
                    f"Mooncake get_into for key={key} returned {received}, "
                    f"expected {size} bytes"
                )
            return _lease_tensor(lease, size), lease
        except BaseException:
            lease.release()
            raise

    def _process_error(self, error_handle, transfer_manifest: dict[str, Any]):
        """Read a producer error marker and raise it as an integrity error."""
        obj, lease = self._read_from_store(error_handle)
        try:
            raw = obj.numpy().tobytes()
        finally:
            lease.release()

        try:
            error_dict = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise MooncakeIntegrityError(
                f"Corrupt Mooncake json for key={error_handle}: {e}"
            ) from e

        if not isinstance(error_dict, dict):
            raise MooncakeIntegrityError(
                f"Invalid Mooncake error marker for key={error_handle}: "
                f"Received: {error_dict}\n"
                f"Transfer manifest: {transfer_manifest}\n"
            )
        raise MooncakeIntegrityError(
            f"Mooncake producer error for key={error_handle}: "
            f"{error_dict.get('error', 'unknown producer error')}\n"
            f"Transfer manifest: {transfer_manifest}\n"
        )

    @staticmethod
    def _extract_tensor(
        key: str, name: str, obj: torch.Tensor, spec: Any
    ) -> torch.Tensor:
        """Copy one tensor out of the staging buffer, which the next get reuses."""
        try:
            shape = tuple(int(d) for d in spec["shape"])
            dtype = _parse_dtype(key, name, spec["dtype"])
            offset, nbytes = int(spec["offset"]), int(spec["nbytes"])
        except (KeyError, TypeError, ValueError) as e:
            raise MooncakeIntegrityError(
                f"Invalid tensor manifest for key={key}:{name}: {spec!r}"
            ) from e

        expected = torch.Size(shape).numel() * dtype.itemsize
        if nbytes != expected or offset < 0 or offset + nbytes > obj.numel():
            raise MooncakeIntegrityError(
                f"Mooncake tensor out of bounds for key={key}:{name}: "
                f"offset={offset}, nbytes={nbytes}, expected_nbytes={expected}, "
                f"object={obj.numel()} bytes"
            )
        view = obj[offset : offset + nbytes].view(dtype).view(shape)

        # Direct H2D (2026-11-19): large tensors are DMA'd from engine-registered memory straight to the NPU,
        # with zero CPU heap allocation. Synchronous H2D ensures the engine buffer is fully consumed before
        # the next get. Note: do not use .to(device) - the frombuffer view points into Mooncake registered
        # memory, and .to() makes the NPU allocator try to free a pointer it did not allocate (invalid device
        # pointer crash, NPUCachingAllocator.cpp:3401). Use empty+copy_ instead.
        if device is not None and nbytes >= 256 * 1024 * 1024:
            npu_t = torch.empty(shape, dtype=dtype, device=device)
            npu_t.copy_(view)
            return npu_t

        # A2: large tensors (>=256MB) are written into pre-allocated slots; small tensors still use clone
        if (
            os.environ.get("MOONCAKE_TENSOR_POOL", "0") == "1"
            and nbytes >= 256 * 1024 * 1024
        ):
            # Lazy self-healing: constructors such as pickle/__new__ bypass __init__ (learned from an
            # AttributeError in the torch loader restore path on 2026-11-20)
            if not hasattr(self, "_tensor_pool"):
                self._tensor_pool = {}
            if not hasattr(self, "_pool_cursor"):
                self._pool_cursor = {}
            if not hasattr(self, "_pool_lock"):
                self._pool_lock = threading.Lock()
            n_slots = int(os.environ.get("MOONCAKE_POOL_SLOTS", "4"))
            with self._pool_lock:
                slots = self._tensor_pool.setdefault(name, [])
                cur = self._pool_cursor.get(name, 0)
                self._pool_cursor[name] = cur + 1
                idx = cur % n_slots
                prealloc = (
                    os.environ.get("MOONCAKE_POOL_PREALLOC", "0") == "1"
                )
                max_bytes = int(
                    os.environ.get("MOONCAKE_POOL_MAX_BYTES", str(8 << 30))
                )
                while len(slots) <= idx:
                    slots.append(torch.empty(0, dtype=torch.uint8))
                slot = slots[idx]
                if slot.numel() < nbytes:
                    alloc_size = max(max_bytes, nbytes) if prealloc else nbytes
                    slot = torch.empty(alloc_size, dtype=torch.uint8)
                    slots[idx] = slot
                out = slot[:nbytes].view(dtype).view(shape)
            out.copy_(view)
            return out
        return view.clone()

    def _wait_for(
        self,
        transfer_manifest: dict[str, Any],
        timeout: float,
        poll_interval: float,
    ) -> None:
        """Wait for the data object or its terminal error marker.

        vLLM answers the HTTP request before the connector's put completes, so
        the sample usually lands a few milliseconds after the consumer asks.
        The error marker is checked first so producer failures take precedence
        if both keys happen to be visible.
        """
        store = self._require_store()

        def _check_key(key: str) -> bool:
            exists = store.is_exist(key)
            if exists == 1:
                return True
            if exists != 0:
                raise RuntimeError(
                    f"Mooncake is_exist failed for key={key} with status={exists}"
                )
            return False

        handle = transfer_manifest["handle"]
        error_handle = handle + ":error"

        deadline = time.monotonic() + timeout
        delay = min(_MIN_POLL_INTERVAL, poll_interval)
        while True:
            # Prefer the terminal error marker over the data object.
            if _check_key(error_handle):
                self._process_error(error_handle, transfer_manifest)
            if _check_key(handle):
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for Mooncake key: {handle}")
            time.sleep(delay)
            delay = min(delay * 2, poll_interval)

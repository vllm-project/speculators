"""Tests for opt-in read-only mmap loading of safetensors samples."""

from __future__ import annotations

import gc
import json
import os
import struct
from pathlib import Path

import torch
from safetensors.torch import save_file

from hs_connectors import readonly_views


def _sample():
    return {
        "hidden_states": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "hidden_states_bf16": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
        "token_ids": torch.arange(3, dtype=torch.int64),
        "mask": torch.tensor([True, False, True]),
        "scalar": torch.tensor(3.5, dtype=torch.float32),
    }


def _assert_mapped_read_only(path: Path) -> None:
    suffix = f" {path}\n"
    with Path("/proc/self/maps").open(encoding="utf-8") as maps:
        matching = [line for line in maps if line.endswith(suffix)]
    assert matching
    assert all(line.split()[1].startswith("r-") for line in matching)


def test_views_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("HS_READONLY_VIEWS", raising=False)
    path = tmp_path / "sample.safetensors"
    save_file(_sample(), path)

    assert readonly_views.load_file_views(path) is None


def test_views_return_equal_read_only_tensors(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_READONLY_VIEWS", "1")
    expected = _sample()
    path = tmp_path / "sample.safetensors"
    save_file(expected, path)

    actual = readonly_views.load_file_views(path)

    assert actual is not None
    assert set(actual) == set(expected)
    for key, tensor in expected.items():
        assert actual[key].dtype == tensor.dtype
        assert actual[key].shape == tensor.shape
        torch.testing.assert_close(actual[key], tensor)
    _assert_mapped_read_only(path)


def test_views_return_none_for_corrupt_file(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_READONLY_VIEWS", "1")
    path = tmp_path / "corrupt.safetensors"
    path.write_bytes(b"\xff" * 16 + b"\x00" * 64)

    assert readonly_views.load_file_views(path) is None


def _write_raw_safetensors(path: Path, header: dict, data: bytes = b"") -> None:
    header_bytes = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + data)


def test_views_return_none_for_unsupported_dtype(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_READONLY_VIEWS", "1")
    path = tmp_path / "unsupported.safetensors"
    _write_raw_safetensors(
        path,
        {"x": {"dtype": "U16", "shape": [1], "data_offsets": [0, 2]}},
        b"\x00" * 2,
    )

    assert readonly_views.load_file_views(path) is None


def test_views_return_none_for_out_of_bounds_offsets(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_READONLY_VIEWS", "1")
    path = tmp_path / "truncated.safetensors"
    _write_raw_safetensors(
        path,
        {"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}},
        b"\x00" * 4,
    )

    assert readonly_views.load_file_views(path) is None


def test_failed_load_does_not_schedule_page_cache_drop(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_READONLY_VIEWS", "1")
    calls = []
    monkeypatch.setattr(
        readonly_views,
        "drop_page_cache",
        lambda *args, **kwargs: calls.append((args, kwargs)) or True,
    )
    path = tmp_path / "unsupported.safetensors"
    _write_raw_safetensors(
        path,
        {"x": {"dtype": "U16", "shape": [1], "data_offsets": [0, 2]}},
        b"\x00" * 2,
    )

    assert readonly_views.load_file_views(path) is None
    gc.collect()
    assert calls == []


def test_views_release_mapping(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_READONLY_VIEWS", "1")
    path = tmp_path / "sample.safetensors"
    save_file(_sample(), path)

    sample = readonly_views.load_file_views(path)
    assert sample is not None
    _assert_mapped_read_only(path)

    del sample
    gc.collect()

    with Path("/proc/self/maps").open(encoding="utf-8") as maps:
        assert not any(line.endswith(f" {path}\n") for line in maps)


def test_views_do_not_leak_file_descriptors(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_READONLY_VIEWS", "1")
    path = tmp_path / "sample.safetensors"
    save_file(_sample(), path)

    fd_dir = Path("/proc/self/fd")
    before = len(os.listdir(fd_dir))
    for _ in range(20):
        sample = readonly_views.load_file_views(path)
        assert sample is not None
        del sample
        gc.collect()
    after = len(os.listdir(fd_dir))
    assert after == before

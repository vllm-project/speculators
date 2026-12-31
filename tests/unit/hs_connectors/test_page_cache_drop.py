"""Tests for the opt-in filesystem page-cache drop helper."""

from __future__ import annotations

import os

import torch

from hs_connectors import page_cache_drop
from hs_connectors.transfer import _load_hs_file


def _file(tmp_path, name="hs.bin", size=1024):
    path = tmp_path / name
    path.write_bytes(b"x" * size)
    return path


def test_fadvise_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("HS_FADVISE_DONTNEED", raising=False)
    calls = []
    monkeypatch.setattr(os, "posix_fadvise", lambda *args: calls.append(args))

    assert page_cache_drop.drop_page_cache(_file(tmp_path)) is False
    assert calls == []


def test_fadvise_issues_dontneed(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_FADVISE_DONTNEED", "1")
    calls = []
    monkeypatch.setattr(os, "posix_fadvise", lambda *args: calls.append(args))

    assert page_cache_drop.drop_page_cache(_file(tmp_path), min_bytes=0) is True
    assert len(calls) == 1
    assert calls[0][1:] == (0, 0, os.POSIX_FADV_DONTNEED)


def test_fadvise_swallows_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_FADVISE_DONTNEED", "1")
    monkeypatch.setattr(
        os, "posix_fadvise", lambda *_args: (_ for _ in ()).throw(OSError("boom"))
    )

    assert page_cache_drop.drop_page_cache(_file(tmp_path), min_bytes=0) is False


def test_fadvise_skips_small_files_and_honors_override(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_FADVISE_DONTNEED", "1")
    calls = []
    monkeypatch.setattr(os, "posix_fadvise", lambda *args: calls.append(args))

    assert page_cache_drop.drop_page_cache(_file(tmp_path)) is False
    assert calls == []

    monkeypatch.setenv("HS_FADVISE_MIN_BYTES", "1")
    assert page_cache_drop.drop_page_cache(_file(tmp_path)) is True


def test_transfer_drops_page_cache_after_load(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    monkeypatch.setenv("HS_FADVISE_DONTNEED", "1")
    monkeypatch.setenv("HS_FADVISE_MIN_BYTES", "0")
    calls = []
    monkeypatch.setattr(os, "posix_fadvise", lambda *args: calls.append(args))
    path = tmp_path / "sample.safetensors"
    save_file({"hidden_states": torch.ones(2, 4)}, path)

    loaded = _load_hs_file(path)

    assert loaded is not None
    assert torch.equal(loaded["hidden_states"], torch.ones(2, 4))
    assert len(calls) == 1

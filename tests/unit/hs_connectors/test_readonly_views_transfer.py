"""Filesystem transfer integration for opt-in read-only views."""

from __future__ import annotations

import torch
from safetensors.torch import save_file

from hs_connectors.transfer import _load_hs_file


def _write(path):
    tensors = {
        "hidden_states": torch.arange(8, dtype=torch.float32).reshape(2, 4),
        "token_ids": torch.arange(2, dtype=torch.int64),
    }
    save_file(tensors, path)
    return tensors


def test_transfer_uses_views_when_enabled(monkeypatch, tmp_path):
    monkeypatch.setenv("HS_READONLY_VIEWS", "1")
    path = tmp_path / "sample.safetensors"
    expected = _write(path)

    loaded = _load_hs_file(path)

    assert loaded is not None
    for key, tensor in expected.items():
        torch.testing.assert_close(loaded[key], tensor)


def test_transfer_falls_back_when_views_disabled(monkeypatch, tmp_path):
    monkeypatch.delenv("HS_READONLY_VIEWS", raising=False)
    path = tmp_path / "sample.safetensors"
    expected = _write(path)

    loaded = _load_hs_file(path)

    assert loaded is not None
    for key, tensor in expected.items():
        torch.testing.assert_close(loaded[key], tensor)

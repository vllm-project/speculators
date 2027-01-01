"""Unit tests for speculators.data_generation.torch_utils."""

from __future__ import annotations

import logging
from typing import Any

import pytest
import torch

from speculators.data_generation.torch_utils import set_default_torch_num_threads


def test_uses_positive_omp_num_threads_and_restores(monkeypatch: pytest.MonkeyPatch):
    previous = torch.get_num_threads()
    target = previous + 2
    monkeypatch.setenv("OMP_NUM_THREADS", str(target))

    with set_default_torch_num_threads():
        assert torch.get_num_threads() == target

    assert torch.get_num_threads() == previous


def test_unset_omp_num_threads_defaults_to_one(monkeypatch: pytest.MonkeyPatch):
    previous = torch.get_num_threads()
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)

    with set_default_torch_num_threads():
        assert torch.get_num_threads() == 1

    assert torch.get_num_threads() == previous


def test_non_integer_omp_num_threads_warns_and_defaults_to_one(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    previous = torch.get_num_threads()
    monkeypatch.setenv("OMP_NUM_THREADS", "not-a-number")

    with (
        caplog.at_level(
            logging.WARNING, logger="speculators.data_generation.torch_utils"
        ),
        set_default_torch_num_threads(),
    ):
        assert torch.get_num_threads() == 1

    assert torch.get_num_threads() == previous
    assert any("OMP_NUM_THREADS is invalid" in r.message for r in caplog.records)


@pytest.mark.parametrize("env_value", ["0", "-4"])
def test_non_positive_omp_num_threads_warns_and_defaults_to_one(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    env_value: str,
):
    previous = torch.get_num_threads()
    monkeypatch.setenv("OMP_NUM_THREADS", env_value)

    with (
        caplog.at_level(
            logging.WARNING, logger="speculators.data_generation.torch_utils"
        ),
        set_default_torch_num_threads(),
    ):
        assert torch.get_num_threads() == 1

    assert torch.get_num_threads() == previous
    assert any("OMP_NUM_THREADS" in r.message for r in caplog.records)


def test_explicit_positive_num_threads_overrides_env(monkeypatch: pytest.MonkeyPatch):
    previous = torch.get_num_threads()
    target = previous + 3
    monkeypatch.setenv("OMP_NUM_THREADS", "invalid")

    with set_default_torch_num_threads(target):
        assert torch.get_num_threads() == target

    assert torch.get_num_threads() == previous


@pytest.mark.parametrize("bad_value", [0, -2, False, True, 1.5, "2"])
def test_invalid_explicit_num_threads_raises_value_error(bad_value: Any):
    previous = torch.get_num_threads()

    with (
        pytest.raises(ValueError, match="num_threads must be a positive integer"),
        set_default_torch_num_threads(bad_value),
    ):
        pass

    assert torch.get_num_threads() == previous

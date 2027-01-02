"""Unit tests for IsRank0Filter rank precedence and explicit-zero handling."""

import logging

import pytest
import torch

from speculators.train.logger import IsRank0Filter


def _make_record(msg: object = "msg", **extra: object) -> logging.LogRecord:
    record = logging.LogRecord(
        "speculators",
        logging.INFO,
        __file__,
        0,
        msg,
        None,
        None,  # type: ignore[arg-type]
    )
    for k, v in extra.items():
        setattr(record, k, v)
    return record


@pytest.fixture
def clean_rank_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)


def _patch_dist(monkeypatch: pytest.MonkeyPatch, rank: int) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)


def test_explicit_rank_val_zero_is_not_overridden_by_lower_sources(
    monkeypatch: pytest.MonkeyPatch, clean_rank_env: None
) -> None:
    _patch_dist(monkeypatch, 3)
    monkeypatch.setenv("RANK", "2")
    flt = IsRank0Filter(rank_val=0)

    assert flt._get_rank(_make_record(rank=4)) == 0
    assert flt.filter(_make_record(rank=4)) is True


def test_record_rank_zero_is_not_overridden_by_env_or_dist(
    monkeypatch: pytest.MonkeyPatch, clean_rank_env: None
) -> None:
    _patch_dist(monkeypatch, 3)
    monkeypatch.setenv("RANK", "2")

    assert IsRank0Filter()._get_rank(_make_record(rank=0)) == 0
    assert IsRank0Filter().filter(_make_record(rank=0)) is True


def test_record_local_rank_zero_is_not_overridden_by_env(
    clean_rank_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_RANK", "2")

    assert IsRank0Filter(local_rank=True)._get_rank(_make_record(local_rank=0)) == 0
    assert IsRank0Filter(local_rank=True).filter(_make_record(local_rank=0)) is True


@pytest.mark.parametrize(
    ("local_rank", "attr", "env_var"),
    [
        (False, "rank", "RANK"),
        (True, "local_rank", "LOCAL_RANK"),
    ],
)
def test_message_mapping_rank_zero_is_not_overridden(
    monkeypatch: pytest.MonkeyPatch,
    clean_rank_env: None,
    local_rank: bool,
    attr: str,
    env_var: str,
) -> None:
    if not local_rank:
        _patch_dist(monkeypatch, 3)
    monkeypatch.setenv(env_var, "2")
    flt = IsRank0Filter(local_rank=local_rank)
    record = _make_record({attr: 0, "loss": 1.0})

    assert flt._get_rank(record) == 0
    assert flt.filter(record) is True


def test_env_rank_zero_is_not_overridden_by_torch_distributed(
    monkeypatch: pytest.MonkeyPatch, clean_rank_env: None
) -> None:
    _patch_dist(monkeypatch, 3)
    monkeypatch.setenv("RANK", "0")
    flt = IsRank0Filter()

    assert flt._get_rank(_make_record()) == 0
    assert flt.filter(_make_record()) is True


def test_empty_env_or_none_message_rank_falls_through(
    monkeypatch: pytest.MonkeyPatch, clean_rank_env: None
) -> None:
    _patch_dist(monkeypatch, 2)
    monkeypatch.setenv("RANK", "")

    assert IsRank0Filter()._get_rank(_make_record({"rank": None})) == 2
    assert IsRank0Filter()._get_rank(_make_record({"rank": ""})) == 2


def test_torch_distributed_rank_zero_and_nonzero(
    monkeypatch: pytest.MonkeyPatch, clean_rank_env: None
) -> None:
    _patch_dist(monkeypatch, 0)
    assert IsRank0Filter()._get_rank(_make_record()) == 0
    assert IsRank0Filter().filter(_make_record()) is True

    _patch_dist(monkeypatch, 3)
    assert IsRank0Filter()._get_rank(_make_record()) == 3
    assert IsRank0Filter().filter(_make_record()) is False


def test_nonzero_higher_precedence_rank_is_not_overridden_by_zero_lower_source(
    monkeypatch: pytest.MonkeyPatch, clean_rank_env: None
) -> None:
    _patch_dist(monkeypatch, 0)
    monkeypatch.setenv("RANK", "0")

    assert IsRank0Filter(rank_val=1)._get_rank(_make_record(rank=0)) == 1
    assert IsRank0Filter(rank_val=1).filter(_make_record(rank=0)) is False
    assert IsRank0Filter()._get_rank(_make_record(rank=2)) == 2
    assert IsRank0Filter().filter(_make_record(rank=2)) is False

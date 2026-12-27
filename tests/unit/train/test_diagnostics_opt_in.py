"""Unit tests for opt-in TensorBoard/CephFS and phase-RSS diagnostics."""

import builtins
import logging
import sys
import types

import pytest
import torch

import speculators.train.trainer as trainer_module
from speculators.train.logger import TensorBoardHandler


def _fake_tensorboard(monkeypatch):
    """Install minimal tensorboard modules with a spy on gfile.makedirs."""
    calls: list[str] = []
    writers: list[dict] = []

    def makedirs(path):
        calls.append(str(path))

    tb_tf = types.ModuleType("tensorboard.compat.tf")
    tb_tf.io = types.SimpleNamespace(
        gfile=types.SimpleNamespace(makedirs=makedirs)
    )
    tb_compat = types.ModuleType("tensorboard.compat")
    tb_compat.tf = tb_tf
    tb = types.ModuleType("tensorboard")
    tb.compat = tb_compat

    torch_tb = types.ModuleType("torch.utils.tensorboard")

    def summary_writer(**kwargs):
        writers.append(kwargs)
        # Mirror TensorBoard's event-file writer: it calls makedirs even when
        # the log dir already exists.
        tb_tf.io.gfile.makedirs(kwargs["log_dir"])
        return object()

    torch_tb.SummaryWriter = summary_writer

    monkeypatch.setitem(sys.modules, "tensorboard", tb)
    monkeypatch.setitem(sys.modules, "tensorboard.compat", tb_compat)
    monkeypatch.setitem(sys.modules, "tensorboard.compat.tf", tb_tf)
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", torch_tb)
    return calls, writers, tb_tf


def test_tensorboard_setup_guards_gfile_makedirs_when_dir_exists(monkeypatch, tmp_path):
    calls, writers, tb_tf = _fake_tensorboard(monkeypatch)
    log_dir = tmp_path / "run"
    log_dir.mkdir()

    handler = TensorBoardHandler(run_name="run", log_dir=tmp_path)
    handler._setup()

    assert len(writers) == 1
    assert writers[0]["log_dir"] == log_dir
    # The directory already exists, so the CephFS-hanging mkdir is skipped.
    assert calls == []
    assert getattr(tb_tf.io.gfile.makedirs, "_cephfs_guard", False) is True


def test_tensorboard_setup_patches_once_and_calls_orig_for_missing_dir(
    monkeypatch, tmp_path
):
    calls, writers, tb_tf = _fake_tensorboard(monkeypatch)
    log_dir = tmp_path / "run"
    assert not log_dir.is_dir()

    handler = TensorBoardHandler(run_name="run", log_dir=tmp_path)
    handler._setup()
    patched = tb_tf.io.gfile.makedirs
    handler._setup()

    assert log_dir.is_dir()
    assert len(writers) == 2
    assert tb_tf.io.gfile.makedirs is patched
    # Existing dir -> guard skips the mkdir; missing dir -> forwards to orig.
    assert calls == []
    patched(tmp_path / "other")
    assert calls == [str(tmp_path / "other")]


def test_log_phase_rss_counts_only_anonymous_no_pathname_mappings(
    monkeypatch, caplog
):
    status = "Name:\ttest\nVmRSS:\t1048576 kB\n"
    smaps = """7f0000000000-7f0000010000 rw-p 00000000 00:00:0 0
Size:              1048576 kB
7f0000010000-7f0000020000 rw-p 00000000 00:00:0 0 [heap]
Size:              2097152 kB
7f0000020000-7f0000030000 rw-p 00000000 00:00:0 0 /lib/libc.so
Size:              3145728 kB
"""
    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if str(path).endswith("/status"):
            return __import__("io").StringIO(status)
        if str(path).endswith("/smaps"):
            return __import__("io").StringIO(smaps)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    with caplog.at_level(logging.INFO):
        trainer_module._log_phase_rss("fetch")

    phase_records = [
        r for r in caplog.records if "[PHASE] fetch" in r.getMessage()
    ]
    assert len(phase_records) == 1
    assert "rss=1.00G" in phase_records[0].getMessage()
    assert "anon_nopath=1.00G" in phase_records[0].getMessage()
    assert phase_records[0].override_rank0_filter is True


def test_phase_rss_probe_is_gated_by_env(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(trainer_module, "_log_phase_rss", calls.append)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(trainer_module.time, "perf_counter", lambda: 0.0)
    timer = trainer_module._StepTimer()
    timer.reset(True)

    monkeypatch.delenv("TRAIN_PHASE_RSS_LOG", raising=False)
    timer.mark("fetch")
    assert calls == []

    monkeypatch.setenv("TRAIN_PHASE_RSS_LOG", "1")
    timer.mark("fwd")
    assert calls == ["fwd"]

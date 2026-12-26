import logging
import queue
from logging.handlers import QueueHandler, QueueListener
from typing import cast

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

import speculators.train.trainer as trainer_module
from speculators.model import SpeculatorModel
from speculators.train.logger import (
    FormatDictFilter,
    IsRank0Filter,
    _AsyncConsoleHandler,
    _SnapshotQueueHandler,
    setup_metric_logger,
    setup_root_logger,
)
from speculators.train.trainer import Trainer, TrainerConfig


def _record(**extra):
    record = logging.LogRecord(
        "speculators", logging.INFO, __file__, 0, "msg", None, None
    )
    for k, v in extra.items():
        setattr(record, k, v)
    return record


@pytest.fixture
def clean_rank_env(monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)


def test_global_rank0_filter_passes_only_global_rank0(monkeypatch, clean_rank_env):
    # Multi-node: a non-zero global rank that happens to be local_rank 0
    # must still be filtered out (the bug this guards against).
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert IsRank0Filter().filter(_record()) is False

    monkeypatch.setenv("RANK", "0")
    assert IsRank0Filter().filter(_record()) is True


def test_override_bypasses_filter(clean_rank_env, monkeypatch):
    monkeypatch.setenv("RANK", "3")
    assert IsRank0Filter().filter(_record(override_rank0_filter=True)) is True


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(self.format(record))


def _through_listener(records):
    """Run records through the queue handler and a listener."""
    capture = _Capture()
    capture.addFilter(FormatDictFilter())
    log_queue: queue.SimpleQueue = queue.SimpleQueue()
    listener = QueueListener(log_queue, capture, respect_handler_level=True)
    listener.start()
    handler = _SnapshotQueueHandler(log_queue)
    try:
        for record in records:
            handler.handle(record)
    finally:
        listener.stop()
    return capture.lines


def test_queue_handler_keeps_the_flat_metric_formatting():
    """``QueueHandler.prepare`` would stringify the message, leaving
    FormatDictFilter a str; downstream tooling greps the ``k=v`` form."""
    record = _record()
    record.msg = {"train": {"loss": 1.5, "step": 7}}

    (line,) = _through_listener([record])

    assert line == "train/loss=1.500, train/step=7"


def test_queue_handler_snapshots_the_metric_dict():
    """The listener formats on another thread, so a metrics dict reused
    across steps would otherwise print later values for this step."""
    metrics = {"train": {"loss": 1.5}}
    record = _record()
    record.msg = metrics

    handler = _SnapshotQueueHandler(queue.SimpleQueue())
    prepared = handler.prepare(record)
    metrics["train"]["loss"] = 99.0

    assert prepared.msg == {"train/loss": 1.5}


@pytest.fixture
def restore_logging():
    """Put the root and metric loggers back as the session found them."""
    root = logging.getLogger()
    metrics = logging.getLogger("speculators.metrics")
    saved = (list(root.handlers), list(metrics.handlers), metrics.propagate)
    yield
    for handler in metrics.handlers:
        handler.close()
    root.handlers, metrics.handlers, metrics.propagate = saved


def test_the_root_console_handler_renders_inline(restore_logging):
    """Everything but metrics renders on the calling thread, so a queue
    cannot still be holding a warning or a traceback at exit."""
    root = logging.getLogger()
    root.handlers = []

    setup_root_logger()

    assert root.handlers
    assert not any(isinstance(h, QueueHandler) for h in root.handlers)


def test_metrics_render_off_thread_and_skip_the_root(restore_logging, tmp_path):
    """Only the hot path is async. Without ``propagate=False`` the root would
    render every metric a second time, synchronously."""
    setup_metric_logger(loggers="", run_name="run", output_dir=str(tmp_path))

    metrics = logging.getLogger("speculators.metrics")
    console = [h for h in metrics.handlers if isinstance(h, _AsyncConsoleHandler)]

    assert len(console) == 1
    assert metrics.propagate is False


def test_the_rank_filter_runs_before_the_record_is_queued(monkeypatch, clean_rank_env):
    """With the filter on the listener's handler instead, every rank would
    copy, flatten and enqueue each metric only to discard it."""
    handler = _AsyncConsoleHandler()
    handler.addFilter(IsRank0Filter())
    prepared = []
    original = handler.prepare

    def spy(record):
        prepared.append(record)
        return original(record)

    monkeypatch.setattr(handler, "prepare", spy)

    try:
        monkeypatch.setenv("RANK", "1")
        handler.handle(_record())
        assert prepared == []

        monkeypatch.setenv("RANK", "0")
        handler.handle(_record())
        assert len(prepared) == 1
    finally:
        handler.close()


def test_closing_the_console_handler_drains_the_queue():
    """``logging.shutdown`` closes handlers at exit; queued metrics must print."""
    handler = _AsyncConsoleHandler()
    listener = handler._listener
    assert listener is not None
    capture = _Capture()
    capture.addFilter(FormatDictFilter())
    listener.handlers = (capture,)
    record = _record()
    record.msg = {"train": {"loss": 1.5}}

    handler.handle(record)
    handler.close()

    assert capture.lines == ["train/loss=1.500"]
    assert handler._listener is None


def test_profiler_measures_complete_accumulation_windows(monkeypatch):
    # Advance time for actual work, independently of the timer's mark calls.
    elapsed = 0.0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.25))

        def forward(self, document_ids, error_records, **_kwargs):
            advance(2)
            loss = self.weight.square()
            loss.register_hook(lambda gradient: (advance(3), gradient)[1])
            return None, loss, {}

    class Loader:
        batch_sampler = None

        def __len__(self):
            return 8

        def __iter__(self):
            for valid_tokens in [1, 2, 3, 4, 4, 4, 4, 4]:
                advance(1)
                yield {
                    "document_ids": torch.tensor(
                        [0] * valid_tokens + [-1] * (4 - valid_tokens)
                    ),
                    "error_records": 0,
                }

    monkeypatch.setattr(trainer_module.time, "perf_counter", lambda: elapsed)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a: advance(4))
    logged = []
    monkeypatch.setattr(
        trainer_module.metric_logger, "info", lambda record, **kw: logged.append(record)
    )

    trainer = Trainer.__new__(Trainer)
    trainer.model = cast("SpeculatorModel", Model())
    trainer.config = TrainerConfig(
        lr=0.01,
        num_epochs=1,
        save_path="unused",
        gradient_accumulation_steps=4,
        log_freq=1,
    )
    trainer.train_loader = cast("DataLoader", Loader())
    trainer.rank = 0
    trainer.local_rank = "cpu"  # type: ignore[assignment]
    trainer.device_type = "cpu"
    trainer.is_distributed = False
    trainer.global_step = 0
    trainer._total_training_steps = 2
    trainer.optimizers = [torch.optim.SGD(trainer.model.parameters(), lr=0.01)]
    trainer.schedulers = []
    optimizer_step = trainer._optimizers_step

    def timed_optimizer_step():
        advance(5)
        optimizer_step()

    monkeypatch.setattr(trainer, "_optimizers_step", timed_optimizer_step)
    trainer.train_epoch(0)

    assert trainer.global_step == 2
    assert len(logged) == 2
    for record, tokens in zip(logged, [10, 16], strict=True):
        profile = record["profile"]
        assert not any(isinstance(value, str) for value in profile.values())
        assert profile["fetch_ms"] == pytest.approx(4_000)
        assert profile["fwd_ms"] == pytest.approx(8_000)
        assert profile["bwd_ms"] == pytest.approx(12_000)
        assert profile["clip_ms"] == pytest.approx(4_000)
        assert profile["opt_ms"] == pytest.approx(5_000)
        assert profile["inter_step_ms"] == pytest.approx(0.0)
        assert profile["step_ms"] == pytest.approx(33_000)
        assert profile["tokens_per_s"] == pytest.approx(tokens / 33)


def test_step_timer_includes_inter_step_work_in_step_ms(monkeypatch):
    """Work between step i's ``opt`` and step i+1's ``start`` must be counted.

    Guards against loop-header prefetchers or post-``opt`` overhead hiding
    outside ``start .. opt`` and deflating ``profile/step_ms``.
    """
    elapsed = 0.0

    def advance(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.25))

        def forward(self, document_ids, error_records):
            advance(0.1)
            loss = self.weight.square()

            def _bwd_hook(gradient):
                advance(0.2)
                return gradient

            loss.register_hook(_bwd_hook)
            return None, loss, {}

    class Loader:
        batch_sampler = None

        def __len__(self):
            return 3

        def __iter__(self):
            for _ in range(3):
                advance(0.05)
                yield {
                    "document_ids": torch.tensor([0, 0, 0, 0]),
                    "error_records": 0,
                }

    monkeypatch.setattr(trainer_module.time, "perf_counter", lambda: elapsed)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a: advance(0.02))
    logged = []
    monkeypatch.setattr(
        trainer_module.metric_logger, "info", lambda record, **kw: logged.append(record)
    )

    trainer = Trainer.__new__(Trainer)
    trainer.model = cast("SpeculatorModel", Model())
    trainer.config = TrainerConfig(
        lr=0.01,
        num_epochs=1,
        save_path="unused",
        gradient_accumulation_steps=1,
        log_freq=1,
    )
    trainer.train_loader = cast("DataLoader", Loader())
    trainer.rank = 0
    trainer.local_rank = "cpu"  # type: ignore[assignment]
    trainer.device_type = "cpu"
    trainer.is_distributed = False
    trainer.global_step = 0
    trainer.optimizers = [torch.optim.SGD(trainer.model.parameters(), lr=0.01)]
    trainer.schedulers = []
    optimizer_step = trainer._optimizers_step

    def _timed_optimizer_step() -> None:
        advance(0.13)
        optimizer_step()

    monkeypatch.setattr(trainer, "_optimizers_step", _timed_optimizer_step)

    # Simulate 0.9s of inter-step work after ``opt`` (e.g. loop-header prefetch
    # or slow logging/callback).
    trainer.train_epoch(0, step_callback=lambda: advance(0.9))

    assert len(logged) == 3
    # Step 0 has no preceding ``opt`` boundary: 0.05 + 0.1 + 0.2 + 0.02 + 0.13 = 0.5s.
    assert logged[0]["profile"]["inter_step_ms"] == pytest.approx(0.0)
    assert logged[0]["profile"]["step_ms"] == pytest.approx(500.0)
    # Steps 1 and 2 include the 0.9s inter-step gap from the previous step.
    for record in logged[1:]:
        profile = record["profile"]
        assert profile["inter_step_ms"] == pytest.approx(900.0)
        assert profile["step_ms"] == pytest.approx(1_400.0)
        assert profile["tokens_per_s"] == pytest.approx(4 / 1.4)


def test_step_timer_does_not_bridge_across_unprofiled_steps(monkeypatch):
    """With ``log_freq > 1``, skipped steps must not inflate the next profile."""
    now = 0.0
    monkeypatch.setattr(trainer_module.time, "perf_counter", lambda: now)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)

    timer = trainer_module._StepTimer()

    def run_profiled_step(duration: float) -> dict:
        nonlocal now
        timer.reset(True)
        timer.mark("start")
        timer.mark("fetch_start")
        timer.mark("queue")
        timer.mark("pre_h2d")
        timer.mark("fetch")
        timer.mark("fwd")
        now += duration
        timer.mark("backward")
        timer.add_microbatch(torch.tensor([0, 0]))
        timer.mark("pre_clip")
        timer.mark("bwd")
        timer.mark("opt")
        profile = timer.profile()
        assert profile is not None
        return profile

    first = run_profiled_step(0.1)
    assert first["inter_step_ms"] == pytest.approx(0.0)
    assert first["step_ms"] == pytest.approx(100.0)
    # Calling profile() twice on the same step is idempotent.
    assert timer.profile() == first

    # Simulate an unprofiled step (log_freq > 1) that consumes 5 seconds.
    timer.reset(False)
    now += 5.0

    resumed = run_profiled_step(0.1)
    assert resumed["inter_step_ms"] == pytest.approx(0.0)
    assert resumed["step_ms"] == pytest.approx(100.0)


def test_step_timer_clears_boundary_after_mid_epoch_checkpoint(monkeypatch):
    """Mid-epoch checkpoint I/O must not inflate the following step's timing."""
    elapsed = 0.0

    def advance(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.25))

        def forward(self, document_ids, error_records):
            advance(0.1)
            return None, self.weight.square(), {}

    class Loader:
        batch_sampler = None

        def __len__(self):
            return 4

        def __iter__(self):
            for _ in range(4):
                yield {"document_ids": torch.tensor([0, 0]), "error_records": 0}

    monkeypatch.setattr(trainer_module.time, "perf_counter", lambda: elapsed)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    logged = []
    monkeypatch.setattr(
        trainer_module.metric_logger, "info", lambda record, **kw: logged.append(record)
    )

    trainer = Trainer.__new__(Trainer)
    trainer.model = cast("SpeculatorModel", Model())
    trainer.config = TrainerConfig(
        lr=0.01,
        num_epochs=1,
        save_path="unused",
        gradient_accumulation_steps=1,
        checkpoint_freq=0.25,
        save_best=False,
        log_freq=1,
    )
    trainer.train_loader = cast("DataLoader", Loader())
    trainer.rank = 0
    trainer.local_rank = "cpu"  # type: ignore[assignment]
    trainer.device_type = "cpu"
    trainer.is_distributed = False
    trainer.global_step = 0
    trainer.optimizers = [torch.optim.SGD(trainer.model.parameters(), lr=0.01)]
    trainer.schedulers = []
    saved_steps = []

    def fake_save_checkpoint(epoch, local_step=None):
        saved_steps.append(local_step)
        advance(50.0)

    monkeypatch.setattr(trainer, "maybe_save_checkpoint", fake_save_checkpoint)

    trainer.train_epoch(0)

    assert saved_steps == [1, 2, 3]
    assert len(logged) == 4
    for record in logged:
        assert record["profile"]["inter_step_ms"] == pytest.approx(0.0)
        assert record["profile"]["step_ms"] == pytest.approx(100.0)

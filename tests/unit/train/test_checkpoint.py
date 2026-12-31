import json
import os
import signal
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch.utils.data import DataLoader

from speculators.model import SpeculatorModel
from speculators.train.checkpointer import SingleGPUCheckpointer
from speculators.train.trainer import Trainer, TrainerConfig


def _make_minimal_trainer(tmp_path: Path, checkpoint_freq: int, save_best: bool):
    trainer = Trainer.__new__(Trainer)
    trainer.config = TrainerConfig(
        lr=1e-3,
        num_epochs=0,
        save_path=str(tmp_path),
        resume_from_checkpoint=False,
        checkpoint_freq=checkpoint_freq,
        save_best=save_best,
    )
    trainer.best_val_loss = float("inf")
    trainer.current_epoch = 0
    trainer.global_step = 0
    trainer.is_distributed = False
    trainer.rank = 0
    trainer.local_rank = 0
    trainer.resume_from_checkpoint = False
    trainer.train_loader = cast("DataLoader[Any]", [])
    trainer.val_loader = cast("DataLoader[Any]", [])
    trainer.checkpointer = SingleGPUCheckpointer(str(tmp_path))

    trainer.model = cast("SpeculatorModel", object())
    trainer.optimizers = cast("list[torch.optim.Optimizer]", [object()])
    trainer.schedulers = []
    return trainer


def test_previous_epoch_ignores_checkpoint_best(tmp_path: Path):
    (tmp_path / "0").mkdir()
    (tmp_path / "2").mkdir()
    (tmp_path / "checkpoint_best").symlink_to("0", target_is_directory=True)

    cp = SingleGPUCheckpointer(str(tmp_path))
    assert cp.previous_epoch == 2


def test_update_best_symlink_creates_and_updates(tmp_path: Path):
    (tmp_path / "1").mkdir()
    (tmp_path / "3").mkdir()

    cp = SingleGPUCheckpointer(str(tmp_path))
    cp.update_best_symlink(1)

    best_path = tmp_path / "checkpoint_best"
    assert best_path.exists()
    assert best_path.is_symlink()
    assert best_path.resolve() == (tmp_path / "1").resolve()

    cp.update_best_symlink(3)
    assert best_path.exists()
    assert best_path.is_symlink()
    assert best_path.resolve() == (tmp_path / "3").resolve()


def test_run_training_updates_checkpoint_best_among_saved_checkpoints_save_best_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    trainer = _make_minimal_trainer(tmp_path, checkpoint_freq=2, save_best=False)
    trainer.config = trainer.config._replace(num_epochs=4)

    saved_epochs = []
    val_losses = {
        0: 0.9,
        1: 0.6,
        2: 0.1,
        3: 0.7,
    }

    def fake_train_epoch(epoch: int):
        return None

    def fake_val_epoch(epoch: int):
        return {"loss_epoch": val_losses[epoch]}

    def fake_cp_save_checkpoint(_model, _opt, epoch: int, **_kwargs):
        saved_epochs.append(epoch)
        (tmp_path / str(epoch)).mkdir(exist_ok=True)

    trainer.train_epoch = fake_train_epoch
    trainer.val_epoch = fake_val_epoch
    monkeypatch.setattr(
        trainer.checkpointer, "save_checkpoint", fake_cp_save_checkpoint
    )
    monkeypatch.setattr(
        trainer.checkpointer,
        "save_scheduler_state_dict",
        lambda *_args, **_kwargs: None,
    )

    trainer.run_training()

    assert saved_epochs == [0, 1, 3]

    best_path = tmp_path / "checkpoint_best"
    assert best_path.exists()
    assert best_path.is_symlink()
    assert best_path.resolve() == (tmp_path / "1").resolve()
    assert trainer.best_val_loss == 0.6


@pytest.mark.parametrize(
    (
        "save_best",
        "checkpoint_freq",
        "expected_saved",
        "expected_remaining_dirs",
        "expected_best_target",
    ),
    [
        (False, 3, [0, 2], {"0", "2"}, "2"),
        (True, 3, [0, 1, 3], {"3"}, "3"),
    ],
)
def test_save_best_flag_changes_checkpoint_behavior(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    save_best: bool,
    checkpoint_freq: int,
    expected_saved: list[int],
    expected_remaining_dirs: set[str],
    expected_best_target: str,
):
    case_dir = tmp_path / ("save_best" if save_best else "save_freq")
    case_dir.mkdir()
    trainer = _make_minimal_trainer(
        case_dir, checkpoint_freq=checkpoint_freq, save_best=save_best
    )
    trainer.config = trainer.config._replace(num_epochs=4)

    saved_epochs: list[int] = []
    val_losses = {0: 0.9, 1: 0.8, 2: 0.85, 3: 0.7}

    trainer.train_epoch = lambda _epoch: None
    trainer.val_epoch = lambda epoch: {"loss_epoch": val_losses[epoch]}

    def fake_cp_save_checkpoint(_model, _opt, epoch: int, **_kwargs):
        saved_epochs.append(epoch)
        (case_dir / str(epoch)).mkdir(exist_ok=True)

    monkeypatch.setattr(
        trainer.checkpointer, "save_checkpoint", fake_cp_save_checkpoint
    )
    monkeypatch.setattr(
        trainer.checkpointer,
        "save_scheduler_state_dict",
        lambda *_args, **_kwargs: None,
    )

    trainer.run_training()

    assert saved_epochs == expected_saved

    remaining_dirs = {
        p.name for p in case_dir.iterdir() if p.is_dir() and p.name.isdigit()
    }
    assert remaining_dirs == expected_remaining_dirs

    best_path = case_dir / "checkpoint_best"
    assert best_path.exists()
    assert best_path.is_symlink()
    assert best_path.resolve() == (case_dir / expected_best_target).resolve()


def test_checkpoint_freq_flag_controls_saves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    trainer = _make_minimal_trainer(tmp_path, checkpoint_freq=3, save_best=False)
    trainer.config = trainer.config._replace(num_epochs=7)

    saved_epochs: list[int] = []
    val_losses = {0: 0.9, 1: 0.1, 2: 0.8, 3: 0.2, 4: 0.7, 5: 0.6, 6: 0.3}

    trainer.train_epoch = lambda _epoch: None
    trainer.val_epoch = lambda epoch: {"loss_epoch": val_losses[epoch]}

    def fake_cp_save_checkpoint(_model, _opt, epoch: int, **_kwargs):
        saved_epochs.append(epoch)
        (tmp_path / str(epoch)).mkdir(exist_ok=True)

    monkeypatch.setattr(
        trainer.checkpointer, "save_checkpoint", fake_cp_save_checkpoint
    )
    monkeypatch.setattr(
        trainer.checkpointer,
        "save_scheduler_state_dict",
        lambda *_args, **_kwargs: None,
    )

    trainer.run_training()

    assert saved_epochs == [0, 2, 5]

    best_path = tmp_path / "checkpoint_best"
    assert best_path.exists()
    assert best_path.is_symlink()
    assert best_path.resolve() == (tmp_path / "5").resolve()


def test_save_and_load_val_metrics(tmp_path: Path):
    cp = SingleGPUCheckpointer(str(tmp_path))

    # No file yet
    assert cp.load_best_val_loss() is None

    # Save val_metrics for epoch 0 and point checkpoint_best at it
    (tmp_path / "0").mkdir()
    cp.save_val_metrics(0, {"loss_epoch": 0.123456, "full_acc_0_epoch": 0.5})
    cp.update_best_symlink(0)
    assert cp.load_best_val_loss() == pytest.approx(0.123456)

    # Save better metrics for epoch 1 and update best
    (tmp_path / "1").mkdir()
    cp.save_val_metrics(1, {"loss_epoch": 0.05, "full_acc_0_epoch": 0.7})
    cp.update_best_symlink(1)
    assert cp.load_best_val_loss() == pytest.approx(0.05)


def test_best_val_loss_restored_on_resume(tmp_path: Path):
    (tmp_path / "4").mkdir()

    cp = SingleGPUCheckpointer(str(tmp_path))
    cp.save_val_metrics(4, {"loss_epoch": 0.42, "full_acc_0_epoch": 0.6})
    cp.update_best_symlink(4)

    trainer = Trainer.__new__(Trainer)
    trainer.resume_from_checkpoint = True
    trainer.is_distributed = False
    trainer.rank = 0
    trainer.local_rank = 0
    trainer.checkpointer = cp

    trainer.current_epoch = cp.previous_epoch + 1
    trainer.global_step = 0
    trainer.best_val_loss = float("inf")

    # Simulate the load that setup_trainer does
    saved = trainer.checkpointer.load_best_val_loss()
    if saved is not None:
        trainer.best_val_loss = saved

    assert trainer.best_val_loss == pytest.approx(0.42)


def test_graceful_shutdown_saves_interrupted_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    trainer = _make_minimal_trainer(tmp_path, checkpoint_freq=99, save_best=False)
    trainer.config = trainer.config._replace(num_epochs=4)

    saved_labels: list[int | str] = []

    def fake_train_epoch(epoch: int):
        if epoch == 2:
            os.kill(os.getpid(), signal.SIGINT)

    def fake_val_epoch(epoch: int):
        return {"loss_epoch": 0.5}

    def fake_cp_save_checkpoint(_model, _opt, epoch: int | str, **_kwargs):
        saved_labels.append(epoch)
        (tmp_path / str(epoch)).mkdir(exist_ok=True)

    trainer.train_epoch = fake_train_epoch
    trainer.val_epoch = fake_val_epoch
    monkeypatch.setattr(
        trainer.checkpointer, "save_checkpoint", fake_cp_save_checkpoint
    )
    monkeypatch.setattr(
        trainer.checkpointer,
        "save_scheduler_state_dict",
        lambda *_args, **_kwargs: None,
    )

    trainer.run_training()

    assert "interrupted" in saved_labels


def test_save_best_persists_training_state_for_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    trainer = _make_minimal_trainer(tmp_path, checkpoint_freq=1, save_best=True)
    trainer.global_step = 12

    def fake_cp_save_checkpoint(_model, _opt, epoch: int, **_kwargs):
        (tmp_path / str(epoch)).mkdir(exist_ok=True)

    monkeypatch.setattr(
        trainer.checkpointer, "save_checkpoint", fake_cp_save_checkpoint
    )

    trainer.maybe_update_best(0, {"loss_epoch": 0.4})

    state_path = tmp_path / "0" / "training_state.json"
    assert state_path.exists()
    state = json.loads(state_path.read_text())
    assert state["global_step"] == 12
    assert state["local_step"] == 0
    assert state["epoch"] == 0

    resume = _make_minimal_trainer(tmp_path, checkpoint_freq=1, save_best=True)
    resume.resume_from_checkpoint = True
    assert resume.checkpointer.previous_epoch == 0
    resume.setup_trainer()
    assert resume.global_step == 12
    assert resume.current_epoch == 1
    assert resume._resume_local_step == 0


# --- atomic save / crash safety (#1541) ---


def test_interrupted_resave_keeps_previous_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    epoch_dir = tmp_path / "0"
    epoch_dir.mkdir()
    (epoch_dir / "model.safetensors").write_bytes(b"old-weights")
    trainer = _make_minimal_trainer(tmp_path, checkpoint_freq=1, save_best=False)

    def interrupted_save(_model, _opt, epoch, dest=None):
        (Path(dest) / "model.safetensors").write_bytes(b"new-weights")
        raise RuntimeError("injected interruption")

    monkeypatch.setattr(trainer.checkpointer, "save_checkpoint", interrupted_save)
    with pytest.raises(RuntimeError, match="injected interruption"):
        trainer.maybe_save_checkpoint(0, local_step=20)

    # The live epoch directory was never touched and no staging dir remains.
    assert (epoch_dir / "model.safetensors").read_bytes() == b"old-weights"
    assert not (tmp_path / ".staging-0").exists()
    assert SingleGPUCheckpointer(str(tmp_path)).previous_epoch == 0


def test_recover_restores_checkpoint_when_promote_is_interrupted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    epoch_dir = tmp_path / "0"
    epoch_dir.mkdir()
    (epoch_dir / "model.safetensors").write_bytes(b"old-weights")
    trainer = _make_minimal_trainer(tmp_path, checkpoint_freq=1, save_best=False)

    def staged_save(_model, _opt, epoch, dest=None):
        (Path(dest) / "model.safetensors").write_bytes(b"new-weights")

    monkeypatch.setattr(trainer.checkpointer, "save_checkpoint", staged_save)

    real_replace = os.replace
    calls = 0

    def flaky_replace(source, destination):
        nonlocal calls
        calls += 1
        real_replace(source, destination)
        if calls == 1:
            # Crash after <epoch> was moved to .previous-<epoch>, before the
            # staging directory was promoted.
            raise RuntimeError("injected power loss")

    monkeypatch.setattr(os, "replace", flaky_replace)
    with pytest.raises(RuntimeError, match="injected power loss"):
        trainer.maybe_save_checkpoint(0, local_step=20)
    monkeypatch.setattr(os, "replace", real_replace)

    assert not epoch_dir.exists()
    assert (tmp_path / ".previous-0").is_dir()

    # A fresh checkpointer restores the last complete checkpoint.
    checkpointer = SingleGPUCheckpointer(str(tmp_path))
    assert checkpointer.previous_epoch == 0
    assert (epoch_dir / "model.safetensors").read_bytes() == b"old-weights"
    assert not (tmp_path / ".previous-0").exists()


def test_recover_removes_incomplete_staging_directory(tmp_path: Path):
    staging = tmp_path / ".staging-5"
    staging.mkdir()
    (staging / "model.safetensors").write_bytes(b"partial")

    checkpointer = SingleGPUCheckpointer(str(tmp_path))

    assert checkpointer.previous_epoch == -1
    assert not staging.exists()


def test_successful_resave_replaces_epoch_and_removes_previous(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    epoch_dir = tmp_path / "0"
    epoch_dir.mkdir()
    (epoch_dir / "model.safetensors").write_bytes(b"old-weights")
    trainer = _make_minimal_trainer(tmp_path, checkpoint_freq=1, save_best=False)

    def staged_save(_model, _opt, epoch, dest=None):
        (Path(dest) / "model.safetensors").write_bytes(b"new-weights")

    monkeypatch.setattr(trainer.checkpointer, "save_checkpoint", staged_save)
    trainer.maybe_save_checkpoint(0, local_step=5)

    assert (epoch_dir / "model.safetensors").read_bytes() == b"new-weights"
    assert (epoch_dir / "training_state.json").exists()
    assert not (tmp_path / ".staging-0").exists()
    assert not (tmp_path / ".previous-0").exists()


def test_recovery_barriers_on_every_rank_when_path_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A node-local save_path exists only on rank 0; every rank must barrier."""
    import speculators.train.checkpointer as checkpointer

    barriers: list[int] = []
    monkeypatch.setattr(checkpointer, "is_distributed", lambda: True)
    monkeypatch.setattr(checkpointer.dist, "barrier", lambda: barriers.append(1))
    for rank in (0, 1):
        barriers.clear()
        monkeypatch.setattr(checkpointer, "get_rank", lambda rank=rank: rank)
        checkpointer.SingleGPUCheckpointer(str(tmp_path / f"missing-{rank}"))
        assert barriers == [1], f"rank {rank} skipped the recovery barrier"

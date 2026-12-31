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

    def fake_cp_save_checkpoint(_model, _opt, epoch: int):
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

    def fake_cp_save_checkpoint(_model, _opt, epoch: int):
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

    def fake_cp_save_checkpoint(_model, _opt, epoch: int):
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

    def fake_cp_save_checkpoint(_model, _opt, epoch: int | str):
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

    def fake_cp_save_checkpoint(_model, _opt, epoch: int):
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


def _run_best_metric_epochs(monkeypatch, tmp_path, best_metric, val_metrics):
    trainer = _make_minimal_trainer(tmp_path, checkpoint_freq=1, save_best=True)
    trainer.config = trainer.config._replace(
        num_epochs=len(val_metrics), best_metric=best_metric
    )
    trainer.setup_trainer()

    def fake_cp_save_checkpoint(_model, _opt, epoch: int):
        (tmp_path / str(epoch)).mkdir(exist_ok=True)

    trainer.train_epoch = lambda epoch: None
    trainer.val_epoch = lambda epoch: val_metrics[epoch]
    monkeypatch.setattr(
        trainer.checkpointer, "save_checkpoint", fake_cp_save_checkpoint
    )
    monkeypatch.setattr(
        trainer.checkpointer,
        "save_scheduler_state_dict",
        lambda *_args, **_kwargs: None,
    )
    trainer.run_training()
    return trainer


# Loss is lowest at epoch 1, eal is highest at epoch 2.
_LOSS_AND_EAL = [
    {"loss_epoch": 0.9, "eal_epoch": 2.0},
    {"loss_epoch": 0.5, "eal_epoch": 2.5},
    {"loss_epoch": 0.6, "eal_epoch": 3.1},
    {"loss_epoch": 0.7, "eal_epoch": 3.0},
]


@pytest.mark.parametrize(
    ("best_metric", "expected_epoch", "expected_best"),
    [("loss", "1", 0.5), ("eal", "2", 3.1)],
)
def test_best_metric_selects_checkpoint_best(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    best_metric: str,
    expected_epoch: str,
    expected_best: float,
):
    trainer = _run_best_metric_epochs(monkeypatch, tmp_path, best_metric, _LOSS_AND_EAL)

    best_path = tmp_path / "checkpoint_best"
    assert best_path.resolve() == (tmp_path / expected_epoch).resolve()
    assert trainer.best_val_loss == expected_best
    # save_best keeps only the selected epoch
    assert {d.name for d in tmp_path.iterdir() if d.name.isdigit()} == {expected_epoch}


def test_best_metric_missing_from_validation_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    with pytest.raises(ValueError, match="accept_len_epoch"):
        _run_best_metric_epochs(
            monkeypatch, tmp_path, "accept_len", [{"loss_epoch": 0.5}]
        )


def test_best_metric_restored_on_resume(tmp_path: Path):
    (tmp_path / "2").mkdir()
    cp = SingleGPUCheckpointer(str(tmp_path))
    cp.save_val_metrics(2, {"loss_epoch": 0.6, "eal_epoch": 3.1}, best_metric="eal")
    cp.update_best_symlink(2)
    assert cp.load_best_val_loss("eal_epoch") == pytest.approx(3.1)

    trainer = _make_minimal_trainer(tmp_path, checkpoint_freq=1, save_best=True)
    trainer.config = trainer.config._replace(best_metric="eal")
    trainer.resume_from_checkpoint = True
    trainer.setup_trainer()
    assert trainer.best_val_loss == pytest.approx(3.1)

    # A later epoch with lower loss but lower eal must not replace it.
    trainer.maybe_update_best(3, {"loss_epoch": 0.4, "eal_epoch": 3.0})
    assert cp.read_best_epoch() == 2


def test_resume_with_changed_best_metric_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # Epoch 0 is crowned by loss; resuming with --best-metric eal must not
    # treat its eal as the best and later delete a better kept epoch.
    _run_best_metric_epochs(monkeypatch, tmp_path, "loss", _LOSS_AND_EAL[:1])
    before = sorted(d.name for d in tmp_path.iterdir())

    trainer = _make_minimal_trainer(tmp_path, checkpoint_freq=1, save_best=True)
    trainer.config = trainer.config._replace(best_metric="eal")
    trainer.resume_from_checkpoint = True
    with pytest.raises(ValueError, match="--best-metric loss.*--best-metric eal"):
        trainer.setup_trainer()
    assert sorted(d.name for d in tmp_path.iterdir()) == before
    assert trainer.checkpointer.read_best_epoch() == 0

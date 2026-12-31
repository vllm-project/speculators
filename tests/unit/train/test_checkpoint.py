import json
import os
import signal
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch.utils.data import DataLoader

from speculators.model import SpeculatorModel
from speculators.train.checkpointer import SingleGPUCheckpointer, atomic_torch_save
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

    def fake_cp_save_checkpoint(_model, _opt, epoch: int, scheduler=None):
        saved_epochs.append(epoch)
        (tmp_path / str(epoch)).mkdir(exist_ok=True)

    trainer.train_epoch = fake_train_epoch
    trainer.val_epoch = fake_val_epoch
    monkeypatch.setattr(
        trainer.checkpointer, "save_checkpoint", fake_cp_save_checkpoint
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

    def fake_cp_save_checkpoint(_model, _opt, epoch: int, scheduler=None):
        saved_epochs.append(epoch)
        (case_dir / str(epoch)).mkdir(exist_ok=True)

    monkeypatch.setattr(
        trainer.checkpointer, "save_checkpoint", fake_cp_save_checkpoint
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

    def fake_cp_save_checkpoint(_model, _opt, epoch: int, scheduler=None):
        saved_epochs.append(epoch)
        (tmp_path / str(epoch)).mkdir(exist_ok=True)

    monkeypatch.setattr(
        trainer.checkpointer, "save_checkpoint", fake_cp_save_checkpoint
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

    def fake_cp_save_checkpoint(_model, _opt, epoch: int | str, scheduler=None):
        saved_labels.append(epoch)
        (tmp_path / str(epoch)).mkdir(exist_ok=True)

    trainer.train_epoch = fake_train_epoch
    trainer.val_epoch = fake_val_epoch
    monkeypatch.setattr(
        trainer.checkpointer, "save_checkpoint", fake_cp_save_checkpoint
    )

    trainer.run_training()

    assert "interrupted" in saved_labels


def test_save_best_persists_training_state_for_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    trainer = _make_minimal_trainer(tmp_path, checkpoint_freq=1, save_best=True)
    trainer.global_step = 12

    def fake_cp_save_checkpoint(_model, _opt, epoch: int, scheduler=None):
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


class TestAtomicTorchSave:
    def test_roundtrip_and_no_temp_leftovers(self, tmp_path: Path):
        destination = tmp_path / "optimizer_0.pt"
        payload: dict[str, Any] = {"step": torch.tensor([3]), "lr": 0.1}

        atomic_torch_save(payload, destination)

        loaded = torch.load(destination, weights_only=False)
        assert torch.equal(loaded["step"], payload["step"])
        assert loaded["lr"] == payload["lr"]
        assert [p.name for p in tmp_path.iterdir()] == ["optimizer_0.pt"]

    def test_overwrites_existing_checkpoint(self, tmp_path: Path):
        destination = tmp_path / "scheduler_0.pt"
        torch.save({"version": 1}, destination)

        atomic_torch_save({"version": 2}, destination)

        assert torch.load(destination, weights_only=False) == {"version": 2}
        assert [p.name for p in tmp_path.iterdir()] == ["scheduler_0.pt"]

    def test_accepts_string_destination(self, tmp_path: Path):
        destination = tmp_path / "optimizer_1.pt"

        atomic_torch_save({"value": 7}, str(destination))

        assert torch.load(destination, weights_only=False) == {"value": 7}

    def test_failure_preserves_previous_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        destination = tmp_path / "optimizer_0.pt"
        torch.save({"version": 1}, destination)

        def crashing_save(_payload, stream):
            stream.write(b"partial")
            raise RuntimeError("simulated crash mid-save")

        monkeypatch.setattr(torch, "save", crashing_save)

        with pytest.raises(RuntimeError, match="simulated crash"):
            atomic_torch_save({"version": 2}, destination)

        # The previous checkpoint must remain intact and loadable, and the
        # partial temporary file must be cleaned up.
        assert torch.load(destination, weights_only=False) == {"version": 1}
        assert [p.name for p in tmp_path.iterdir()] == ["optimizer_0.pt"]


class _StubModel:
    """Minimal PreTrainedModel stand-in writing dummy weights and config."""

    dtype = torch.float32

    def __init__(self, fail: bool = False):
        self.fail = fail

    def state_dict(self):
        return {"weight": torch.zeros(2)}

    def save_pretrained(self, directory, state_dict=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model.safetensors").write_bytes(b"weights")
        (directory / "config.json").write_text(json.dumps({"dtype": "float32"}))
        if self.fail:
            raise RuntimeError("simulated crash mid-save")


def _make_optimizer() -> torch.optim.SGD:
    return torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)


class TestStagedEpochDir:
    def test_publishes_complete_epoch_dir(self, tmp_path: Path):
        cp = SingleGPUCheckpointer(str(tmp_path))
        (tmp_path / "train_command.txt").write_text("train command")
        optimizer = _make_optimizer()
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

        cp.save_checkpoint(
            cast("Any", _StubModel()), optimizer, epoch=0, scheduler=scheduler
        )

        epoch_dir = tmp_path / "0"
        assert (epoch_dir / "model.safetensors").read_bytes() == b"weights"
        config = json.loads((epoch_dir / "config.json").read_text())
        assert config["dtype"] == "bfloat16"
        assert torch.load(epoch_dir / "optimizer_state_dict.pt", weights_only=False)
        assert torch.load(epoch_dir / "scheduler_state_dict.pt", weights_only=False)
        assert (epoch_dir / "train_command.txt").read_text() == "train command"
        # No staging or backup residue next to the published epoch.
        assert sorted(p.name for p in tmp_path.iterdir()) == ["0", "train_command.txt"]

    def test_failed_save_leaves_previous_epoch_intact(self, tmp_path: Path):
        cp = SingleGPUCheckpointer(str(tmp_path))
        optimizer = _make_optimizer()
        cp.save_checkpoint(cast("Any", _StubModel()), optimizer, epoch=0)
        before = sorted(p.name for p in (tmp_path / "0").iterdir())

        with pytest.raises(RuntimeError, match="simulated crash"):
            cp.save_checkpoint(cast("Any", _StubModel(fail=True)), optimizer, epoch=1)

        assert not (tmp_path / "1").exists()
        assert sorted(p.name for p in (tmp_path / "0").iterdir()) == before
        assert [p.name for p in tmp_path.iterdir()] == ["0"]
        assert SingleGPUCheckpointer(str(tmp_path)).previous_epoch == 0

    def test_resave_overwrites_existing_epoch(self, tmp_path: Path):
        cp = SingleGPUCheckpointer(str(tmp_path))
        optimizer = _make_optimizer()
        cp.save_checkpoint(cast("Any", _StubModel()), optimizer, epoch=0)
        optimizer.param_groups[0]["lr"] = 0.2

        cp.save_checkpoint(cast("Any", _StubModel()), optimizer, epoch=0)

        loaded = torch.load(
            tmp_path / "0" / "optimizer_state_dict.pt", weights_only=False
        )
        assert loaded["param_groups"][0]["lr"] == 0.2
        assert [p.name for p in tmp_path.iterdir()] == ["0"]

    def test_failed_resave_restores_previous_epoch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        cp = SingleGPUCheckpointer(str(tmp_path))
        optimizer = _make_optimizer()
        cp.save_checkpoint(cast("Any", _StubModel()), optimizer, epoch=0)

        real_replace = os.replace

        def flaky_replace(src, dst):
            # Fail only the staging -> final publish rename, not the
            # final -> backup move or the backup -> final restore.
            if ".tmp-" in str(src) and Path(dst) == tmp_path / "0":
                raise OSError("simulated publish failure")
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", flaky_replace)
        with pytest.raises(OSError, match="simulated publish failure"):
            cp.save_checkpoint(cast("Any", _StubModel()), optimizer, epoch=0)

        assert [p.name for p in tmp_path.iterdir()] == ["0"]
        assert torch.load(
            tmp_path / "0" / "optimizer_state_dict.pt", weights_only=False
        )

    def test_resume_skips_staging_and_backup_dirs(self, tmp_path: Path):
        (tmp_path / "2").mkdir()
        staging = tmp_path / "7.tmp-deadbeef"
        staging.mkdir()
        (staging / "model.safetensors").write_bytes(b"partial")
        (tmp_path / "0.old-cafef00d").mkdir()

        assert SingleGPUCheckpointer(str(tmp_path)).previous_epoch == 2

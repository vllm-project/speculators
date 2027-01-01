"""Unit tests verifying max_steps stops both train_epoch and run_training."""

from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from speculators.model import SpeculatorModel
from speculators.train.checkpointer import SingleGPUCheckpointer
from speculators.train.trainer import Trainer, TrainerConfig


class _TinyLoader:
    def __init__(self, size: int):
        self.size = size
        self.batch_sampler = None

    def __len__(self) -> int:
        return self.size

    def __iter__(self):
        for idx in range(self.size):
            yield {
                "input_ids": torch.tensor([idx % 7], dtype=torch.long),
                "document_ids": torch.tensor([0], dtype=torch.long),
                "error_records": 0,
            }


class _CountingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))
        self.forward_calls = 0

    def forward(self, input_ids: torch.Tensor, **_kwargs: Any):
        self.forward_calls += 1
        loss = self.weight * input_ids.float().mean() + 1.0
        return None, loss, {"loss": loss.detach()}


def _make_trainer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    num_epochs: int,
    max_steps: int | None,
    batches_per_epoch: int,
    global_step: int = 0,
    current_epoch: int = 0,
) -> tuple[Trainer, _CountingModel, list[int], list[int], torch.optim.AdamW, Any]:
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    model = _CountingModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=max(num_epochs * batches_per_epoch, 1),
    )
    loader = _TinyLoader(batches_per_epoch)

    trainer = Trainer.__new__(Trainer)
    trainer.config = TrainerConfig(
        lr=1e-3,
        num_epochs=num_epochs,
        save_path=str(tmp_path),
        resume_from_checkpoint=False,
        checkpoint_freq=1,
        save_best=False,
        max_steps=max_steps,
        gradient_accumulation_steps=1,
        log_freq=1000,
        scheduler_type="linear",
        hidden_states_dtype=torch.bfloat16,
        total_seq_len=1,
    )
    trainer.best_val_loss = float("inf")
    trainer.current_epoch = current_epoch
    trainer.global_step = global_step
    trainer._resume_local_step = 0
    trainer._total_training_steps = max_steps or (num_epochs * batches_per_epoch)
    trainer.is_distributed = False
    trainer.rank = 0
    trainer.local_rank = "cpu"  # type: ignore[assignment]
    trainer.device_type = "cpu"
    trainer.train_loader = cast("DataLoader[Any]", loader)
    trainer.val_loader = cast("DataLoader[Any]", loader)
    trainer.model = cast("SpeculatorModel", model)
    trainer.optimizers = [optimizer]
    trainer.schedulers = [scheduler]
    trainer.checkpointer = SingleGPUCheckpointer(str(tmp_path))

    saved_epochs: list[int] = []
    validated_epochs: list[int] = []

    def fake_save_checkpoint(_model, _opt, epoch: int):
        saved_epochs.append(epoch)
        (tmp_path / str(epoch)).mkdir(exist_ok=True)

    def fake_val_epoch(epoch: int) -> dict[str, float]:
        validated_epochs.append(epoch)
        return {"loss_epoch": 1.0 / (epoch + 1)}

    trainer.checkpointer.save_checkpoint = fake_save_checkpoint  # type: ignore[method-assign]
    trainer.checkpointer.save_scheduler_state_dict = (  # type: ignore[method-assign]
        lambda *_args, **_kwargs: None
    )
    trainer.val_epoch = fake_val_epoch  # type: ignore[method-assign]
    return trainer, model, saved_epochs, validated_epochs, optimizer, scheduler


def test_run_training_stops_outer_epoch_loop_at_max_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Reaching max_steps finishes the current epoch and skips remaining epochs."""
    trainer, model, saved_epochs, validated_epochs, _opt, _sched = _make_trainer(
        monkeypatch,
        tmp_path,
        num_epochs=5,
        max_steps=2,
        batches_per_epoch=3,
    )

    trainer.run_training()

    assert trainer.global_step == 2
    assert model.forward_calls == 2
    assert saved_epochs == [0]
    assert validated_epochs == [0]


def test_run_training_stops_at_exact_epoch_boundary_max_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Hitting max_steps on the last batch of an epoch does not start the next."""
    trainer, model, saved_epochs, validated_epochs, _opt, _sched = _make_trainer(
        monkeypatch,
        tmp_path,
        num_epochs=4,
        max_steps=2,
        batches_per_epoch=2,
    )

    trainer.run_training()

    assert trainer.global_step == 2
    assert model.forward_calls == 2
    assert saved_epochs == [0]
    assert validated_epochs == [0]


def test_run_training_skips_when_max_steps_already_reached(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Resuming with global_step >= max_steps does not run any further epochs."""
    trainer, model, saved_epochs, validated_epochs, _opt, _sched = _make_trainer(
        monkeypatch,
        tmp_path,
        num_epochs=5,
        max_steps=2,
        batches_per_epoch=3,
        global_step=2,
        current_epoch=1,
    )

    trainer.run_training()

    assert trainer.global_step == 2
    assert model.forward_calls == 0
    assert saved_epochs == []
    assert validated_epochs == []


def test_train_epoch_does_not_step_past_max_steps_on_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Calling train_epoch when global_step >= max_steps executes zero steps."""
    trainer, model, _saved, _validated, _opt, scheduler = _make_trainer(
        monkeypatch,
        tmp_path,
        num_epochs=5,
        max_steps=2,
        batches_per_epoch=3,
        global_step=2,
        current_epoch=1,
    )
    initial_last_epoch = scheduler.last_epoch

    trainer.train_epoch(1)

    assert trainer.global_step == 2
    assert model.forward_calls == 0
    assert scheduler.last_epoch == initial_last_epoch

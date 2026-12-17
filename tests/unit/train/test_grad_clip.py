"""The trainer clips gradients to ``TrainerConfig.max_grad_norm``."""

from typing import cast

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from speculators.model import SpeculatorModel
from speculators.train.trainer import Trainer, TrainerConfig


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, document_ids, error_records):
        # loss = 3 * weight; with total_seq_len=1 the gradient is 3.0
        return None, 3.0 * self.weight, {}


class _Loader:
    batch_sampler = None

    def __len__(self):
        return 1

    def __iter__(self):
        yield {"document_ids": torch.zeros(4, dtype=torch.long), "error_records": 0}


def _run_one_step(monkeypatch, **config_kwargs) -> float:
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    model = _Model()
    trainer = Trainer.__new__(Trainer)
    trainer.model = cast("SpeculatorModel", model)
    trainer.config = TrainerConfig(
        lr=0.1,
        num_epochs=1,
        save_path="unused",
        log_freq=1,
        total_seq_len=1,  # the trainer divides the loss by this
        **config_kwargs,
    )
    trainer.train_loader = cast("DataLoader", _Loader())
    trainer.rank = 0
    trainer.local_rank = "cpu"  # type: ignore[assignment]
    trainer.device_type = "cpu"
    trainer.is_distributed = False
    trainer.global_step = 0
    trainer.optimizers = [torch.optim.SGD(trainer.model.parameters(), lr=0.1)]
    trainer.schedulers = []
    trainer.train_epoch(0)
    return model.weight.item()


@pytest.mark.parametrize(
    ("config_kwargs", "expected_grad"),
    [
        ({}, 1.0),  # default clips to 1.0
        ({"max_grad_norm": 0.5}, 0.5),
        ({"max_grad_norm": float("inf")}, 3.0),  # inf leaves the gradient alone
    ],
)
def test_train_step_clips_to_max_grad_norm(monkeypatch, config_kwargs, expected_grad):
    weight = _run_one_step(monkeypatch, **config_kwargs)
    # One SGD step: weight = 1.0 - lr * clipped_grad
    assert weight == pytest.approx(1.0 - 0.1 * expected_grad)

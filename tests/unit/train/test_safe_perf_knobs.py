"""Unit tests for the opt-in selective checkpoint, DDP tuning, and shutdown knobs."""

import json
from types import SimpleNamespace

import pytest
import torch

from speculators.train import trainer as trainer_mod
from speculators.train.graceful_shutdown import DEFAULT_SHUTDOWN_TIMEOUT
from speculators.train.trainer import (
    Trainer,
    apply_selective_checkpointing,
    ddp_kwargs_from_env,
)


class _CheckpointedModule:
    def __init__(self, enabled=True):
        self.gradient_checkpointing = enabled


class _Model:
    def __init__(self, n=4):
        self.layers = [_CheckpointedModule() for _ in range(n)]

    def named_modules(self):
        yield ("", self)
        for i, layer in enumerate(self.layers):
            yield (f"layers.{i}", layer)


def test_selective_checkpointing_disables_only_requested_indices():
    model = _Model()
    disabled, total = apply_selective_checkpointing(model, "1,3")
    assert (disabled, total) == (2, 4)
    assert [m.gradient_checkpointing for m in model.layers] == [
        True,
        False,
        True,
        False,
    ]


def test_selective_checkpointing_is_inert_by_default(monkeypatch):
    monkeypatch.delenv("TRAIN_UNCHECKPOINTED_LAYERS", raising=False)
    model = _Model()
    assert apply_selective_checkpointing(model) == (0, 0)
    assert all(m.gradient_checkpointing for m in model.layers)


def test_selective_checkpointing_reads_env(monkeypatch):
    monkeypatch.setenv("TRAIN_UNCHECKPOINTED_LAYERS", "0")
    model = _Model()
    assert apply_selective_checkpointing(model) == (1, 4)
    assert [m.gradient_checkpointing for m in model.layers] == [
        False,
        True,
        True,
        True,
    ]


@pytest.mark.parametrize("raw", ["abc", "-1", "1,abc"])
def test_selective_checkpointing_rejects_invalid_indices(raw):
    with pytest.raises(ValueError, match="TRAIN_UNCHECKPOINTED_LAYERS"):
        apply_selective_checkpointing(_Model(), raw)


def test_ddp_kwargs_from_env_default_is_empty(monkeypatch):
    for key in (
        "DDP_BUCKET_CAP_MB",
        "DDP_GRADIENT_AS_BUCKET_VIEW",
        "DDP_STATIC_GRAPH",
    ):
        monkeypatch.delenv(key, raising=False)
    assert ddp_kwargs_from_env() == {}


def test_ddp_kwargs_from_env_all_knobs():
    kwargs = ddp_kwargs_from_env(
        {
            "DDP_BUCKET_CAP_MB": "200",
            "DDP_GRADIENT_AS_BUCKET_VIEW": "1",
            "DDP_STATIC_GRAPH": "1",
        }
    )
    assert kwargs == {
        "bucket_cap_mb": 200,
        "gradient_as_bucket_view": True,
        "static_graph": True,
    }


@pytest.mark.parametrize("cap", ["0", "-5", "abc"])
def test_ddp_kwargs_rejects_invalid_bucket_cap(cap):
    with pytest.raises(ValueError, match="DDP_BUCKET_CAP_MB"):
        ddp_kwargs_from_env({"DDP_BUCKET_CAP_MB": cap})


def test_setup_model_ddp_forwards_tuning_kwargs(monkeypatch):
    captured = {}

    def fake_ddp(model, **kwargs):
        captured["kwargs"] = kwargs
        return model

    monkeypatch.setattr(trainer_mod, "DistributedDataParallel", fake_ddp)
    monkeypatch.setattr(
        trainer_mod.dist,
        "get_rank",
        lambda: 0,
        raising=False,
    )
    monkeypatch.setattr(
        trainer_mod.dist,
        "get_world_size",
        lambda: 2,
        raising=False,
    )
    monkeypatch.setattr(trainer_mod.dist, "barrier", lambda: None, raising=False)
    monkeypatch.setattr(
        trainer_mod.dist, "broadcast", lambda *a, **k: None, raising=False
    )
    monkeypatch.setenv("DDP_BUCKET_CAP_MB", "200")
    monkeypatch.setenv("DDP_GRADIENT_AS_BUCKET_VIEW", "1")
    monkeypatch.setenv("DDP_STATIC_GRAPH", "1")

    casts = []

    class _DummyModel:
        def to(self, target):
            casts.append(target)
            return self

        def parameters(self):
            return []

        def buffers(self):
            return []

    trainer = Trainer.__new__(Trainer)
    trainer.model = _DummyModel()
    trainer.local_rank = 0
    trainer.config = SimpleNamespace(hidden_states_dtype=torch.float32)
    trainer.checkpointer = SimpleNamespace(load_model_state_dict=lambda *a, **k: None)

    trainer._setup_model_ddp(load_checkpoint=False)

    assert casts == [0]
    assert captured["kwargs"] == {
        "broadcast_buffers": True,
        "bucket_cap_mb": 200,
        "gradient_as_bucket_view": True,
        "static_graph": True,
    }


def test_setup_model_ddp_bf16_masters(monkeypatch):
    captured = {}

    def fake_ddp(model, **kwargs):
        return model

    monkeypatch.setattr(trainer_mod, "DistributedDataParallel", fake_ddp)
    monkeypatch.setattr(trainer_mod.dist, "get_rank", lambda: 0, raising=False)
    monkeypatch.setattr(trainer_mod.dist, "get_world_size", lambda: 2, raising=False)
    monkeypatch.setattr(trainer_mod.dist, "barrier", lambda: None, raising=False)
    monkeypatch.setenv("TRAIN_BF16_MASTERS", "1")
    for key in (
        "DDP_BUCKET_CAP_MB",
        "DDP_GRADIENT_AS_BUCKET_VIEW",
        "DDP_STATIC_GRAPH",
    ):
        monkeypatch.delenv(key, raising=False)

    casts = []

    class _DummyModel:
        def to(self, target):
            casts.append(target)
            return self

        def parameters(self):
            return []

        def buffers(self):
            return []

    trainer = Trainer.__new__(Trainer)
    trainer.model = _DummyModel()
    trainer.local_rank = 0
    trainer.config = SimpleNamespace(hidden_states_dtype=torch.float32)
    trainer.checkpointer = SimpleNamespace(load_model_state_dict=lambda *a, **k: None)

    trainer._setup_model_ddp(load_checkpoint=False)
    assert casts == [0, torch.bfloat16]


def test_interrupted_checkpoint_writes_training_state(tmp_path):
    saved = []
    trainer = Trainer.__new__(Trainer)
    trainer.checkpointer = SimpleNamespace(
        path=tmp_path,
        save_checkpoint=lambda model, optimizers, epoch: saved.append(epoch),
    )
    trainer.model = None
    trainer.optimizers = []
    trainer.schedulers = []
    trainer.config = SimpleNamespace(
        save_best=False,
        checkpoint_freq=1,
        gradient_accumulation_steps=2,
    )
    trainer.is_distributed = False
    trainer.global_step = 7
    trainer._current_epoch = 0
    trainer._current_local_step = 5

    trainer.maybe_save_checkpoint("interrupted")

    assert saved == ["interrupted"]
    state = json.loads((tmp_path / "interrupted" / "training_state.json").read_text())
    assert state == {
        "epoch": 0,
        "local_step": 5,
        "global_step": 7,
        "gradient_accumulation_steps": 2,
    }


def test_shutdown_timeout_covers_large_rank0_saves():
    assert DEFAULT_SHUTDOWN_TIMEOUT == 600

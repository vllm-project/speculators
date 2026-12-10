"""Validation must not average in batches whose samples all failed generation."""

import inspect
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from speculators.losses import resolve_loss_config
from speculators.models.dspark.metrics import compute_metrics
from speculators.train import trainer as trainer_module
from speculators.train.recovery import RECOVERY_METADATA_KEY, RecoveryMetadata
from speculators.train.trainer import Trainer

SEQ_LEN, VOCAB = 8, 16

_metrics_fn = partial(
    compute_metrics,
    block_size=2,
    loss_config=resolve_loss_config('{"ce": 0.1, "tv": 0.9}', "eager"),
)
# A private generator keeps the global RNG untouched for other tests.
_gen = torch.Generator().manual_seed(0)
_LOGITS = torch.randn(1, SEQ_LEN, VOCAB, generator=_gen)
_TARGETS = torch.randn(1, SEQ_LEN, VOCAB, generator=_gen)
_CONFIDENCE = torch.randn(1, SEQ_LEN, generator=_gen)


class _Model:
    def __init__(self, forward: Callable):
        self.forward = forward
        self.calls = 0

    def __call__(self, loss_mask, **_kwargs):
        self.calls += 1
        return self.forward(loss_mask)

    def eval(self):
        pass


def _dspark_forward(loss_mask):
    # Same draft outputs for every batch; only the loss mask differs.
    loss, metrics = _metrics_fn(_LOGITS, _TARGETS, _CONFIDENCE, loss_mask.float())
    return None, loss, metrics


def _eagle3_forward(loss_mask):
    # Like eagle3/core.py: a masked-mean loss and loss_total=1 for every batch.
    loss = torch.tensor(1.5 if loss_mask.any() else 0.0)
    return None, loss, {"loss_sum": loss.clone(), "loss_total": torch.ones(())}


def _unpaired_forward(loss_mask):
    # Like MTP's loss_step_{step}: a per-batch value with no _sum/_total pair.
    value = torch.tensor(2.0 if loss_mask.any() else 0.0)
    return None, value, {"loss_step_0": value}


_model = _Model(_dspark_forward)


class _Loader(list):
    batch_sampler = None


def _real_batch():
    return {"loss_mask": torch.ones(1, SEQ_LEN, dtype=torch.bool)}


def _empty_batch():
    # What collate returns when every sample in the batch failed generation.
    return {
        "loss_mask": torch.zeros(1, SEQ_LEN, dtype=torch.bool),
        RECOVERY_METADATA_KEY: RecoveryMetadata(failure_count=1, locally_empty=True),
    }


def _val_epoch(batches, model=_model, is_distributed=False):
    trainer = SimpleNamespace(
        val_loader=_Loader(batches),
        model=model,
        rank=1,  # skip the rank-0 progress bar
        local_rank="cpu",
        device_type="cpu",
        is_distributed=is_distributed,
        global_step=0,
        config=SimpleNamespace(
            hidden_states_dtype=torch.bfloat16, val_call_kwargs=None
        ),
        _maybe_val_sync=lambda _index: None,
    )
    # Unwrap torch.no_grad; gradients are irrelevant here.
    return inspect.unwrap(Trainer.val_epoch)(trainer, 0)


@pytest.mark.parametrize("forward", [_dspark_forward, _eagle3_forward])
def test_empty_batches_do_not_lower_validation_loss(forward):
    model = _Model(forward)
    real_only = _val_epoch([_real_batch() for _ in range(4)], model=model)
    with_empty = _val_epoch(
        [_real_batch() for _ in range(4)] + [_empty_batch() for _ in range(4)],
        model=model,
    )

    assert real_only["loss_epoch"] > 0
    assert with_empty["loss_epoch"] == pytest.approx(real_only["loss_epoch"])


@pytest.mark.parametrize("forward", [_dspark_forward, _eagle3_forward])
def test_validation_with_no_data_returns_none(forward):
    batches = [_empty_batch() for _ in range(4)]
    assert _val_epoch(batches, model=_Model(forward)) is None


def test_unpaired_metric_is_averaged_over_non_empty_batches():
    metrics = _val_epoch(
        [_real_batch(), _empty_batch()], model=_Model(_unpaired_forward)
    )

    assert metrics["loss_step_0_epoch"] == pytest.approx(2.0)


def _reduce_with_other_rank(monkeypatch, other_rank):
    """Patch the cross-rank sum to add *other_rank*'s accumulated metrics."""
    calls = []

    def fake_reduce(metrics):
        calls.append(dict(metrics))
        other = other_rank(metrics)
        return {k: v + other.get(k, torch.zeros_like(v)) for k, v in metrics.items()}

    monkeypatch.setattr(trainer_module, "_all_reduce_metrics", fake_reduce)
    return calls


def _counted(n):
    return {trainer_module._COUNTED_BATCHES_KEY: torch.tensor(n, dtype=torch.int64)}


def test_no_data_on_every_rank_returns_none_on_each(monkeypatch):
    # The decision uses the reduced count, so every rank returns the same thing
    # and nobody skips the collective. The other rank also had no data.
    calls = _reduce_with_other_rank(monkeypatch, dict)
    model = _Model(_dspark_forward)

    assert _val_epoch([_empty_batch()], model=model, is_distributed=True) is None
    # This rank still ran the forward and joined the reduction.
    assert model.calls == 1
    assert len(calls) == 1


def test_other_rank_data_is_counted_when_this_rank_is_empty(monkeypatch):
    # This rank has only an empty batch; the other rank had one real batch.
    other = {**_dspark_forward(_real_batch()["loss_mask"])[2], **_counted(1)}
    _reduce_with_other_rank(monkeypatch, lambda _metrics: other)

    metrics = _val_epoch([_empty_batch()], is_distributed=True)
    expected = _val_epoch([_real_batch()])

    assert metrics["loss_epoch"] == pytest.approx(expected["loss_epoch"])


def test_unpaired_metric_divides_by_global_non_empty_count(monkeypatch):
    # This rank: two real batches (2.0 each) and one empty. Other rank: one real
    # batch with value 8.0. Reduced: (2 + 2 + 8) / 3 non-empty batches = 4.0.
    other = {"loss_step_0": torch.tensor(8.0), **_counted(1)}
    _reduce_with_other_rank(monkeypatch, lambda _metrics: other)

    batches = [_real_batch(), _real_batch(), _empty_batch()]
    metrics = _val_epoch(batches, model=_Model(_unpaired_forward), is_distributed=True)

    assert metrics["loss_step_0_epoch"] == pytest.approx(4.0)

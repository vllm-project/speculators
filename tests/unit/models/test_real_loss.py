"""Unit tests for the REAL expected-acceptance-length drafter."""

import json
import tempfile

import pytest
import torch
from torch import nn
from transformers import Qwen3Config

from speculators import (
    SpeculatorModel,
    SpeculatorModelConfig,
    SpeculatorsConfig,
    VerifierConfig,
)
from speculators.models.real_loss import (
    RealLossDraftModel,
    RealLossSpeculatorConfig,
)
from speculators.models.real_loss.metrics import compute_real_loss_metrics
from speculators.proposals import GreedyTokenProposalConfig

VOCAB = 256
HIDDEN = 64


def _tiny_config(**overrides) -> RealLossSpeculatorConfig:
    kwargs = {
        "transformer_layer_config": Qwen3Config(
            hidden_size=HIDDEN,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=VOCAB,
            _attn_implementation="eager",
            attention_dropout=0.0,
        ),
        "draft_vocab_size": VOCAB,
        "block_size": 4,
        "aux_hidden_state_layer_ids": [0, 1],
        "mask_token_id": 0,
        "speculators_config": SpeculatorsConfig(
            algorithm="real_loss",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=None, architectures=[]),
        ),
    }
    kwargs.update(overrides)
    return RealLossSpeculatorConfig(**kwargs)


def _tiny_model(seed: int = 0) -> RealLossDraftModel:
    torch.manual_seed(seed)
    model = RealLossDraftModel(_tiny_config()).float()
    with torch.no_grad():
        for weight in (
            model.embed_tokens.weight,
            model.lm_head.weight,
            model.verifier_lm_head.weight,
        ):
            nn.init.normal_(weight, std=0.02)
    return model


def _batch(total_seq_len: int = 32, seed: int = 7) -> dict:
    generator = torch.Generator().manual_seed(seed)
    return {
        "hidden_states": torch.randn(1, total_seq_len, 2 * HIDDEN, generator=generator),
        "input_ids": torch.randint(0, VOCAB, (1, total_seq_len), generator=generator),
        "loss_mask": torch.ones(1, total_seq_len),
        "verifier_last_hidden_states": torch.randn(
            1, total_seq_len, HIDDEN, generator=generator
        ),
        "document_ids": torch.zeros(1, total_seq_len, dtype=torch.long),
        "position_ids": torch.arange(total_seq_len).unsqueeze(0),
    }


def test_registration_resolves_new_classes():
    assert SpeculatorModelConfig.get_class("real_loss") is RealLossSpeculatorConfig
    assert SpeculatorModel.get_class("real_loss") is RealLossDraftModel


def test_config_round_trip_preserves_real_fields():
    config = _tiny_config(
        real_loss_lambda=0.75,
        real_ce_weight=0.25,
        real_temperature=0.8,
        real_rao_blackwell=False,
    )
    reloaded = SpeculatorModelConfig.from_dict(
        json.loads(json.dumps(config.to_dict()))
    )
    assert isinstance(reloaded, RealLossSpeculatorConfig)
    assert reloaded.speculators_model_type == "real_loss"
    assert reloaded.real_loss_lambda == pytest.approx(0.75)
    assert reloaded.real_ce_weight == pytest.approx(0.25)
    assert reloaded.real_temperature == pytest.approx(0.8)
    assert reloaded.real_rao_blackwell is False


def test_forward_returns_finite_loss_and_metrics():
    model = _tiny_model()
    _, loss, metrics = model(**_batch(), max_anchors=4)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    for key in (
        "loss_sum",
        "loss_total",
        "eal_j_branch_sum",
        "eal_j_branch_total",
        "eal_j_wtv_sum",
        "eal_j_wtv_total",
        "ce_loss_sum",
        "real_loss_sum",
        "eal_sum",
        "eal_total",
    ):
        assert key in metrics
        assert torch.isfinite(metrics[key])


def test_branch_estimator_matches_paper_counterexample():
    """The two-step counterexample has J2 = 0.86 + 0.20*theta; WTV has the
    opposite gradient at theta = 0.5."""

    def log_probs(values):
        return torch.log(torch.tensor(values))

    theta = torch.tensor(0.0, requires_grad=True)
    q1 = log_probs([0.8, 0.2])
    p1 = log_probs([0.4, 0.6])
    p2 = {"A": log_probs([0.9, 0.1]), "B": log_probs([0.1, 0.9])}
    q2 = torch.stack([theta, theta * 0.0])
    windows = [(0, 0, 18), (0, 1, 2), (1, 0, 3), (1, 1, 27)]
    logits, targets, ids = [], [], []
    for first, second, count in windows:
        branch = "A" if first == 0 else "B"
        for _ in range(count):
            logits.extend([q1, q2])
            targets.extend([p1, p2[branch]])
            ids.extend([first, second])
    token_ids = torch.tensor(ids).unsqueeze(0)
    loss, metrics = compute_real_loss_metrics(
        torch.stack(logits).unsqueeze(0),
        torch.stack(targets).unsqueeze(0),
        token_ids,
        torch.ones_like(token_ids),
        2,
        sample_from_anchor=True,
        real_loss_lambda=1.0,
        real_ce_weight=0.0,
    )
    assert float(loss.detach()) == pytest.approx(1.0 - 0.96 / 2, abs=1e-5)
    assert float(metrics["eal_j_branch_sum"] / metrics["eal_j_branch_total"]) == (
        pytest.approx(0.96, abs=1e-5)
    )
    loss.backward()
    assert theta.grad is not None
    assert theta.grad.item() == pytest.approx(-0.025, abs=1e-5)


def test_cpu_synthetic_smoke_training_converges_and_round_trips():
    model = _tiny_model(seed=0)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert params
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    batch = _batch()

    torch.manual_seed(123)
    model.train()
    optimizer.zero_grad()
    _, initial_loss, _ = model(**batch, max_anchors=4)
    initial_loss.backward()
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in params
        if parameter.grad is not None
    )
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in params
    )
    optimizer.step()

    losses = [float(initial_loss.detach())]
    for _ in range(29):
        torch.manual_seed(123)
        optimizer.zero_grad()
        _, loss, _ = model(**batch, max_anchors=4)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))

    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < losses[0]
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in params
        if parameter.grad is not None
    )

    with tempfile.TemporaryDirectory() as save_dir:
        model.save_pretrained(save_dir)
        loaded = SpeculatorModel.from_pretrained(save_dir)
    assert isinstance(loaded, RealLossDraftModel)
    assert loaded.config.speculators_model_type == "real_loss"
    torch.testing.assert_close(
        loaded.layers[0].self_attn.q_proj.weight,
        model.layers[0].self_attn.q_proj.weight,
    )

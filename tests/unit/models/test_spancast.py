"""Unit and CPU synthetic smoke tests for the Spancast drafter."""

import json
import tempfile

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from speculators import (
    SpeculatorModel,
    SpeculatorModelConfig,
    SpeculatorsConfig,
    VerifierConfig,
)
from speculators.models.spancast import SpancastDraftModel, SpancastSpeculatorConfig
from speculators.models.spancast.core import GroupedStateChannel, NullKeyAttention
from speculators.proposals import GreedyTokenProposalConfig

HIDDEN = 64
VOCAB = 256


def _transformer_config(num_hidden_layers: int = 2) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=128,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=VOCAB,
    )


def _speculators_config() -> SpeculatorsConfig:
    return SpeculatorsConfig(
        algorithm="spancast",
        proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=4)],
        default_proposal_method="greedy",
        verifier=VerifierConfig(name_or_path=None, architectures=[]),
    )


def _config(**overrides) -> SpancastSpeculatorConfig:
    kwargs = {
        "transformer_layer_config": _transformer_config(),
        "draft_vocab_size": VOCAB,
        "span_horizon": 4,
        "prefix_layers": 1,
        "num_decoder_cells": 2,
        "depth_stage0": 2,
        "depth_path": 1,
        "depth_branch": 1,
        "branch_width": 2,
        "num_prefix_positions": 4,
        "gsc_groups": 4,
        "gsc_group_width": 16,
        "num_attention_heads": 4,
        "num_decoder_heads": 4,
        "speculators_config": _speculators_config(),
    }
    kwargs.update(overrides)
    return SpancastSpeculatorConfig(**kwargs)


def _batch(seq_len: int = 40):
    pattern = (torch.arange(seq_len) * 7 + 3) % 11
    input_ids = pattern.unsqueeze(0).long()
    document_ids = torch.zeros(1, seq_len, dtype=torch.long)
    loss_mask = torch.ones(1, seq_len, dtype=torch.bool)
    return input_ids, document_ids, loss_mask


class TestRegistration:
    def test_config_registered(self):
        assert SpeculatorModelConfig.registry["spancast"] is SpancastSpeculatorConfig

    def test_model_registered(self):
        assert SpeculatorModel.registry["spancast"] is SpancastDraftModel

    def test_module_exports(self):
        from speculators.models import SpancastDraftModel as Exported

        assert Exported is SpancastDraftModel


class TestConfigRoundTrip:
    def test_dict_round_trip(self):
        config = _config()
        dumped = config.to_dict()
        assert dumped["speculators_model_type"] == "spancast"
        assert dumped["span_horizon"] == 4
        assert dumped["gsc_groups"] == 4
        reloaded = SpeculatorModelConfig.from_dict(dumped)
        assert isinstance(reloaded, SpancastSpeculatorConfig)
        assert reloaded.span_horizon == 4
        assert reloaded.num_decoder_cells == 2
        assert reloaded.gsc_group_width == 16
        assert reloaded.draft_vocab_size == VOCAB

    def test_json_round_trip(self):
        config = _config()
        payload = json.loads(json.dumps(config.to_dict()))
        reloaded = SpancastSpeculatorConfig.model_validate(payload)
        assert reloaded.speculators_model_type == "spancast"
        assert reloaded.prefix_layers == 1
        assert reloaded.hidden_size == HIDDEN
        assert reloaded.vocab_size == VOCAB


class TestForward:
    def test_forward_shapes_and_metrics(self):
        model = SpancastDraftModel(_config())
        input_ids, document_ids, loss_mask = _batch()
        draft_tokens, loss, metrics = model(
            input_ids=input_ids, document_ids=document_ids, loss_mask=loss_mask
        )
        assert draft_tokens and draft_tokens[0].shape == (4, 4)
        assert loss.ndim == 0 and torch.isfinite(loss)
        for key in ("loss", "loss_sum", "loss_total", "loss_pref", "loss_blk"):
            assert key in metrics
            assert torch.isfinite(metrics[key])

    def test_forward_with_packed_documents(self):
        model = SpancastDraftModel(_config())
        seq_len = 40
        input_ids, _, loss_mask = _batch(seq_len)
        document_ids = torch.zeros(1, seq_len, dtype=torch.long)
        document_ids[:, seq_len // 2 :] = 1
        _, loss, _ = model(
            input_ids=input_ids, document_ids=document_ids, loss_mask=loss_mask
        )
        assert torch.isfinite(loss)

    def test_gsc_state_is_unit_rms(self):
        gsc = GroupedStateChannel(
            width=32, groups=4, group_width=8, eps=1e-6, kappa=1.0
        )
        x = torch.randn(1, 12, 32)
        _, state = gsc.forward_sequence(x)
        rms = state.pow(2).mean(dim=-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-2)

    def test_null_key_prefix_attention_is_finite(self):
        attn = NullKeyAttention(
            width=32, heads=4, eps=1e-6, rope_base=10000.0,
            phase_scale=0.5, null_bias_init=-4.0, gamma_init=1.0,
        )
        x = torch.randn(1, 10, 32)
        pos = torch.arange(10).unsqueeze(0)
        docs = torch.zeros(1, 10, dtype=torch.long)
        out = attn.forward_prefix(x, pos, docs)
        assert out.shape == x.shape
        assert torch.isfinite(out).all()


class TestSyntheticSmokeTraining:
    def test_thirty_step_training_converges(self):
        torch.manual_seed(0)
        model = SpancastDraftModel(
            _config(span_horizon=3, num_prefix_positions=4, depth_stage0=1,
                    num_decoder_cells=1, branch_width=2)
        )
        model.train()
        input_ids, document_ids, loss_mask = _batch(32)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)

        losses: list[float] = []
        for _ in range(30):
            optimizer.zero_grad()
            _, loss, _ = model(
                input_ids=input_ids, document_ids=document_ids, loss_mask=loss_mask
            )
            assert torch.isfinite(loss)
            loss.backward()
            finite_grads = [
                p.grad for p in model.parameters()
                if p.requires_grad and p.grad is not None
            ]
            assert finite_grads
            assert all(torch.isfinite(g).all() for g in finite_grads)
            assert any(g.abs().sum() > 0 for g in finite_grads)
            optimizer.step()
            losses.append(float(loss.detach()))

        assert all(torch.isfinite(torch.tensor(losses)))
        assert losses[-1] < losses[0]

        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            reloaded = SpancastDraftModel.from_pretrained(tmp)
            assert isinstance(reloaded, SpancastDraftModel)
            _, reloaded_loss, _ = reloaded(
                input_ids=input_ids, document_ids=document_ids, loss_mask=loss_mask
            )
            assert torch.isfinite(reloaded_loss)

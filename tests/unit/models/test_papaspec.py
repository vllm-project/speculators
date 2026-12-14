"""Unit tests for the PaPaSpec (parallel-parallel speculative) drafter."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from safetensors.torch import load_file
from transformers import Qwen3Config

from speculators import SpeculatorModel, SpeculatorModelConfig
from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.models.papaspec import PaPaSpecDraftModel, PaPaSpecSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig

if TYPE_CHECKING:
    from pathlib import Path

VOCAB_SIZE = 256
BLOCK_SIZE = 4
NUM_TARGET_LAYERS = 2
TARGET_LAYER_IDS = [0, 1]


def _speculators_config() -> SpeculatorsConfig:
    return SpeculatorsConfig(
        algorithm="papaspec",
        proposal_methods=[
            GreedyTokenProposalConfig(speculative_tokens=BLOCK_SIZE - 1)
        ],
        default_proposal_method="greedy",
        verifier=VerifierConfig(name_or_path=None, architectures=[]),
    )


def _make_config(**overrides) -> PaPaSpecSpeculatorConfig:
    tl_config = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=VOCAB_SIZE,
        _attn_implementation="eager",  # type: ignore[call-arg]
    )
    kwargs = {
        "transformer_layer_config": tl_config,
        "draft_vocab_size": VOCAB_SIZE,
        "block_size": BLOCK_SIZE,
        "aux_hidden_state_layer_ids": TARGET_LAYER_IDS,
        "mask_token_id": 0,
        "sample_from_anchor": False,
        "num_loops": 2,
        "depth_causal_rho": 0.9,
        "speculators_config": _speculators_config(),
    }
    kwargs.update(overrides)
    return PaPaSpecSpeculatorConfig(**kwargs)


def _init_verifier_owned(model: PaPaSpecDraftModel) -> None:
    """Replace the NaN placeholders that ``load_verifier_weights`` normally fills."""
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.copy_(torch.randn_like(parameter) * 0.02)
        model.verifier_norm.weight.fill_(1.0)
        model.embed_tokens.weight.normal_(0, 0.2)
        # A frozen verifier head whose first eight rows select an easy target token.
        weight = torch.zeros(VOCAB_SIZE, 64)
        for token in range(8):
            weight[token, token] = 10.0
        weight[8:] = torch.randn(VOCAB_SIZE - 8, 64) * 0.01
        model.verifier_lm_head.weight.copy_(weight)
        model.lm_head.weight.copy_(weight)


def _make_model(**overrides) -> PaPaSpecDraftModel:
    torch.manual_seed(0)
    model = PaPaSpecDraftModel(_make_config(**overrides)).float()
    _init_verifier_owned(model)
    return model


def _batch() -> dict[str, torch.Tensor]:
    total_seq_len = 32
    token_ids = (torch.arange(total_seq_len) * 3) % 8
    verifier_hidden = torch.zeros(1, total_seq_len, 64)
    verifier_hidden[0, torch.arange(total_seq_len), token_ids] = 1.0
    return {
        "hidden_states": torch.cat([verifier_hidden, verifier_hidden], dim=-1),
        "input_ids": token_ids.unsqueeze(0),
        "loss_mask": torch.ones(1, total_seq_len),
        "verifier_last_hidden_states": verifier_hidden,
        "document_ids": torch.zeros(1, total_seq_len, dtype=torch.long),
        "position_ids": torch.arange(total_seq_len).unsqueeze(0),
    }


class TestRegistration:
    def test_config_registered(self):
        assert SpeculatorModelConfig.registry["papaspec"] is PaPaSpecSpeculatorConfig

    def test_model_registered(self):
        assert SpeculatorModel.registry["papaspec"] is PaPaSpecDraftModel

    def test_exported_from_models_package(self):
        import speculators.models as models

        assert models.PaPaSpecDraftModel is PaPaSpecDraftModel
        assert models.PaPaSpecSpeculatorConfig is PaPaSpecSpeculatorConfig


class TestConfig:
    def test_defaults(self):
        config = _make_config()
        assert config.speculators_model_type == "papaspec"
        assert config.architectures == ["PaPaSpecDraftModel"]
        assert config.num_loops == 2
        assert config.depth_causal_rho == 0.9

    def test_round_trip(self):
        config = _make_config(num_loops=4, loop_start_layer=0, loop_end_layer=0)
        recreated = PaPaSpecSpeculatorConfig(**config.to_dict())

        assert isinstance(recreated, PaPaSpecSpeculatorConfig)
        assert recreated.speculators_model_type == "papaspec"
        assert recreated.num_loops == 4
        assert recreated.loop_start_layer == 0
        assert recreated.loop_end_layer == 0
        assert recreated.depth_causal_rho == config.depth_causal_rho
        assert recreated.target_vocab_size == VOCAB_SIZE

    def test_base_class_validation_resolves_subclass(self):
        config = _make_config()
        recreated = SpeculatorModelConfig.model_validate(config.model_dump())
        assert isinstance(recreated, PaPaSpecSpeculatorConfig)


class TestForward:
    def test_shapes_loss_and_metrics(self):
        model = _make_model()
        model.train()
        output, loss, metrics = model(
            **_batch(),
            max_anchors=4,
            loss_config=resolve_loss_config("kl_div", "eager"),
        )

        assert output is None
        assert loss.ndim == 0
        assert torch.isfinite(loss)
        assert loss > 0
        for key in ("loss_sum", "loss_total", "eal_sum", "eal_total"):
            assert key in metrics
        assert torch.isfinite(metrics["loss_sum"])

    def test_depth_causal_mask_and_layer_mixing(self):
        model = _make_model()
        mask = model._build_verification_mask(
            torch.tensor([8, 16]),
            torch.ones(1, 32),
            torch.zeros(1, 32, dtype=torch.long),
            32,
            rho=0.9,
        )
        assert mask.shape == (32,)
        assert mask.dtype == torch.bool
        # Verification windows sit strictly before each anchor and never reach
        # further back than one block.
        assert not mask[16:].any()
        assert not mask[:5].any()

        latents = torch.randn(1, 32, NUM_TARGET_LAYERS * 64)
        verification = torch.zeros(1, 32, dtype=torch.bool)
        verification[:, 7] = True
        shallow = model.backbone.mix_conditioning(latents, verification, 0)
        deep = model.backbone.mix_conditioning(latents, verification, 1)
        assert shallow.shape == (1, 32, 64)
        # Past the selected depth all layers reduce to the same prefix mix.
        assert torch.allclose(
            model.backbone.mix_conditioning(latents, None, 0)[:, 7],
            model.backbone.mix_conditioning(latents, None, 1)[:, 7],
        )
        assert not torch.allclose(shallow[:, 7], deep[:, 7])

    def test_looping_schedule_repeats_middle_block(self):
        model = _make_model()
        assert model.backbone.loop_indices(1) == [0]
        assert model.backbone.loop_indices(2) == [0, 0]


class TestSyntheticTraining:
    def test_cpu_smoke_training_converges_and_round_trips(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        model = _make_model()
        model.train()
        batch = _batch()
        loss_config = resolve_loss_config("kl_div", "eager")
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=3e-3, weight_decay=0.0)

        torch.manual_seed(7)
        losses = []
        for _ in range(30):
            optimizer.zero_grad()
            _, loss, _ = model(
                **batch, max_anchors=4, loss_config=loss_config, num_loops=2
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            losses.append(loss.item())

        assert all(torch.isfinite(torch.tensor(x)) for x in losses)
        assert losses[-1] < losses[0]
        grads = [p.grad for p in trainable if p.grad is not None]
        assert grads
        assert all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)

        model.save_pretrained(tmp_path)
        assert "backbone.alpha_logits" in load_file(tmp_path / "model.safetensors")

        monkeypatch.setattr(
            PaPaSpecDraftModel, "load_verifier_weights", lambda self: None
        )
        loaded = PaPaSpecDraftModel.from_pretrained(tmp_path, local_files_only=True)

        assert isinstance(loaded, PaPaSpecDraftModel)
        assert loaded.config.num_loops == model.config.num_loops
        for name, tensor in model.backbone.state_dict().items():
            assert torch.allclose(loaded.backbone.state_dict()[name], tensor)

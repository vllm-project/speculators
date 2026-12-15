"""Unit tests for the HSM/HSGD MTP variant (arXiv:2611.34092)."""

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import Qwen3Config

from speculators import SpeculatorModel, SpeculatorModelConfig
from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.models.hsm_hsgd import (
    HSMHSGDAugmenter,
    HSMHSGDDraftModel,
    HSMHSGDSpeculatorConfig,
    mix_aligned_hidden_states,
)
from speculators.proposals import GreedyTokenProposalConfig

VOCAB = 256
HIDDEN = 64
NUM_STEPS = 3


def _tiny_layer_config() -> Qwen3Config:
    config = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=VOCAB,
        head_dim=16,
    )
    # Dense masks keep the test portable to CPU-only runners.
    config._attn_implementation = "eager"
    return config


def _speculators_config(verifier_path: str | None = None) -> SpeculatorsConfig:
    return SpeculatorsConfig(
        algorithm="hsm_hsgd",
        proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=NUM_STEPS)],
        default_proposal_method="greedy",
        verifier=VerifierConfig(
            name_or_path=verifier_path,
            architectures=["Qwen3ForCausalLM"],
        ),
    )


def _build_model(**overrides) -> HSMHSGDDraftModel:
    config = HSMHSGDSpeculatorConfig(
        transformer_layer_config=_tiny_layer_config(),
        speculators_config=_speculators_config(),
        **overrides,
    )
    model = HSMHSGDDraftModel(config)
    nn.init.normal_(model.embed_tokens.weight, std=0.02)
    nn.init.normal_(model.lm_head.weight, std=0.02)
    return model


# ===== Registration =====


def test_registration_resolves_both_classes():
    assert SpeculatorModelConfig.get_class("hsm_hsgd") is HSMHSGDSpeculatorConfig
    assert SpeculatorModel.get_class("hsm_hsgd") is HSMHSGDDraftModel
    assert SpeculatorModelConfig.registry["hsm_hsgd"] is HSMHSGDSpeculatorConfig
    assert SpeculatorModel.registry["hsm_hsgd"] is HSMHSGDDraftModel


# ===== Config round-trip =====


def test_config_roundtrip_preserves_algorithm_fields():
    config = HSMHSGDSpeculatorConfig(
        transformer_layer_config=_tiny_layer_config(),
        speculators_config=_speculators_config(),
        hsm_strategy="off",
        hsgd_hidden_detach_prob=0.25,
        hsgd_embed_detach_prob=0.5,
    )
    dumped = json.loads(json.dumps(config.to_dict()))
    reloaded = HSMHSGDSpeculatorConfig.from_dict(dumped)

    assert isinstance(reloaded, HSMHSGDSpeculatorConfig)
    assert reloaded.speculators_model_type == "hsm_hsgd"
    assert reloaded.architectures == ["HSMHSGDDraftModel"]
    assert reloaded.hsm_strategy == "off"
    assert reloaded.hsgd_hidden_detach_prob == 0.25
    assert reloaded.hsgd_embed_detach_prob == 0.5
    assert reloaded.hidden_size == HIDDEN
    assert reloaded.vocab_size == VOCAB


def test_config_rejects_out_of_range_probability():
    with pytest.raises(ValueError, match="detach probability"):
        HSMHSGDSpeculatorConfig(
            transformer_layer_config=_tiny_layer_config(),
            speculators_config=_speculators_config(),
            hsgd_hidden_detach_prob=1.5,
        )


# ===== Forward pass =====


def test_forward_output_shapes_loss_and_metrics():
    model = _build_model()
    model.train()
    input_ids = torch.randint(0, VOCAB, (1, 12))
    hidden = torch.randn(1, 12, HIDDEN)
    draft_tokens, loss, metrics = model(
        input_ids=input_ids,
        hidden_states=hidden,
        document_ids=torch.zeros_like(input_ids),
        generator=torch.Generator().manual_seed(0),
    )

    assert len(draft_tokens) == NUM_STEPS
    for step in range(NUM_STEPS):
        assert draft_tokens[step].shape == (12 - step - 2,)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert loss >= 0

    required = {f"loss_step_{k}" for k in range(NUM_STEPS)} | {
        "loss_sum",
        "loss_total",
    }
    for k in range(1, NUM_STEPS + 1):
        required |= {
            f"accept_pos_{k}_sum",
            f"accept_pos_{k}_total",
            f"step_{k}_acc_sum",
            f"step_{k}_acc_total",
        }
    assert required <= set(metrics)
    for key in required:
        assert math.isfinite(metrics[key])


def test_hsgd_preserves_forward_values():
    """Stop-gradient changes only the backward pass, not the forward loss."""
    torch.manual_seed(0)
    input_ids = torch.randint(0, VOCAB, (1, 12))
    hidden = torch.randn(1, 12, HIDDEN)
    doc = torch.zeros_like(input_ids)

    plain = _build_model(hsm_strategy="off", hsgd_hidden_detach_prob=0.0,
                         hsgd_embed_detach_prob=0.0)
    detached = _build_model(hsm_strategy="off", hsgd_hidden_detach_prob=1.0,
                            hsgd_embed_detach_prob=1.0)
    detached.load_state_dict(plain.state_dict())

    with torch.no_grad():
        _, plain_loss, _ = plain.train()(
            input_ids=input_ids, hidden_states=hidden, document_ids=doc
        )
        _, detached_loss, _ = detached.train()(
            input_ids=input_ids, hidden_states=hidden, document_ids=doc
        )
    torch.testing.assert_close(plain_loss, detached_loss)


def test_uniform_mixing_uses_aligned_depth_sources():
    """Every token position receives a hidden state aligned to the same target."""
    hidden_size = 4
    length = 6
    bank = [torch.full((1, length, hidden_size), float(depth)) for depth in range(3)]
    doc = torch.zeros(length, dtype=torch.long)
    def rand(shape, device):
        return torch.rand(shape, device=device)

    mixed = mix_aligned_hidden_states(bank, step=2, doc=doc, rand=rand)

    assert mixed.shape == (1, length, hidden_size)
    # Each output value must come from one of the depth-aligned sources at that
    # position: source r appears shifted left by (step - r).
    torch.manual_seed(0)
    for position in range(length):
        candidates = {
            float(bank[r][0, position + 2 - r, 0])
            for r in range(3)
            if position + 2 - r < length
        }
        assert float(mixed[0, position, 0]) in candidates


# ===== CPU synthetic smoke training =====


def test_cpu_synthetic_smoke_training_converges():
    torch.manual_seed(1234)
    model = _build_model(hsm_strategy="uniform", hsgd_hidden_detach_prob=0.3,
                         hsgd_embed_detach_prob=0.3)
    model.train()

    generator = torch.Generator().manual_seed(7)
    seq_len = 32
    input_ids = torch.randint(0, VOCAB, (1, seq_len), generator=generator)
    hidden = torch.randn(1, seq_len, HIDDEN, generator=generator)
    doc = torch.zeros_like(input_ids)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=3e-2)

    losses: list[float] = []
    first_grad_norm = 0.0
    for step in range(40):
        optimizer.zero_grad()
        _, loss, _ = model(
            input_ids=input_ids,
            hidden_states=hidden,
            document_ids=doc,
            generator=torch.Generator().manual_seed(1000 + step),
        )
        assert torch.isfinite(loss)
        loss.backward()
        if step == 0:
            first_grad_norm = sum(
                float((p.grad**2).sum()) for p in trainable if p.grad is not None
            )
        optimizer.step()
        losses.append(loss.item())

    assert all(math.isfinite(value) for value in losses)
    assert first_grad_norm > 0.0
    assert losses[-1] < losses[0]


# ===== Save / load round-trip =====


def _write_tiny_verifier(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=VOCAB,
        head_dim=16,
    ).save_pretrained(directory)
    generator = torch.Generator().manual_seed(0)
    save_file(
        {
            "model.embed_tokens.weight": torch.randn(VOCAB, HIDDEN, generator=generator)
            * 0.02,
            "lm_head.weight": torch.randn(VOCAB, HIDDEN, generator=generator) * 0.02,
            "model.norm.weight": torch.ones(HIDDEN),
        },
        str(directory / "model.safetensors"),
    )


def test_save_and_from_pretrained_roundtrip(tmp_path):
    verifier_dir = tmp_path / "verifier"
    _write_tiny_verifier(verifier_dir)

    config = HSMHSGDSpeculatorConfig(
        transformer_layer_config=_tiny_layer_config(),
        speculators_config=_speculators_config(str(verifier_dir)),
        hsgd_hidden_detach_prob=0.2,
    )
    model = HSMHSGDDraftModel(config)
    model.load_verifier_weights()
    checkpoint = tmp_path / "draft"
    model.save_pretrained(checkpoint)
    assert (checkpoint / "config.json").exists()

    reloaded = HSMHSGDDraftModel.from_pretrained(checkpoint)
    assert isinstance(reloaded, HSMHSGDDraftModel)
    assert reloaded.config.speculators_model_type == "hsm_hsgd"
    assert reloaded.config.hsgd_hidden_detach_prob == 0.2

    original = dict(model.mtp_layers.named_parameters())
    restored = dict(reloaded.mtp_layers.named_parameters())
    assert original.keys() == restored.keys()
    for name, tensor in original.items():
        torch.testing.assert_close(tensor, restored[name])


# ===== Augmenter plumbing =====


def test_eval_mode_skips_augmentation():
    model = _build_model(hsgd_hidden_detach_prob=1.0)
    model.eval()
    augmenter = HSMHSGDAugmenter(model.config)
    assert augmenter.strategy == "uniform"
    # Eval uses the parent forward directly (no augmenter), so detach never fires.
    input_ids = torch.randint(0, VOCAB, (1, 10))
    hidden = torch.randn(1, 10, HIDDEN)
    with torch.no_grad():
        _, loss, _ = model(
            input_ids=input_ids,
            hidden_states=hidden,
            document_ids=torch.zeros_like(input_ids),
        )
    assert torch.isfinite(loss)

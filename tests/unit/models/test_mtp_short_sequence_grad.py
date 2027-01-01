"""Regression tests for MTPDraftModel backward pass when effective_steps == 0."""

import pytest
import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.models.mtp.config import MTPSpeculatorConfig
from speculators.models.mtp.core import MTPDraftModel
from speculators.proposals.greedy import GreedyTokenProposalConfig


def _make_mtp_model(num_steps: int = 3) -> MTPDraftModel:
    tl_config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
    )
    tl_config._attn_implementation = "eager"
    config = MTPSpeculatorConfig(
        transformer_layer_config=tl_config,
        num_nextn_predict_layers=1,
        speculators_config=SpeculatorsConfig(
            algorithm="mtp",
            proposal_methods=[
                GreedyTokenProposalConfig(speculative_tokens=num_steps),
            ],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=None, architectures=[]),
        ),
    )
    model = MTPDraftModel(config)
    with torch.no_grad():
        model.embed_tokens.weight.normal_(std=0.02)
        model.lm_head.weight.normal_(std=0.02)
    return model


@pytest.mark.parametrize("seq_len", [0, 1, 2])
def test_mtp_short_sequence_loss_supports_backward(seq_len: int) -> None:
    """When seq_len <= 2 (effective_steps == 0), loss stays connected to autograd."""
    model = _make_mtp_model(num_steps=3)
    model.train()

    input_ids = torch.zeros((1, seq_len), dtype=torch.long)
    hidden_states = torch.randn((1, seq_len, model.config.hidden_size))
    document_ids = torch.zeros((1, seq_len), dtype=torch.long)

    draft_tokens, loss, metrics = model(
        input_ids=input_ids,
        hidden_states=hidden_states,
        document_ids=document_ids,
    )

    assert draft_tokens == []
    assert loss.item() == 0.0
    assert loss.requires_grad
    assert metrics["loss_sum"].item() == 0.0
    assert metrics["loss_total"].item() == 0
    for step in range(3):
        assert metrics[f"loss_step_{step}"].item() == 0.0
        assert metrics[f"accept_pos_{step + 1}_sum"].item() == 0
        assert metrics[f"accept_pos_{step + 1}_total"].item() == 0
        assert metrics[f"step_{step + 1}_acc_sum"].item() == 0
        assert metrics[f"step_{step + 1}_acc_total"].item() == 0

    loss.backward()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    assert trainable_params
    for param in trainable_params:
        assert param.grad is not None
        assert torch.equal(param.grad, torch.zeros_like(param))


def test_mtp_short_sequence_no_grad_keeps_detached_zero_loss() -> None:
    """Under torch.no_grad(), short sequences still return a detached zero loss."""
    model = _make_mtp_model(num_steps=2)
    model.eval()

    input_ids = torch.zeros((1, 2), dtype=torch.long)
    hidden_states = torch.randn((1, 2, model.config.hidden_size))
    document_ids = torch.zeros((1, 2), dtype=torch.long)

    with torch.no_grad():
        draft_tokens, loss, metrics = model(
            input_ids=input_ids,
            hidden_states=hidden_states,
            document_ids=document_ids,
        )

    assert draft_tokens == []
    assert loss.item() == 0.0
    assert not loss.requires_grad
    assert metrics["loss_sum"].item() == 0.0
    assert metrics["loss_total"].item() == 0

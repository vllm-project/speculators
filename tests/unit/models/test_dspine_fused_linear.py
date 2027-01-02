"""Regression tests ensuring DSpine rejects unsupported fused_linear loss mode."""

import pytest
import torch
from transformers import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.models.dspine import DSpineDraftModel, DSpineSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig


def _make_dspine_model() -> DSpineDraftModel:
    config = DSpineSpeculatorConfig(
        transformer_layer_config=Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=32,
        ),
        draft_vocab_size=32,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        transfer_dim=4,
        message_dim=4,
        transition_top_k=4,
        curriculum_layers=1,
        speculators_config=SpeculatorsConfig(
            algorithm="dspine",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=None, architectures=[]),
        ),
    )
    config.transformer_layer_config._attn_implementation = "eager"
    model = DSpineDraftModel(config).float()
    with torch.no_grad():
        model.lm_head.weight.normal_(std=0.02)
        model.embed_tokens.weight.normal_(std=0.02)
        model.verifier_lm_head.weight.normal_(std=0.02)
        model.transfer_embeddings.normal_(std=0.02)
    return model


def _make_batch() -> dict[str, torch.Tensor]:
    return {
        "hidden_states": torch.randn(1, 24, 32),
        "input_ids": torch.randint(0, 32, (1, 24)),
        "loss_mask": torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0] * 2]).float(),
        "verifier_last_hidden_states": torch.randn(1, 24, 16),
        "document_ids": torch.tensor([[0] * 12 + [1] * 12]),
        "position_ids": torch.tensor([list(range(12)) * 2]),
    }


def test_dspine_get_trainer_kwargs_rejects_fused_linear() -> None:
    train_kwargs, val_kwargs = DSpineDraftModel.get_trainer_kwargs(
        loss_fn="ce", loss_implementation="fused"
    )
    assert train_kwargs == val_kwargs

    with pytest.raises(ValueError, match="fused_linear"):
        DSpineDraftModel.get_trainer_kwargs(
            loss_fn="ce", loss_implementation="fused_linear"
        )


def test_dspine_forward_rejects_fused_linear() -> None:
    model = _make_dspine_model()
    with pytest.raises(ValueError, match="fused_linear"):
        model(**_make_batch(), max_anchors=3, fused_linear=True)

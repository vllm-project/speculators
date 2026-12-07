"""Unit tests for the G-MTP speculator model."""

import math

import pytest
import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from speculators import SpeculatorModelConfig, SpeculatorsConfig, VerifierConfig
from speculators.model import SpeculatorModel
from speculators.models.g_mtp import (
    GMTPDraftModel,
    GMTPSpeculatorConfig,
    compute_step_weights,
    shift_batch_g_mtp,
)
from speculators.proposals import GreedyTokenProposalConfig

HIDDEN = 64
VOCAB = 256
AUX_LAYERS = [0, 1]


def _speculators_config() -> SpeculatorsConfig:
    return SpeculatorsConfig(
        algorithm="g_mtp",
        proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
        default_proposal_method="greedy",
        verifier=VerifierConfig(
            name_or_path=None, architectures=["Qwen3ForCausalLM"]
        ),
    )


def _tiny_transformer_config() -> Qwen3Config:
    config = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=HIDDEN // 4,
        vocab_size=VOCAB,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
    )
    config._attn_implementation = "eager"
    return config


def _tiny_config(**kwargs) -> GMTPSpeculatorConfig:
    return GMTPSpeculatorConfig(
        transformer_layer_config=_tiny_transformer_config(),
        draft_vocab_size=VOCAB,
        aux_hidden_state_layer_ids=AUX_LAYERS,
        speculators_config=_speculators_config(),
        **kwargs,
    )


@pytest.fixture
def gmtp_model() -> GMTPDraftModel:
    torch.manual_seed(0)
    model = GMTPDraftModel(_tiny_config())
    with torch.no_grad():
        model.embed_tokens.weight.normal_(std=0.02)
        model.lm_head.weight.normal_(std=0.02)
        model.verifier_lm_head.weight.normal_(std=0.02)
    model.eval()
    return model


def _synthetic_batch(seq_len: int = 20, seed: int = 1):
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, VOCAB, (1, seq_len), generator=generator)
    token_embeddings = torch.randn(VOCAB, HIDDEN, generator=generator)
    hidden_states = torch.cat(
        [
            token_embeddings[input_ids[0]],
            token_embeddings[(input_ids[0] + 1) % VOCAB],
        ],
        dim=-1,
    ).unsqueeze(0)
    verifier_last = token_embeddings[(input_ids[0] + 2) % VOCAB].unsqueeze(0)
    document_ids = torch.zeros_like(input_ids)
    return input_ids, hidden_states, verifier_last, document_ids


# ===== Registration =====


def test_registration():
    assert SpeculatorModelConfig.registry is not None
    assert SpeculatorModelConfig.registry["g_mtp"] is GMTPSpeculatorConfig
    assert SpeculatorModel.registry is not None
    assert SpeculatorModel.registry["g_mtp"] is GMTPDraftModel


# ===== Config round-trip =====


def test_config_roundtrip():
    config = _tiny_config(distill_weight=0.25, step_weight_beta=0.5)
    dumped = config.model_dump()
    recreated = GMTPSpeculatorConfig.model_validate(dumped)

    assert isinstance(recreated, GMTPSpeculatorConfig)
    assert recreated.speculators_model_type == "g_mtp"
    assert recreated.architectures == ["GMTPDraftModel"]
    assert recreated.distill_weight == 0.25
    assert recreated.step_weight_beta == 0.5
    assert recreated.aux_hidden_state_layer_ids == AUX_LAYERS
    assert recreated.num_speculative_steps == 3

    via_base = SpeculatorModelConfig.from_dict(config.to_dict())
    assert isinstance(via_base, GMTPSpeculatorConfig)
    assert via_base.distill_weight == 0.25


def test_clustered_config_resolves_and_validates():
    config = _tiny_config(
        use_clustered_vocab=True,
        num_clusters=8,
        cluster_token_size=32,
        top_k_clusters=4,
    )
    assert config.resolved_num_clusters == 8

    default_clusters = _tiny_config(
        use_clustered_vocab=True, cluster_token_size=64, top_k_clusters=2
    )
    assert default_clusters.resolved_num_clusters == 4

    with pytest.raises(ValueError, match="divisible"):
        _tiny_config(
            use_clustered_vocab=True,
            num_clusters=7,
            cluster_token_size=32,
            top_k_clusters=2,
        )


def test_get_trainer_kwargs():
    train_kwargs, val_kwargs = GMTPDraftModel.get_trainer_kwargs(
        num_speculative_steps=3, step_weight_beta=0.5, distill_weight=0.75
    )
    assert train_kwargs == val_kwargs
    assert train_kwargs["distill_weight"] == 0.75
    assert train_kwargs["step_weights"] == compute_step_weights(0.5, 3)


# ===== Forward =====


def test_forward_shapes_loss_and_metrics(gmtp_model):
    input_ids, hidden_states, verifier_last, document_ids = _synthetic_batch()
    draft_tokens, loss, metrics = gmtp_model(
        input_ids=input_ids,
        hidden_states=hidden_states,
        verifier_last_hidden_states=verifier_last,
        document_ids=document_ids,
        distill_weight=0.5,
    )

    num_steps = gmtp_model.config.num_speculative_steps
    assert len(draft_tokens) == num_steps
    for step in range(num_steps):
        assert draft_tokens[step].shape == (input_ids.shape[1] - step - 2,)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert loss >= 0

    for key in ("loss_sum", "loss_total"):
        assert key in metrics
    for step in range(num_steps):
        assert f"loss_step_{step}" in metrics
        assert f"ce_step_{step}" in metrics
        assert f"tvd_step_{step}" in metrics
    for value in metrics.values():
        assert math.isfinite(float(value))


def test_forward_without_optional_inputs(gmtp_model):
    input_ids, hidden_states, _verifier_last, _document_ids = _synthetic_batch()
    draft_tokens, loss, _ = gmtp_model(
        input_ids=input_ids,
        hidden_states=hidden_states,
    )
    assert draft_tokens
    assert torch.isfinite(loss)


def test_clustered_forward_is_finite():
    torch.manual_seed(0)
    model = GMTPDraftModel(
        _tiny_config(
            use_clustered_vocab=True,
            num_clusters=8,
            cluster_token_size=32,
            top_k_clusters=4,
        )
    )
    with torch.no_grad():
        model.embed_tokens.weight.normal_(std=0.02)
        model.lm_head.weight.normal_(std=0.02)
        model.verifier_lm_head.weight.normal_(std=0.02)
    model.refresh_clusters()
    input_ids, hidden_states, verifier_last, document_ids = _synthetic_batch()
    _, loss, metrics = model(
        input_ids=input_ids,
        hidden_states=hidden_states,
        verifier_last_hidden_states=verifier_last,
        document_ids=document_ids,
        distill_weight=1.0,
    )
    assert torch.isfinite(loss)
    assert math.isfinite(float(metrics["loss_step_0"]))


# ===== CPU synthetic smoke training =====


def test_cpu_synthetic_training_converges(tmp_path):
    torch.manual_seed(0)
    model = GMTPDraftModel(_tiny_config())
    with torch.no_grad():
        model.embed_tokens.weight.normal_(std=0.02)
        model.lm_head.weight.normal_(std=0.02)
        model.verifier_lm_head.weight.normal_(std=0.02)
    model.train()

    input_ids, hidden_states, verifier_last, document_ids = _synthetic_batch()
    step_weights = compute_step_weights(beta=0.5, num_steps=3)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-2
    )

    losses: list[float] = []
    for _ in range(30):
        optimizer.zero_grad()
        _, loss, _ = model(
            input_ids=input_ids,
            hidden_states=hidden_states,
            verifier_last_hidden_states=verifier_last,
            document_ids=document_ids,
            step_weights=step_weights,
            distill_weight=0.5,
        )
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    assert all(math.isfinite(loss) for loss in losses)
    assert losses[-1] < losses[0]
    grad_norm = sum(
        float(parameter.grad.abs().sum())
        for parameter in model.parameters()
        if parameter.grad is not None and parameter.requires_grad
    )
    assert grad_norm > 0.0 and math.isfinite(grad_norm)

    model.save_pretrained(tmp_path)
    reloaded = GMTPDraftModel.from_pretrained(tmp_path, config=model.config)
    assert reloaded.config.speculators_model_type == "g_mtp"
    assert torch.allclose(
        reloaded.pre_projection.weight, model.pre_projection.weight
    )
    assert torch.allclose(
        reloaded.post_projection.weight, model.post_projection.weight
    )


def test_shift_batch_g_mtp_preserves_fields():
    batch = {
        "input_ids": torch.zeros(1, 4, dtype=torch.long),
        "hidden_states": torch.zeros(1, 4, 8),
        "verifier_last_hidden_states": torch.zeros(1, 4, 4),
        "loss_mask": torch.ones(1, 4),
        "lengths": torch.tensor([4]),
        "position_ids": torch.arange(4).unsqueeze(0),
    }
    shifted = shift_batch_g_mtp(batch)
    assert set(shifted) == set(batch)
    assert shifted["hidden_states"] is batch["hidden_states"]

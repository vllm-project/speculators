"""D-MTP v1.5 joint MTP-DFlash training unit tests.

Covers: the ``train_mtp`` config switch (frozen vs trainable MTP block), the
T1 LogTV term (loss/metrics emitted only in joint mode), gradient routing
(T1 LogTV is the only path into the MTP block; tail objectives never reach
it through the detached fusion branch), config round-trip, and the
``t1_loss_alpha`` runtime weight.
"""

from __future__ import annotations

import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import eager as eager_losses
from speculators.models.dmtp import DMTPDraftModel, DMTPSpeculatorConfig
from speculators.models.dmtp.metrics import compute_t1_metrics
from speculators.models.dmtp2 import DMTP2DraftModel, DMTP2SpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig

VERIFIER_VOCAB = 64
HIDDEN_SIZE = 16
NUM_TARGET_LAYERS = 2
NUM_DRAFT_LAYERS = 2
BLOCK_SIZE = 4


def _tl_config(num_hidden_layers: int = NUM_DRAFT_LAYERS) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=HIDDEN_SIZE,
        intermediate_size=32,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=VERIFIER_VOCAB,
        _attn_implementation="eager",  # type: ignore[call-arg]
    )


def _config_kwargs(algorithm: str) -> dict:
    return {
        "transformer_layer_config": _tl_config(),
        "mtp_transformer_config": _tl_config(num_hidden_layers=1),
        "draft_vocab_size": VERIFIER_VOCAB,
        "block_size": BLOCK_SIZE,
        "aux_hidden_state_layer_ids": list(range(NUM_TARGET_LAYERS)),
        "mask_token_id": 0,
        "speculators_config": SpeculatorsConfig(
            algorithm=algorithm,
            proposal_methods=[
                GreedyTokenProposalConfig(speculative_tokens=BLOCK_SIZE - 1)
            ],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path="dummy", architectures=[]),
        ),
    }


def _fill_verifier_weights(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for param in model.parameters():
            if param.isnan().any():
                torch.nn.init.normal_(param, mean=0.0, std=0.02)
    torch.nn.init.normal_(model.verifier_lm_head.weight)
    torch.nn.init.ones_(model.verifier_norm.weight)


def _make_dmtp(train_mtp: bool) -> DMTPDraftModel:
    config = DMTPSpeculatorConfig(**_config_kwargs("dmtp"), train_mtp=train_mtp)
    model = DMTPDraftModel(config)
    _fill_verifier_weights(model)
    return model


def _make_dmtp2(train_mtp: bool) -> DMTP2DraftModel:
    config = DMTP2SpeculatorConfig(**_config_kwargs("dmtp2"), train_mtp=train_mtp)
    model = DMTP2DraftModel(config)
    _fill_verifier_weights(model)
    return model


def _forward(model, seq_len: int = 32, **extra):
    torch.manual_seed(0)
    hidden = torch.randn(1, seq_len, NUM_TARGET_LAYERS * HIDDEN_SIZE)
    verifier_last = torch.randn(1, seq_len, HIDDEN_SIZE)
    input_ids = torch.randint(1, VERIFIER_VOCAB, (1, seq_len))
    loss_mask = torch.ones(1, seq_len)
    document_ids = torch.zeros(1, seq_len, dtype=torch.long)
    return model(
        hidden_states=hidden,
        input_ids=input_ids,
        loss_mask=loss_mask,
        verifier_last_hidden_states=verifier_last,
        document_ids=document_ids,
        loss_config={"nla": (eager_losses.neg_log_acceptance_loss, 1.0)},
        max_anchors=5,
        **extra,
    )


def test_train_mtp_config_defaults_to_frozen():
    model = _make_dmtp(train_mtp=False)
    assert model.config.train_mtp is False
    assert all(not p.requires_grad for p in model.mtp_layers.parameters())
    assert all(p.requires_grad for p in model.fusion.parameters())


def test_train_mtp_unfreezes_only_the_mtp_block():
    model = _make_dmtp(train_mtp=True)
    assert all(p.requires_grad for p in model.mtp_layers.parameters())
    # Verifier-owned weights stay frozen (blog: Target backbone, shared
    # embedding and LM head remain frozen).
    assert not model.embed_tokens.weight.requires_grad
    assert not model.verifier_lm_head.weight.requires_grad
    assert not model.verifier_norm.weight.requires_grad


def test_load_verifier_weights_reapplies_mtp_grad_policy():
    for train_mtp in (False, True):
        model = _make_dmtp(train_mtp=train_mtp)
        # Simulate HF's from_pretrained resetting requires_grad on all params;
        # the load_verifier_weights override ends with _apply_mtp_grad_policy.
        model.mtp_layers.requires_grad_(not train_mtp)
        model._apply_mtp_grad_policy()
        assert all(p.requires_grad == train_mtp for p in model.mtp_layers.parameters())
        # The override itself delegates to the policy hook.
        assert type(model).load_verifier_weights.__qualname__.startswith(
            "MTPFirstTokenMixin"
        )


def test_frozen_mode_emits_no_t1_metrics_and_no_mtp_grads():
    model = _make_dmtp(train_mtp=False).train()
    _, loss, metrics = _forward(model)
    assert "t1_loss_sum" not in metrics
    assert "t1_acc_sum" not in metrics
    loss.backward()
    assert all(p.grad is None for p in model.mtp_layers.parameters())


def test_joint_mode_t1_logtv_updates_the_mtp_block():
    model = _make_dmtp(train_mtp=True).train()
    _, loss, metrics = _forward(model)
    assert torch.isfinite(loss)
    assert "t1_loss_sum" in metrics
    assert "t1_acc_sum" in metrics
    assert metrics["t1_acc_total"] > 0
    loss.backward()
    mtp_grads = [p.grad for p in model.mtp_layers.parameters()]
    assert any(g is not None and torch.any(g != 0) for g in mtp_grads)
    # Draft trunk and fusion still train.
    assert model.layers[0].self_attn.q_proj.weight.grad is not None
    assert model.fusion.fusion_proj.weight.grad is not None
    # Frozen verifier-owned weights receive no grads.
    assert model.verifier_lm_head.weight.grad is None
    assert model.embed_tokens.weight.grad is None


def test_tail_objectives_never_reach_the_mtp_block():
    """With t1_loss_alpha=0 the T1 term is the only disabled path; the fusion
    branch is detached, so MTP grads must vanish even in joint mode."""
    model = _make_dmtp(train_mtp=True).train()
    _, loss, _ = _forward(model, t1_loss_alpha=0.0)
    loss.backward()
    for param in model.mtp_layers.parameters():
        assert param.grad is None or not torch.any(param.grad != 0)


def test_dmtp2_joint_mode_full_stack():
    model = _make_dmtp2(train_mtp=True).train()
    _, loss, metrics = _forward(model)
    assert torch.isfinite(loss)
    assert "t1_loss_sum" in metrics
    assert "selector_loss_sum" in metrics  # selector objective unchanged
    loss.backward()
    mtp_grads = [p.grad for p in model.mtp_layers.parameters()]
    assert any(g is not None and torch.any(g != 0) for g in mtp_grads)
    selector_grads = [
        p.grad for p in model.candidate_selector.parameters() if p.requires_grad
    ]
    assert any(g is not None for g in selector_grads)


def test_compute_t1_metrics_is_masked_logtv():
    torch.manual_seed(0)
    t1_logits = torch.randn(1, 6, VERIFIER_VOCAB)
    t1_targets = torch.randn(1, 6, VERIFIER_VOCAB)
    t1_mask = torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0, 1.0]])
    t1_loss, metrics = compute_t1_metrics(t1_logits, t1_targets, t1_mask)
    elementwise = eager_losses.neg_log_acceptance_loss(t1_logits, t1_targets)
    expected = (elementwise * t1_mask).sum() / (t1_mask.sum() + 1e-5)
    torch.testing.assert_close(t1_loss, expected)
    assert metrics["t1_acc_total"] == t1_mask.sum()


def test_config_roundtrips_train_mtp():
    config = DMTPSpeculatorConfig(**_config_kwargs("dmtp"), train_mtp=True)
    dumped = {k: v for k, v in config.model_dump().items() if v is not None}
    rebuilt = DMTPSpeculatorConfig(
        **{**dumped, "transformer_layer_config": config.transformer_layer_config}
    )
    assert rebuilt.train_mtp is True
    assert DMTPSpeculatorConfig(**_config_kwargs("dmtp")).train_mtp is False

"""Unit tests and CPU smoke training for the REAL loss drafter."""

import tempfile
from pathlib import Path

import torch
from transformers import Qwen3Config

from speculators import SpeculatorModelConfig, SpeculatorsConfig, VerifierConfig
from speculators.model import SpeculatorModel
from speculators.models.real_loss import (
    RealLossDraftModel,
    RealLossSpeculatorConfig,
)
from speculators.proposals import GreedyTokenProposalConfig

HIDDEN = 64
INTERMEDIATE = 128
VOCAB = 256
BLOCK = 8
SEQ_LEN = 64
MAX_ANCHORS = 8


def _tiny_config(**overrides) -> RealLossSpeculatorConfig:
    tl_config = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=VOCAB,
        _attn_implementation="eager",  # type: ignore[call-arg]
    )
    kwargs = {
        "transformer_layer_config": tl_config,
        "draft_vocab_size": VOCAB,
        "block_size": BLOCK,
        "aux_hidden_state_layer_ids": [0, 1],
        "mask_token_id": 0,
        "sample_from_anchor": False,
        "speculators_config": SpeculatorsConfig(
            algorithm="real_loss",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=BLOCK - 1)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=None, architectures=[]),
        ),
    }
    kwargs.update(overrides)
    return RealLossSpeculatorConfig(**kwargs)


def _tiny_model(**overrides) -> RealLossDraftModel:
    torch.manual_seed(0)
    model = RealLossDraftModel(_tiny_config(**overrides)).float()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.isnan().any():
                torch.nn.init.normal_(parameter, std=0.02)
        torch.nn.init.normal_(model.lm_head.weight, std=0.3)
        model.verifier_lm_head.weight.copy_(
            model.lm_head.weight + 0.1 * torch.randn_like(model.lm_head.weight)
        )
        torch.nn.init.ones_(model.verifier_norm.weight)
    return model.train()


def _inputs(seed: int = 1) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "hidden_states": torch.randn(1, SEQ_LEN, 2 * HIDDEN, generator=gen),
        "input_ids": torch.randint(0, VOCAB, (1, SEQ_LEN), generator=gen),
        "loss_mask": torch.ones(1, SEQ_LEN),
        "verifier_last_hidden_states": torch.randn(
            1, SEQ_LEN, HIDDEN, generator=gen
        ),
        "document_ids": torch.zeros(1, SEQ_LEN, dtype=torch.long),
    }


def _train_kwargs() -> dict:
    shared, _ = RealLossDraftModel.get_trainer_kwargs(
        loss_fn="ce",
        loss_implementation="eager",
        max_anchors=MAX_ANCHORS,
        real_lambda=0.9,
        real_use_rao_blackwell=True,
    )
    return shared


def test_registration():
    assert SpeculatorModelConfig.registry["real_loss"] is RealLossSpeculatorConfig
    assert SpeculatorModel.registry["real_loss"] is RealLossDraftModel


def test_config_roundtrip():
    config = _tiny_config(real_lambda=0.75, real_use_rao_blackwell=False)
    dumped = config.model_dump()
    recreated = SpeculatorModelConfig.model_validate(dumped)
    assert isinstance(recreated, RealLossSpeculatorConfig)
    assert recreated.speculators_model_type == "real_loss"
    assert recreated.real_lambda == 0.75
    assert recreated.real_use_rao_blackwell is False
    assert recreated.transformer_layer_config.hidden_size == HIDDEN


def test_forward_shapes_and_metrics():
    model = _tiny_model()
    with torch.no_grad():
        output, loss, metrics = model(**_inputs(), **_train_kwargs())

    assert output is None
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert loss > 0
    for key in ("loss_sum", "loss_total", "eal_sum", "eal_total", "full_acc_sum"):
        assert key in metrics
    assert "real_eal_sum" in metrics
    assert "real_ce_sum" in metrics
    assert metrics["eal_j_b_total"] > 0
    for key, value in metrics.items():
        assert torch.isfinite(torch.as_tensor(value)), key


def test_path_weight_semantics():
    """With q == p the branch EAL is the full window; a mismatched q is worse."""
    from speculators.models.real_loss.metrics import compute_real_metrics

    torch.manual_seed(0)
    targets = torch.randn(1, 4 * BLOCK, VOCAB)
    token_ids = torch.randint(0, VOCAB, (1, 4 * BLOCK))
    mask = torch.ones(1, 4 * BLOCK)
    mask[:, BLOCK - 1 :: BLOCK] = 0  # anchor slots (not trained)
    aligned = targets + 0.01 * torch.randn_like(targets)
    loss_match, metrics_match = compute_real_metrics(
        aligned, targets, token_ids, mask, BLOCK
    )
    wrong = torch.randn_like(targets)
    loss_wrong, _ = compute_real_metrics(wrong, targets, token_ids, mask, BLOCK)
    assert torch.isfinite(loss_match)
    assert loss_match < loss_wrong
    assert metrics_match["eal_j_b_sum"] > 0


def test_cpu_synthetic_smoke_training():
    model = _tiny_model()
    inputs = _inputs()
    kwargs = _train_kwargs()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-2
    )

    losses = []
    for step in range(30):
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(100 + step)  # deterministic anchor sampling
        _, loss, _ = model(**inputs, **kwargs)
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert grads
        assert all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)
        optimizer.step()
        losses.append(loss.detach().item())

    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < losses[0]

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        model.eval()
        model.save_pretrained(tmp_path)
        loaded = RealLossDraftModel.from_pretrained(tmp_path)
        assert isinstance(loaded, RealLossDraftModel)
        assert loaded.config.speculators_model_type == "real_loss"
        assert loaded.config.real_lambda == model.config.real_lambda

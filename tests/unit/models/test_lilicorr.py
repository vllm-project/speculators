import math

import pytest
import torch
from safetensors.torch import load_file
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.models.components import BlockLayout
from speculators.models.lilicorr import LiLiCorrDraftModel, LiLiCorrSpeculatorConfig
from speculators.models.lilicorr.metrics import (
    compute_dflash_metrics,
    compute_selector_objective,
)
from speculators.proposals.greedy import GreedyTokenProposalConfig

VOCAB = 64
HIDDEN = 16
BLOCK = 4
CALL_KWARGS = {
    "max_anchors": 6,
    "loss_config": resolve_loss_config("ce", "eager"),
}


def _tiny_model(**overrides) -> LiLiCorrDraftModel:
    tl_config = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=VOCAB,
        _attn_implementation="eager",  # type: ignore[call-arg]
    )
    config = LiLiCorrSpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=overrides.pop("draft_vocab_size", VOCAB),
        block_size=BLOCK,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        speculators_config=SpeculatorsConfig(
            algorithm="lilicorr",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=BLOCK - 1)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=None, architectures=[]),
        ),
        **{
            "lilicorr_candidate_topk": 4,
            "lilicorr_hidden_size": 8,
            "lilicorr_factor_dim": 8,
            "lilicorr_num_heads": 2,
            **overrides,
        },
    )
    model = LiLiCorrDraftModel(config)
    for param in (
        model.embed_tokens.weight,
        model.lm_head.weight,
        model.verifier_lm_head.weight,
    ):
        torch.nn.init.normal_(param)
    torch.nn.init.ones_(model.verifier_norm.weight)
    return model


def _batch(seq_len: int = 32) -> dict[str, torch.Tensor]:
    return {
        "hidden_states": torch.randn(1, seq_len, 2 * HIDDEN),
        "input_ids": torch.randint(0, VOCAB, (1, seq_len)),
        "loss_mask": torch.ones(1, seq_len),
        "verifier_last_hidden_states": torch.randn(1, seq_len, HIDDEN),
        # Two packed documents, to exercise the same-document checks.
        "document_ids": torch.cat(
            [torch.zeros(1, seq_len // 2), torch.ones(1, seq_len // 2)], dim=1
        ).long(),
    }


@pytest.mark.parametrize("target_source", ["argmax", "input_ids"])
@pytest.mark.parametrize("weighting", ["fixed-exp-decay", "dpace"])
def test_forward_loss_metrics_and_gradients(target_source, weighting):
    torch.manual_seed(0)
    model = _tiny_model()
    _, loss, metrics = model(
        **_batch(),
        **CALL_KWARGS,
        lilicorr_target_source=target_source,
        per_position_loss_weight=weighting,
    )

    assert torch.isfinite(loss)
    lattice = 0.25 * metrics["lilicorr_ce_sum"] + 0.25 * metrics["lilicorr_penalty_sum"]
    torch.testing.assert_close(
        metrics["loss_sum"], metrics["dflash_loss_sum"] + lattice
    )
    for name in ("lilicorr_eal", "lilicorr_top1_eal", "lilicorr_oracle_eal"):
        assert f"{name}_sum" in metrics
        assert f"{name}_total" in metrics

    loss.backward()
    assert all(
        p.grad is not None
        for n, p in model.named_parameters()
        if n.startswith("lilicorr.")
    )
    assert model.embed_tokens.weight.grad is None
    assert model.lm_head.weight.grad is None


def test_lattice_terms_alone_reach_the_backbone(mocker):
    torch.manual_seed(0)
    model = _tiny_model()
    batch = _batch()
    # Keep every ground-truth token in the candidate lattice, independent of
    # anchor RNG or the randomly initialized verifier's predictions.
    captured = {}

    def capture_logits(_module, _args, logits):
        captured["targets"] = logits.detach()

    handle = model.lm_head.register_forward_hook(capture_logits)
    mocker.patch.object(
        model, "_build_targets", side_effect=lambda *_: captured["targets"]
    )
    _, loss, metrics = model(
        **batch,
        **dict(CALL_KWARGS, loss_config=resolve_loss_config('{"ce": 0.0}', "eager")),
    )
    handle.remove()
    assert metrics["lilicorr_ce_sum"] > 0
    assert metrics["dflash_loss_sum"] == 0
    loss.backward()
    assert model.backbone.fc.weight.grad is not None
    assert model.backbone.fc.weight.grad.abs().sum() > 0
    layer_grads = [
        p.grad for p in model.backbone.layers.parameters() if p.grad is not None
    ]
    assert layer_grads
    assert any(g.abs().sum() > 0 for g in layer_grads)


def test_rejects_unservable_configs():
    with pytest.raises(ValueError, match="power of two"):
        _tiny_model(lilicorr_candidate_topk=3)
    with pytest.raises(ValueError, match="sample_from_anchor"):
        _tiny_model(sample_from_anchor=True)
    with pytest.raises(ValueError, match="full verifier vocabulary"):
        _tiny_model(draft_vocab_size=VOCAB // 2)
    with pytest.raises(ValueError, match="divisible"):
        _tiny_model(lilicorr_hidden_size=7)


def test_checkpoint_round_trip_preserves_head_and_backbone(tmp_path):
    model = _tiny_model()
    model.save_pretrained(tmp_path)
    state = load_file(tmp_path / "model.safetensors")
    assert {
        "lilicorr.token_proj.weight",
        "lilicorr.layers.0.attn.in_proj_weight",
        "lilicorr.factor_input_proj.weight",
        "lilicorr.out_head.weight",
    }.issubset(state)
    assert "embed_tokens.weight" not in state
    assert "lm_head.weight" not in state

    reloaded = _tiny_model()
    result = reloaded.load_state_dict(
        reloaded.remap_checkpoint_keys_for_load(state),
        strict=False,
    )
    assert not result.unexpected_keys
    assert not [k for k in result.missing_keys if k.startswith("lilicorr.")]
    torch.testing.assert_close(
        reloaded.lilicorr.state_dict(), model.lilicorr.state_dict()
    )
    torch.testing.assert_close(
        reloaded.backbone.state_dict(), model.backbone.state_dict()
    )


def test_observed_ce_keeps_teacher_distribution_and_accuracy():
    logits = torch.tensor([[[0.0, 2.0], [1.0, -1.0]]], requires_grad=True)
    teacher = torch.tensor([[[0.0, 3.0], [4.0, 0.0]]])
    teacher_before = teacher.clone()
    labels = 1 - teacher.argmax(-1)
    mask = torch.ones(1, 2)
    config = resolve_loss_config('{"ce": 0.25, "tv": 0.75}', "eager")
    loss, metrics = compute_dflash_metrics(
        logits,
        teacher,
        mask,
        1,
        gamma=4.0,
        loss_config=config,
        sample_from_anchor=True,
        ce_target_ids=labels,
    )
    ce = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), reduction="none"
    ).reshape_as(mask)
    tv = config["tv"][0](logits, teacher)
    expected = ((0.25 * ce + 0.75 * tv) * mask).sum() / (mask.sum() + 1e-5)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(teacher, teacher_before)
    assert metrics["full_acc_sum"] == 2
    actual_grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("target_source", ["argmax", "input_ids"])
@pytest.mark.parametrize(
    ("case", "expected_count"),
    [("valid", 3), ("miss", 1), ("cross_document", 0), ("masked", 0)],
)
def test_lattice_supervision_and_penalty(target_source, case, expected_count):
    model = _tiny_model(lilicorr_candidate_topk=2)
    # A zero head gives a uniform candidate distribution: CE=log(2), and
    # the teacher gap of four contributes a distractor penalty of two per slot.
    with torch.no_grad():
        for parameter in model.lilicorr.parameters():
            parameter.zero_()
    logits = torch.arange(8.0, 0.0, -1).expand(1, BLOCK, -1)
    targets = torch.zeros_like(logits)
    targets[..., 0] = 5
    targets[..., 1] = 1
    labels = torch.zeros(1, BLOCK, dtype=torch.long)
    if case == "miss":
        labels[0, 2] = 7
        targets[0, 2, 7] = 10
    documents = torch.zeros(1, BLOCK, dtype=torch.long)
    if case == "cross_document":
        documents[0, 2:] = 1
    mask = (
        torch.zeros(1, BLOCK)
        if case == "masked"
        else torch.tensor([[0.0, 1.0, 1.0, 1.0]])
    )
    layout = BlockLayout(torch.tensor([0]), torch.arange(BLOCK), mask, BLOCK, False)
    result = compute_selector_objective(
        model.lilicorr,
        model.embed_tokens,
        torch.zeros(1, HIDDEN),
        torch.tensor([False]),
        logits,
        targets,
        torch.zeros(1, BLOCK, HIDDEN),
        layout,
        documents,
        labels,
        target_source,
    )
    assert result.supervised_count == expected_count
    torch.testing.assert_close(
        result.ce, torch.tensor(math.log(2) if expected_count else 0.0)
    )
    torch.testing.assert_close(
        result.penalty, torch.tensor(2.0 if expected_count else 0.0)
    )
    assert result.metrics["lilicorr_oracle_eal_total"] == (expected_count > 0)


@pytest.mark.parametrize("head_width", [8, HIDDEN])
def test_invalid_anchor_does_not_influence_scores(head_width):
    torch.manual_seed(7)
    head = _tiny_model(lilicorr_hidden_size=head_width).lilicorr
    with torch.no_grad():
        head.context_proj.bias.fill_(0.5)
    topk = head.candidate_topk
    inputs = (
        torch.randn(1, BLOCK - 1, topk, HIDDEN),
        torch.randn(1, BLOCK - 1, topk).log_softmax(-1),
        torch.randn(1, BLOCK - 1, HIDDEN),
    )
    scores = head(*inputs, torch.randn(1, HIDDEN), torch.tensor([False]))
    changed = head(*inputs, torch.randn(1, HIDDEN) * 10, torch.tensor([False]))
    for expected, actual in zip(scores, changed, strict=True):
        torch.testing.assert_close(actual, expected)


def test_trainer_defaults_and_rejected_options():
    train, validation = LiLiCorrDraftModel.get_trainer_kwargs(
        loss_fn="ce", loss_implementation="eager"
    )
    assert train == validation
    assert train["lilicorr_target_source"] == "input_ids"
    assert train["lilicorr_w_ce"] == train["lilicorr_w_pen"] == 0.25
    with pytest.raises(ValueError, match="target_source"):
        LiLiCorrDraftModel.get_trainer_kwargs(
            loss_fn="ce", lilicorr_target_source="invalid"
        )
    with pytest.raises(ValueError, match="candidate logits"):
        LiLiCorrDraftModel.get_trainer_kwargs(
            loss_fn="ce", loss_implementation="fused_linear"
        )
    model = _tiny_model()
    with pytest.raises(ValueError, match="candidate logits"):
        model(**_batch(), fused_linear=True, **CALL_KWARGS)


def test_masked_batch_has_zero_loss_and_counts():
    model = _tiny_model()
    batch = _batch()
    batch["loss_mask"].zero_()
    _, loss, metrics = model(**batch, **CALL_KWARGS)
    assert loss == 0
    assert all(value == 0 for key, value in metrics.items() if key.endswith("_sum"))
    assert metrics["lilicorr_eal_total"] == 0
    loss.backward()
    assert all(
        p.grad is None or torch.count_nonzero(p.grad) == 0 for p in model.parameters()
    )

import math

import pytest
import torch
from safetensors.torch import load_file
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.models.components import BlockLayout
from speculators.models.lilicorr import LiLiCorrDraftModel, LiLiCorrSpeculatorConfig
from speculators.models.lilicorr.metrics import compute_backbone_loss, compute_metrics
from speculators.models.lilicorr.model_definitions import LatticeScores
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.train.utils import normalize_counted_metrics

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
    )
    tl_config._attn_implementation = "eager"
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
    torch.testing.assert_close(metrics["loss_sum"], loss.detach())
    reported = normalize_counted_metrics(
        {name: value.item() for name, value in metrics.items()}
    )
    assert reported["loss"] == pytest.approx(loss.item() / metrics["loss_total"].item())
    assert reported["lilicorr_loss"] == pytest.approx(
        0.25 * reported["lilicorr_ce"] + 0.25 * reported["lilicorr_penalty"]
    )
    assert reported["eal"] <= reported["lilicorr_oracle_eal"]
    assert reported["lilicorr_top1_eal"] <= reported["lilicorr_oracle_eal"]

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
    # The only fully supervised block crosses the document boundary at position 16.
    batch["loss_mask"].zero_()
    batch["loss_mask"][0, 14:18] = 1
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
    assert metrics["lilicorr_ce_total"] == BLOCK - 1
    assert metrics["eal_total"] == 1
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
    logits = torch.tensor([[[0.0, 0.0], [0.0, 2.0], [1.0, -1.0]]], requires_grad=True)
    teacher = torch.tensor([[[0.0, 0.0], [0.0, 3.0], [4.0, 0.0]]])
    teacher_before = teacher.clone()
    labels = 1 - teacher.argmax(-1)
    mask = torch.tensor([[0.0, 1.0, 1.0]])
    layout = BlockLayout(torch.tensor([0]), torch.arange(3), mask, 3, False)
    config = resolve_loss_config('{"ce": 0.25, "tv": 0.75}', "eager")
    out = compute_backbone_loss(
        logits,
        teacher,
        layout,
        gamma=1.0,
        loss_config=config,
        ce_target_ids=labels,
        per_position_loss_weight="fixed-exp-decay",
        dpace_alpha=0.5,
    )
    ce = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), reduction="none"
    ).reshape_as(mask)
    tv = config["tv"][0](logits, teacher)
    weights = torch.tensor([[0.0, 1.0, math.exp(-1.0)]])
    expected = ((0.25 * ce + 0.75 * tv) * weights).sum()
    torch.testing.assert_close(out.token_count, mask.count_nonzero())
    torch.testing.assert_close(out.loss, expected)
    torch.testing.assert_close(teacher, teacher_before)
    torch.testing.assert_close(out.target_ids, teacher.argmax(-1))
    actual_grad = torch.autograd.grad(out.loss, logits, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("target_source", ["argmax", "input_ids"])
@pytest.mark.parametrize(
    ("case", "expected_count"),
    [("valid", 3), ("miss", 1), ("masked", 0)],
)
def test_lattice_supervision_and_penalty(target_source, case, expected_count):
    # Uniform candidate scores give CE=log(2) and expected verifier gap=2.
    lattice = LatticeScores(
        torch.arange(2).expand(1, BLOCK - 1, 2),
        torch.zeros(1, 2),
        torch.zeros(1, BLOCK - 2, 2, 2),
    )
    logits = torch.arange(8.0, 0.0, -1).expand(1, BLOCK, -1)
    targets = torch.zeros_like(logits)
    targets[..., 0] = 5
    targets[..., 1] = 1
    labels = torch.zeros(1, BLOCK, dtype=torch.long)
    if case == "miss":
        labels[0, 2] = 7
        targets[0, 2, 7] = 10
    mask = torch.tensor([[0.0, 1.0, 1.0, 1.0]])
    if case == "masked":
        mask[0, 2:] = 0
    layout = BlockLayout(torch.tensor([0]), torch.arange(BLOCK), mask, BLOCK, False)
    _, metrics = compute_metrics(
        logits,
        targets,
        layout,
        lattice,
        input_ids=labels,
        target_source=target_source,
        loss_config=resolve_loss_config("ce", "eager"),
    )
    for name, expected in (("lilicorr_ce", math.log(2)), ("lilicorr_penalty", 2.0)):
        assert metrics[name + "_total"].item() == expected_count
        assert metrics[name + "_sum"].item() == pytest.approx(expected * expected_count)
    assert metrics["lilicorr_oracle_eal_total"] == (expected_count > 0)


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
    assert metrics["eal_total"] == 0
    loss.backward()
    assert all(
        p.grad is None or torch.count_nonzero(p.grad) == 0 for p in model.parameters()
    )


def test_anchor_context_gathers_the_projected_rows_once(mocker):
    model = _tiny_model()
    batch = _batch()
    # Include sequence start, a document boundary, a valid predecessor, and padding.
    positions = torch.tensor([0, 16, 20, 0])
    mocker.patch(
        "speculators.models.dflash.core.select_anchors",
        return_value=(positions, torch.tensor([True, True, True, False])),
    )
    projected = []
    anchors = []
    model.backbone.hidden_norm.register_forward_hook(
        lambda _module, _args, output: projected.append(output)
    )
    model.lilicorr.register_forward_pre_hook(
        lambda _module, args: anchors.append(args[-2:])
    )
    model(**batch, **dict(CALL_KWARGS, max_anchors=len(positions)))
    assert len(projected) == len(anchors) == 1
    rows, valid = anchors[0]
    expected = projected[0][0, [0, 15, 19, 0]]
    torch.testing.assert_close(valid, torch.tensor([False, True, True, False]))
    torch.testing.assert_close(rows, expected)
    weight = model.backbone.fc.weight
    actual_grad = torch.autograd.grad(rows[valid].sum(), weight, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected[valid].sum(), weight)[0]
    assert actual_grad.abs().sum() > 0
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("weighting", ["fixed-exp-decay", "dpace"])
def test_pooled_loss_and_greedy_metrics(weighting):
    # The unary chooses rank zero. The walk starts at rank one and stays there
    # only when it follows the row selected at the preceding slot.
    n = 3
    candidates = torch.tensor([0, 1]).expand(n, BLOCK - 1, 2)
    start = torch.tensor([0.0, 4.0]).expand(n, 2)
    pairs = torch.tensor([[2.0, 0.0], [0.0, 2.0]]).expand(n, BLOCK - 2, 2, 2)
    draft = torch.tensor([3.0, 1.0, 0.0]).expand(n, BLOCK, 3).clone()
    draft[1:, :, 0] += 2
    draft.requires_grad_()
    start.requires_grad_()
    pairs.requires_grad_()
    teacher = torch.tensor([1.0, 5.0, 0.0]).expand(n, BLOCK, 3)
    observed = torch.zeros(n, BLOCK, dtype=torch.long)
    observed[1, 1] = 1  # A verifier-preferred label contributes a nonzero penalty.
    observed[1, 2] = 2  # Only the first slot is supervised in this prefix.
    mask = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1], [0, 1, 0, 0]])
    config = resolve_loss_config("ce", "eager")

    def run(rows):
        masks = mask[rows].reshape(1, -1)
        layout = BlockLayout(
            torch.arange(0, masks.numel(), BLOCK),
            torch.arange(masks.numel()),
            masks,
            BLOCK,
            False,
        )
        return compute_metrics(
            draft[rows].reshape(1, -1, 3),
            teacher[rows].reshape(1, -1, 3),
            layout,
            LatticeScores(candidates[rows], start[rows], pairs[rows]),
            input_ids=observed[rows].reshape(1, -1),
            loss_config=config,
            target_source="input_ids",
            per_position_loss_weight=weighting,
            lilicorr_w_ce=0.4,
            lilicorr_w_pen=0.1,
        )

    loss, combined = run(slice(None))
    parts = [run(slice(i, i + 1)) for i in range(n)]
    split_loss = torch.stack([part_loss for part_loss, _ in parts]).sum()
    torch.testing.assert_close(split_loss, loss)
    parameters = (draft, start, pairs)
    torch.testing.assert_close(
        torch.autograd.grad(split_loss, parameters),
        torch.autograd.grad(loss, parameters),
    )
    pooled = {
        key: torch.stack([part[key] for _, part in parts]).sum() for key in combined
    }
    torch.testing.assert_close(pooled, combined)
    metrics = normalize_counted_metrics(
        {key: value.item() for key, value in pooled.items()}
    )
    torch.testing.assert_close(
        loss.detach(),
        combined["dflash_loss_sum"]
        + 0.4 * combined["lilicorr_ce_sum"]
        + 0.1 * combined["lilicorr_penalty_sum"],
    )
    torch.testing.assert_close(combined["loss_total"], mask.count_nonzero())
    assert metrics["loss"] == pytest.approx(loss.item() / mask.count_nonzero().item())
    assert combined["lilicorr_ce_total"] == 4
    torch.testing.assert_close(combined["dflash_loss_total"], mask.count_nonzero())
    assert combined["lilicorr_penalty_sum"] > 0
    assert metrics["eal"] == metrics["lilicorr_oracle_eal"] == BLOCK
    assert metrics["full_acc"] == metrics["position_1_acc"] == 1
    assert metrics["lilicorr_top1_eal"] == 1
    assert metrics["lilicorr_observed_eal"] == 1.5

"""Unit tests for DFlash2 convolution and candidate selection."""

import math
from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators import SpeculatorModelConfig, SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.models.components import BlockLayout
from speculators.models.dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig
from speculators.models.dflash2.metrics import (
    SelectorTrainingOutput,
    compute_selector_loss,
    selector_training_candidates,
)
from speculators.models.dflash2.metrics import (
    compute_metrics as compute_dflash2_metrics,
)
from speculators.models.dflash2.model_definitions import (
    CandidateSelector,
    GroupedDynamicCausalConv,
    grouped_dynamic_conv,
)
from speculators.models.dspark.metrics import compute_metrics as compute_unary_metrics
from speculators.proposals import GreedyTokenProposalConfig
from speculators.train.optimizers import split_named_params_for_muon


def _reference_grouped_conv(
    hidden_states,
    delta_kernel,
    base_kernel,
    *,
    block_size,
    group_size,
):
    output = torch.zeros_like(hidden_states)
    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_delta = delta_kernel.reshape(
        -1, base_kernel.shape[0], hidden_states.shape[-1] // group_size
    )
    flat_output = output.reshape_as(flat_hidden)
    for token_idx in range(flat_hidden.shape[0]):
        block_position = token_idx % block_size
        for tap in range(min(base_kernel.shape[0], block_position + 1)):
            for channel_idx in range(flat_hidden.shape[-1]):
                group_idx = channel_idx // group_size
                coefficient = (
                    base_kernel[tap, channel_idx]
                    + flat_delta[token_idx, tap, group_idx]
                )
                flat_output[token_idx, channel_idx] += (
                    flat_hidden[token_idx - tap, channel_idx] * coefficient
                )
    return output


def test_grouped_dynamic_conv_matches_scalar_reference():
    """The vectorized kernel must preserve the public grouped-convolution formula."""
    torch.manual_seed(0)
    hidden = torch.randn(1, 8, 6)
    delta = torch.randn(1, 8, 3, 3)
    base = torch.randn(3, 6)

    actual = grouped_dynamic_conv(
        hidden,
        delta,
        base,
        block_size=4,
        group_size=2,
    )
    expected = _reference_grouped_conv(
        hidden,
        delta,
        base,
        block_size=4,
        group_size=2,
    )

    torch.testing.assert_close(actual, expected)


def test_grouped_dynamic_conv_does_not_cross_block_boundaries():
    """A causal tap at a new block must not read the prior block's final token."""
    hidden = torch.zeros(1, 8, 4)
    hidden[:, 3] = 7
    delta = torch.zeros(1, 8, 2, 2)
    base = torch.zeros(2, 4)
    base[1] = 1

    output = grouped_dynamic_conv(
        hidden,
        delta,
        base,
        block_size=4,
        group_size=2,
    )

    assert torch.count_nonzero(output) == 0


def test_grouped_dynamic_conv_preserves_bfloat16_activation_dtype():
    """FP32 master kernels must not upcast the BF16 convolution activation."""
    hidden = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    delta = torch.randn(1, 4, 2, 2, dtype=torch.bfloat16)
    base = torch.randn(2, 8, dtype=torch.float32, requires_grad=True)

    output = grouped_dynamic_conv(
        hidden,
        delta,
        base,
        block_size=4,
        group_size=4,
    )

    assert output.dtype == torch.bfloat16
    output.float().sum().backward()
    assert base.grad is not None
    assert torch.isfinite(base.grad).all()


def test_grouped_dynamic_conv_validates_shapes():
    hidden = torch.zeros(1, 4, 6)
    delta = torch.zeros(1, 4, 2, 3)
    base = torch.zeros(2, 6)

    with pytest.raises(ValueError, match="divisible"):
        grouped_dynamic_conv(
            hidden,
            delta,
            base,
            block_size=4,
            group_size=4,
        )
    with pytest.raises(ValueError, match="delta_kernel"):
        grouped_dynamic_conv(
            hidden,
            delta[..., :2],
            base,
            block_size=4,
            group_size=2,
        )


def test_convolution_identity_initialization_and_gradients():
    """Identity warm-start must still allow both kernels and projection to learn."""
    torch.manual_seed(0)
    module = GroupedDynamicCausalConv(
        8,
        block_size=4,
        kernel_size=2,
        group_size=2,
    )
    hidden = torch.randn(2, 4, 8, requires_grad=True)

    prepared, output_kernel = module.prepare(hidden)
    output = module.finish(prepared.square(), output_kernel)
    torch.testing.assert_close(prepared, hidden)
    torch.testing.assert_close(output, hidden.square())

    output.sum().backward()
    assert module.base_kernel.grad is not None
    assert module.kernel_projection.weight.grad is not None
    assert torch.isfinite(module.base_kernel.grad).all()
    assert torch.isfinite(module.kernel_projection.weight.grad).all()


def test_candidate_selector_matches_loop_reference():
    """Vectorized transition scores must equal the bilinear edge definition."""
    torch.manual_seed(0)
    selector = CandidateSelector(
        vocab_size=11,
        hidden_size=6,
        rank=4,
        top_k=3,
    )
    hidden = torch.randn(2, 3, 6)
    predecessor_ids = torch.randint(0, 11, (2, 3))
    candidate_ids = torch.randint(0, 11, (2, 3, 3))

    actual = selector.transition_scores(
        hidden,
        predecessor_ids,
        candidate_ids,
    )
    expected = torch.empty_like(actual)
    projected = selector.hidden_projection(hidden)
    for block_idx in range(2):
        for position_idx in range(3):
            context = (
                selector.predecessor_codebook[predecessor_ids[block_idx, position_idx]]
                * projected[block_idx, position_idx]
            )
            for candidate_idx in range(3):
                token_id = candidate_ids[block_idx, position_idx, candidate_idx]
                expected[block_idx, position_idx, candidate_idx] = (
                    context * selector.successor_codebook[token_id]
                ).sum()

    torch.testing.assert_close(actual, expected)


def test_candidate_selector_selects_only_from_unary_top_k():
    selector = CandidateSelector(
        vocab_size=7,
        hidden_size=4,
        rank=3,
        top_k=2,
    )
    unary = torch.tensor([[[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]])
    hidden = torch.randn(1, 1, 4)
    predecessor_ids = torch.tensor([[1]])

    candidate_ids, scores = selector.select(unary, hidden, predecessor_ids)

    assert candidate_ids.tolist() == [[[6, 5]]]
    assert scores.shape == (1, 1, 2)


def test_candidate_codebooks_use_adamw_under_muon_optimizer():
    selector = CandidateSelector(
        vocab_size=11,
        hidden_size=6,
        rank=4,
        top_k=3,
    )

    muon, adamw = split_named_params_for_muon(selector)
    muon_names = {name for name, _ in muon}
    adamw_names = {name for name, _ in adamw}

    assert muon_names == {"hidden_projection.weight"}
    assert adamw_names == {
        "predecessor_codebook",
        "successor_codebook",
    }


def _tiny_config(**overrides) -> DFlash2SpeculatorConfig:
    transformer_config = Qwen3Config(
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        # TorchInductor requires a head dimension of at least 16 for FlexAttention.
        head_dim=16,
        vocab_size=64,
    )
    transformer_config._attn_implementation = "eager"
    values: dict[str, Any] = {
        "transformer_layer_config": transformer_config,
        "draft_vocab_size": 64,
        "block_size": 4,
        "aux_hidden_state_layer_ids": [0, 1],
        "mask_token_id": 0,
        "conv_kernel_size": 2,
        "conv_group_size": 4,
        "selector_rank": 8,
        "selector_top_k": 4,
    }
    values.update(overrides)
    return DFlash2SpeculatorConfig(**values)


def test_model_uses_canonical_checkpoint_keys(tmp_path):
    """Saved parameter names must load directly in the public vLLM implementation."""
    model = DFlash2DraftModel(_tiny_config())
    assert model.layers is model.backbone.layers
    assert "layers" not in model._modules
    assert "backbone.layers.0.attention_conv.base_kernel" in model.state_dict()

    model.save_pretrained(tmp_path)
    state_keys = load_file(tmp_path / "model.safetensors").keys()
    assert "layers.0.attention_conv.base_kernel" in state_keys
    assert "layers.0.attention_conv.kernel_projection.weight" in state_keys
    assert "layers.0.mlp_conv.base_kernel" in state_keys
    assert "layers.0.mlp_conv.kernel_projection.weight" in state_keys
    assert "candidate_selector.predecessor_codebook" in state_keys
    assert "candidate_selector.successor_codebook" in state_keys
    assert "candidate_selector.hidden_projection.weight" in state_keys
    assert "candidate_selector.predecessor_codebook.weight" not in state_keys


def test_config_round_trip_preserves_dflash2_contract(tmp_path):
    config = _tiny_config(
        speculators_config=SpeculatorsConfig(
            algorithm="dflash2",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path="Qwen/Qwen3-4B",
                architectures=["Qwen3ForCausalLM"],
            ),
        )
    )

    config.save_pretrained(tmp_path)
    loaded = SpeculatorModelConfig.from_pretrained(tmp_path)

    assert isinstance(loaded, DFlash2SpeculatorConfig)
    assert loaded.speculators_model_type == "dflash2"
    assert loaded.speculators_config.algorithm == "dflash2"
    assert loaded.architectures == ["DFlash2DraftModel"]
    assert loaded.sliding_window_non_causal is True
    assert loaded.conv_kernel_size == config.conv_kernel_size
    assert loaded.conv_group_size == config.conv_group_size
    assert loaded.selector_rank == config.selector_rank
    assert loaded.selector_top_k == config.selector_top_k


def test_model_rejects_pruned_draft_vocabulary():
    with pytest.raises(ValueError, match="full verifier vocabulary"):
        DFlash2DraftModel(_tiny_config(draft_vocab_size=32))


@pytest.mark.parametrize(
    ("sample_from_anchor", "expected"),
    [
        (False, [[2, 2, 3, 4], [8, 8, 9, 10]]),
        (True, [[2, 3, 4, 5], [8, 9, 10, 11]]),
    ],
)
def test_block_layout_predecessor_ids(sample_from_anchor, expected):
    layout = BlockLayout(
        anchor_positions=torch.tensor([2, 8]),
        block_positions=torch.tensor([2, 3, 4, 5, 8, 9, 10, 11]),
        loss_mask=torch.ones(1, 8),
        block_size=4,
        sample_from_anchor=sample_from_anchor,
    )
    actual = layout.predecessor_ids(torch.arange(16).unsqueeze(0))
    torch.testing.assert_close(actual, torch.tensor(expected))


def test_selector_training_candidates_keep_strict_top_k_and_inject_missing_target():
    unary_logits = torch.tensor(
        [[[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]]
    )
    strict_candidate_ids = unary_logits.topk(3, dim=-1).indices
    original_candidate_ids = strict_candidate_ids.clone()
    target_ids = torch.tensor([[4, 0]])

    training_candidate_ids, target_positions, contains_target = (
        selector_training_candidates(
            strict_candidate_ids,
            target_ids,
            miss_policy="replace",
        )
    )

    assert strict_candidate_ids.tolist() == [[[5, 4, 3], [5, 4, 3]]]
    assert training_candidate_ids.tolist() == [[[5, 4, 3], [5, 4, 0]]]
    assert target_positions.tolist() == [[1, 2]]
    assert contains_target.tolist() == [[True, False]]
    torch.testing.assert_close(strict_candidate_ids, original_candidate_ids)


def test_selector_training_candidates_strict_policy_never_modifies_candidates():
    """Under miss_policy='strict' the top-K set is never touched, even on a miss."""
    unary_logits = torch.tensor(
        [[[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]]
    )
    candidate_ids = unary_logits.topk(3, dim=-1).indices
    original_candidate_ids = candidate_ids.clone()
    target_ids = torch.tensor([[4, 0]])  # position 0 hits top-k; position 1 misses

    training_candidate_ids, target_positions, contains_target = (
        selector_training_candidates(candidate_ids, target_ids)
    )

    torch.testing.assert_close(training_candidate_ids, original_candidate_ids)
    torch.testing.assert_close(candidate_ids, original_candidate_ids)
    assert contains_target.tolist() == [[True, False]]
    # The miss position gets a dummy label (position 0); compute_selector_loss
    # is responsible for excluding it from the selector CE via contains_target.
    assert target_positions.tolist() == [[1, 0]]


def test_selector_training_candidates_rejects_unknown_miss_policy():
    candidate_ids = torch.tensor([[[0, 1, 2]]])
    target_ids = torch.tensor([[1]])

    with pytest.raises(ValueError, match="Unknown selector miss policy"):
        selector_training_candidates(candidate_ids, target_ids, miss_policy="bogus")


def _selector_objective_inputs():
    torch.manual_seed(7)
    selector = CandidateSelector(
        vocab_size=7,
        hidden_size=4,
        rank=3,
        top_k=2,
    )
    unary_logits = torch.randn(1, 4, 7, requires_grad=True)
    hidden_states = torch.randn(1, 4, 4)
    predecessor_ids = torch.tensor([[2, 2, 6, 5]])
    target_ids = torch.tensor([[2, 6, 5, 4]])
    targets = torch.full_like(unary_logits, -4.0)
    targets.scatter_(-1, target_ids.unsqueeze(-1), 4.0)
    loss_mask = torch.tensor([[0.0, 1.0, 1.0, 1.0]])
    return (
        selector,
        unary_logits,
        hidden_states,
        predecessor_ids,
        target_ids,
        targets,
        loss_mask,
    )


def test_selector_loss_alpha_zero_preserves_unary_objective():
    (
        selector,
        _unary_logits,
        _hidden_states,
        _predecessor_ids,
        target_ids,
        targets,
        loss_mask,
    ) = _selector_objective_inputs()
    # The selector corrects the first unary argmax. At the second draft slot the
    # target is outside unary top-k but injected for training; choosing that
    # injected target must still end the serving path.
    unary_logits = torch.full_like(targets, -10.0)
    unary_logits.scatter_(-1, target_ids.unsqueeze(-1), 5.0)
    unary_logits.scatter_(-1, ((target_ids + 1) % 7).unsqueeze(-1), 6.0)
    unary_logits[0, 2, target_ids[0, 2]] = -10.0
    unary_logits[0, 2, (target_ids[0, 2] + 2) % 7] = 5.0
    unary_logits.requires_grad_()
    loss_config = resolve_loss_config("ce", "eager")

    expected, unary_metrics = compute_unary_metrics(
        unary_logits,
        targets,
        None,
        loss_mask,
        4,
        loss_config=loss_config,
        gamma=4.0,
        confidence_head_alpha=0.0,
        per_position_loss_weight="fixed-exp-decay",
        dpace_alpha=0.5,
        sample_from_anchor=False,
    )
    target_ids = targets.argmax(dim=-1)
    candidate_ids = unary_logits.topk(selector.top_k, dim=-1).indices
    training_candidate_ids, target_positions, contains_target = (
        selector_training_candidates(candidate_ids, target_ids, miss_policy="replace")
    )
    assert contains_target.tolist() == [[True, True, False, True]]
    candidate_logits = torch.zeros_like(training_candidate_ids, dtype=torch.float32)
    candidate_logits.scatter_(-1, target_positions.unsqueeze(-1), 1.0)
    actual, metrics = compute_dflash2_metrics(
        unary_logits=unary_logits,
        targets=targets,
        correction=SelectorTrainingOutput(
            unary_candidate_ids=candidate_ids,
            candidate_logits=candidate_logits,
            target_positions=target_positions,
            contains_target=contains_target,
            selected_token_ids=target_ids,
            target_ids=target_ids,
        ),
        loss_mask=loss_mask,
        block_size=4,
        top_k=selector.top_k,
        loss_config=loss_config,
        selector_loss_alpha=0.0,
        selector_miss_policy="replace",
    )

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(metrics["unary_loss_sum"], unary_metrics["loss_sum"])
    torch.testing.assert_close(metrics["unary_loss_total"], unary_metrics["loss_total"])
    assert metrics["selector_loss_sum"] > 0
    # One selected draft token plus the verifier's bonus token.
    assert metrics["eal_sum"].item() == 2.0
    assert metrics["eal_total"].item() == 1.0
    # The inherited unary EAL would stop at the first drafted position.
    assert unary_metrics["eal_sum"].item() == 1.0
    assert metrics["full_acc_sum"].item() == 2.0
    assert metrics["full_acc_total"].item() == 3.0
    assert metrics["position_1_acc_sum"].item() == 1.0
    assert metrics["position_2_acc_sum"].item() == 0.0
    assert metrics["position_3_acc_sum"].item() == 1.0
    for name in ("accept_rate", "accept_len"):
        for suffix in ("sum", "total"):
            key = f"{name}_{suffix}"
            assert key not in metrics
            torch.testing.assert_close(metrics[f"unary_{key}"], unary_metrics[key])


@pytest.mark.parametrize(
    ("sample_from_anchor", "expected_sum", "expected_total"),
    [(False, 4, 2), (True, 6, 3)],
)
def test_top_k_oracle_accepted_length_respects_anchor_sampling(
    sample_from_anchor, expected_sum, expected_total
):
    # All hits, a slot-zero miss followed by a hit, and only slot zero valid.
    logits = torch.tensor([[[1.0, 0.0]] * 2 + [[0.0, 1.0]] + [[1.0, 0.0]] * 3])
    targets = torch.tensor([[[1.0, 0.0]] * 6])
    target_ids = targets.argmax(dim=-1)
    candidate_ids = logits.topk(1, dim=-1).indices
    _, target_positions, contains_target = selector_training_candidates(
        candidate_ids, target_ids, miss_policy="strict"
    )
    loss_mask = torch.tensor(
        [
            [
                sample_from_anchor,
                True,
                sample_from_anchor,
                True,
                sample_from_anchor,
                False,
            ]
        ]
    )
    _, metrics = compute_dflash2_metrics(
        unary_logits=logits,
        targets=targets,
        correction=SelectorTrainingOutput(
            unary_candidate_ids=candidate_ids,
            candidate_logits=logits.gather(-1, candidate_ids),
            target_positions=target_positions,
            contains_target=contains_target,
            selected_token_ids=candidate_ids.squeeze(-1),
            target_ids=target_ids,
        ),
        loss_mask=loss_mask,
        block_size=2,
        top_k=1,
        sample_from_anchor=sample_from_anchor,
        loss_config=resolve_loss_config("ce", "eager"),
        selector_miss_policy="strict",
    )

    assert metrics["unary_top_1_oracle_accepted_length_sum"].item() == expected_sum
    assert metrics["unary_top_1_oracle_accepted_length_total"].item() == expected_total


@pytest.mark.parametrize("per_position_loss_weight", ["fixed-exp-decay", "dpace"])
def test_dual_anchor_metrics_start_at_first_predicted_slot(per_position_loss_weight):
    hit, miss = [100.0, 0.0], [0.0, 100.0]
    logits = torch.tensor([[miss, miss, hit, hit, miss, miss, miss, hit]])
    targets = torch.tensor([[hit] * 8])
    target_ids = targets.argmax(dim=-1)
    candidate_ids = logits.topk(1, dim=-1).indices
    _, target_positions, contains_target = selector_training_candidates(
        candidate_ids, target_ids, miss_policy="strict"
    )
    _, metrics = compute_dflash2_metrics(
        unary_logits=logits,
        targets=targets,
        correction=SelectorTrainingOutput(
            unary_candidate_ids=candidate_ids,
            candidate_logits=logits.gather(-1, candidate_ids),
            target_positions=target_positions,
            contains_target=contains_target,
            selected_token_ids=candidate_ids.squeeze(-1),
            target_ids=target_ids,
        ),
        loss_mask=torch.tensor([[0, 0, 1, 1, 0, 0, 1, 1]], dtype=torch.float),
        block_size=4,
        top_k=1,
        loss_config=resolve_loss_config("ce", "eager"),
        per_position_loss_weight=per_position_loss_weight,
        first_predicted_slot=2,
    )

    expected_accepted_len_sum = (2 + 1) + (0 + 1)
    for name in ("eal", "unary_top_1_oracle_accepted_length", "unary_accept_len"):
        assert metrics[f"{name}_sum"].item() == pytest.approx(
            expected_accepted_len_sum
        ), name
        assert metrics[f"{name}_total"].item() == 2, name
    assert not any(f"position_{i}_acc_sum" in metrics for i in (0, 1))
    assert metrics["position_2_acc_sum"].item() == 1
    assert metrics["position_3_acc_sum"].item() == 2


def test_dual_anchor_selector_loss_decays_from_first_predicted_slot():
    torch.manual_seed(0)
    candidate_logits = torch.randn(1, 8, 3)
    target_positions = torch.randint(0, 3, (1, 8))
    loss = compute_selector_loss(
        candidate_logits,
        target_positions,
        torch.ones(1, 8),
        4,
        gamma=4.0,
        per_position_loss_weight="fixed-exp-decay",
        dpace_alpha=0.5,
        first_predicted_slot=2,
    )
    ce = torch.nn.functional.cross_entropy(
        candidate_logits[0], target_positions[0], reduction="none"
    )
    weights = torch.tensor([0.0, 0.0, 1.0, math.exp(-1 / 4.0)] * 2)
    torch.testing.assert_close(loss, (ce * weights).sum())


@pytest.mark.parametrize("all_hits", [False, True])
def test_candidate_target_mass_matches_dense_reference(all_hits):
    """Chunk boundaries and a partial final chunk preserve FP32 target mass."""
    num_rows = 2052
    generator = torch.Generator().manual_seed(7)
    targets = torch.randn(1, num_rows, 17, generator=generator, dtype=torch.bfloat16)
    unary_logits = torch.randn(targets.shape, generator=generator, dtype=torch.bfloat16)
    if all_hits:
        targets[..., 0] = 10.0
        unary_logits = targets
    candidate_ids = unary_logits.topk(2, dim=-1).indices
    training_candidate_ids, target_positions, contains_target = (
        selector_training_candidates(candidate_ids, targets.argmax(dim=-1))
    )
    loss_mask = torch.ones(1, num_rows)
    if all_hits:
        loss_mask[:, 257:] = 0
    else:
        loss_mask[:, ::3] = 0
        assert ((~contains_target) & loss_mask.bool()).any()
    candidate_logits = unary_logits.gather(-1, training_candidate_ids)
    selected_token_ids = training_candidate_ids.gather(
        -1, candidate_logits.argmax(dim=-1, keepdim=True)
    ).squeeze(-1)
    _, metrics = compute_dflash2_metrics(
        unary_logits=unary_logits,
        targets=targets,
        correction=SelectorTrainingOutput(
            unary_candidate_ids=candidate_ids,
            candidate_logits=candidate_logits,
            target_positions=target_positions,
            contains_target=contains_target,
            selected_token_ids=selected_token_ids,
            target_ids=targets.argmax(dim=-1),
        ),
        loss_mask=loss_mask,
        block_size=4,
        top_k=2,
        loss_config=resolve_loss_config("ce", "eager"),
    )
    expected_mass = torch.exp(
        torch.logsumexp(targets.gather(-1, candidate_ids).float(), dim=-1)
        - torch.logsumexp(targets.float(), dim=-1)
    )
    actual = metrics["unary_candidate_target_mass_at_2_sum"]
    assert actual.dtype == torch.float32
    assert actual.device == targets.device
    assert not actual.requires_grad
    torch.testing.assert_close(
        actual, (expected_mass * loss_mask).sum(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        metrics["unary_candidate_target_mass_at_2_total"],
        loss_mask.count_nonzero(),
    )
    if all_hits:
        for name in ("unary_candidate_recall_at_2", "teacher_forced_selector_acc"):
            for suffix in ("sum", "total"):
                torch.testing.assert_close(
                    metrics[f"{name}_{suffix}"], torch.tensor(257)
                )


def test_selector_loss_reaches_every_selector_parameter():
    (
        selector,
        unary_logits,
        hidden_states,
        predecessor_ids,
        target_ids,
        _targets,
        loss_mask,
    ) = _selector_objective_inputs()
    candidate_ids = unary_logits.topk(selector.top_k, dim=-1).indices
    training_candidate_ids, target_positions, _contains_target = (
        selector_training_candidates(candidate_ids, target_ids)
    )
    candidate_logits = selector.score_candidates(
        unary_logits, hidden_states, predecessor_ids, training_candidate_ids
    )

    loss = compute_selector_loss(
        candidate_logits,
        target_positions,
        loss_mask,
        4,
        gamma=4.0,
        per_position_loss_weight="fixed-exp-decay",
        dpace_alpha=0.5,
    )
    loss.backward()

    for name, parameter in selector.named_parameters():
        assert parameter.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(parameter.grad).all(), f"non-finite gradient for {name}"
        assert torch.count_nonzero(parameter.grad), f"zero gradient for {name}"


def test_compute_selector_loss_masks_excluded_positions_and_their_gradients():
    """selector_valid_mask=False positions contribute zero loss and zero grad."""
    torch.manual_seed(0)
    block_size = 4
    top_k = 3
    candidate_logits = torch.randn(1, block_size, top_k, requires_grad=True)
    target_positions = torch.tensor([[0, 1, 2, 0]])
    loss_mask = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    # Exclude position 1 (nonzero decay weight) from the selector loss while
    # keeping position 2 (also nonzero decay weight) included.
    selector_valid_mask = torch.tensor([[True, False, True, True]])

    loss = compute_selector_loss(
        candidate_logits,
        target_positions,
        loss_mask,
        block_size,
        gamma=4.0,
        per_position_loss_weight="fixed-exp-decay",
        dpace_alpha=0.5,
        selector_valid_mask=selector_valid_mask,
    )
    loss.backward()

    assert candidate_logits.grad is not None
    torch.testing.assert_close(candidate_logits.grad[0, 1], torch.zeros(top_k))
    assert torch.count_nonzero(candidate_logits.grad[0, 2])


def test_compute_metrics_rejects_unknown_selector_miss_policy():
    (
        selector,
        unary_logits,
        hidden_states,
        predecessor_ids,
        target_ids,
        targets,
        loss_mask,
    ) = _selector_objective_inputs()
    loss_config = resolve_loss_config("ce", "eager")
    candidate_ids = unary_logits.topk(selector.top_k, dim=-1).indices
    training_candidate_ids, target_positions, contains_target = (
        selector_training_candidates(candidate_ids, target_ids)
    )
    candidate_logits = selector.score_candidates(
        unary_logits, hidden_states, predecessor_ids, training_candidate_ids
    )

    selected_token_ids = training_candidate_ids.gather(
        -1, candidate_logits.argmax(dim=-1, keepdim=True)
    ).squeeze(-1)
    with pytest.raises(ValueError, match="Unknown selector miss policy"):
        compute_dflash2_metrics(
            unary_logits=unary_logits,
            targets=targets,
            correction=SelectorTrainingOutput(
                unary_candidate_ids=candidate_ids,
                candidate_logits=candidate_logits,
                target_positions=target_positions,
                contains_target=contains_target,
                selected_token_ids=selected_token_ids,
                target_ids=target_ids,
            ),
            loss_mask=loss_mask,
            block_size=4,
            top_k=selector.top_k,
            loss_config=loss_config,
            selector_miss_policy="bogus",
        )


def test_trainer_kwargs_include_selector_loss_alpha():
    train_kwargs, val_kwargs = DFlash2DraftModel.get_trainer_kwargs(
        loss_fn="ce",
        loss_implementation="eager",
        selector_loss_alpha=0.25,
    )

    assert train_kwargs["selector_loss_alpha"] == pytest.approx(0.25)
    assert val_kwargs["selector_loss_alpha"] == pytest.approx(0.25)


def test_trainer_kwargs_selector_miss_policy_defaults_to_strict():
    train_kwargs, val_kwargs = DFlash2DraftModel.get_trainer_kwargs(
        loss_fn="ce",
        loss_implementation="eager",
    )

    assert train_kwargs["selector_miss_policy"] == "strict"
    assert val_kwargs["selector_miss_policy"] == "strict"


def test_trainer_kwargs_include_selector_miss_policy():
    train_kwargs, val_kwargs = DFlash2DraftModel.get_trainer_kwargs(
        loss_fn="ce",
        loss_implementation="eager",
        selector_miss_policy="replace",
    )

    assert train_kwargs["selector_miss_policy"] == "replace"
    assert val_kwargs["selector_miss_policy"] == "replace"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_tiny_gpu_forward_backward_reaches_all_new_parameters():
    """A real training step must update every convolution and selector tensor."""
    torch.manual_seed(0)
    model = DFlash2DraftModel(_tiny_config()).to(  # type: ignore[call-arg]
        device="cuda",
        dtype=torch.bfloat16,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.isnan().any():
                torch.nn.init.normal_(parameter, std=0.02)

    seq_len = 32
    hidden_size = model.config.transformer_layer_config.hidden_size
    inputs = {
        "hidden_states": torch.randn(
            1,
            seq_len,
            2 * hidden_size,
            device="cuda",
            dtype=torch.bfloat16,
        ),
        "input_ids": torch.randint(
            0,
            model.verifier_vocab_size,
            (1, seq_len),
            device="cuda",
        ),
        "loss_mask": torch.ones(1, seq_len, device="cuda"),
        "verifier_last_hidden_states": torch.randn(
            1,
            seq_len,
            hidden_size,
            device="cuda",
            dtype=torch.bfloat16,
        ),
        "document_ids": torch.zeros(1, seq_len, device="cuda", dtype=torch.long),
    }
    eager_kl = resolve_loss_config("kl_div", "eager")

    _, loss, _ = model(  # type: ignore[call-arg]
        **inputs,
        max_anchors=4,
        loss_config=eager_kl,
    )
    assert torch.isfinite(loss)
    loss.backward()

    new_parameter_fragments = (
        "attention_conv",
        "mlp_conv",
        "candidate_selector",
    )
    new_parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if any(fragment in name for fragment in new_parameter_fragments)
    }
    assert new_parameters
    for name, parameter in new_parameters.items():
        assert parameter.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(parameter.grad).all(), f"non-finite gradient for {name}"
        assert torch.count_nonzero(parameter.grad), f"zero gradient for {name}"

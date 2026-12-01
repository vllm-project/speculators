"""Unit tests for speculators.train.layer_selection."""

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from speculators.train.layer_selection import (
    BIAS_TYPES,
    FunnelState,
    LayerSelectionPlan,
    StageBudget,
    TrialResult,
    TrialSpec,
    bias_type_weights,
    generate_depth_stratified_candidates,
    generate_single_layer_sweep,
    make_trial_id,
    parse_candidate_lines,
    run_staged_layer_selection,
    validate_candidates,
)


def test_single_layer_sweep_matches_stride_and_include_last():
    # Matches RFC #1015 Gemma-4-31B 60-layer stride-4 sweep (0, 4, ..., 56)
    gemma_sweep = generate_single_layer_sweep(60, stride=4)
    assert len(gemma_sweep) == 15
    assert gemma_sweep[0] == (0,)
    assert gemma_sweep[-1] == (56,)
    assert gemma_sweep == [(i,) for i in range(0, 60, 4)]

    with_last = generate_single_layer_sweep(60, stride=4, include_last=True)
    assert with_last[-2:] == [(56,), (59,)]

    sliced = generate_single_layer_sweep(32, stride=5, start=2, stop=20)
    assert sliced == [(2,), (7,), (12,), (17,)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_hidden_layers": 0},
        {"num_hidden_layers": 32, "stride": 0},
        {"num_hidden_layers": 32, "start": -1},
        {"num_hidden_layers": 32, "start": 10, "stop": 10},
        {"num_hidden_layers": 32, "stop": 33},
        {"num_hidden_layers": True},
    ],
)
def test_single_layer_sweep_rejects_invalid_args(kwargs):
    with pytest.raises(ValueError):
        generate_single_layer_sweep(**kwargs)


def test_depth_stratified_generation_respects_bias_gap_uniqueness_and_seed():
    first = generate_depth_stratified_candidates(
        num_hidden_layers=32,
        num_layer_ids=5,
        num_candidates_per_bias=3,
        bias_types=BIAS_TYPES,
        minimum_gap=1,
        seed=0,
    )
    second = generate_depth_stratified_candidates(
        num_hidden_layers=32,
        num_layer_ids=5,
        num_candidates_per_bias=3,
        bias_types=BIAS_TYPES,
        minimum_gap=1,
        seed=0,
    )
    assert first == second
    assert len(first) == len(BIAS_TYPES) * 3
    assert len(set(first)) == len(first)
    for candidate in first:
        assert len(candidate) == 5
        assert list(candidate) == sorted(candidate)
        assert candidate[0] >= 0
        assert candidate[-1] <= 31
        assert all(b - a > 1 for a, b in zip(candidate, candidate[1:], strict=False))

    # Zero-weight endpoints are excluded by deep/shallow/center weightings.
    deep_only = generate_depth_stratified_candidates(
        num_hidden_layers=16,
        num_layer_ids=3,
        num_candidates_per_bias=5,
        bias_types=("deep",),
        minimum_gap=1,
        seed=7,
    )
    assert all(0 not in candidate for candidate in deep_only)
    assert bias_type_weights("shallow", 5) == [4, 3, 2, 1, 0]
    assert bias_type_weights("center", 5) == [0, 1, 2, 1, 0]
    assert bias_type_weights("tails", 5) == [4, 2, 0, 2, 4]


def test_depth_stratified_generation_rejects_infeasible_or_exhausted_space():
    # At most ceil(6 / 2) = 3 layers can satisfy minimum_gap=1.
    with pytest.raises(ValueError, match="infeasible"):
        generate_depth_stratified_candidates(
            num_hidden_layers=6,
            num_layer_ids=4,
            minimum_gap=1,
        )

    # For num_hidden_layers=4, center weights are [0, 1, 1, 0], so only 2 layers
    # have positive weight and they are adjacent (cannot pick 2 with minimum_gap=1).
    with pytest.raises(ValueError, match="cannot form a candidate"):
        generate_depth_stratified_candidates(
            num_hidden_layers=4,
            num_layer_ids=2,
            bias_types=("center",),
            minimum_gap=1,
        )

    # Requesting more distinct candidates than exist fails cleanly instead of looping.
    with pytest.raises(ValueError, match="Could only sample"):
        generate_depth_stratified_candidates(
            num_hidden_layers=4,
            num_layer_ids=2,
            num_candidates_per_bias=5,
            bias_types=("uniform",),
            minimum_gap=1,
            seed=0,
            max_attempts_per_candidate=16,
        )


def test_validate_and_parse_candidates():
    text = """
    # deep
    28 12 4
    4, 12, 28   # duplicate of first after canonicalization
    # uniform
    2 14 25
    """
    parsed = parse_candidate_lines(text.splitlines())
    assert parsed == [(28, 12, 4), (4, 12, 28), (2, 14, 25)]

    deduped = validate_candidates(parsed, num_hidden_layers=32, minimum_gap=1)
    assert deduped == [(4, 12, 28), (2, 14, 25)]

    with pytest.raises(ValueError, match="Duplicate candidate"):
        validate_candidates(parsed, num_hidden_layers=32, deduplicate=False)

    # Final hidden state (id == num_hidden_layers) is allowed only when opted in.
    with pytest.raises(ValueError, match="out of bounds"):
        validate_candidates([[2, 14, 32]], num_hidden_layers=32)
    assert validate_candidates(
        [[2, 14, 32]], num_hidden_layers=32, allow_last_layer=True
    ) == [(2, 14, 32)]

    with pytest.raises(ValueError, match="Invalid layer id on line 2"):
        parse_candidate_lines(["1 2 3", "1 bad 3"])


@pytest.mark.parametrize(
    ("candidates", "kwargs", "match"),
    [
        ([], {"num_hidden_layers": 32}, "non-empty"),
        ([[]], {"num_hidden_layers": 32}, "non-empty"),
        ([[-1, 4]], {"num_hidden_layers": 32}, "out of bounds"),
        ([[2, 32]], {"num_hidden_layers": 32}, "out of bounds"),
        (
            [[2, 33]],
            {"num_hidden_layers": 32, "allow_last_layer": True},
            "out of bounds",
        ),
        ([[4, 4]], {"num_hidden_layers": 32}, "distinct"),
        ([[2, 10], [2, 10, 20]], {"num_hidden_layers": 32}, "same auxiliary layer"),
        (
            [[2, 10]],
            {"num_hidden_layers": 32, "expected_count": 3},
            "same auxiliary layer",
        ),
        ([[2, 3, 10]], {"num_hidden_layers": 32, "minimum_gap": 1}, "minimum_gap"),
        ([[True, 4]], {"num_hidden_layers": 32}, "integers"),
    ],
)
def test_validate_candidates_rejects_invalid_inputs(candidates, kwargs, match):
    with pytest.raises(ValueError, match=match):
        validate_candidates(candidates, **kwargs)


def test_three_stage_funnel_preserves_true_winner_despite_stage1_jitter(tmp_path: Path):
    """Exact RFC #1015 scenario: Stage 1 #1 and #2 swap at Stage 2 scale."""
    candidates = [
        (2, 10, 20, 30, 40),
        (4, 14, 24, 34, 44),
        (6, 16, 26, 36, 46),
        (8, 18, 28, 38, 48),
        (10, 20, 30, 40, 50),
        (12, 22, 32, 42, 52),
        (14, 24, 34, 44, 54),  # Stage 1 #1 (slightly noisy lead at 4k)
        (16, 26, 36, 46, 56),  # True winner: Stage 1 #2, overtakes in Stage 2
    ]
    stage1_leader = candidates[6]
    true_winner = candidates[7]
    third_finalist = candidates[5]

    plan = LayerSelectionPlan(
        num_hidden_layers=60,
        candidates=candidates,
        stages=(
            StageBudget(name="screen", sample_budget=4096, top_k=3),
            StageBudget(name="confirm", sample_budget=65536, top_k=1),
            StageBudget(name="final", sample_budget=262144, top_k=1),
        ),
    )

    stage1_scores: dict[tuple[int, ...], float] = {
        candidates[0]: 2.41,
        candidates[1]: 2.55,
        candidates[2]: 2.63,
        candidates[3]: 2.72,
        candidates[4]: 2.84,
        third_finalist: 2.96,
        stage1_leader: 3.12,
        true_winner: 3.09,
    }
    stage2_scores: dict[tuple[int, ...], float] = {
        third_finalist: 3.31,
        stage1_leader: 3.55,
        true_winner: 3.68,
    }
    stage3_scores: dict[tuple[int, ...], float] = {
        true_winner: 3.91,
    }
    scores_by_budget: dict[int, dict[tuple[int, ...], float]] = {
        4096: stage1_scores,
        65536: stage2_scores,
        262144: stage3_scores,
    }

    calls: list[TrialSpec] = []

    def evaluator(trial: TrialSpec) -> TrialResult:
        calls.append(trial)
        return TrialResult.from_spec(
            trial,
            status="succeeded",
            metric=scores_by_budget[trial.sample_budget][trial.layer_ids],
            metadata={"checkpoint": f"ckpt/{trial.trial_id}"},
        )

    ledger_path = tmp_path / "funnel_ledger.json"
    state = run_staged_layer_selection(plan, evaluator, ledger_path=ledger_path)

    # 8 Stage-1 + 3 Stage-2 + 1 Stage-3 = 12 trials instead of 24.
    assert len(calls) == 12
    assert state.winning_layer_ids == true_winner
    assert [s.stage_name for s in state.stage_summaries] == [
        "screen",
        "confirm",
        "final",
    ]
    assert state.stage_summaries[0].promoted_candidates == (
        stage1_leader,
        true_winner,
        third_finalist,
    )
    assert state.stage_summaries[1].promoted_candidates == (true_winner,)
    assert state.stage_summaries[2].promoted_candidates == (true_winner,)

    # Explicit {trial_id -> layer_ids} mapping covers every trial across all stages.
    assert len(state.trial_layer_map) == 12
    assert state.trial_layer_map[make_trial_id(2, true_winner)] == true_winner
    assert state.leaderboard()[0].trial_id == make_trial_id(2, true_winner)
    assert state.leaderboard()[0].metadata == {
        "checkpoint": f"ckpt/{make_trial_id(2, true_winner)}"
    }

    # Persisted JSON round-trips cleanly.
    reloaded = FunnelState.load(ledger_path)
    assert reloaded == state


def test_deterministic_tie_breaking_and_min_metric_direction():
    # Shuffled candidate input order must still tie-break by canonical layer_ids.
    candidates_a = [(10, 20), (2, 12), (6, 16)]
    candidates_b = [(6, 16), (10, 20), (2, 12)]
    stages = (StageBudget(name="screen", sample_budget=1024, top_k=2),)

    plan_max_a = LayerSelectionPlan(
        num_hidden_layers=32, candidates=candidates_a, stages=stages
    )
    plan_max_b = LayerSelectionPlan(
        num_hidden_layers=32, candidates=candidates_b, stages=stages
    )

    state_a = run_staged_layer_selection(plan_max_a, lambda _trial: 2.5)
    state_b = run_staged_layer_selection(plan_max_b, lambda _trial: 2.5)
    assert state_a.stage_summaries[0].promoted_candidates == ((2, 12), (6, 16))
    assert state_b.stage_summaries[0].promoted_candidates == ((2, 12), (6, 16))
    assert state_a.winning_layer_ids == (2, 12)

    # metric_direction="min" selects lowest loss with identical tie-breaking.
    plan_min = LayerSelectionPlan(
        num_hidden_layers=32,
        candidates=candidates_a,
        stages=stages,
        metric_name="val_loss",
        metric_direction="min",
    )
    losses: dict[tuple[int, ...], float] = {(10, 20): 1.2, (2, 12): 0.8, (6, 16): 0.8}
    state_min = run_staged_layer_selection(
        plan_min, lambda trial: losses[trial.layer_ids]
    )
    assert state_min.stage_summaries[0].promoted_candidates == ((2, 12), (6, 16))
    assert state_min.winning_layer_ids == (2, 12)


def test_failed_trials_are_isolated_and_all_failed_raises(tmp_path: Path):
    plan = LayerSelectionPlan(
        num_hidden_layers=24,
        candidates=[(2, 10), (4, 14), (6, 18), (8, 22)],
        stages=(
            StageBudget(name="screen", sample_budget=2048, top_k=2),
            StageBudget(name="confirm", sample_budget=8192, top_k=1),
        ),
    )

    def flaky_evaluator(trial: TrialSpec) -> TrialResult | float:
        if trial.stage_index == 0 and trial.layer_ids == (2, 10):
            raise RuntimeError("CUDA OOM")
        if trial.stage_index == 0 and trial.layer_ids == (4, 14):
            return math.nan
        if trial.stage_index == 0 and trial.layer_ids == (6, 18):
            return TrialResult(
                trial_id=trial.trial_id,
                stage_index=trial.stage_index,
                stage_name=trial.stage_name,
                layer_ids=trial.layer_ids,
                sample_budget=trial.sample_budget,
                epochs=trial.epochs,
                status="failed",
                error="vLLM server timeout",
            )
        return 3.25 if trial.stage_index == 0 else 3.70

    ledger_path = tmp_path / "flaky.json"
    state = run_staged_layer_selection(plan, flaky_evaluator, ledger_path=ledger_path)

    # Only 1 of 4 Stage 1 trials succeeded; it still advances cleanly to Stage 2.
    assert state.winning_layer_ids == (8, 22)
    assert len(state.stage_summaries[0].failed_trial_ids) == 3
    assert state.stage_summaries[0].promoted_candidates == ((8, 22),)
    assert state.trials[make_trial_id(0, (2, 10))].error == "RuntimeError: CUDA OOM"
    assert "non-finite" in (state.trials[make_trial_id(0, (4, 14))].error or "")
    assert state.trials[make_trial_id(0, (6, 18))].error == "vLLM server timeout"

    # fail_fast persists the failing trial before propagating the error.
    ff_ledger = tmp_path / "fail_fast.json"
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        run_staged_layer_selection(
            plan, flaky_evaluator, ledger_path=ff_ledger, fail_fast=True
        )
    persisted = FunnelState.load(ff_ledger)
    assert persisted.trials[make_trial_id(0, (2, 10))].status == "failed"

    # All-failed stage raises clearly after persisting failures.
    all_fail_ledger = tmp_path / "all_fail.json"
    with pytest.raises(RuntimeError, match="All 4 trial\\(s\\) failed"):
        run_staged_layer_selection(
            plan,
            lambda _trial: (_ for _ in ()).throw(RuntimeError("down")),
            ledger_path=all_fail_ledger,
        )
    assert len(FunnelState.load(all_fail_ledger).trials) == 4


def test_ledger_resume_skips_completed_trials_and_supports_retry_failed(tmp_path: Path):
    plan = LayerSelectionPlan(
        num_hidden_layers=32,
        candidates=[(2, 12), (4, 16), (6, 20), (8, 24)],
        stages=(
            StageBudget(name="screen", sample_budget=2048, top_k=2),
            StageBudget(name="confirm", sample_budget=16384, top_k=1),
        ),
    )
    ledger_path = tmp_path / "resume_ledger.json"

    # Run 1: crash after 2 Stage-1 trials complete (3rd fails under fail_fast).
    run1_calls: list[str] = []

    def crash_mid_stage1(trial: TrialSpec) -> float:
        run1_calls.append(trial.trial_id)
        if trial.layer_ids == (6, 20):
            raise RuntimeError("transient network drop")
        stage1_partial: dict[tuple[int, ...], float] = {
            (2, 12): 2.6,
            (4, 16): 2.9,
        }
        return stage1_partial[trial.layer_ids]

    with pytest.raises(RuntimeError, match="transient network drop"):
        run_staged_layer_selection(
            plan, crash_mid_stage1, ledger_path=ledger_path, fail_fast=True
        )
    assert run1_calls == [
        make_trial_id(0, (2, 12)),
        make_trial_id(0, (4, 16)),
        make_trial_id(0, (6, 20)),
    ]

    # Run 2 (retry_failed=False): skips the 2 succeeded AND 1 failed trial, runs only
    # the remaining Stage-1 trial plus the 2 Stage-2 finalists.
    run2_calls: list[str] = []
    scores: dict[tuple[int, tuple[int, ...]], float] = {
        (0, (8, 24)): 3.1,
        (1, (8, 24)): 3.4,
        (1, (4, 16)): 3.2,
    }

    def resume_without_retry(trial: TrialSpec) -> float:
        run2_calls.append(trial.trial_id)
        return scores[(trial.stage_index, trial.layer_ids)]

    state2 = run_staged_layer_selection(
        plan, resume_without_retry, ledger_path=ledger_path, resume=True
    )
    assert run2_calls == [
        make_trial_id(0, (8, 24)),
        make_trial_id(1, (8, 24)),
        make_trial_id(1, (4, 16)),
    ]
    assert state2.winning_layer_ids == (8, 24)

    # Run 3 (already completed, retry_failed=False): zero evaluator calls.
    run3_calls: list[str] = []

    def should_not_run(trial: TrialSpec) -> float:
        run3_calls.append(trial.trial_id)
        return 0.0

    state3 = run_staged_layer_selection(
        plan,
        should_not_run,
        ledger_path=ledger_path,
        resume=True,
    )
    assert run3_calls == []
    assert state3 == state2

    # Run 4 (retry_failed=True): re-runs ONLY the previously failed (6, 20) in Stage 1;
    # now it scores highest (3.5), enters Stage 2, and wins (3.9), while (8, 24) in
    # Stage 2 is still reused from the ledger!
    run4_calls: list[str] = []
    recovered_scores: dict[tuple[int, tuple[int, ...]], float] = {
        (0, (6, 20)): 3.5,
        (1, (6, 20)): 3.9,
    }

    def recover_failed_trial(trial: TrialSpec) -> float:
        run4_calls.append(trial.trial_id)
        return recovered_scores[(trial.stage_index, trial.layer_ids)]

    state4 = run_staged_layer_selection(
        plan,
        recover_failed_trial,
        ledger_path=ledger_path,
        resume=True,
        retry_failed=True,
    )
    assert run4_calls == [
        make_trial_id(0, (6, 20)),
        make_trial_id(1, (6, 20)),
    ]
    assert state4.winning_layer_ids == (6, 20)

    # Incompatible plan on resume fails loudly rather than reusing stale trials.
    different_plan = LayerSelectionPlan(
        num_hidden_layers=32,
        candidates=[(2, 12), (4, 16), (6, 20), (8, 24)],
        stages=(StageBudget(name="screen", sample_budget=4096, top_k=1),),
    )
    with pytest.raises(ValueError, match="does not match"):
        run_staged_layer_selection(
            different_plan, lambda _trial: 1.0, ledger_path=ledger_path, resume=True
        )

    # resume=False starts fresh and overwrites the existing ledger cleanly.
    fresh_state = run_staged_layer_selection(
        different_plan,
        lambda trial: float(trial.layer_ids[0]),
        ledger_path=ledger_path,
        resume=False,
    )
    assert fresh_state.winning_layer_ids == (8, 24)
    assert len(fresh_state.trials) == 4
    assert FunnelState.load(ledger_path) == fresh_state


def test_edge_cases_top_k_exceeds_candidates_and_single_stage():
    # top_k >= len(candidates) promotes all candidates in ranked order.
    plan_wide_k = LayerSelectionPlan(
        num_hidden_layers=16,
        candidates=[(1, 5), (3, 9), (5, 13)],
        stages=(
            StageBudget(name="screen", sample_budget=1024, top_k=10),
            StageBudget(name="confirm", sample_budget=1024, epochs=4, top_k=1),
        ),
    )
    seen_stage2: list[tuple[int, ...]] = []

    def evaluator(trial: TrialSpec) -> float:
        if trial.stage_index == 0:
            s1: dict[tuple[int, ...], float] = {
                (1, 5): 2.0,
                (3, 9): 2.8,
                (5, 13): 2.4,
            }
            return s1[trial.layer_ids]
        seen_stage2.append(trial.layer_ids)
        s2: dict[tuple[int, ...], float] = {
            (1, 5): 3.1,
            (3, 9): 3.0,
            (5, 13): 3.3,
        }
        return s2[trial.layer_ids]

    state = run_staged_layer_selection(plan_wide_k, evaluator)
    assert state.stage_summaries[0].promoted_candidates == ((3, 9), (5, 13), (1, 5))
    assert seen_stage2 == [(3, 9), (5, 13), (1, 5)]
    assert state.winning_layer_ids == (5, 13)

    # Single-stage funnel selects winner directly.
    single_stage_plan = LayerSelectionPlan(
        num_hidden_layers=16,
        candidates=[(0,), (8,), (15,)],
        stages=(StageBudget(name="only", sample_budget=2048, top_k=1),),
    )
    single_state = run_staged_layer_selection(
        single_stage_plan, lambda trial: float(trial.layer_ids[0])
    )
    assert len(single_state.stage_summaries) == 1
    assert single_state.winning_layer_ids == (15,)


@pytest.mark.parametrize(
    ("stages", "match"),
    [
        ((), "at least 1"),
        (
            (
                StageBudget(name="s1", sample_budget=8192, top_k=2),
                StageBudget(name="s2", sample_budget=4096, top_k=1),
            ),
            "sample_budget",
        ),
        (
            (
                StageBudget(name="s1", sample_budget=4096, epochs=1, top_k=2),
                StageBudget(name="s2", sample_budget=4096, epochs=1, top_k=1),
            ),
            "effective budget",
        ),
        (
            (
                StageBudget(name="s1", sample_budget=4096, top_k=2),
                StageBudget(name="s2", sample_budget=8192, top_k=4),
            ),
            "top_k",
        ),
        (
            (
                StageBudget(name="dup", sample_budget=4096, top_k=2),
                StageBudget(name="dup", sample_budget=8192, top_k=1),
            ),
            "Duplicate stage name",
        ),
    ],
)
def test_plan_rejects_invalid_stage_budgets(stages, match):
    with pytest.raises(ValidationError, match=match):
        LayerSelectionPlan(
            num_hidden_layers=16,
            candidates=[(1,), (5,), (9,)],
            stages=stages,
        )


def test_stage_budget_and_evaluator_contract_validation(tmp_path: Path):
    with pytest.raises(ValidationError):
        StageBudget(name="bad", sample_budget=0, top_k=1)
    with pytest.raises(ValidationError):
        StageBudget(name="bad", sample_budget=1024, top_k=0)
    with pytest.raises(ValidationError):
        StageBudget(name="bad", sample_budget=True, top_k=1)  # type: ignore[arg-type]

    plan = LayerSelectionPlan(
        num_hidden_layers=16,
        candidates=[(2, 10)],
        stages=(StageBudget(name="s1", sample_budget=1024, top_k=1),),
    )

    # Evaluator returning wrong TrialResult identity raises ValueError immediately.
    def wrong_result(_trial: TrialSpec) -> TrialResult:
        return TrialResult(
            trial_id=make_trial_id(0, (4, 12)),
            stage_index=0,
            stage_name="s1",
            layer_ids=(4, 12),
            sample_budget=1024,
            status="succeeded",
            metric=3.0,
        )

    with pytest.raises(ValueError, match="does not match requested TrialSpec"):
        run_staged_layer_selection(plan, wrong_result)

    # Evaluator returning a boolean instead of float raises TypeError immediately.
    with pytest.raises(TypeError, match="float or TrialResult"):
        run_staged_layer_selection(plan, lambda _trial: True)  # type: ignore[arg-type, return-value]

    # Plan loaded from JSON/dict canonicalizes and deduplicates unsorted lists.
    raw_plan = LayerSelectionPlan.model_validate(
        {
            "num_hidden_layers": 16,
            "candidates": [[10, 2], [2, 10], [14, 4]],
            "stages": [{"name": "s1", "sample_budget": 1024, "top_k": 1}],
        }
    )
    assert raw_plan.candidates == ((2, 10), (4, 14))
    assert raw_plan.num_aux_layers == 2

    # Tampered ledger JSON with unsupported schema_version is rejected on load.
    state = run_staged_layer_selection(plan, lambda _trial: 2.5)
    bad_ledger = tmp_path / "bad_schema.json"
    payload = json.loads(state.model_dump_json())
    payload["schema_version"] = 99
    bad_ledger.write_text(json.dumps(payload))
    with pytest.raises(ValidationError, match="Unsupported funnel ledger"):
        FunnelState.load(bad_ledger)


def test_retry_displaced_finalist_excluded_from_rank_stage_and_leaderboard(
    tmp_path: Path,
):
    """Displaced Stage-2 winner stays in ledger history but not active rankings."""
    cand_a, cand_b, cand_c, cand_d = (2, 12), (4, 16), (6, 20), (8, 24)
    plan = LayerSelectionPlan(
        num_hidden_layers=32,
        candidates=[cand_a, cand_b, cand_c, cand_d],
        stages=(
            StageBudget(name="screen", sample_budget=2048, top_k=2),
            StageBudget(name="confirm", sample_budget=16384, top_k=1),
        ),
    )
    ledger_path = tmp_path / "displaced_finalist.json"

    # Run 1: cand_c fails in stage 1; cand_d & cand_b advance, cand_b wins stage 2
    # with 5.0.
    run1_scores: dict[tuple[int, tuple[int, ...]], float] = {
        (0, cand_a): 2.6,
        (0, cand_b): 2.9,
        (0, cand_d): 3.1,
        (1, cand_d): 3.4,
        (1, cand_b): 5.0,
    }

    def eval_run1(trial: TrialSpec) -> float:
        if trial.stage_index == 0 and trial.layer_ids == cand_c:
            raise RuntimeError("transient OOM")
        return run1_scores[(trial.stage_index, trial.layer_ids)]

    state1 = run_staged_layer_selection(plan, eval_run1, ledger_path=ledger_path)
    assert state1.winning_layer_ids == cand_b
    assert [t.layer_ids for t in state1.rank_stage(1)] == [cand_b, cand_d]
    assert state1.leaderboard()[0].layer_ids == cand_b

    # Run 2 (retry_failed=True): cand_c recovers in stage 1 (3.5), displacing cand_b,
    # and wins stage 2 with 3.9 (< cand_b's old 5.0).
    run2_scores: dict[tuple[int, tuple[int, ...]], float] = {
        (0, cand_c): 3.5,
        (1, cand_c): 3.9,
    }
    state2 = run_staged_layer_selection(
        plan,
        lambda trial: run2_scores[(trial.stage_index, trial.layer_ids)],
        ledger_path=ledger_path,
        resume=True,
        retry_failed=True,
    )
    assert state2.winning_layer_ids == cand_c
    # Active stage-2 ranking and overall leaderboard exclude displaced cand_b.
    assert [t.layer_ids for t in state2.rank_stage(1)] == [cand_c, cand_d]
    assert state2.leaderboard()[0].layer_ids == cand_c
    assert make_trial_id(1, cand_b) not in {t.trial_id for t in state2.leaderboard()}
    # Displaced cand_b remains stored in the ledger for history and future reuse.
    assert make_trial_id(1, cand_b) in state2.trials
    assert state2.trials[make_trial_id(1, cand_b)].metric == 5.0

    # Reload and no-op resume preserve the identical active ranking.
    reloaded = FunnelState.load(ledger_path)
    assert [t.trial_id for t in reloaded.rank_stage(1)] == [
        make_trial_id(1, cand_c),
        make_trial_id(1, cand_d),
    ]
    assert [t.trial_id for t in reloaded.leaderboard()] == [
        t.trial_id for t in state2.leaderboard()
    ]
    resume_calls: list[str] = []

    def no_op_eval(trial: TrialSpec) -> float:
        resume_calls.append(trial.trial_id)
        return 0.0

    resumed = run_staged_layer_selection(
        plan, no_op_eval, ledger_path=ledger_path, resume=True
    )
    assert resume_calls == []
    assert [t.trial_id for t in resumed.leaderboard()] == [
        t.trial_id for t in state2.leaderboard()
    ]


def test_trial_result_rejects_boolean_metric():
    spec = TrialSpec(
        trial_id=make_trial_id(0, (2, 10)),
        stage_index=0,
        stage_name="screen",
        layer_ids=(2, 10),
        sample_budget=1024,
    )
    for bad_metric in (True, False):
        with pytest.raises(ValidationError, match="not a boolean"):
            TrialResult.from_spec(spec, status="succeeded", metric=bad_metric)
    with pytest.raises(ValidationError, match="not a boolean"):
        TrialResult.model_validate(
            {
                "trial_id": spec.trial_id,
                "stage_index": 0,
                "stage_name": "screen",
                "layer_ids": [2, 10],
                "sample_budget": 1024,
                "status": "succeeded",
                "metric": True,
            }
        )
    # Valid int/float metrics and failed metric=None remain accepted.
    assert TrialResult.from_spec(spec, status="succeeded", metric=3).metric == 3.0
    assert TrialResult.from_spec(spec, status="succeeded", metric=2.75).metric == 2.75
    assert TrialResult.from_spec(spec, status="failed", error="oom").metric is None


def test_funnel_state_rejects_trials_outside_plan_candidates(tmp_path: Path):
    plan = LayerSelectionPlan(
        num_hidden_layers=24,
        candidates=[(2, 10), (4, 14)],
        stages=(StageBudget(name="screen", sample_budget=1024, top_k=1),),
    )
    state = run_staged_layer_selection(plan, lambda _trial: 2.5)
    payload = json.loads(state.model_dump_json())

    # Inject a structurally valid trial for (6, 18), which is NOT in plan.candidates.
    rogue_id = make_trial_id(0, (6, 18))
    payload["trials"][rogue_id] = {
        "trial_id": rogue_id,
        "stage_index": 0,
        "stage_name": "screen",
        "layer_ids": [6, 18],
        "sample_budget": 1024,
        "epochs": 1,
        "status": "succeeded",
        "metric": 9.9,
        "error": None,
        "metadata": {},
    }
    rogue_ledger = tmp_path / "rogue_trial.json"
    rogue_ledger.write_text(json.dumps(payload))
    with pytest.raises(ValidationError, match="not in plan.candidates"):
        FunnelState.load(rogue_ledger)

    # Also reject a winning_layer_ids outside plan.candidates.
    payload_bad_winner = json.loads(state.model_dump_json())
    payload_bad_winner["winning_layer_ids"] = [6, 18]
    bad_winner_ledger = tmp_path / "bad_winner.json"
    bad_winner_ledger.write_text(json.dumps(payload_bad_winner))
    with pytest.raises(ValidationError, match="not in plan.candidates"):
        FunnelState.load(bad_winner_ledger)


def test_depth_stratified_backtracks_when_later_bias_needs_earlier_candidate():
    # Exact scenario: with 3 layers, shallow weights are [2, 1, 0] and center weights
    # are [0, 1, 0]. Even if shallow initially draws (1,), backtracking reassigns
    # shallow to (0,) so center can take (1,) deterministically.
    first = generate_depth_stratified_candidates(
        num_hidden_layers=3,
        num_layer_ids=1,
        num_candidates_per_bias=1,
        bias_types=("shallow", "center"),
        minimum_gap=1,
        seed=0,
    )
    second = generate_depth_stratified_candidates(
        num_hidden_layers=3,
        num_layer_ids=1,
        num_candidates_per_bias=1,
        bias_types=("shallow", "center"),
        minimum_gap=1,
        seed=0,
    )
    assert first == second
    assert first == [(0,), (1,)]

    # Multi-hop chain: uniform ({0,1,2}), deep ({1,2}), center ({1}) all succeed.
    chain = generate_depth_stratified_candidates(
        num_hidden_layers=3,
        num_layer_ids=1,
        num_candidates_per_bias=1,
        bias_types=("uniform", "deep", "center"),
        minimum_gap=0,
        seed=0,
    )
    assert len(set(chain)) == 3
    assert chain[2] == (1,)
    assert chain[1] == (2,)
    assert chain[0] == (0,)

    # Multi-candidate per bias: uniform ({0,1,2,3}) releases {1,2} to center ({1,2}).
    multi = generate_depth_stratified_candidates(
        num_hidden_layers=4,
        num_layer_ids=1,
        num_candidates_per_bias=2,
        bias_types=("uniform", "center"),
        minimum_gap=0,
        seed=0,
    )
    assert len(set(multi)) == 4
    assert set(multi[:2]) == {(0,), (3,)}
    assert set(multi[2:]) == {(1,), (2,)}

    # Truly infeasible request (center has only 1 positive-weight layer) still raises.
    with pytest.raises(ValueError, match="Could only sample"):
        generate_depth_stratified_candidates(
            num_hidden_layers=3,
            num_layer_ids=1,
            num_candidates_per_bias=2,
            bias_types=("shallow", "center"),
            minimum_gap=0,
            seed=0,
            max_attempts_per_candidate=16,
        )

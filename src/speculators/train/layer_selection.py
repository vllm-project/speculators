"""Staged hidden-state layer-selection funnel core and deterministic trial ledger.

Provides candidate generation and validation, staged cheap-to-expensive
narrowing, and atomic JSON ledger persistence with resume support for RFC #1015.
All candidates within a sweep share a fixed auxiliary layer count so small-budget
rankings control for drafter projector capacity.
"""

import math
import random
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from speculators.provenance import atomic_write

__all__ = [
    "BIAS_TYPES",
    "SCHEMA_VERSION",
    "DepthBias",
    "FunnelState",
    "LayerSelectionPlan",
    "MetricDirection",
    "StageBudget",
    "StageSummary",
    "TrialEvaluator",
    "TrialResult",
    "TrialSpec",
    "TrialStatus",
    "bias_type_weights",
    "generate_depth_stratified_candidates",
    "generate_single_layer_sweep",
    "make_trial_id",
    "parse_candidate_lines",
    "run_staged_layer_selection",
    "validate_candidates",
]

SCHEMA_VERSION = 1

DepthBias = Literal["uniform", "deep", "shallow", "center", "tails"]
MetricDirection = Literal["max", "min"]
TrialStatus = Literal["succeeded", "failed"]

BIAS_TYPES: tuple[DepthBias, ...] = (
    "uniform",
    "deep",
    "shallow",
    "center",
    "tails",
)


def _reject_bool_int(value: Any, field_name: str) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, not a boolean")
    return value


def _validate_int_arg(value: int, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def bias_type_weights(bias_type: DepthBias, num_hidden_layers: int) -> list[int]:
    """Per-layer sampling weights over ``[0, num_hidden_layers - 1]``.

    Matches the depth-bias weightings in ``scripts/sample_layer_candidates.py``:
    ``uniform`` (flat), ``deep`` (proportional to layer id), ``shallow`` (reverse
    of deep), ``center`` (peaked mid-depth), and ``tails`` (peaked at both ends).
    """
    _validate_int_arg(num_hidden_layers, "num_hidden_layers", minimum=1)
    if bias_type not in BIAS_TYPES:
        raise ValueError(
            f"Unsupported bias_type {bias_type!r}; expected one of {BIAS_TYPES}"
        )
    last = num_hidden_layers - 1
    if bias_type == "uniform":
        return [1] * num_hidden_layers
    if bias_type == "deep":
        return list(range(num_hidden_layers))
    if bias_type == "shallow":
        return [last - i for i in range(num_hidden_layers)]
    if bias_type == "center":
        return [min(i, last - i) for i in range(num_hidden_layers)]
    return [abs(2 * i - last) for i in range(num_hidden_layers)]


def _max_picks(ids: Sequence[int], minimum_gap: int) -> int:
    """Largest count of sorted ``ids`` with pairwise gap > ``minimum_gap``."""
    count = 0
    prev: int | None = None
    for layer_id in ids:
        if prev is None or layer_id - prev > minimum_gap:
            count += 1
            prev = layer_id
    return count


def _sample_weighted_candidate(
    weights: Sequence[int],
    size: int,
    minimum_gap: int,
    rng: random.Random,
) -> tuple[int, ...]:
    """Sample one sorted candidate of ``size`` ids satisfying ``minimum_gap``."""
    allowed = [True] * len(weights)
    picked: list[int] = []
    for _ in range(size):
        remaining = size - len(picked) - 1
        eligible = [
            i
            for i, (weight, ok) in enumerate(zip(weights, allowed, strict=True))
            if ok and weight > 0
        ]
        safe = [
            i
            for i in eligible
            if _max_picks(
                [j for j in eligible if not (i - minimum_gap <= j <= i + minimum_gap)],
                minimum_gap,
            )
            >= remaining
        ]
        if not safe:
            raise ValueError(
                "No eligible layers left to sample; reduce num_layer_ids or "
                "minimum_gap, or choose a bias_type with more positive-weight layers."
            )
        threshold = rng.random() * sum(weights[i] for i in safe)
        cumulative = 0
        chosen = safe[-1]
        for i in safe:
            cumulative += weights[i]
            if threshold < cumulative:
                chosen = i
                break
        picked.append(chosen)
        lo = max(0, chosen - minimum_gap)
        hi = min(len(weights), chosen + minimum_gap + 1)
        allowed[lo:hi] = [False] * (hi - lo)
    return tuple(sorted(picked))


def _canonicalize_single_candidate(
    raw_ids: Sequence[int],
    *,
    max_layer_id: int,
    minimum_gap: int,
) -> tuple[int, ...]:
    if not raw_ids:
        raise ValueError("Candidate layer-id list must be non-empty")
    validated: list[int] = []
    for layer_id in raw_ids:
        if isinstance(layer_id, bool) or not isinstance(layer_id, int):
            raise ValueError(f"Layer ids must be integers, got {layer_id!r}")
        if layer_id < 0 or layer_id > max_layer_id:
            raise ValueError(
                f"Layer id {layer_id} out of bounds for [0, {max_layer_id}]"
            )
        validated.append(layer_id)
    if len(set(validated)) != len(validated):
        raise ValueError(
            f"Layer ids within a candidate must be distinct, got {list(raw_ids)}"
        )
    canonical = tuple(sorted(validated))
    if minimum_gap > 0:
        for prev, curr in zip(canonical, canonical[1:], strict=False):
            if curr - prev <= minimum_gap:
                raise ValueError(
                    f"Candidate {list(canonical)} violates minimum_gap={minimum_gap} "
                    f"between layers {prev} and {curr}"
                )
    return canonical


def validate_candidates(
    candidates: Sequence[Sequence[int]],
    *,
    num_hidden_layers: int,
    expected_count: int | None = None,
    allow_last_layer: bool = False,
    minimum_gap: int = 0,
    deduplicate: bool = True,
) -> list[tuple[int, ...]]:
    """Validate, canonicalize, and optionally deduplicate fixed-width candidates.

    All candidates must have the same auxiliary layer count so rankings control
    for projector width. Layer ids span ``[0, num_hidden_layers - 1]`` by default
    or ``[0, num_hidden_layers]`` when ``allow_last_layer=True``.
    """
    _validate_int_arg(num_hidden_layers, "num_hidden_layers", minimum=1)
    _validate_int_arg(minimum_gap, "minimum_gap", minimum=0)
    if expected_count is not None:
        _validate_int_arg(expected_count, "expected_count", minimum=1)
    if not candidates:
        raise ValueError("candidates must be non-empty")

    max_layer_id = num_hidden_layers if allow_last_layer else num_hidden_layers - 1
    target_count = expected_count
    normalized: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    for raw_ids in candidates:
        canonical = _canonicalize_single_candidate(
            raw_ids,
            max_layer_id=max_layer_id,
            minimum_gap=minimum_gap,
        )
        if target_count is None:
            target_count = len(canonical)
        elif len(canonical) != target_count:
            raise ValueError(
                "All candidates in a layer-selection sweep must have the same "
                f"auxiliary layer count ({target_count}) to control for projector "
                f"width, got {len(canonical)} in {list(canonical)}"
            )
        if canonical in seen:
            if not deduplicate:
                raise ValueError(f"Duplicate candidate layer set: {list(canonical)}")
            continue
        seen.add(canonical)
        normalized.append(canonical)
    return normalized


def generate_single_layer_sweep(
    num_hidden_layers: int,
    *,
    stride: int = 1,
    start: int = 0,
    stop: int | None = None,
    include_last: bool = False,
) -> list[tuple[int, ...]]:
    """Generate single-layer stride-sweep candidates over ``[start, stop)``."""
    _validate_int_arg(num_hidden_layers, "num_hidden_layers", minimum=1)
    _validate_int_arg(stride, "stride", minimum=1)
    _validate_int_arg(start, "start", minimum=0)
    resolved_stop = num_hidden_layers if stop is None else stop
    _validate_int_arg(resolved_stop, "stop", minimum=1)
    if resolved_stop > num_hidden_layers or start >= resolved_stop:
        raise ValueError(
            f"Invalid sweep range [{start}, {resolved_stop}) for "
            f"num_hidden_layers={num_hidden_layers}"
        )
    ids = list(range(start, resolved_stop, stride))
    last_id = resolved_stop - 1
    if include_last and ids[-1] != last_id:
        ids.append(last_id)
    return [(layer_id,) for layer_id in ids]


def _sample_until_free(
    weights: Sequence[int],
    *,
    num_layer_ids: int,
    minimum_gap: int,
    rng: random.Random,
    max_attempts: int,
    seen: set[tuple[int, ...]],
    owner: dict[tuple[int, ...], int],
    excluded_owners: set[int],
) -> tuple[tuple[int, ...] | None, list[tuple[int, ...]]]:
    """Sample until finding an unseen candidate, recording distinct-owner collisions."""
    collided: list[tuple[int, ...]] = []
    collided_owners: set[int] = set()
    for _ in range(max_attempts):
        draw = _sample_weighted_candidate(weights, num_layer_ids, minimum_gap, rng)
        if draw not in seen:
            return draw, collided
        draw_owner = owner[draw]
        if draw_owner not in excluded_owners and draw_owner not in collided_owners:
            collided_owners.add(draw_owner)
            collided.append(draw)
    return None, collided


def _try_release_candidate(
    candidate: tuple[int, ...],
    *,
    weights_list: Sequence[list[int]],
    num_layer_ids: int,
    minimum_gap: int,
    rng: random.Random,
    max_attempts: int,
    slots_by_bias: list[list[tuple[int, ...]]],
    owner: dict[tuple[int, ...], int],
    seen: set[tuple[int, ...]],
    visited_owners: set[int],
) -> bool:
    """Vacate ``candidate`` by reassigning its owner bias to another valid draw."""
    owner_idx = owner[candidate]
    if owner_idx in visited_owners:
        return False
    visited_owners.add(owner_idx)

    replacement, collided = _sample_until_free(
        weights_list[owner_idx],
        num_layer_ids=num_layer_ids,
        minimum_gap=minimum_gap,
        rng=rng,
        max_attempts=max_attempts,
        seen=seen,
        owner=owner,
        excluded_owners=visited_owners,
    )
    if replacement is None:
        for alt in collided:
            if _try_release_candidate(
                alt,
                weights_list=weights_list,
                num_layer_ids=num_layer_ids,
                minimum_gap=minimum_gap,
                rng=rng,
                max_attempts=max_attempts,
                slots_by_bias=slots_by_bias,
                owner=owner,
                seen=seen,
                visited_owners=visited_owners,
            ):
                replacement = alt
                break
    if replacement is None:
        return False

    slot_pos = slots_by_bias[owner_idx].index(candidate)
    slots_by_bias[owner_idx][slot_pos] = replacement
    del owner[candidate]
    seen.remove(candidate)
    owner[replacement] = owner_idx
    seen.add(replacement)
    return True


def _acquire_candidate_for_bias(
    bias_idx: int,
    *,
    weights_list: Sequence[list[int]],
    num_layer_ids: int,
    minimum_gap: int,
    rng: random.Random,
    max_attempts: int,
    slots_by_bias: list[list[tuple[int, ...]]],
    owner: dict[tuple[int, ...], int],
    seen: set[tuple[int, ...]],
) -> tuple[int, ...] | None:
    """Draw a free candidate for ``bias_idx``, backtracking to earlier biases."""
    chosen, collided = _sample_until_free(
        weights_list[bias_idx],
        num_layer_ids=num_layer_ids,
        minimum_gap=minimum_gap,
        rng=rng,
        max_attempts=max_attempts,
        seen=seen,
        owner=owner,
        excluded_owners={bias_idx},
    )
    if chosen is not None:
        return chosen
    visited_owners = {bias_idx}
    for candidate in collided:
        if _try_release_candidate(
            candidate,
            weights_list=weights_list,
            num_layer_ids=num_layer_ids,
            minimum_gap=minimum_gap,
            rng=rng,
            max_attempts=max_attempts,
            slots_by_bias=slots_by_bias,
            owner=owner,
            seen=seen,
            visited_owners=visited_owners,
        ):
            return candidate
    return None


def generate_depth_stratified_candidates(
    num_hidden_layers: int,
    num_layer_ids: int,
    *,
    num_candidates_per_bias: int = 4,
    bias_types: Sequence[DepthBias] = BIAS_TYPES,
    minimum_gap: int = 1,
    seed: int | None = None,
    max_attempts_per_candidate: int = 128,
) -> list[tuple[int, ...]]:
    """Sample unique depth-stratified k-layer candidate sets over ``[0, N - 1]``.

    Uses the same depth weightings and exclusive pairwise ``minimum_gap`` rule as
    ``scripts/sample_layer_candidates.py``, enforcing uniqueness across draws.
    """
    _validate_int_arg(num_hidden_layers, "num_hidden_layers", minimum=1)
    _validate_int_arg(num_layer_ids, "num_layer_ids", minimum=1)
    _validate_int_arg(num_candidates_per_bias, "num_candidates_per_bias", minimum=1)
    _validate_int_arg(minimum_gap, "minimum_gap", minimum=0)
    _validate_int_arg(
        max_attempts_per_candidate, "max_attempts_per_candidate", minimum=1
    )
    if not bias_types:
        raise ValueError("bias_types must be non-empty")

    max_size = -(-num_hidden_layers // (minimum_gap + 1))
    if num_layer_ids > max_size:
        raise ValueError(
            f"num_layer_ids={num_layer_ids} is infeasible: at most {max_size} ids "
            f"from {num_hidden_layers} layers satisfy |a - b| > {minimum_gap}"
        )

    ordered_biases: list[DepthBias] = []
    weights_list: list[list[int]] = []
    for bias_type in dict.fromkeys(bias_types):
        weights = bias_type_weights(bias_type, num_hidden_layers)
        positive_ids = [i for i, weight in enumerate(weights) if weight > 0]
        if _max_picks(positive_ids, minimum_gap) < num_layer_ids:
            raise ValueError(
                f"bias_type={bias_type!r} cannot form a candidate of size "
                f"{num_layer_ids} with minimum_gap={minimum_gap} at "
                f"num_hidden_layers={num_hidden_layers}"
            )
        ordered_biases.append(bias_type)
        weights_list.append(weights)

    rng = random.Random(seed)
    slots_by_bias: list[list[tuple[int, ...]]] = [[] for _ in ordered_biases]
    owner: dict[tuple[int, ...], int] = {}
    seen: set[tuple[int, ...]] = set()
    for bias_idx, bias_type in enumerate(ordered_biases):
        for drawn in range(num_candidates_per_bias):
            chosen = _acquire_candidate_for_bias(
                bias_idx,
                weights_list=weights_list,
                num_layer_ids=num_layer_ids,
                minimum_gap=minimum_gap,
                rng=rng,
                max_attempts=max_attempts_per_candidate,
                slots_by_bias=slots_by_bias,
                owner=owner,
                seen=seen,
            )
            if chosen is None:
                raise ValueError(
                    f"Could only sample {drawn}/{num_candidates_per_bias} distinct "
                    f"candidates for bias_type={bias_type!r} after "
                    f"{max_attempts_per_candidate} attempts; reduce "
                    "num_candidates_per_bias or minimum_gap."
                )
            slots_by_bias[bias_idx].append(chosen)
            owner[chosen] = bias_idx
            seen.add(chosen)
    return [candidate for group in slots_by_bias for candidate in group]


def parse_candidate_lines(lines: Iterable[str]) -> list[tuple[int, ...]]:
    """Parse candidate layer-id lines (compatible with sample_layer_candidates.py)."""
    parsed: list[tuple[int, ...]] = []
    for line_no, raw_line in enumerate(lines, start=1):
        content = raw_line.split("#", 1)[0].strip()
        if not content:
            continue
        tokens = content.replace(",", " ").split()
        try:
            ids = tuple(int(token) for token in tokens)
        except ValueError as exc:
            raise ValueError(
                f"Invalid layer id on line {line_no}: {raw_line.strip()!r}"
            ) from exc
        parsed.append(ids)
    return parsed


def make_trial_id(stage_index: int, layer_ids: Sequence[int]) -> str:
    """Build a deterministic, filesystem-safe trial identifier."""
    _validate_int_arg(stage_index, "stage_index", minimum=0)
    if not layer_ids:
        raise ValueError("layer_ids must be non-empty")
    for layer_id in layer_ids:
        _validate_int_arg(layer_id, "layer_id", minimum=0)
    layers_part = "-".join(str(layer_id) for layer_id in layer_ids)
    return f"stage{stage_index + 1}_layers_{layers_part}"


class StageBudget(BaseModel):
    """Configuration for one stage in a cheap-to-expensive selection funnel."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    sample_budget: int = Field(gt=0)
    top_k: int = Field(ge=1)
    epochs: int = Field(default=1, ge=1)

    @field_validator("sample_budget", "top_k", "epochs", mode="before")
    @classmethod
    def _reject_booleans(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, info.field_name)


class LayerSelectionPlan(BaseModel):
    """Validated specification for a staged hidden-state layer-selection funnel."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    num_hidden_layers: int = Field(ge=1)
    candidates: Sequence[tuple[int, ...]] = Field(min_length=1)
    stages: Sequence[StageBudget] = Field(min_length=1)
    metric_name: str = Field(default="acceptance_length", min_length=1)
    metric_direction: MetricDirection = Field(default="max")
    allow_last_layer: bool = Field(default=False)
    minimum_gap: int = Field(default=0, ge=0)

    @field_validator("num_hidden_layers", "minimum_gap", mode="before")
    @classmethod
    def _reject_scalar_booleans(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, info.field_name)

    @field_validator("candidates", mode="before")
    @classmethod
    def _reject_bool_layer_ids(cls, value: Any) -> Any:
        if isinstance(value, (str, bytes)):
            raise ValueError("candidates must be a sequence of integer sequences")
        if isinstance(value, Iterable):
            raw_candidates = list(value)
            for candidate in raw_candidates:
                if isinstance(candidate, (str, bytes)) or not isinstance(
                    candidate, Iterable
                ):
                    raise ValueError("Each candidate must be a sequence of integers")
                for layer_id in candidate:
                    if isinstance(layer_id, bool):
                        raise ValueError("Layer ids must be integers, not booleans")
            return raw_candidates
        return value

    @model_validator(mode="after")
    def _validate_plan(self) -> "LayerSelectionPlan":
        normalized = validate_candidates(
            self.candidates,
            num_hidden_layers=self.num_hidden_layers,
            allow_last_layer=self.allow_last_layer,
            minimum_gap=self.minimum_gap,
            deduplicate=True,
        )
        object.__setattr__(self, "candidates", tuple(normalized))
        object.__setattr__(self, "stages", tuple(self.stages))

        seen_names: set[str] = set()
        for idx, stage in enumerate(self.stages):
            if stage.name in seen_names:
                raise ValueError(f"Duplicate stage name: {stage.name!r}")
            seen_names.add(stage.name)
            if idx == 0:
                continue
            prev = self.stages[idx - 1]
            if stage.sample_budget < prev.sample_budget:
                raise ValueError(
                    f"Stage {stage.name!r} sample_budget ({stage.sample_budget}) "
                    f"must be >= previous stage {prev.name!r} ({prev.sample_budget})"
                )
            prev_effective = prev.sample_budget * prev.epochs
            curr_effective = stage.sample_budget * stage.epochs
            if curr_effective <= prev_effective:
                raise ValueError(
                    f"Stage {stage.name!r} effective budget "
                    f"({stage.sample_budget} x {stage.epochs} = {curr_effective}) "
                    f"must strictly exceed previous stage {prev.name!r} "
                    f"({prev.sample_budget} x {prev.epochs} = {prev_effective})"
                )
            if stage.top_k > prev.top_k:
                raise ValueError(
                    f"Stage {stage.name!r} top_k ({stage.top_k}) must be <= "
                    f"previous stage {prev.name!r} top_k ({prev.top_k})"
                )
        return self

    @property
    def num_aux_layers(self) -> int:
        """Fixed number of auxiliary hidden-state layers per candidate."""
        return len(self.candidates[0])


class TrialSpec(BaseModel):
    """Input passed to a :class:`TrialEvaluator` for one candidate trial."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trial_id: str = Field(min_length=1)
    stage_index: int = Field(ge=0)
    stage_name: str = Field(min_length=1)
    layer_ids: tuple[int, ...] = Field(min_length=1)
    sample_budget: int = Field(gt=0)
    epochs: int = Field(default=1, ge=1)
    metric_name: str = Field(default="acceptance_length", min_length=1)


class TrialResult(BaseModel):
    """Recorded outcome of one candidate trial in the funnel ledger."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trial_id: str = Field(min_length=1)
    stage_index: int = Field(ge=0)
    stage_name: str = Field(min_length=1)
    layer_ids: tuple[int, ...] = Field(min_length=1)
    sample_budget: int = Field(gt=0)
    epochs: int = Field(default=1, ge=1)
    status: TrialStatus
    metric: float | None = Field(default=None)
    error: str | None = Field(default=None)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("metric", mode="before")
    @classmethod
    def _reject_bool_metric(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Trial metric must be a float, not a boolean")
        return value

    @classmethod
    def from_spec(
        cls,
        spec: TrialSpec,
        *,
        status: TrialStatus,
        metric: float | None = None,
        error: str | None = None,
        metadata: dict[str, JsonValue] | None = None,
    ) -> "TrialResult":
        """Construct a :class:`TrialResult` bound to ``spec``."""
        return cls(
            trial_id=spec.trial_id,
            stage_index=spec.stage_index,
            stage_name=spec.stage_name,
            layer_ids=spec.layer_ids,
            sample_budget=spec.sample_budget,
            epochs=spec.epochs,
            status=status,
            metric=metric,
            error=error,
            metadata=metadata or {},
        )

    @model_validator(mode="after")
    def _validate_outcome(self) -> "TrialResult":
        if any(layer_id < 0 for layer_id in self.layer_ids):
            raise ValueError(
                f"Trial layer_ids must be non-negative, got {list(self.layer_ids)}"
            )
        if tuple(sorted(set(self.layer_ids))) != self.layer_ids:
            raise ValueError(
                "Trial layer_ids must be canonically sorted and distinct, "
                f"got {list(self.layer_ids)}"
            )
        if self.status == "succeeded":
            if self.metric is None or not math.isfinite(self.metric):
                raise ValueError(
                    "Succeeded trial must provide a finite float metric, "
                    f"got {self.metric!r}"
                )
            if self.error is not None:
                raise ValueError("Succeeded trial must not set an error message")
        elif self.metric is not None:
            raise ValueError("Failed trial must have metric=None")
        return self


class StageSummary(BaseModel):
    """Ranked outcome summary for one completed funnel stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_index: int = Field(ge=0)
    stage_name: str = Field(min_length=1)
    sample_budget: int = Field(gt=0)
    epochs: int = Field(default=1, ge=1)
    candidates: tuple[tuple[int, ...], ...]
    ranked_trial_ids: tuple[str, ...]
    promoted_candidates: tuple[tuple[int, ...], ...]
    failed_trial_ids: tuple[str, ...] = ()


def _rank_key(
    result: TrialResult, direction: MetricDirection
) -> tuple[float, tuple[int, ...]]:
    metric = result.metric
    if metric is None or not math.isfinite(metric):
        raise ValueError(
            f"Cannot rank trial {result.trial_id!r} without a finite metric"
        )
    primary = -metric if direction == "max" else metric
    return (primary, result.layer_ids)


class FunnelState(BaseModel):
    """Serializable state and deterministic trial ledger for a funnel run."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=SCHEMA_VERSION, ge=1)
    plan: LayerSelectionPlan
    trials: dict[str, TrialResult] = Field(default_factory=dict)
    stage_summaries: list[StageSummary] = Field(default_factory=list)
    winning_layer_ids: tuple[int, ...] | None = Field(default=None)

    def _validate_trial_entry(
        self,
        key: str,
        result: TrialResult,
        *,
        valid_candidates: set[tuple[int, ...]],
        max_layer_id: int,
    ) -> None:
        num_stages = len(self.plan.stages)
        expected_width = self.plan.num_aux_layers
        if key != result.trial_id:
            raise ValueError(
                f"Ledger key {key!r} does not match trial_id {result.trial_id!r}"
            )
        if result.stage_index >= num_stages:
            raise ValueError(
                f"Trial {key!r} references stage_index={result.stage_index}, "
                f"but plan has {num_stages} stage(s)"
            )
        if len(result.layer_ids) != expected_width:
            raise ValueError(
                f"Trial {key!r} has {len(result.layer_ids)} layer ids, "
                f"expected {expected_width}"
            )
        if max(result.layer_ids) > max_layer_id:
            raise ValueError(
                f"Trial {key!r} contains layer id > {max_layer_id}: "
                f"{list(result.layer_ids)}"
            )
        if result.layer_ids not in valid_candidates:
            raise ValueError(
                f"Trial {key!r} layer_ids {list(result.layer_ids)} is not in "
                "plan.candidates"
            )
        expected_id = make_trial_id(result.stage_index, result.layer_ids)
        if result.trial_id != expected_id:
            raise ValueError(
                f"Trial id {result.trial_id!r} does not match canonical id "
                f"{expected_id!r}"
            )
        stage = self.plan.stages[result.stage_index]
        if (
            result.stage_name != stage.name
            or result.sample_budget != stage.sample_budget
            or result.epochs != stage.epochs
        ):
            raise ValueError(
                f"Trial {key!r} metadata does not match stage {stage.name!r} in plan"
            )

    def _validate_stage_summaries(self) -> None:
        num_stages = len(self.plan.stages)
        seen_stages: set[int] = set()
        for summary in self.stage_summaries:
            if summary.stage_index >= num_stages:
                raise ValueError(
                    f"StageSummary references stage_index={summary.stage_index}, "
                    f"but plan has {num_stages} stage(s)"
                )
            if summary.stage_index in seen_stages:
                raise ValueError(
                    f"Duplicate StageSummary for stage_index={summary.stage_index}"
                )
            seen_stages.add(summary.stage_index)
            for trial_id in summary.ranked_trial_ids:
                trial = self.trials.get(trial_id)
                if (
                    trial is None
                    or trial.stage_index != summary.stage_index
                    or trial.status != "succeeded"
                ):
                    raise ValueError(
                        f"StageSummary for stage {summary.stage_index} references "
                        f"invalid ranked trial {trial_id!r}"
                    )

    @model_validator(mode="after")
    def _validate_state(self) -> "FunnelState":
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported funnel ledger schema_version {self.schema_version}; "
                f"expected {SCHEMA_VERSION}"
            )
        expected_width = self.plan.num_aux_layers
        valid_candidates = set(self.plan.candidates)
        max_layer_id = (
            self.plan.num_hidden_layers
            if self.plan.allow_last_layer
            else self.plan.num_hidden_layers - 1
        )
        for key, result in self.trials.items():
            self._validate_trial_entry(
                key,
                result,
                valid_candidates=valid_candidates,
                max_layer_id=max_layer_id,
            )
        self._validate_stage_summaries()
        if self.winning_layer_ids is not None:
            if len(self.winning_layer_ids) != expected_width:
                raise ValueError(
                    f"winning_layer_ids has {len(self.winning_layer_ids)} layer ids, "
                    f"expected {expected_width}"
                )
            if self.winning_layer_ids not in valid_candidates:
                raise ValueError(
                    f"winning_layer_ids {list(self.winning_layer_ids)} is not in "
                    "plan.candidates"
                )
        return self

    @property
    def trial_layer_map(self) -> dict[str, tuple[int, ...]]:
        """Explicit ``{trial_id -> layer_ids}`` mapping recorded by the orchestrator."""
        return {trial_id: result.layer_ids for trial_id, result in self.trials.items()}

    def _stage_summary(self, stage_index: int) -> StageSummary | None:
        for summary in self.stage_summaries:
            if summary.stage_index == stage_index:
                return summary
        return None

    def stage_trials(self, stage_index: int) -> list[TrialResult]:
        """Return all recorded trials belonging to ``stage_index``."""
        return [
            result
            for result in self.trials.values()
            if result.stage_index == stage_index
        ]

    def rank_stage(self, stage_index: int) -> list[TrialResult]:
        """Deterministically rank active succeeded trials in ``stage_index``."""
        summary = self._stage_summary(stage_index)
        if summary is not None:
            return [self.trials[trial_id] for trial_id in summary.ranked_trial_ids]

        active_candidates: set[tuple[int, ...]] | None = None
        if stage_index > 0:
            prev_summary = self._stage_summary(stage_index - 1)
            if prev_summary is not None:
                active_candidates = set(prev_summary.promoted_candidates)

        succeeded = [
            result
            for result in self.stage_trials(stage_index)
            if result.status == "succeeded"
            and (active_candidates is None or result.layer_ids in active_candidates)
        ]
        return sorted(
            succeeded,
            key=lambda result: _rank_key(result, self.plan.metric_direction),
        )

    def leaderboard(self, stage_index: int | None = None) -> list[TrialResult]:
        """Return ranked active succeeded trials for one stage or deepest-first."""
        if stage_index is not None:
            return self.rank_stage(stage_index)
        ranked: list[TrialResult] = []
        for idx in range(len(self.plan.stages) - 1, -1, -1):
            ranked.extend(self.rank_stage(idx))
        return ranked

    def save(self, path: str | Path) -> Path:
        """Atomically persist the funnel state and trial ledger as JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(target, self.model_dump_json(indent=2) + "\n")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "FunnelState":
        """Load and validate a persisted funnel ledger from JSON."""
        return cls.model_validate_json(Path(path).read_text())


class TrialEvaluator(Protocol):
    """Callback that trains and evaluates one candidate layer-id trial."""

    def __call__(self, trial: TrialSpec, /) -> TrialResult | float:
        """Evaluate ``trial`` and return a finite scalar metric or full result."""


def _trial_matches_spec(result: TrialResult, spec: TrialSpec) -> bool:
    return (
        result.trial_id == spec.trial_id
        and result.stage_index == spec.stage_index
        and result.stage_name == spec.stage_name
        and result.layer_ids == spec.layer_ids
        and result.sample_budget == spec.sample_budget
        and result.epochs == spec.epochs
    )


def _evaluate_trial(
    spec: TrialSpec,
    evaluator: TrialEvaluator,
) -> tuple[TrialResult, Exception | None]:
    try:
        raw = evaluator(spec)
    except Exception as exc:  # noqa: BLE001 - isolate per-trial training/eval failures
        return (
            TrialResult.from_spec(
                spec,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            ),
            exc,
        )

    if isinstance(raw, TrialResult):
        if not _trial_matches_spec(raw, spec):
            raise ValueError(
                f"Evaluator returned TrialResult for {raw.trial_id!r} that does not "
                f"match requested TrialSpec {spec.trial_id!r}"
            )
        return raw, None

    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(
            f"Evaluator must return a float or TrialResult, got {type(raw).__name__}"
        )

    metric = float(raw)
    if not math.isfinite(metric):
        message = f"Evaluator returned non-finite metric: {metric!r}"
        return (
            TrialResult.from_spec(spec, status="failed", error=message),
            ValueError(message),
        )

    return TrialResult.from_spec(spec, status="succeeded", metric=metric), None


def _initialize_state(
    plan: LayerSelectionPlan,
    ledger_path: Path | None,
    *,
    resume: bool,
) -> FunnelState:
    if resume and ledger_path is not None and ledger_path.exists():
        state = FunnelState.load(ledger_path)
        if state.plan != plan:
            raise ValueError(
                f"Existing ledger at {ledger_path} does not match the requested "
                "LayerSelectionPlan; use a new ledger_path or pass resume=False."
            )
        state.stage_summaries = []
        state.winning_layer_ids = None
        return state
    return FunnelState(plan=plan)


def _run_stage(
    state: FunnelState,
    *,
    stage_index: int,
    stage: StageBudget,
    stage_candidates: Sequence[tuple[int, ...]],
    evaluator: TrialEvaluator,
    ledger_path: Path | None,
    retry_failed: bool,
    fail_fast: bool,
) -> StageSummary:
    stage_results: list[TrialResult] = []
    for layer_ids in stage_candidates:
        spec = TrialSpec(
            trial_id=make_trial_id(stage_index, layer_ids),
            stage_index=stage_index,
            stage_name=stage.name,
            layer_ids=layer_ids,
            sample_budget=stage.sample_budget,
            epochs=stage.epochs,
            metric_name=state.plan.metric_name,
        )
        existing = state.trials.get(spec.trial_id)
        if (
            existing is not None
            and _trial_matches_spec(existing, spec)
            and (existing.status == "succeeded" or not retry_failed)
        ):
            stage_results.append(existing)
            continue

        result, caught_exc = _evaluate_trial(spec, evaluator)
        state.trials[spec.trial_id] = result
        if ledger_path is not None:
            state.save(ledger_path)
        if result.status == "failed" and fail_fast:
            if caught_exc is not None:
                raise caught_exc
            raise RuntimeError(
                f"Trial {spec.trial_id} failed: {result.error or 'unknown error'}"
            )
        stage_results.append(result)

    succeeded = [r for r in stage_results if r.status == "succeeded"]
    failed = [r for r in stage_results if r.status == "failed"]
    if not succeeded:
        raise RuntimeError(
            f"All {len(stage_candidates)} trial(s) failed in stage "
            f"{stage_index + 1} ({stage.name!r})"
        )

    ranked = sorted(
        succeeded,
        key=lambda result: _rank_key(result, state.plan.metric_direction),
    )
    promoted = tuple(result.layer_ids for result in ranked[: stage.top_k])
    return StageSummary(
        stage_index=stage_index,
        stage_name=stage.name,
        sample_budget=stage.sample_budget,
        epochs=stage.epochs,
        candidates=tuple(stage_candidates),
        ranked_trial_ids=tuple(result.trial_id for result in ranked),
        promoted_candidates=promoted,
        failed_trial_ids=tuple(result.trial_id for result in failed),
    )


def run_staged_layer_selection(
    plan: LayerSelectionPlan,
    evaluator: TrialEvaluator,
    *,
    ledger_path: str | Path | None = None,
    resume: bool = True,
    retry_failed: bool = False,
    fail_fast: bool = False,
) -> FunnelState:
    """Execute a cheap-to-expensive staged layer-selection funnel.

    Evaluates Stage 1 over all candidates in ``plan``, deterministically ranks
    completed trials (tie-breaking on canonical ``layer_ids``), and promotes the
    top-k finalists to each subsequent stage at larger budgets. When
    ``ledger_path`` is provided, state is persisted atomically after every trial
    and stage so interrupted runs resume without repeating finished trials.
    """
    target_path = Path(ledger_path) if ledger_path is not None else None
    state = _initialize_state(plan, target_path, resume=resume)

    stage_candidates: Sequence[tuple[int, ...]] = plan.candidates
    for stage_index, stage in enumerate(plan.stages):
        summary = _run_stage(
            state,
            stage_index=stage_index,
            stage=stage,
            stage_candidates=stage_candidates,
            evaluator=evaluator,
            ledger_path=target_path,
            retry_failed=retry_failed,
            fail_fast=fail_fast,
        )
        state.stage_summaries.append(summary)
        stage_candidates = summary.promoted_candidates
        if target_path is not None:
            state.save(target_path)

    state.winning_layer_ids = state.stage_summaries[-1].promoted_candidates[0]
    if target_path is not None:
        state.save(target_path)
    return state

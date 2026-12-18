"""Shared loss selection, weighting, and reduction utilities."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import cast

import torch

from speculators.losses import eager
from speculators.losses.real import RealContext, compute_real_loss

_LOSS_REDUCTION_EPS = 1e-5

LossConfig = dict[
    str, tuple[Callable[[torch.Tensor, torch.Tensor], torch.Tensor], float]
]


def dflash_loss_decay(
    pos_idx: torch.Tensor, gamma: float, sample_from_anchor: bool = False, **_kwargs
):
    """Compute DFlash-style exponential decay weights per position.

    When ``sample_from_anchor`` is False (DFlash), position 0 is the anchor and
    gets weight 0; position 1 gets weight 1, and subsequent positions decay as
    ``exp(-(pos - 1) / gamma)``.

    When ``sample_from_anchor`` is True (DSpark), position 0 is the first real
    prediction and gets weight 1; subsequent positions decay as
    ``exp(-pos / gamma)``.

    Args:
        pos_idx: Position indices within each speculative block.
        gamma: Decay rate (higher = slower decay).
        sample_from_anchor: Whether position 0 is a prediction (DSpark) or the
            anchor input (DFlash).

    Returns:
        Decay multiplier tensor with same shape as pos_idx.
    """
    if sample_from_anchor:
        # DSpark: slot 0 predicts the token after the anchor, so decay from 0.
        return torch.exp(-pos_idx / gamma)
    # DFlash: slot 0 is the anchor (no prediction); decay from slot 1.
    # pos_idx = 0 1 2 3 0 1 2 3, block_size = 4
    decay_mult = torch.exp(-((pos_idx - 1).clamp(min=0)) / gamma)
    # decay_mult = e^-(0 0 1 2 0 0 1 2) / gamma
    decay_mult = decay_mult * (pos_idx != 0).to(decay_mult.dtype)
    # w = 0 1 e^-1/gamma e^-2/gamma 0 1 e^-1/gamma e^-2/gamma
    return decay_mult  # noqa: RET504


def exp_loss_decay(pos_idx: torch.Tensor, gamma: float, **_kwargs):
    """Compute simple exponential decay weights as gamma^pos_idx.

    Args:
        pos_idx: Position indices within each speculative block.
        gamma: Base of the exponent (typically in (0, 1]).

    Returns:
        Decay multiplier tensor with same shape as pos_idx.
    """
    return gamma**pos_idx


def dpace_loss_decay(
    pos_idx: torch.Tensor,  # noqa: ARG001
    loss_mask: torch.Tensor,
    block_size: int,
    dpace_alpha: float,
    elementwise_loss: torch.Tensor,
    **_kwargs,
):
    """
    Per-position block-drafting loss weight based on D-PACE

    Args:
        elementwise_loss: requires to be cross-entropy loss, negative log-likelihood
            of per-position confidence
        dpace_alpha: confidence smoothing constant

    Returns:
        Decay multiplier tensor with same shape as pos_idx.
    """
    with torch.no_grad():
        # convert CE to per-position confidence
        q = torch.exp(-elementwise_loss).float()

        # reshape loss to [num_anchors, block_size]
        # for intra-block cumulative multiplication
        if q.shape[1] % block_size != 0:
            raise ValueError(
                f"q.shape[1] ({q.shape[1]}) must be divisible by "
                f"block_size ({block_size})"
            )
        num_anchors = q.shape[1] // block_size
        q = q.reshape(num_anchors, block_size)
        mask = loss_mask.reshape(num_anchors, block_size).to(q.dtype)

        # smoothed confidence for numerical stability
        smooth = (1.0 - dpace_alpha) * q + dpace_alpha
        smooth = torch.where(mask > 0, smooth, torch.ones_like(smooth))

        # prefix cumulative production
        prefix = torch.cumprod(smooth, dim=-1)

        # suffix summation: flip -> cumsum -> flip
        weight = torch.flip(
            torch.cumsum(torch.flip(prefix * mask, dims=[-1]), dim=-1), dims=[-1]
        )
        weight = weight * mask

    # reshape weight
    return weight.reshape(1, -1)


def _fused_kernel(name: str):
    """Import a fused loss by name."""
    try:
        from speculators.losses import fused as mod  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeError(
            "Fused losses require Triton; use --loss-implementation eager for "
            "compatibility testing."
        ) from error
    return getattr(mod, name)


def kl_div_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return _fused_kernel("fused_kl_div_loss")(logits, targets)


def reverse_kl_div_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return _fused_kernel("fused_reverse_kl_div_loss")(logits, targets)


def js_div_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return _fused_kernel("fused_js_div_loss")(logits, targets)


def ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return _fused_kernel("fused_ce_loss")(logits, targets)


def tv_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return _fused_kernel("fused_tv_loss")(logits, targets)


def neg_log_acceptance_loss(
    logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    return _fused_kernel("fused_nla_loss")(logits, targets)


def lk_hybrid_loss(
    logits: torch.Tensor, targets: torch.Tensor, eta: float = 3.0
) -> torch.Tensor:
    return _fused_kernel("fused_lk_hybrid_loss")(logits, targets, eta=eta)


def real_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Sentinel for the block-structured REAL objective (fused implementation).

    REAL requires per-slot target token IDs and block layout, so it is handled
    inside ``compound_loss`` when passed a ``RealContext`` by DFlash-family
    models rather than called as a plain elementwise loss.
    """
    raise NotImplementedError(
        "Loss 'real' is block-structured and only supported by DFlash-family models "
        "(dflash, dspark, dflash2, xpress, lilicorr)."
    )


def _real_loss_eager(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Sentinel for the block-structured REAL objective (eager implementation)."""
    return real_loss(logits, targets)


_FUSED_LOSS_FN_MAP: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "kl_div": kl_div_loss,
    "rkl": reverse_kl_div_loss,
    "jsd": js_div_loss,
    "ce": ce_loss,
    "tv": tv_loss,
    "nla": neg_log_acceptance_loss,
    "lk_hybrid": lk_hybrid_loss,
    "real": real_loss,
}


def _fused_name(fn: Callable) -> str | None:
    """Name of ``fn`` if it is a registered elementwise fused loss (by identity:
    custom losses may be unhashable callables)."""
    if fn is real_loss:
        return None
    return next((n for n, f in _FUSED_LOSS_FN_MAP.items() if f is fn), None)


_EAGER_LOSS_FN_MAP: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "kl_div": eager.kl_div_loss,
    "rkl": eager.reverse_kl_div_loss,
    "jsd": eager.js_div_loss,
    "ce": eager.ce_loss,
    "tv": eager.tv_loss,
    "nla": eager.neg_log_acceptance_loss,
    "lk_hybrid": eager.lk_hybrid_loss,
    "real": _real_loss_eager,
}


_LOSS_FN_MAPS = {"fused": _FUSED_LOSS_FN_MAP, "eager": _EAGER_LOSS_FN_MAP}


def resolve_loss_config(spec: str, implementation: str = "fused") -> LossConfig:
    """Parse a loss spec into ``{name: (loss_fn, weight)}``.

    Accepts either a plain loss name (``"kl_div"``) or a JSON dict mapping
    loss names to weights (``'{"ce": 0.1, "tv": 0.9}'``).
    """
    if implementation == "fused_linear":
        # Models that support it (DFlash) resolve their config with "fused"
        # and take the hidden-state path themselves.
        raise ValueError(
            "loss_implementation='fused_linear' is only supported by DFlash; "
            "use 'fused' or 'eager' for this model"
        )
    try:
        loss_fn_map = _LOSS_FN_MAPS[implementation]
    except KeyError:
        raise ValueError(
            f"Unknown loss implementation '{implementation}'. Choose from: "
            f"{sorted(_LOSS_FN_MAPS)}"
        ) from None

    if spec in loss_fn_map:
        return {spec: (loss_fn_map[spec], 1.0)}

    try:
        parsed = json.loads(spec)
    except json.JSONDecodeError:
        raise ValueError(
            f"Unknown loss function '{spec}'. Pass a known name "
            f"({sorted(loss_fn_map)}) or a JSON dict, "
            f'e.g. \'{{"ce": 0.1, "tv": 0.9}}\'.'
        ) from None

    if not isinstance(parsed, dict) or not parsed:
        raise ValueError(
            "Loss config must be a non-empty JSON dict mapping loss names to weights, "
            f'e.g. \'{{"ce": 0.1, "tv": 0.9}}\'. Got: {spec}'
        )

    config: LossConfig = {}
    for name, weight in parsed.items():
        if name not in loss_fn_map:
            raise ValueError(
                f"Unknown loss function '{name}' in loss config. "
                f"Choose from: {sorted(loss_fn_map)}"
            )
        if not isinstance(weight, (int, float)):
            raise ValueError(
                f"Loss weight for '{name}' must be a number, "
                f"got {type(weight).__name__}"
            )
        config[name] = (loss_fn_map[name], float(weight))

    return config


@dataclass
class CompoundLossOutput:
    """``compound_loss`` results plus what the same logits pass can provide."""

    loss: torch.Tensor
    """Differentiable weighted sum of eligible token losses."""
    pred_ids: torch.Tensor
    """``[1, T]`` ``argmax(logits, -1)``, first index on ties; empty unless
    the fused pass provided it or ``with_ids`` was set."""
    target_ids: torch.Tensor
    """``[1, T]`` ``argmax(targets, -1)``, as ``pred_ids``."""
    metric_terms: dict[str, torch.Tensor]
    """Requested per-position ``[1, T]`` primitive terms, detached: from the
    fused pass, or the eager functions on a non-fused config."""

    term_loss_sums: dict[str, torch.Tensor]
    """Detached unweighted sums keyed by term name with a _loss suffix."""
    token_count: torch.Tensor
    """Exact eligible-token count shared by all terms."""
    extra_metrics: dict[str, torch.Tensor] = field(default_factory=dict)
    """Optional extra counted metrics (e.g. ``real_accept_len_{sum,total}``)."""
    effective_loss_mask: torch.Tensor | None = None
    """Prefix-truncated trajectory mask when a block loss narrows ``loss_mask``."""


@torch.no_grad()
def _eager_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    metric_terms: Sequence[str],
    with_ids: bool,
    chunk_rows: int,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Compute per-token metrics and IDs in one traversal of the token chunks."""
    metrics: dict[str, torch.Tensor] = {}
    pred_ids = target_ids = torch.empty(0, dtype=torch.long)
    if not metric_terms and not with_ids:
        return metrics, pred_ids, target_ids

    metric_fns = {name: _EAGER_LOSS_FN_MAP[name] for name in metric_terms}
    if with_ids:
        pred_ids = logits.new_empty(logits.shape[:-1], dtype=torch.long)
        target_ids = targets.new_empty(targets.shape[:-1], dtype=torch.long)

    seq_len = logits.shape[-2]
    # Run once for empty sequences to preserve each metric's output dtype.
    for start in range(0, max(seq_len, 1), chunk_rows):
        rows = slice(start, start + chunk_rows)
        draft = logits[..., rows, :]
        target = targets[..., rows, :]
        for name, metric_fn in metric_fns.items():
            values = metric_fn(draft, target)
            if start == 0:
                metrics[name] = values.new_empty(logits.shape[:-1])
            metrics[name][..., rows] = values
        if with_ids:
            pred_ids[..., rows] = draft.argmax(dim=-1)
            target_ids[..., rows] = target.argmax(dim=-1)

    return metrics, pred_ids, target_ids


def _compound_loss_with_real(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    pos_idx: torch.Tensor,
    loss_config: LossConfig,
    decay_fn: Callable[..., torch.Tensor] | None,
    metric_terms: Sequence[str],
    with_ids: bool,
    chunk_rows: int,
    real_context: RealContext,
) -> CompoundLossOutput:
    """Evaluate a loss config containing the block-structured ``real`` objective."""
    real_fn, real_weight = loss_config["real"]
    std_config = {k: v for k, v in loss_config.items() if k != "real"}
    real_is_fused = real_fn is real_loss
    std_fused_names = [_fused_name(fn) for fn, _ in std_config.values()]
    all_fused = real_is_fused and all(name is not None for name in std_fused_names)

    tv_for_real: torch.Tensor | None = None
    if all_fused:
        std_names = [cast("str", name) for name in std_fused_names]
        kernel_names = list(std_names)
        if real_context.use_rb and "tv" not in kernel_names:
            kernel_names.append("tv")
        if kernel_names or metric_terms or with_ids:
            fused = _fused_kernel("fused_compound")(
                logits, targets, kernel_names, metric_terms
            )
            std_elementwise = [fused.losses[name] for name in std_names]
            if real_context.use_rb:
                tv_for_real = fused.losses["tv"]
            pred_ids, target_ids = fused.pred_ids, fused.target_ids
            metrics = fused.metrics
        else:
            std_elementwise = []
            pred_ids = target_ids = torch.empty(0, dtype=torch.long)
            metrics = {}
    else:
        std_elementwise = [fn(logits, targets) for fn, _ in std_config.values()]
        if real_context.use_rb:
            if "tv" in std_config:
                tv_index = list(std_config).index("tv")
                tv_for_real = std_elementwise[tv_index]
            else:
                tv_for_real = (
                    tv_loss(logits, targets)
                    if real_is_fused
                    else eager.tv_loss(logits, targets)
                )
        if tv_for_real is not None and "tv" in metric_terms:
            remaining = tuple(name for name in metric_terms if name != "tv")
            metrics, pred_ids, target_ids = _eager_metrics(
                logits, targets, remaining, with_ids, chunk_rows
            )
            metrics["tv"] = tv_for_real.detach()
        else:
            metrics, pred_ids, target_ids = _eager_metrics(
                logits, targets, metric_terms, with_ids, chunk_rows
            )

    real_mask = (
        real_context.slot_mask if real_context.slot_mask is not None else loss_mask
    )
    real_out = compute_real_loss(
        logits,
        targets,
        real_context.token_ids,
        real_mask,
        real_context.block_size,
        sample_from_anchor=real_context.sample_from_anchor,
        use_rb=real_context.use_rb,
        document_ids=real_context.document_ids,
        tv=tv_for_real,
        implementation="fused" if real_is_fused else "eager",
        chunk_rows=chunk_rows,
    )
    effective_mask = real_out.valid_mask.to(loss_mask.dtype)
    multi = len(loss_config) > 1
    loss_sum, term_loss_sums = _weighted_sum(
        std_config, std_elementwise, effective_mask, pos_idx, decay_fn, multi=multi
    )
    if multi:
        term_loss_sums["real_loss"] = real_out.loss.detach()
    loss_sum = loss_sum + real_weight * real_out.loss
    token_count = effective_mask.count_nonzero()
    extra_metrics = {
        "real_accept_len_sum": real_out.accept_len_sum,
        "real_accept_len_total": real_out.valid_blocks,
    }
    return CompoundLossOutput(
        loss_sum,
        pred_ids,
        target_ids,
        metrics,
        term_loss_sums,
        token_count,
        extra_metrics=extra_metrics,
        effective_loss_mask=effective_mask,
    )


def compound_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    pos_idx: torch.Tensor,
    loss_config: LossConfig,
    decay_fn: Callable[..., torch.Tensor] | None = None,
    metric_terms: Sequence[str] = (),
    with_ids: bool = False,
    *,
    chunk_rows: int = 1024,
    real_context: RealContext | None = None,
) -> CompoundLossOutput:
    """Compute a weighted sum of loss terms.

    Each entry in *loss_config* maps a name to ``(loss_fn, weight)``; the
    result sums the masked, weighted token losses over all entries.

    When every term is a fused loss, all terms come from one kernel call
    (``fused_compound_losses``): the draft/target softmax statistics are
    computed once and backward writes a single combined logits gradient.
    The same pass returns both argmaxes and ``metric_terms`` (primitive terms
    such as ``"tv"``, never differentiated), so no extra read of the
    ``[1, T, V]`` tensors happens. A config that mixes fused and eager terms
    runs each term on its own; there ``metric_terms`` come from the eager
    functions and share a traversal of up to ``chunk_rows`` token rows at a time
    with the optional argmaxes.

    ``term_loss_sums`` holds the per-term unweighted loss sums keyed as
    ``"{name}_loss"``. When the config contains a single term it is empty
    (the overall loss already captures it).
    """
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be positive, got {chunk_rows}")
    if "real" in loss_config:
        if real_context is None:
            raise ValueError(
                "Loss 'real' is block-structured and only supported by DFlash-family "
                "models (dflash, dspark, dflash2, xpress, lilicorr)."
            )
        return _compound_loss_with_real(
            logits,
            targets,
            loss_mask,
            pos_idx,
            loss_config,
            decay_fn,
            metric_terms,
            with_ids,
            chunk_rows,
            real_context,
        )
    fused_names = [_fused_name(fn) for fn, _ in loss_config.values()]
    if fused_names and all(name is not None for name in fused_names):
        fused = _fused_kernel("fused_compound")(
            logits, targets, fused_names, metric_terms
        )
        elementwise = [fused.losses[name] for name in fused_names]
        pred_ids, target_ids = fused.pred_ids, fused.target_ids
        metrics = fused.metrics
    else:
        elementwise = [fn(logits, targets) for fn, _ in loss_config.values()]
        metrics, pred_ids, target_ids = _eager_metrics(
            logits, targets, metric_terms, with_ids, chunk_rows
        )
    token_count = loss_mask.count_nonzero()
    loss_sum, term_loss_sums = _weighted_sum(
        loss_config, elementwise, loss_mask, pos_idx, decay_fn
    )
    return CompoundLossOutput(
        loss_sum,
        pred_ids,
        target_ids,
        metrics,
        term_loss_sums,
        token_count,
    )


def compound_loss_from_hidden(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    pos_idx: torch.Tensor,
    loss_config: LossConfig,
    decay_fn: Callable[..., torch.Tensor] | None = None,
    metric_terms: Sequence[str] = (),
    chunk_rows: int | None = None,
    target_weight: torch.Tensor | None = None,
    grad_mode: str = "auto",
) -> CompoundLossOutput:
    """``compound_loss`` from hidden states and the ``lm_head``
    weight, without materializing the ``[1, T, V]`` draft logits.

    The logits are produced chunk by chunk inside ``fused_linear_compound``;
    every term of ``loss_config`` must be a fused loss. With
    ``target_weight`` (the verifier ``lm_head``), ``targets`` holds the
    post-norm verifier hidden states and the target logits are recomputed
    per chunk too. ``grad_mode`` is passed to ``fused_linear_compound``.
    """
    if "real" in loss_config:
        raise ValueError(
            "Loss 'real' does not support loss_implementation='fused_linear'; "
            "use 'fused' or 'eager'."
        )
    names: list[str] = []
    for fn, _ in loss_config.values():
        name = _fused_name(fn)
        if name is None:
            raise ValueError(
                "compound_loss_from_hidden needs a loss config resolved with "
                "the 'fused' implementation"
            )
        names.append(name)
    try:
        from speculators.losses import fused_linear  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeError("Fused linear losses require Triton.") from error
    out = fused_linear.fused_linear_compound(
        hidden,
        weight,
        targets,
        names,
        metric_terms,
        chunk_rows=chunk_rows,
        target_weight=target_weight,
        grad_mode=grad_mode,
    )
    elementwise = [out.losses[name] for name in names]
    token_count = loss_mask.count_nonzero()
    loss_sum, term_loss_sums = _weighted_sum(
        loss_config, elementwise, loss_mask, pos_idx, decay_fn
    )
    return CompoundLossOutput(
        loss_sum,
        out.pred_ids,
        out.target_ids,
        out.metrics,
        term_loss_sums,
        token_count,
    )


def _weighted_sum(
    loss_config, elementwise, loss_mask, pos_idx, decay_fn, *, multi: bool | None = None
):
    """Combine weighted term sums."""
    loss_sum = torch.zeros((), device=loss_mask.device, dtype=torch.float32)
    term_loss_sums: dict[str, torch.Tensor] = {}
    record_terms = len(loss_config) > 1 if multi is None else multi
    for (name, (_, weight)), term_elementwise in zip(
        loss_config.items(), elementwise, strict=True
    ):
        term_sum = _sum_elementwise_loss(term_elementwise, loss_mask, pos_idx, decay_fn)
        if record_terms:
            term_loss_sums[f"{name}_loss"] = term_sum.detach()
        loss_sum = loss_sum + weight * term_sum
    return loss_sum, term_loss_sums


def loss_function(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    loss_mask: torch.Tensor,  # shape: [1, seq_len]
    pos_idx: torch.Tensor,  # shape: [1, seq_len]
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = kl_div_loss,
    decay_fn: Callable[..., torch.Tensor] | None = None,
):
    """Compute masked, optionally position-decayed training loss.

    Args:
        logits: Draft model logits.
        targets: Target model logits.
        loss_mask: Boolean mask selecting positions to include in the loss.
        pos_idx: Position indices within each speculative block.
        loss_fn: Per-position loss function (default: kl_div_loss).
        decay_fn: Optional position-dependent decay weighting function.

    Returns:
        Scalar mean loss over eligible tokens in the packed input.
    """
    loss_sum = _sum_elementwise_loss(
        loss_fn(logits, targets), loss_mask, pos_idx, decay_fn
    )
    denominator = loss_mask.count_nonzero().to(loss_sum.dtype) + _LOSS_REDUCTION_EPS
    return loss_sum / denominator


def _sum_elementwise_loss(
    elementwise_loss: torch.Tensor,  # shape: [1, seq_len]
    loss_mask: torch.Tensor,  # shape: [1, seq_len]
    pos_idx: torch.Tensor,  # shape: [1, seq_len]
    decay_fn: Callable[..., torch.Tensor] | None,
) -> torch.Tensor:
    """Sum the masked, optionally position-weighted token losses."""
    loss_mask = loss_mask.to(elementwise_loss.dtype)
    elementwise_loss = elementwise_loss * loss_mask

    if decay_fn is not None:
        if getattr(decay_fn, "func", decay_fn) is dpace_loss_decay:
            decay_mult = decay_fn(
                pos_idx.to(elementwise_loss.dtype),
                elementwise_loss=elementwise_loss,
                loss_mask=loss_mask,
            )
        else:
            decay_mult = decay_fn(
                pos_idx.to(elementwise_loss.dtype), elementwise_loss=elementwise_loss
            )
        elementwise_loss = elementwise_loss * decay_mult

    return elementwise_loss.sum()

"""Loss and metrics for the DSpark draft model.

loss = compound_loss(logits, targets) + conf_alpha * BCE(confidence, accept_rate)

The confidence target ``accept_rate = sum_v min(q_v, p_v) = 1 - d_TV`` is the
analytical acceptance rate (the overlap ``tv_loss`` already computes).

Two acceptance lengths are reported, both counting the verifier's bonus token:
``accept_len`` from that analytical rate (acceptance under rejection sampling)
and ``eal`` from greedy argmax matches (acceptance at temperature 0, and the
value comparable across the DFlash family).
"""

from collections.abc import Callable
from functools import partial

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from speculators.losses import (
    LossConfig,
    compound_loss,
    dflash_loss_decay,
)
from speculators.models.dflash.utils import (
    block_positions_and_loss_decay,
    first_mismatch_loss_mask,
)
from speculators.models.metrics import (
    compute_analytical_block_acceptance,
    compute_base_metrics,
)

__all__ = [
    "compute_metrics",
]

_EPS = 1e-8


def _masked_decayed_sum(
    elementwise: torch.Tensor,  # [1, T]
    loss_mask: torch.Tensor,  # [1, T]
    pos_idx: torch.Tensor,  # [1, T]
    decay_fn: Callable[..., torch.Tensor] | None,
) -> torch.Tensor:
    """Masked, optionally position-decayed sum of a precomputed per-position term."""
    loss_mask = loss_mask.to(elementwise.dtype)
    weighted = elementwise * loss_mask
    if decay_fn is not None:
        weighted = weighted * decay_fn(
            pos_idx.to(weighted.dtype), elementwise_loss=elementwise
        )
    return weighted.sum()


def compute_confidence_loss_and_metrics(
    confidence_logits: torch.Tensor,
    accept_rate: torch.Tensor,
    accept_prefix: torch.Tensor,
    draft_mask: torch.Tensor,
    loss_mask: torch.Tensor,
    pos_idx: torch.Tensor,
    block_size: int,
    gamma: float,
    sample_from_anchor: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Supervise the confidence head and measure its calibration."""
    metrics: dict[str, torch.Tensor] = {}
    c_star = accept_rate.detach().to(confidence_logits.dtype)
    bce = binary_cross_entropy_with_logits(
        confidence_logits, c_star, reduction="none"
    )  # [1, T]
    # D-PACE expects token CE, so keep the confidence BCE on fixed decay.
    confidence_decay_fn = partial(
        dflash_loss_decay, gamma=gamma, sample_from_anchor=sample_from_anchor
    )
    conf_sum = _masked_decayed_sum(bce, loss_mask, pos_idx, confidence_decay_fn)
    token_count = loss_mask.count_nonzero()
    conf_loss = conf_sum / (token_count.to(conf_sum.dtype) + _EPS)

    with torch.no_grad():
        mask_f = loss_mask.to(accept_rate.dtype)
        conf_prob = confidence_logits.float().sigmoid()
        metrics["confidence_loss_sum"] = conf_sum.detach()
        metrics["confidence_loss_total"] = token_count
        metrics["confidence_abs_error_sum"] = (
            (conf_prob - accept_rate).abs() * mask_f
        ).sum()
        metrics["confidence_abs_error_total"] = token_count
        # Mean predicted vs. observed acceptance — a calibration sanity check.
        metrics["confidence_pred_mean_sum"] = (conf_prob * mask_f).sum()
        metrics["confidence_pred_mean_total"] = token_count
        # Calibration of the cumulative acceptance product, which is what
        # dynamic draft-length thresholding consumes (signed pred - target).
        start_pos = 0 if sample_from_anchor else 1
        conf_prefix = (
            conf_prob.reshape(-1, block_size)[:, start_pos:] * draft_mask
        ).cumprod(dim=-1)
        metrics["confidence_cumprod_bias_sum"] = (
            (conf_prefix - accept_prefix) * draft_mask
        ).sum()
        metrics["confidence_cumprod_bias_total"] = token_count
    return conf_loss, metrics


def compute_metrics(
    logits: torch.Tensor,  # [1, T, draft_vocab_size] (Markov-corrected)
    targets: torch.Tensor,  # [1, T, draft_vocab_size]
    confidence_logits: torch.Tensor | None,  # [1, T] or None
    loss_mask: torch.Tensor,  # [1, T]
    block_size: int,
    loss_config: LossConfig,
    gamma: float = 4.0,
    confidence_head_alpha: float = 1.0,
    per_position_loss_weight: str = "fixed-exp-decay",
    dpace_alpha: float = 0.5,
    sample_from_anchor: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Compute the DSpark loss and a metrics dict (``*_sum``/``*_total`` pairs)."""

    pos_idx, decay_fn = block_positions_and_loss_decay(
        loss_mask,
        block_size,
        gamma=gamma,
        per_position_loss_weight=per_position_loss_weight,
        dpace_alpha=dpace_alpha,
        sample_from_anchor=sample_from_anchor,
    )

    # With an all-fused config the TV behind accept_rate and both argmaxes
    # come from the loss's own kernel pass (TV as a metric-only term when the
    # loss does not use it); otherwise they are computed separately below.
    reduction_mask = loss_mask
    if per_position_loss_weight == "first-mismatch":
        reduction_mask = first_mismatch_loss_mask(
            logits.argmax(dim=-1), targets.argmax(dim=-1), loss_mask, block_size
        )
    out = compound_loss(
        logits,
        targets,
        reduction_mask,
        pos_idx,
        loss_config=loss_config,
        decay_fn=decay_fn,
        metric_terms=("tv",),
        with_ids=True,
        normalization_count=loss_mask.count_nonzero(),
    )
    loss = out.loss

    # Analytical per-position acceptance rate = distributional overlap
    # = 1 - TV; the fused kernel avoids the two full-vocab fp32 softmaxes.
    accept_rate = 1.0 - out.metric_terms["tv"]
    metrics, accept_prefix, draft_mask = compute_analytical_block_acceptance(
        accept_rate, loss_mask, block_size, sample_from_anchor
    )
    loss_sum = out.loss_sum
    if confidence_logits is not None:
        conf_loss, confidence_metrics = compute_confidence_loss_and_metrics(
            confidence_logits,
            accept_rate,
            accept_prefix,
            draft_mask,
            loss_mask,
            pos_idx,
            block_size,
            gamma,
            sample_from_anchor,
        )
        loss = loss + confidence_head_alpha * conf_loss
        loss_sum = (
            loss_sum + confidence_head_alpha * confidence_metrics["confidence_loss_sum"]
        )
        metrics.update(confidence_metrics)

    metrics.update(
        compute_base_metrics(
            loss_sum,
            out.term_loss_sums,
            out.token_count,
            out.pred_ids == out.target_ids,
            loss_mask,
            block_size,
            sample_from_anchor,
        )
    )
    return loss, metrics

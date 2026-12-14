"""Metrics and loss for the D-MTP draft model.

Mirrors ``speculators.models.dflash.metrics.compute_metrics`` with one layout
difference: block slot 0 is the anchor (as in DFlash) and slot 1 is the
MTP-proposed T1 -- a known input that receives no draft loss. Accuracy and
expected-accepted-length metrics therefore start at slot 2, measuring the
DFlash continuation conditioned on T1; reusing the DFlash metrics with a
zeroed slot-1 mask would instead zero every block's accepted run.
"""

from functools import partial
from typing import Any

import torch

from speculators.losses import (
    LossConfig,
    compound_loss,
    dflash_loss_decay,
    dpace_loss_decay,
    kl_div_loss,
)
from speculators.losses.eager import neg_log_acceptance_loss as _eager_logtv
from speculators.models.metrics import compute_greedy_block_metrics

_DEFAULT_LOSS_CONFIG: LossConfig = {"kl_div": (kl_div_loss, 1.0)}

# Slots 0 (anchor) and 1 (T1) are inputs, not predictions.
_FIRST_DRAFT_SLOT = 2

_T1_MASK_EPS = 1e-5


def _token_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Continuation CE against recorded tokens, without a dense teacher tensor."""
    return torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), labels.flatten().long(), reduction="none"
    ).view_as(labels)


def compute_t1_metrics(
    t1_logits: torch.Tensor,  # [1, num_anchors, draft_vocab_size]
    t1_targets: torch.Tensor,  # [1, num_anchors, draft_vocab_size]
    t1_mask: torch.Tensor,  # [1, num_anchors]
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """T1 LogTV loss and accuracy for v1.5 joint MTP training.

    ``LogTV(p, q) = -log(max(sum_v min(p_v, q_v), eps))`` is exactly the
    negative-log-acceptance loss; the eager implementation is used because the
    T1 term only covers one row per sampled anchor. The T1 slot's weight in
    the DFlash decay is 1, so no positional factor applies; the masked mean
    mirrors ``loss_function``'s reduction.
    """
    elementwise = _eager_logtv(t1_logits, t1_targets, eps=1e-6)  # [1, num_anchors]
    mask = t1_mask.to(elementwise.dtype)
    denominator = mask.sum(dim=1) + _T1_MASK_EPS
    t1_loss = (torch.sum(elementwise * mask, dim=1) / denominator).mean()

    with torch.no_grad():
        correct = t1_logits.argmax(dim=-1).eq(t1_targets.argmax(dim=-1))
        metrics = {
            "t1_loss_sum": t1_loss.detach().clone(),
            "t1_loss_total": torch.ones((), device=t1_logits.device),
            "t1_acc_sum": (correct.to(mask.dtype) * mask).sum(),
            "t1_acc_total": mask.sum(),
        }
    return t1_loss, metrics


def compute_metrics(
    logits: torch.Tensor,  # shape: [1, num_anchors*block_size, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, num_anchors*block_size, draft_vocab_size]
    loss_mask: torch.Tensor,  # shape: [1, num_anchors*block_size], slots 0/1 zeroed
    block_size: int,
    gamma: float = 4.0,
    loss_config: LossConfig | None = None,
    per_position_loss_weight: str = "fixed-exp-decay",
    dpace_alpha: float = 0.5,
    t1_logits: torch.Tensor | None = None,  # [1, num_anchors, draft_vocab_size]
    t1_targets: torch.Tensor | None = None,  # [1, num_anchors, draft_vocab_size]
    t1_mask: torch.Tensor | None = None,  # [1, num_anchors]
    t1_loss_alpha: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    """Compute D-MTP training loss and DFlash-continuation metrics.

    ``loss_mask`` must already have block slots 0 and 1 zeroed; the loss then
    covers exactly the ``block_size - 2`` DFlash continuation positions. When
    the T1 pieces are provided (v1.5 joint MTP training), the MTP block's T1
    LogTV term is added with weight ``t1_loss_alpha``.
    """
    if loss_config is None:
        loss_config = _DEFAULT_LOSS_CONFIG
    seq_len = logits.shape[1]
    pos_idx = torch.arange(seq_len, device=logits.device) % block_size
    pos_idx = pos_idx.unsqueeze(0)  # shape: [1, T]

    if per_position_loss_weight == "dpace":
        decay_fn = partial(
            dpace_loss_decay,
            loss_mask=loss_mask,
            block_size=block_size,
            dpace_alpha=dpace_alpha,
        )
    else:
        # DFlash decay re-based at the D-MTP layout's first prediction slot:
        # weight 0 at slots 0 (anchor) and 1 (T1), weight 1 at T2, decaying
        # after -- matching the official SpecForge weighting where the first
        # trained position carries weight 1.
        decay_fn = partial(
            dflash_loss_decay,
            gamma=gamma,
            sample_from_anchor=False,
            first_pred_slot=_FIRST_DRAFT_SLOT,
        )

    token_labels = targets.ndim == logits.ndim - 1
    if token_labels:
        loss_config = {"ce": (_token_ce, loss_config["ce"][1])}
    out = compound_loss(
        logits,
        targets,
        loss_mask,
        pos_idx,
        loss_config=loss_config,
        decay_fn=decay_fn,
    )

    loss = out.loss
    t1_metrics: dict[str, torch.Tensor] = {}
    if t1_logits is not None:
        if t1_targets is None or t1_mask is None:
            raise ValueError(
                "t1_logits requires t1_targets and t1_mask (v1.5 joint training)."
            )
        t1_loss, t1_metrics = compute_t1_metrics(t1_logits, t1_targets, t1_mask)
        loss = loss + t1_loss_alpha * t1_loss

    pred_ids = torch.argmax(logits, dim=-1)
    target_ids = targets if token_labels else torch.argmax(targets, dim=-1)

    ones = torch.tensor(1.0, device=logits.device)
    metrics: dict[str, Any] = {}
    metrics["loss_sum"] = loss.detach().clone()
    metrics["loss_total"] = ones
    metrics.update(t1_metrics)
    for term_name, term_val in out.term_losses.items():
        metrics[f"{term_name}_sum"] = term_val
        metrics[f"{term_name}_total"] = ones.clone()

    metrics.update(
        compute_greedy_block_metrics(
            pred_ids == target_ids,
            loss_mask,
            block_size,
            False,
            first_pred_slot=_FIRST_DRAFT_SLOT,
        )
    )
    return loss, metrics

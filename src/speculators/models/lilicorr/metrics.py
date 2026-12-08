"""LiLiCorr selector supervision and training metrics."""

from functools import partial
from typing import NamedTuple

import torch
import torch.nn.functional as F  # noqa: N812

from speculators.losses import LossConfig, dflash_loss_decay, kl_div_loss
from speculators.losses.utils import _LOSS_REDUCTION_EPS
from speculators.models.dflash.metrics import (
    compute_metrics as compute_backbone_metrics,
)
from speculators.models.metrics import compute_greedy_block_metrics


class SelectorTrainingOutput(NamedTuple):
    ce: torch.Tensor
    penalty: torch.Tensor
    supervised_count: torch.Tensor
    metrics: dict[str, torch.Tensor]


def compute_selector_objective(
    head,
    embed_tokens,
    anchor_hidden,
    anchor_valid,
    logits,
    targets,
    hidden,
    layout,
    document_ids,
    input_ids,
    target_source="argmax",
):
    """Compute selector supervision and acceptance over valid target prefixes."""
    block = layout.block_size
    aligned_loss_mask = layout.loss_mask
    block_indices = layout.block_positions
    topk = head.candidate_topk
    num_blocks = logits.shape[1] // block
    # Block position 0 is the anchor token; the lattice covers positions 1..B-1.
    logits_s = logits.view(num_blocks, block, -1)[:, 1:]
    targets_s = targets.view(num_blocks, block, -1)[:, 1:]
    hidden_s = hidden.view(num_blocks, block, -1)[:, 1:]
    slot_mask = aligned_loss_mask.view(num_blocks, block)[:, 1:].bool()
    block_docs = document_ids[0, block_indices].view(num_blocks, block)
    # Score a block only if every slot is supervised and it stays in one document.
    valid_block = slot_mask.all(-1) & (block_docs == block_docs[:, :1]).all(-1)

    with torch.no_grad():
        candidate_ids = logits_s.topk(topk, dim=-1).indices  # [N, S, K]
        if target_source == "input_ids":
            gt_ids = input_ids[0, block_indices].view(num_blocks, block)[:, 1:]
        else:
            gt_ids = targets_s.argmax(-1)  # [N, S]
        gt_hits = candidate_ids == gt_ids.unsqueeze(-1)
        gt_in_lattice = gt_hits.any(-1)
        gt_index = gt_hits.float().argmax(-1)  # [N, S]

    # Recomputed from the live logits so the lattice terms reach the backbone.
    candidate_log_probs = logits_s.gather(-1, candidate_ids).float() - torch.logsumexp(
        logits_s.float(), dim=-1, keepdim=True
    )

    log_start, log_pair = head(
        embed_tokens(candidate_ids).detach(),
        candidate_log_probs,
        hidden_s,
        anchor_hidden,
        anchor_valid,
    )

    # Teacher-forced node potentials: slot 0 against the anchor, slot s > 0
    # leaving the candidate that held the ground truth at slot s-1.
    prev_gt = gt_index[:, :-1, None, None].expand(-1, -1, 1, topk)
    nodes = torch.cat(
        [log_start.unsqueeze(1), log_pair.gather(2, prev_gt).squeeze(2)], dim=1
    )  # [N, S, K]
    log_p = F.log_softmax(nodes, dim=-1)

    supervised = (
        gt_in_lattice.long().cumprod(-1).bool() & valid_block[:, None]
    ).float()
    ce = -log_p.gather(-1, gt_index.unsqueeze(-1)).squeeze(-1)
    ce_num = (ce * supervised).sum()

    # Distractor penalty: the head's mass on each candidate, weighted by how far
    # below the ground truth the target's logit puts it.
    cand_target_logits = targets_s.gather(-1, candidate_ids).float()
    gt_target_logit = cand_target_logits.gather(-1, gt_index.unsqueeze(-1))
    rejection = (gt_target_logit - cand_target_logits).clamp_min(0.0)
    pen_num = ((log_p.exp() * rejection).sum(-1) * supervised).sum()
    supervised_count = supervised.sum()

    with torch.no_grad():
        # Greedy left-to-right walk, as served.
        current = log_start.argmax(-1)
        picks = [current]
        for slot in range(block - 2):
            row = log_pair[:, slot].gather(
                1, current[:, None, None].expand(-1, 1, topk)
            )
            current = row.squeeze(1).argmax(-1)
            picks.append(current)
        selected_ids = candidate_ids.gather(
            -1, torch.stack(picks, dim=1).unsqueeze(-1)
        ).squeeze(-1)
        eval_mask = slot_mask & valid_block[:, None]
        # Same blocks for all three, so lilicorr_eal - lilicorr_top1_eal is the
        # head's gain and lilicorr_oracle_eal bounds what any walk could reach.
        metrics = {}
        for name, correct in (
            ("lilicorr_eal", selected_ids == gt_ids),
            ("lilicorr_top1_eal", candidate_ids[..., 0] == gt_ids),
            ("lilicorr_oracle_eal", gt_in_lattice),
        ):
            counts = compute_greedy_block_metrics(correct, eval_mask, block - 1, True)
            metrics[f"{name}_sum"] = counts["eal_sum"]
            metrics[f"{name}_total"] = counts["eal_total"]
    denominator = supervised_count.clamp_min(1.0)
    return SelectorTrainingOutput(
        ce_num / denominator, pen_num / denominator, supervised_count, metrics
    )


def _observed_ce(logits, _targets, *, labels):
    """Train CE against observed IDs without modifying the teacher distribution."""
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        reduction="none",
    ).reshape(logits.shape[:-1])


def compute_dflash_metrics(
    logits,
    targets,
    loss_mask,
    block_size,
    *,
    loss_config: LossConfig | None = None,
    ce_target_ids=None,
    **kwargs,
):
    """Reuse shared loss reduction and metrics, with LiLiCorr's CE labels.

    The teacher argmax remains the accuracy target and all distillation terms
    retain the original teacher logits. Only CE receives observed-token labels.
    """
    config: LossConfig = (
        dict(loss_config) if loss_config is not None else {"kl_div": (kl_div_loss, 1.0)}
    )
    if ce_target_ids is not None and "ce" in config:
        config["ce"] = (partial(_observed_ce, labels=ce_target_ids), config["ce"][1])
    loss, metrics = compute_backbone_metrics(
        logits, targets, loss_mask, block_size, loss_config=config, **kwargs
    )
    return loss, metrics


def compute_metrics(
    logits,
    targets,
    layout,
    correction,
    *,
    gamma=4.0,
    per_position_loss_weight="fixed-exp-decay",
    lilicorr_w_ce=0.25,
    lilicorr_w_pen=0.25,
    **metric_kwargs,
):
    """Combine the backbone loss with the selector's CE and distractor penalty."""
    selector, ce_target_ids = correction
    backbone_loss, metrics = compute_dflash_metrics(
        logits,
        targets,
        layout.loss_mask,
        layout.block_size,
        ce_target_ids=ce_target_ids,
        sample_from_anchor=layout.sample_from_anchor,
        gamma=gamma,
        per_position_loss_weight=per_position_loss_weight,
        **metric_kwargs,
    )
    if per_position_loss_weight != "dpace":
        # Preserve LiLiCorr's fixed-decay normalization by the weighted mask.
        positions = (
            torch.arange(layout.loss_mask.shape[1], device=logits.device)
            % layout.block_size
        ).unsqueeze(0)
        weights = dflash_loss_decay(positions, gamma, sample_from_anchor=False)
        scale = (
            (layout.loss_mask.sum(1) + _LOSS_REDUCTION_EPS)
            / ((layout.loss_mask.float() * weights).sum(1) + _LOSS_REDUCTION_EPS)
        ).mean()
        backbone_loss = backbone_loss * scale
        for key in [
            key for key in metrics if key == "loss_sum" or key.endswith("_loss_sum")
        ]:
            metrics[key] = metrics[key] * scale
    metrics["dflash_loss_sum"] = metrics.pop("loss_sum")
    metrics["dflash_loss_total"] = metrics.pop("loss_total")
    metrics.update(selector.metrics)
    loss = (
        backbone_loss + lilicorr_w_ce * selector.ce + lilicorr_w_pen * selector.penalty
    )
    for name, value in (
        ("loss", loss),
        ("lilicorr_ce", selector.ce),
        ("lilicorr_penalty", selector.penalty),
    ):
        metrics[f"{name}_sum"] = value.detach()
        metrics[f"{name}_total"] = torch.ones_like(loss)
    return loss, metrics

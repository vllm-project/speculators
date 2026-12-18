"""LiLiCorr selector supervision and training metrics."""

import torch
import torch.nn.functional as F  # noqa: N812

from speculators.losses import (
    CompoundLossOutput,
    LossConfig,
    RealContext,
    compound_loss,
    kl_div_loss,
)
from speculators.models.components import BlockLayout
from speculators.models.dflash.utils import block_positions_and_loss_decay
from speculators.models.lilicorr.model_definitions import LatticeScores
from speculators.models.metrics import (
    compute_base_metrics,
    compute_greedy_block_metrics,
)


def compute_backbone_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    layout: BlockLayout,
    *,
    loss_config: LossConfig | None,
    gamma: float,
    per_position_loss_weight: str,
    dpace_alpha: float,
    real_context: RealContext | None = None,
) -> CompoundLossOutput:
    config: LossConfig = (
        loss_config if loss_config is not None else {"kl_div": (kl_div_loss, 1.0)}
    )
    mask = layout.loss_mask
    positions, decay = block_positions_and_loss_decay(
        mask,
        layout.block_size,
        gamma=gamma,
        per_position_loss_weight=per_position_loss_weight,
        dpace_alpha=dpace_alpha,
        sample_from_anchor=layout.sample_from_anchor,
    )
    return compound_loss(
        logits,
        targets,
        mask,
        positions,
        config,
        decay_fn=decay,
        with_ids=True,
        real_context=real_context,
    )


def compute_selector_objective(
    lattice: LatticeScores,
    target_logits: torch.Tensor,
    label_ids: torch.Tensor,
    valid_prefix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return CE/penalty sums over the valid, candidate-covered prefix."""
    matches = lattice.candidate_ids == label_ids.unsqueeze(-1)
    label_ranks = matches.long().argmax(-1)
    candidate_prefix = matches.any(-1).long().cumprod(-1).bool()
    supervised = candidate_prefix & valid_prefix

    # Teacher-force each transition on the previous label's candidate rank.
    previous = label_ranks[:, :-1, None, None].expand(-1, -1, 1, lattice.start.size(-1))
    nodes = torch.cat(
        [lattice.start.unsqueeze(1), lattice.pairs.gather(2, previous).squeeze(2)],
        dim=1,
    )
    log_probs = F.log_softmax(nodes, dim=-1)
    ce = -log_probs.gather(-1, label_ranks.unsqueeze(-1)).squeeze(-1)

    candidate_logits = target_logits.gather(-1, lattice.candidate_ids).float()
    label_logits = candidate_logits.gather(-1, label_ranks.unsqueeze(-1))
    rejection = (label_logits - candidate_logits).clamp_min(0.0)
    penalty = (log_probs.exp() * rejection).sum(-1)
    return (ce * supervised).sum(), (penalty * supervised).sum(), supervised.sum()


def compute_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    layout: BlockLayout,
    lattice: LatticeScores,
    *,
    loss_config: LossConfig | None = None,
    gamma: float = 4.0,
    per_position_loss_weight: str = "fixed-exp-decay",
    dpace_alpha: float = 0.5,
    lilicorr_w_ce: float = 0.25,
    lilicorr_w_pen: float = 0.25,
    real_context: RealContext | None = None,
):
    """Train on eligible prefixes and measure the greedy walk against the verifier."""
    block = layout.block_size
    unary = compute_backbone_loss(
        logits,
        targets,
        layout,
        loss_config=loss_config,
        gamma=gamma,
        per_position_loss_weight=per_position_loss_weight,
        dpace_alpha=dpace_alpha,
        real_context=real_context,
    )
    effective_mask = (
        unary.effective_loss_mask
        if unary.effective_loss_mask is not None
        else layout.loss_mask
    )
    verifier_ids = unary.target_ids.reshape(-1, block)[:, 1:]
    valid_slots = effective_mask.reshape(-1, block)[:, 1:].bool()
    valid_prefix = valid_slots.long().cumprod(-1).bool()
    ce_sum, penalty_sum, count = compute_selector_objective(
        lattice,
        targets.reshape(-1, block, targets.size(-1))[:, 1:],
        verifier_ids,
        valid_prefix,
    )
    selector_sum = lilicorr_w_ce * ce_sum + lilicorr_w_pen * penalty_sum
    loss = unary.loss + selector_sum

    selected = lattice.greedy_ids()
    # Metrics cover the same contiguous loss-mask prefix, keeping slot zero as anchor.
    eval_mask = F.pad(valid_prefix, (1, 0))
    metrics = compute_base_metrics(
        loss.detach(),
        unary.term_loss_sums,
        unary.token_count,
        F.pad(selected == verifier_ids, (1, 0)),
        eval_mask,
        block,
        layout.sample_from_anchor,
    )
    metrics.update(unary.extra_metrics)
    metrics["dflash_loss_sum"] = unary.loss.detach()
    metrics["dflash_loss_total"] = unary.token_count
    metrics["lilicorr_ce_sum"] = ce_sum.detach()
    metrics["lilicorr_ce_total"] = count
    metrics["lilicorr_penalty_sum"] = penalty_sum.detach()
    metrics["lilicorr_penalty_total"] = count
    metrics["lilicorr_loss_sum"] = selector_sum.detach()
    metrics["lilicorr_loss_total"] = count

    top1 = lattice.candidate_ids[..., 0]
    comparisons = {
        "lilicorr_top1_eal": top1 == verifier_ids,
        "lilicorr_oracle_eal": (
            lattice.candidate_ids == verifier_ids.unsqueeze(-1)
        ).any(-1),
    }
    for name, correct in comparisons.items():
        counts = compute_greedy_block_metrics(
            F.pad(correct, (1, 0)), eval_mask, block, False
        )
        metrics[f"{name}_sum"] = counts["eal_sum"]
        metrics[f"{name}_total"] = counts["eal_total"]
    return loss, metrics

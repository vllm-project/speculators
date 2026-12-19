"""REAL expected-acceptance-length loss for anchored block drafters."""

import torch
import torch.nn.functional as F  # noqa: N812

from speculators.models.metrics import compute_base_metrics

__all__ = ["compute_real_metrics"]


def _gather_token_logprob(
    logits: torch.Tensor,  # [1, T, V]
    token_ids: torch.Tensor,  # [1, T]
) -> torch.Tensor:  # [1, T]
    """Log-probability of each data token under a (possibly differentiable) head."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return log_probs.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)


def _single_step_acceptance(
    logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """``a = sum_v min(p_v, q_v) = 1 - TV(p, q)`` for each row."""
    q = F.softmax(logits.float(), dim=-1)
    p = F.softmax(targets.float(), dim=-1)
    return torch.minimum(q, p).sum(dim=-1)


def _prediction_slots(tensor: torch.Tensor, block_size: int, start_pos: int):
    blocks = tensor.reshape(-1, block_size, *tensor.shape[2:])
    return blocks[:, start_pos:].reshape(tensor.shape[0], -1, *tensor.shape[2:])


def compute_real_metrics(
    logits: torch.Tensor,  # [1, num_blocks * block_size, V]
    targets: torch.Tensor,  # [1, num_blocks * block_size, V]
    token_ids: torch.Tensor,  # [1, num_blocks * block_size]
    loss_mask: torch.Tensor,  # [1, num_blocks * block_size]
    block_size: int,
    *,
    sample_from_anchor: bool = False,
    real_lambda: float = 0.9,
    use_rao_blackwell: bool = True,
    ce_weight: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the REAL loss and acceptance diagnostics.

    The trajectory follows the target-sampled data tokens. At every prediction
    slot the path weight is ``b_i = min(1, q(y_i) / p(y_i))``; the branch
    estimator replaces the last sampled factor of each prefix term with its
    conditional mean ``a_k``. The paper's fixed-gamma normalization uses the
    number of prediction slots (``block_size - start_pos``).
    """
    start_pos = 0 if sample_from_anchor else 1
    prediction_length = block_size - start_pos
    if prediction_length <= 0:
        raise ValueError("block_size must leave at least one prediction slot")
    if logits.shape[-1] != targets.shape[-1]:
        raise ValueError("REAL requires a shared target/draft vocabulary")

    pred_logits = _prediction_slots(logits, block_size, start_pos)
    pred_targets = _prediction_slots(targets, block_size, start_pos)
    pred_ids = _prediction_slots(token_ids.unsqueeze(-1), block_size, start_pos).squeeze(-1)
    mask = _prediction_slots(loss_mask.unsqueeze(-1), block_size, start_pos).squeeze(-1)
    num_blocks = pred_logits.shape[1] // prediction_length
    valid = mask.bool().reshape(num_blocks, prediction_length)
    valid = valid.cumprod(dim=-1).bool()
    valid_f = valid.to(pred_logits.dtype)

    log_q = _gather_token_logprob(pred_logits, pred_ids).reshape(
        num_blocks, prediction_length
    )
    with torch.no_grad():
        log_p = _gather_token_logprob(pred_targets, pred_ids).reshape(
            num_blocks, prediction_length
        )
    log_b = (log_q - log_p).clamp(max=0.0)
    log_b = torch.where(valid, log_b, torch.zeros_like(log_b))
    b = log_b.exp()
    a = _single_step_acceptance(pred_logits, pred_targets).reshape(
        num_blocks, prediction_length
    )
    a = torch.where(valid, a, torch.zeros_like(a))

    log_prefix = log_b.cumsum(dim=-1)
    log_prev = torch.cat(
        [torch.zeros_like(log_prefix[:, :1]), log_prefix[:, :-1]], dim=-1
    )
    log_prev = torch.where(valid, log_prev, torch.zeros_like(log_prev))

    gamma = prediction_length
    if use_rao_blackwell:
        j = (log_prev.exp() * a).sum(dim=-1)
    else:
        j = (log_prefix.exp() * valid_f).sum(dim=-1)
    block_valid = valid.any(dim=-1)
    count = block_valid.sum().clamp(min=1)
    mean_j = (j * block_valid.to(j.dtype)).sum() / count
    eal_loss = 1.0 - mean_j / gamma

    target_ids = pred_targets.argmax(dim=-1)
    ce = F.cross_entropy(
        pred_logits.float().reshape(-1, pred_logits.shape[-1]),
        target_ids.reshape(-1),
        reduction="none",
    ).reshape(num_blocks, prediction_length)
    ce = ce * valid_f
    ce_loss = ce.sum() / valid_f.sum().clamp(min=1.0)

    lam = float(real_lambda)
    mix_ce = (1.0 - lam) if ce_weight is None else float(ce_weight)
    loss = lam * eal_loss + mix_ce * ce_loss
    if not bool(block_valid.any()):
        loss = torch.zeros((), device=logits.device, dtype=loss.dtype)

    restored_mask = torch.zeros_like(loss_mask)
    restored_blocks = restored_mask.reshape(-1, block_size)
    restored_blocks[:, start_pos:] = valid.to(restored_mask.dtype)
    correct = (pred_logits.argmax(dim=-1) == target_ids).reshape(
        num_blocks, prediction_length
    )
    full_correct = torch.zeros_like(restored_mask, dtype=torch.bool)
    full_correct.reshape(-1, block_size)[:, start_pos:] = correct
    full_correct = full_correct.reshape_as(restored_mask)

    term_losses = {
        "real_eal": eal_loss.detach(),
        "real_ce": ce_loss.detach(),
    }
    metrics = compute_base_metrics(
        loss,
        term_losses,
        full_correct,
        restored_mask,
        block_size,
        sample_from_anchor,
    )
    metrics["eal_j_b_sum"] = (j * block_valid.to(j.dtype)).sum().detach()
    metrics["eal_j_b_total"] = block_valid.sum().to(j.dtype)
    wtv_j = a.cumprod(dim=-1).sum(dim=-1)
    metrics["eal_j_wtv_sum"] = (wtv_j * block_valid.to(j.dtype)).sum().detach()
    metrics["eal_j_wtv_total"] = block_valid.sum().to(j.dtype)
    for pos in range(start_pos, block_size):
        index = pos - start_pos
        metrics[f"eal_a_pos_{pos}_sum"] = (a[:, index] * valid_f[:, index]).sum().detach()
        metrics[f"eal_a_pos_{pos}_total"] = valid_f[:, index].sum()
        metrics[f"eal_b_pos_{pos}_sum"] = (b[:, index] * valid_f[:, index]).sum().detach()
        metrics[f"eal_b_pos_{pos}_total"] = valid_f[:, index].sum()
    return loss, metrics

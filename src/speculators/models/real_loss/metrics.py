"""REAL expected-acceptance-length loss and diagnostics.

The paper (arXiv:2611.14399) derives an unbiased estimator of the expected
acceptance length for chain speculative decoding with target-sampled
trajectories. For a proposal window of length ``gamma`` and target token
``y_i`` with target/draft probabilities ``p_i(y_i)`` and ``q_i(y_i)``:

    b_i = min(1, q_i(y_i) / p_i(y_i))       path weight
    a_i = sum_v min(p_i(v), q_i(v))         single-step acceptance rate
    J_branch = sum_k (prod_{i<k} b_i) a_k   RAO-Blackwellized EAL estimate

The REAL objective is ``1 - J_branch / gamma``. The optional auxiliary
cross-entropy term stabilizes early training. Target log-probabilities are
detached; draft probabilities and prefix weights both backpropagate.
"""

from typing import Any

import torch
import torch.nn.functional as F

from speculators.models.metrics import compute_base_metrics

__all__ = [
    "compute_real_loss_metrics",
    "compute_real_terms",
]


def compute_real_terms(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    *,
    sample_from_anchor: bool = False,
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Per-block REAL quantities on target-sampled trajectories.

    Args:
        logits: Draft logits ``[1, num_blocks * block_size, vocab]``.
        targets: Target/verifier logits with the same shape and vocabulary.
        token_ids: Target-sampled token id at every block slot.
        loss_mask: Valid-token mask ``[1, num_blocks * block_size]``.
        block_size: Number of slots per proposal window.
        sample_from_anchor: If True, slot 0 predicts the next token; otherwise
            slot 0 is the untrained anchor and predictions start at slot 1.
        temperature: Sampling temperature applied to both distributions.

    Returns:
        A dict with per-block (``[num_blocks, prediction_length]``) tensors
        ``a``, ``b``, ``log_b``, ``log_prefix``, ``log_prev`` and ``valid``.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if logits.shape != targets.shape:
        raise ValueError("REAL requires identical draft and target vocabularies")
    if logits.shape[1] % block_size != 0:
        raise ValueError(
            f"Sequence length {logits.shape[1]} is not divisible by block_size "
            f"{block_size}"
        )
    if token_ids.shape != loss_mask.shape:
        raise ValueError("token_ids and loss_mask must have the same shape")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    start = 0 if sample_from_anchor else 1
    prediction_length = block_size - start
    if prediction_length <= 0:
        raise ValueError("sample_from_anchor requires block_size > 1")
    num_blocks = logits.shape[1] // block_size

    vocab = logits.shape[-1]
    draft_slots = logits.view(num_blocks, block_size, vocab)[:, start:]
    target_slots = targets.view(num_blocks, block_size, vocab)[:, start:]
    ids = token_ids.view(num_blocks, block_size)[:, start:]
    valid = loss_mask.view(num_blocks, block_size)[:, start:].bool().cumprod(dim=-1)
    valid = valid.bool()

    draft_logp = F.log_softmax(draft_slots.float() / temperature, dim=-1)
    with torch.no_grad():
        target_logp = F.log_softmax(target_slots.float() / temperature, dim=-1)

    gather_ids = ids.unsqueeze(-1)
    log_q = draft_logp.gather(-1, gather_ids).squeeze(-1)
    with torch.no_grad():
        log_p = target_logp.gather(-1, gather_ids).squeeze(-1)

    zeros = torch.zeros_like(log_q)
    log_b = torch.where(valid, (log_q - log_p).clamp(max=0.0), zeros)
    a = torch.minimum(draft_logp.exp(), target_logp.exp()).sum(dim=-1)
    a = torch.where(valid, a, zeros)

    log_prefix = torch.where(valid, log_b.cumsum(dim=-1), zeros)
    log_prev = torch.cat([torch.zeros_like(log_prefix[:, :1]), log_prefix[:, :-1]], -1)
    log_prev = torch.where(valid, log_prev, zeros)

    return {
        "a": a,
        "b": log_b.exp(),
        "log_b": log_b,
        "log_prefix": log_prefix,
        "log_prev": log_prev,
        "valid": valid,
    }


def compute_real_loss_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    *,
    sample_from_anchor: bool = False,
    temperature: float = 1.0,
    real_loss_lambda: float = 0.9,
    real_ce_weight: float | None = None,
    real_rao_blackwell: bool = True,
    **_kwargs: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the REAL training loss and reporting metrics.

    The EAL term is normalized by the fixed prediction window
    ``gamma = block_size - start`` as in the paper. The auxiliary CE term uses
    the verifier argmax as the hard label, matching Speculators' ``ce`` loss.
    """
    if not 0.0 <= real_loss_lambda <= 1.0:
        raise ValueError(
            f"real_loss_lambda must be in [0, 1], got {real_loss_lambda}"
        )
    ce_weight = (
        1.0 - real_loss_lambda if real_ce_weight is None else real_ce_weight
    )
    if ce_weight < 0.0:
        raise ValueError(f"real_ce_weight must be non-negative, got {ce_weight}")

    terms = compute_real_terms(
        logits,
        targets,
        token_ids,
        loss_mask,
        block_size,
        sample_from_anchor=sample_from_anchor,
        temperature=temperature,
    )
    a = terms["a"]
    valid = terms["valid"]
    block_valid = valid.any(dim=-1).to(a.dtype)
    count = block_valid.sum().clamp(min=1.0)
    prediction_length = a.shape[-1]
    vocab = logits.shape[-1]

    j_branch = (terms["log_prev"].exp() * a).sum(dim=-1)
    j_path = (terms["log_prefix"].exp() * valid.to(a.dtype)).sum(dim=-1)
    j_wtv = a.cumprod(dim=-1).sum(dim=-1)

    j_estimate = j_branch if real_rao_blackwell else j_path
    mean_j = (j_estimate * block_valid).sum() / count
    real_loss = 1.0 - mean_j / prediction_length

    labels = targets.reshape(-1, block_size, vocab)[:, -prediction_length:].argmax(-1)
    draft_slots = logits.reshape(-1, block_size, vocab)[:, -prediction_length:]
    token_ce = F.cross_entropy(
        (draft_slots.float() / temperature).reshape(-1, vocab),
        labels.reshape(-1),
        reduction="none",
    ).view_as(labels)
    ce_mask = valid.to(token_ce.dtype)
    ce_loss = (token_ce * ce_mask).sum() / ce_mask.sum().clamp(min=1.0)

    loss = real_loss_lambda * real_loss + ce_weight * ce_loss
    if not bool(block_valid.any()):
        real_loss = real_loss * 0.0
        ce_loss = ce_loss * 0.0
        loss = loss * 0.0

    pred_ids = logits.argmax(dim=-1)
    target_ids = targets.argmax(dim=-1)
    metrics = compute_base_metrics(
        loss,
        {"real": real_loss.detach(), "ce": ce_loss.detach()},
        pred_ids == target_ids,
        loss_mask,
        block_size,
        sample_from_anchor,
    )
    total_valid = valid.to(a.dtype).sum().clamp(min=1.0)
    metrics.update(
        {
            "loss": loss.detach().clone(),
            "eal_j_branch_sum": (j_branch * block_valid).sum().detach(),
            "eal_j_branch_total": block_valid.sum().detach(),
            "eal_j_path_sum": (j_path * block_valid).sum().detach(),
            "eal_j_path_total": block_valid.sum().detach(),
            "eal_j_wtv_sum": (j_wtv * block_valid).sum().detach(),
            "eal_j_wtv_total": block_valid.sum().detach(),
            "accept_rate_sum": (a * valid.to(a.dtype)).sum().detach(),
            "accept_rate_total": total_valid.detach(),
            "real_loss_sum": real_loss.detach().clone(),
            "real_loss_total": torch.ones((), device=loss.device),
            "ce_loss_sum": ce_loss.detach().clone(),
            "ce_loss_total": torch.ones((), device=loss.device),
        }
    )
    return loss, metrics

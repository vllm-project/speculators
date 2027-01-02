"""Training objective and diagnostics for DSpine."""

from typing import Any, NamedTuple

import torch
from torch.nn import functional

from speculators.losses import dflash_loss_decay
from speculators.losses.eager import ce_loss
from speculators.models.metrics import compute_base_metrics

__all__ = [
    "DSpineTrainingOutput",
    "compute_dspine_loss",
]

# Chunk along the sequence dimension so [chunk_rows, V] fp32 intermediates stay
# cache-resident instead of materializing multiple full [1, T, V] fp32 tensors.
_UNARY_LOSS_CHUNK_ROWS = 256


class DSpineTrainingOutput(NamedTuple):
    refined_candidate_logits: torch.Tensor
    candidate_ids: torch.Tensor
    target_ids: torch.Tensor
    layer_features: torch.Tensor
    target_features: torch.Tensor


def _weighted_mean(
    values: torch.Tensor,
    loss_mask: torch.Tensor,
    position_weights: torch.Tensor,
) -> torch.Tensor:
    weights = loss_mask.to(values.dtype) * position_weights.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


@torch.compile(dynamic=True)
def _unary_ce_l1_fwd_chunk(
    logits_c: torch.Tensor,
    targets_c: torch.Tensor,
    candidate_ids_c: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    logits_f = logits_c.float()
    targets_f = targets_c.float()
    lse_u = torch.logsumexp(logits_f, dim=-1)
    lse_t = torch.logsumexp(targets_f, dim=-1)
    t_ids = targets_f.argmax(dim=-1)
    ce = lse_u - logits_f.gather(-1, t_ids.unsqueeze(-1)).squeeze(-1)
    p = torch.exp(logits_f - lse_u.unsqueeze(-1))
    q = torch.exp(targets_f - lse_t.unsqueeze(-1))
    tv = (p - q).abs().sum(dim=-1)
    cand_probs = torch.exp(targets_f.gather(-1, candidate_ids_c) - lse_t.unsqueeze(-1))
    return ce, tv, cand_probs, lse_u, lse_t, t_ids


@torch.compile(dynamic=True)
def _unary_ce_l1_bwd_chunk(
    logits_c: torch.Tensor,
    targets_c: torch.Tensor,
    lse_u: torch.Tensor,
    lse_t: torch.Tensor,
    g_ce: torch.Tensor,
    g_tv: torch.Tensor,
    g_cand_lse: torch.Tensor,
    need_u: bool,
    need_t: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    logits_f = logits_c.float()
    targets_f = targets_c.float()
    p = torch.exp(logits_f - lse_u.unsqueeze(-1))
    q = torch.exp(targets_f - lse_t.unsqueeze(-1))
    s = torch.sign(p - q)
    g_ce_u = g_ce.float().unsqueeze(-1)
    g_tv_u = g_tv.float().unsqueeze(-1)
    grad_u = (
        (p * (g_ce_u + g_tv_u * (s - (p * s).sum(dim=-1, keepdim=True)))).to(
            logits_c.dtype
        )
        if need_u
        else None
    )
    grad_t = (
        (
            q
            * (
                g_tv_u * ((q * s).sum(dim=-1, keepdim=True) - s)
                + g_cand_lse.float().unsqueeze(-1)
            )
        ).to(targets_c.dtype)
        if need_t
        else None
    )
    return grad_u, grad_t


class _DSpineUnaryLossFn(torch.autograd.Function):
    """Chunked fused unary CE + L1 + candidate target probability kernel.

    Avoids materializing full [B, T, V] fp32 target_probs, unary_probs, and
    diff/abs tensors in forward and backward while producing exact analytical
    gradients for every ``requires_grad`` combination of ``(unary_logits,
    targets)``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        unary_logits: torch.Tensor,
        targets: torch.Tensor,
        candidate_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq_len, vocab_size = unary_logits.shape
        top_k = candidate_ids.shape[-1]
        u_flat = unary_logits.detach().reshape(-1, vocab_size)
        t_flat = targets.detach().reshape(-1, vocab_size)
        c_flat = candidate_ids.detach().reshape(-1, top_k)
        num_rows = u_flat.shape[0]
        device = u_flat.device

        if num_rows == 0 or vocab_size == 0:
            empty_f = u_flat.new_zeros((batch, seq_len), dtype=torch.float32)
            empty_p = u_flat.new_zeros((batch, seq_len, top_k), dtype=torch.float32)
            empty_i = torch.empty((batch, seq_len), dtype=torch.long, device=device)
            ctx.save_for_backward(
                u_flat, t_flat, c_flat, empty_i, empty_f, empty_f, empty_f
            )
            ctx.mark_non_differentiable(empty_i)
            return empty_f, empty_f.clone(), empty_p, empty_i

        ce_all = torch.empty(num_rows, dtype=torch.float32, device=device)
        tv_all = torch.empty(num_rows, dtype=torch.float32, device=device)
        cand_all = torch.empty((num_rows, top_k), dtype=torch.float32, device=device)
        u_lse_all = torch.empty(num_rows, dtype=torch.float32, device=device)
        t_lse_all = torch.empty(num_rows, dtype=torch.float32, device=device)
        t_ids_all = torch.empty(num_rows, dtype=torch.long, device=device)

        with torch.no_grad():
            for start in range(0, num_rows, _UNARY_LOSS_CHUNK_ROWS):
                end = min(start + _UNARY_LOSS_CHUNK_ROWS, num_rows)
                ce, tv, cand, u_lse, t_lse, t_ids = _unary_ce_l1_fwd_chunk(
                    u_flat[start:end], t_flat[start:end], c_flat[start:end]
                )
                ce_all[start:end] = ce
                tv_all[start:end] = tv
                cand_all[start:end] = cand
                u_lse_all[start:end] = u_lse
                t_lse_all[start:end] = t_lse
                t_ids_all[start:end] = t_ids

        ctx.save_for_backward(
            u_flat, t_flat, c_flat, t_ids_all, cand_all, u_lse_all, t_lse_all
        )
        ctx.vocab_size = vocab_size
        ctx.orig_shape = (batch, seq_len, vocab_size)
        ctx.mark_non_differentiable(t_ids_all)
        return (
            ce_all.view(batch, seq_len),
            tv_all.view(batch, seq_len),
            cand_all.view(batch, seq_len, top_k),
            t_ids_all.view(batch, seq_len),
        )

    @staticmethod
    def backward(
        ctx: Any,
        grad_ce: torch.Tensor | None,
        grad_tv: torch.Tensor | None,
        grad_cand_probs: torch.Tensor | None,
        _grad_t_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        need_u, need_t = ctx.needs_input_grad[:2]
        if not need_u and not need_t:
            return None, None, None

        (
            u_flat,
            t_flat,
            c_flat,
            t_ids_all,
            cand_all,
            u_lse_all,
            t_lse_all,
        ) = ctx.saved_tensors
        num_rows, vocab_size = u_flat.shape
        device = u_flat.device
        if num_rows == 0 or vocab_size == 0:
            return (
                torch.zeros(ctx.orig_shape, dtype=u_flat.dtype, device=device)
                if need_u
                else None,
                torch.zeros(ctx.orig_shape, dtype=t_flat.dtype, device=device)
                if need_t
                else None,
                None,
            )

        g_ce = (
            torch.zeros(num_rows, dtype=torch.float32, device=device)
            if grad_ce is None
            else grad_ce.detach().reshape(num_rows).float()
        )
        g_tv = (
            torch.zeros(num_rows, dtype=torch.float32, device=device)
            if grad_tv is None
            else grad_tv.detach().reshape(num_rows).float()
        )
        g_cand_lse = (
            torch.zeros(num_rows, dtype=torch.float32, device=device)
            if grad_cand_probs is None or not need_t
            else -(grad_cand_probs.detach().float() * cand_all)
            .sum(dim=-1)
            .view(num_rows)
        )

        grad_u_flat = (
            torch.empty_like(u_flat)
            if need_u
            else torch.empty((0,), dtype=u_flat.dtype, device=device)
        )
        grad_t_flat = (
            torch.empty_like(t_flat)
            if need_t
            else torch.empty((0,), dtype=t_flat.dtype, device=device)
        )

        with torch.no_grad():
            for start in range(0, num_rows, _UNARY_LOSS_CHUNK_ROWS):
                end = min(start + _UNARY_LOSS_CHUNK_ROWS, num_rows)
                gu, gt = _unary_ce_l1_bwd_chunk(
                    u_flat[start:end],
                    t_flat[start:end],
                    u_lse_all[start:end],
                    t_lse_all[start:end],
                    g_ce[start:end],
                    g_tv[start:end],
                    g_cand_lse[start:end],
                    need_u,
                    need_t,
                )
                if need_u and gu is not None:
                    grad_u_flat[start:end] = gu
                if need_t and gt is not None:
                    grad_t_flat[start:end] = gt

            if need_u:
                grad_u_flat.scatter_add_(
                    -1,
                    t_ids_all.unsqueeze(-1),
                    (-g_ce).to(u_flat.dtype).unsqueeze(-1),
                )

            if need_t and grad_cand_probs is not None and c_flat.shape[-1] > 0:
                grad_t_flat.scatter_add_(
                    -1,
                    c_flat,
                    (
                        grad_cand_probs.detach().reshape(num_rows, -1).float()
                        * cand_all
                    ).to(t_flat.dtype),
                )

        return (
            grad_u_flat.view(ctx.orig_shape) if need_u else None,
            grad_t_flat.view(ctx.orig_shape) if need_t else None,
            None,
        )


def _unary_ce_l1_eager(
    unary_logits: torch.Tensor,
    targets: torch.Tensor,
    candidate_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fullgraph-friendly fallback used when tracing under torch.compile."""
    unary_f = unary_logits.float()
    targets_f = targets.float()
    ce_target_ids = targets_f.argmax(dim=-1)
    lse_u = torch.logsumexp(unary_f, dim=-1, keepdim=True)
    lse_t = torch.logsumexp(targets_f, dim=-1, keepdim=True)
    unary_ce_values = lse_u.squeeze(-1) - unary_f.gather(
        -1, ce_target_ids.unsqueeze(-1)
    ).squeeze(-1)
    unary_probs = torch.exp(unary_f - lse_u)
    target_probs = torch.exp(targets_f - lse_t)
    unary_l1_values = (unary_probs - target_probs).abs().sum(dim=-1)
    candidate_target_probs = target_probs.gather(-1, candidate_ids)
    return unary_ce_values, unary_l1_values, candidate_target_probs, ce_target_ids


def compute_dspine_loss(
    *,
    unary_logits: torch.Tensor,
    refined_candidate_logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    targets: torch.Tensor,
    target_ids: torch.Tensor,
    layer_features: torch.Tensor,
    target_features: torch.Tensor,
    loss_mask: torch.Tensor,
    block_size: int,
    gamma: float,
    alpha: float,
    embedding_beta: float,
    embedding_warmup_steps: int,
    global_step: int,
    transition_min_target_mass: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute DSpine losses with verifier-argmax CE and teacher distributions."""
    seq_len = unary_logits.shape[1]
    positions = torch.arange(seq_len, device=unary_logits.device) % block_size
    positions = positions.unsqueeze(0)
    position_weights = dflash_loss_decay(
        positions.to(torch.float32), gamma=gamma, sample_from_anchor=False
    )

    if torch.compiler.is_compiling():
        (
            unary_ce_values,
            unary_l1_values,
            candidate_target_probs,
            ce_target_ids,
        ) = _unary_ce_l1_eager(unary_logits, targets, candidate_ids)
    else:
        (
            unary_ce_values,
            unary_l1_values,
            candidate_target_probs,
            ce_target_ids,
        ) = _DSpineUnaryLossFn.apply(unary_logits, targets, candidate_ids)

    unary_ce = _weighted_mean(unary_ce_values, loss_mask, position_weights)
    unary_l1 = _weighted_mean(unary_l1_values, loss_mask, position_weights)
    unary_loss = alpha * unary_ce + (1.0 - alpha) * unary_l1

    candidate_mass = candidate_target_probs.sum(dim=-1)
    renormalized_targets = candidate_target_probs / candidate_mass.unsqueeze(
        -1
    ).clamp_min(1e-12)
    refined_probs = functional.softmax(refined_candidate_logits.float(), dim=-1)
    ce_target_matches = candidate_ids.eq(ce_target_ids.unsqueeze(-1))
    contains_ce_target = ce_target_matches.any(dim=-1)
    # Preserve the global verifier argmax when tied tokens reorder in the pool.
    refined_ce_values = ce_loss(
        refined_candidate_logits.float(), ce_target_matches.float()
    )
    refined_l1_values = (refined_probs - renormalized_targets).abs().sum(dim=-1)

    refined_ce_mask = loss_mask * contains_ce_target.to(loss_mask.dtype)
    refined_l1_mask = loss_mask * candidate_mass.gt(transition_min_target_mass).to(
        loss_mask.dtype
    )
    refined_ce = _weighted_mean(refined_ce_values, refined_ce_mask, position_weights)
    refined_l1 = _weighted_mean(refined_l1_values, refined_l1_mask, position_weights)
    refined_loss = alpha * refined_ce + (1.0 - alpha) * refined_l1
    distribution_loss = unary_loss + refined_loss

    embedding_loss = unary_logits.new_zeros((), dtype=torch.float32)
    if len(layer_features) > 0:
        target_features_f = target_features.float()
        emb_weights = loss_mask.to(torch.float32) * position_weights
        emb_weight_denom = emb_weights.sum().clamp_min(1e-8)
        for features in layer_features:
            cosine = functional.cosine_similarity(
                features.float(), target_features_f, dim=-1
            )
            embedding_loss = embedding_loss + (
                ((1.0 - cosine) * emb_weights).sum() / emb_weight_denom
            )

    if embedding_warmup_steps == 0:
        beta = embedding_beta
    else:
        beta = embedding_beta * min(global_step / embedding_warmup_steps, 1.0)
    embedding_lambda = unary_ce.detach() * beta
    # Preserve the relative weights of the separately masked means. The trainer
    # expects a sum over supervised slots and applies a fixed denominator.
    token_count = loss_mask.count_nonzero()
    loss = (distribution_loss + embedding_lambda * embedding_loss) * token_count

    with torch.no_grad():
        term_sums = {
            "distribution_loss": distribution_loss * token_count,
            "unary_ce": unary_ce * token_count,
            "unary_l1": unary_l1 * token_count,
            "refined_ce": refined_ce * token_count,
            "refined_l1": refined_l1 * token_count,
            "embedding_loss": embedding_loss * token_count,
            "embedding_lambda": embedding_lambda * token_count,
        }
        # Keep diagnostics referenced to the actual training tokens.
        selected_ids = candidate_ids.gather(
            -1, refined_candidate_logits.argmax(dim=-1, keepdim=True)
        ).squeeze(-1)
        correct = selected_ids.eq(target_ids)
        metrics = compute_base_metrics(
            loss.detach(), term_sums, token_count, correct, loss_mask, block_size, False
        )
        valid = loss_mask.to(torch.bool)
        contains_target = candidate_ids.eq(target_ids.unsqueeze(-1)).any(dim=-1)
        recall = f"unary_candidate_recall_at_{candidate_ids.shape[-1]}"
        metrics[f"{recall}_sum"] = (contains_target & valid).sum()
        metrics[f"{recall}_total"] = token_count

        start_pos = 1
        num_blocks = seq_len // block_size
        draft_correct = correct.view(num_blocks, block_size)[:, start_pos:]
        draft_valid = valid.view(num_blocks, block_size)[:, start_pos:]
        eal_total = metrics["eal_total"]

        # Teacher-forced prefix acceptance, excluding the known anchor.
        # Position 1 is the first draft token (paper p. 3, Section 2.1).
        accepted_prefix = (draft_correct & draft_valid).to(torch.float32).cumprod(-1)
        accepted_per_position = accepted_prefix.sum(dim=0)
        for position in range(block_size - start_pos):
            # Use all valid blocks as denominator, including an earlier rejection
            # or a masked suffix. This keeps sum(position rates) == EAL - 1.
            metrics[f"acceptance_rate_pos_{position + 1}_sum"] = accepted_per_position[
                position
            ].clone()
            metrics[f"acceptance_rate_pos_{position + 1}_total"] = eal_total.clone()

    return loss, metrics

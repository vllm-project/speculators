"""Unit tests for DSpine fused unary loss and metrics."""

import pytest
import torch
from torch.nn import functional

from speculators.losses import dflash_loss_decay
from speculators.losses.eager import ce_loss
from speculators.models.dspine import metrics as dspine_metrics
from speculators.models.metrics import compute_base_metrics


def _reference_compute_dspine_loss(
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
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    def _ref_wmean(values, mask, pos_w):
        weights = mask.to(values.dtype) * pos_w.to(values.dtype)
        return (values * weights).sum() / weights.sum().clamp_min(1e-8)

    seq_len = unary_logits.shape[1]
    positions = (
        torch.arange(seq_len, device=unary_logits.device) % block_size
    ).unsqueeze(0)
    position_weights = dflash_loss_decay(
        positions.to(torch.float32), gamma=gamma, sample_from_anchor=False
    )
    target_probs = functional.softmax(targets.float(), dim=-1)
    ce_target_ids = targets.argmax(dim=-1)
    unary_ce_values = ce_loss(unary_logits.float(), targets)
    unary_probs = functional.softmax(unary_logits.float(), dim=-1)
    unary_l1_values = (unary_probs - target_probs).abs().sum(dim=-1)
    unary_ce = _ref_wmean(unary_ce_values, loss_mask, position_weights)
    unary_l1 = _ref_wmean(unary_l1_values, loss_mask, position_weights)
    unary_loss = alpha * unary_ce + (1.0 - alpha) * unary_l1

    candidate_target_probs = target_probs.gather(-1, candidate_ids)
    candidate_mass = candidate_target_probs.sum(dim=-1)
    renormalized_targets = candidate_target_probs / candidate_mass.unsqueeze(
        -1
    ).clamp_min(1e-12)
    candidate_log_probs = functional.log_softmax(
        refined_candidate_logits.float(), dim=-1
    )
    ce_target_matches = candidate_ids.eq(ce_target_ids.unsqueeze(-1))
    contains_ce_target = ce_target_matches.any(dim=-1)
    refined_ce_values = ce_loss(
        refined_candidate_logits.float(), ce_target_matches.float()
    )
    refined_l1_values = (
        (candidate_log_probs.exp() - renormalized_targets).abs().sum(dim=-1)
    )
    refined_ce_mask = loss_mask * contains_ce_target.to(loss_mask.dtype)
    refined_l1_mask = loss_mask * candidate_mass.gt(transition_min_target_mass).to(
        loss_mask.dtype
    )
    refined_ce = _ref_wmean(refined_ce_values, refined_ce_mask, position_weights)
    refined_l1 = _ref_wmean(refined_l1_values, refined_l1_mask, position_weights)
    refined_loss = alpha * refined_ce + (1.0 - alpha) * refined_l1
    distribution_loss = unary_loss + refined_loss

    embedding_loss = unary_logits.new_zeros((), dtype=torch.float32)
    for features in layer_features:
        cosine = functional.cosine_similarity(
            features.float(), target_features.float(), dim=-1
        )
        embedding_loss = embedding_loss + _ref_wmean(
            1.0 - cosine, loss_mask, position_weights
        )

    beta = (
        embedding_beta
        if embedding_warmup_steps == 0
        else embedding_beta * min(global_step / embedding_warmup_steps, 1.0)
    )
    embedding_lambda = unary_ce.detach() * beta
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
        accepted_prefix = (draft_correct & draft_valid).to(torch.float32).cumprod(-1)
        accepted_per_position = accepted_prefix.sum(dim=0)
        for position in range(block_size - start_pos):
            metrics[f"acceptance_rate_pos_{position + 1}_sum"] = accepted_per_position[
                position
            ].clone()
            metrics[f"acceptance_rate_pos_{position + 1}_total"] = eal_total.clone()
    return loss, metrics


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("req_u", [False, True])
@pytest.mark.parametrize("req_t", [False, True])
def test_compute_dspine_loss_parity_multi_chunk(dtype, req_u, req_t, monkeypatch):
    monkeypatch.setattr(dspine_metrics, "_UNARY_LOSS_CHUNK_ROWS", 12)
    torch.manual_seed(7)
    batch, seq_len, vocab, top_k, hidden = 1, 32, 128, 4, 16
    block_size = 4

    ul_base = torch.randn(batch, seq_len, vocab, dtype=dtype)
    rl_base = torch.randn(batch, seq_len, top_k, dtype=dtype, requires_grad=True)
    targets_base = torch.randn(batch, seq_len, vocab, dtype=dtype)
    # Include some rows with very low candidate mass and some with high mass
    candidate_ids = torch.randint(0, vocab, (batch, seq_len, top_k))
    candidate_ids[:, ::2, 0] = targets_base[:, ::2].argmax(dim=-1)
    target_ids = targets_base.argmax(dim=-1)
    lf_base = torch.randn(3, batch, seq_len, hidden, dtype=dtype, requires_grad=True)
    target_features = torch.randn(batch, seq_len, hidden, dtype=dtype)
    loss_mask = torch.tensor(
        [[0, 1, 1, 1, 0, 0, 1, 1] * (seq_len // 8)], dtype=torch.bool
    )

    ul_ref = ul_base.clone().requires_grad_(req_u)
    rl_ref = rl_base.detach().clone().requires_grad_(True)
    targets_ref = targets_base.clone().requires_grad_(req_t)
    lf_ref = lf_base.detach().clone().requires_grad_(True)
    loss_ref, metrics_ref = _reference_compute_dspine_loss(
        unary_logits=ul_ref,
        refined_candidate_logits=rl_ref,
        candidate_ids=candidate_ids,
        targets=targets_ref,
        target_ids=target_ids,
        layer_features=lf_ref,
        target_features=target_features,
        loss_mask=loss_mask,
        block_size=block_size,
        gamma=4.0,
        alpha=0.6,
        embedding_beta=0.2,
        embedding_warmup_steps=100,
        global_step=50,
        transition_min_target_mass=0.05,
    )
    if req_u or req_t:
        loss_ref.backward()

    ul_opt = ul_base.clone().requires_grad_(req_u)
    rl_opt = rl_base.detach().clone().requires_grad_(True)
    targets_opt = targets_base.clone().requires_grad_(req_t)
    lf_opt = lf_base.detach().clone().requires_grad_(True)
    loss_opt, metrics_opt = dspine_metrics.compute_dspine_loss(
        unary_logits=ul_opt,
        refined_candidate_logits=rl_opt,
        candidate_ids=candidate_ids,
        targets=targets_opt,
        target_ids=target_ids,
        layer_features=lf_opt,
        target_features=target_features,
        loss_mask=loss_mask,
        block_size=block_size,
        gamma=4.0,
        alpha=0.6,
        embedding_beta=0.2,
        embedding_warmup_steps=100,
        global_step=50,
        transition_min_target_mass=0.05,
    )
    if req_u or req_t:
        loss_opt.backward()

    tol = 1e-5 if dtype == torch.float32 else 5e-2
    torch.testing.assert_close(loss_opt, loss_ref, atol=tol, rtol=tol)
    assert set(metrics_opt) == set(metrics_ref)
    for k in metrics_ref:
        torch.testing.assert_close(metrics_opt[k], metrics_ref[k], atol=tol, rtol=tol)

    torch.testing.assert_close(rl_opt.grad, rl_ref.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(lf_opt.grad, lf_ref.grad, atol=tol, rtol=tol)
    if req_u:
        assert ul_opt.grad is not None
        assert ul_ref.grad is not None
        torch.testing.assert_close(ul_opt.grad, ul_ref.grad, atol=tol, rtol=tol)
    else:
        assert ul_opt.grad is None
    if req_t:
        assert targets_opt.grad is not None
        assert targets_ref.grad is not None
        torch.testing.assert_close(
            targets_opt.grad, targets_ref.grad, atol=tol, rtol=tol
        )
    else:
        assert targets_opt.grad is None


def test_compute_dspine_loss_fullgraph_compile_and_underflow(monkeypatch):
    monkeypatch.setattr(dspine_metrics, "_UNARY_LOSS_CHUNK_ROWS", 8)
    torch.manual_seed(11)
    ul = torch.randn(1, 16, 64, requires_grad=True)
    rl = torch.randn(1, 16, 4, requires_grad=True)
    targets = torch.randn(1, 16, 64) * 50.0  # sharp targets -> some rows underflow mass
    candidate_ids = torch.randint(0, 64, (1, 16, 4))
    target_ids = targets.argmax(dim=-1)
    lf = torch.randn(2, 1, 16, 16, requires_grad=True)
    tf = torch.randn(1, 16, 16)
    lm = torch.ones(1, 16, dtype=torch.bool)

    loss_ref, _ = _reference_compute_dspine_loss(
        unary_logits=ul,
        refined_candidate_logits=rl,
        candidate_ids=candidate_ids,
        targets=targets,
        target_ids=target_ids,
        layer_features=lf,
        target_features=tf,
        loss_mask=lm,
        block_size=4,
        gamma=4.0,
        alpha=0.5,
        embedding_beta=0.1,
        embedding_warmup_steps=0,
        global_step=10,
        transition_min_target_mass=0.05,
    )
    compiled_fn = torch.compile(dspine_metrics.compute_dspine_loss, fullgraph=True)
    loss_c, metrics_c = compiled_fn(
        unary_logits=ul,
        refined_candidate_logits=rl,
        candidate_ids=candidate_ids,
        targets=targets,
        target_ids=target_ids,
        layer_features=lf,
        target_features=tf,
        loss_mask=lm,
        block_size=4,
        gamma=4.0,
        alpha=0.5,
        embedding_beta=0.1,
        embedding_warmup_steps=0,
        global_step=10,
        transition_min_target_mass=0.05,
    )
    torch.testing.assert_close(loss_c, loss_ref, atol=1e-4, rtol=1e-4)
    assert all(torch.isfinite(v) for v in metrics_c.values())
    loss_c.backward()
    assert ul.grad is not None
    assert torch.isfinite(ul.grad).all()

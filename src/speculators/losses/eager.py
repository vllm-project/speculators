"""PyTorch-native losses using compiled kernels without [1, S, V] intermediates."""

import math
from typing import Any

import torch

_NLA_EPS = 1e-5
_LOG2 = math.log(2.0)


def _log_softmax_pair(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    logits_f = logits.float()
    targets_f = targets.float()
    lse_q = torch.logsumexp(logits_f, dim=-1)
    lse_p = torch.logsumexp(targets_f, dim=-1)
    return logits_f - lse_q.unsqueeze(-1), targets_f - lse_p.unsqueeze(-1), lse_q, lse_p


@torch.compile(dynamic=True)
def _kl_fwd_kernel(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    log_q, log_p, lse_q, lse_p = _log_softmax_pair(logits, targets)
    p = torch.exp(log_p)
    loss = (p * (log_p - log_q)).sum(dim=-1)
    return loss, lse_q, lse_p


@torch.compile(dynamic=True)
def _kl_bwd_kernel(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse_q: torch.Tensor,
    lse_p: torch.Tensor,
    kl: torch.Tensor,
    grad_out: torch.Tensor,
    need_q: bool,
    need_p: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    logits_f = logits.float()
    targets_f = targets.float()
    g = grad_out.float().unsqueeze(-1)
    log_q = logits_f - lse_q.unsqueeze(-1)
    log_p = targets_f - lse_p.unsqueeze(-1)
    q = torch.exp(log_q)
    p = torch.exp(log_p)
    grad_logits = (g * (q - p)).to(logits.dtype) if need_q else None
    grad_targets = (
        (g * p * (log_p - log_q - kl.unsqueeze(-1))).to(targets.dtype)
        if need_p
        else None
    )
    return grad_logits, grad_targets


@torch.compile(dynamic=True)
def _rkl_fwd_kernel(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    log_q, log_p, lse_q, lse_p = _log_softmax_pair(logits, targets)
    q = torch.exp(log_q)
    loss = (q * (log_q - log_p)).sum(dim=-1)
    return loss, lse_q, lse_p


@torch.compile(dynamic=True)
def _rkl_bwd_kernel(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse_q: torch.Tensor,
    lse_p: torch.Tensor,
    rkl: torch.Tensor,
    grad_out: torch.Tensor,
    need_q: bool,
    need_p: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    logits_f = logits.float()
    targets_f = targets.float()
    g = grad_out.float().unsqueeze(-1)
    log_q = logits_f - lse_q.unsqueeze(-1)
    log_p = targets_f - lse_p.unsqueeze(-1)
    q = torch.exp(log_q)
    p = torch.exp(log_p)
    grad_logits = (
        (g * q * (log_q - log_p - rkl.unsqueeze(-1))).to(logits.dtype)
        if need_q
        else None
    )
    grad_targets = (g * (p - q)).to(targets.dtype) if need_p else None
    return grad_logits, grad_targets


@torch.compile(dynamic=True)
def _jsd_fwd_kernel(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    log_q, log_p, lse_q, lse_p = _log_softmax_pair(logits, targets)
    log_m = torch.logaddexp(log_q, log_p) - _LOG2
    q = torch.exp(log_q)
    p = torch.exp(log_p)
    kl_q = (q * (log_q - log_m)).sum(dim=-1)
    kl_p = (p * (log_p - log_m)).sum(dim=-1)
    loss = 0.5 * (kl_q + kl_p)
    return loss, lse_q, lse_p, kl_q, kl_p


@torch.compile(dynamic=True)
def _jsd_bwd_kernel(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse_q: torch.Tensor,
    lse_p: torch.Tensor,
    kl_q: torch.Tensor,
    kl_p: torch.Tensor,
    grad_out: torch.Tensor,
    need_q: bool,
    need_p: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    logits_f = logits.float()
    targets_f = targets.float()
    g = (0.5 * grad_out.float()).unsqueeze(-1)
    log_q = logits_f - lse_q.unsqueeze(-1)
    log_p = targets_f - lse_p.unsqueeze(-1)
    log_m = torch.logaddexp(log_q, log_p) - _LOG2
    q = torch.exp(log_q)
    p = torch.exp(log_p)
    grad_logits = (
        (g * q * (log_q - log_m - kl_q.unsqueeze(-1))).to(logits.dtype)
        if need_q
        else None
    )
    grad_targets = (
        (g * p * (log_p - log_m - kl_p.unsqueeze(-1))).to(targets.dtype)
        if need_p
        else None
    )
    return grad_logits, grad_targets


@torch.compile(dynamic=True)
def _overlap_fwd_kernel(
    logits: torch.Tensor, targets: torch.Tensor, need_stats: bool
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None
]:
    log_q, log_p, lse_q, lse_p = _log_softmax_pair(logits, targets)
    q = torch.exp(log_q)
    p = torch.exp(log_p)
    overlap = torch.minimum(p, q).sum(dim=-1)
    if not need_stats:
        return overlap, lse_q, lse_p, None, None
    # Match PyTorch's torch.minimum subgradient (0.5 on exact ties p == q).
    s_q = 0.5 * ((q * (q <= p)).sum(dim=-1) + (q * (q < p)).sum(dim=-1))
    s_p = 0.5 * ((p * (p <= q)).sum(dim=-1) + (p * (p < q)).sum(dim=-1))
    return overlap, lse_q, lse_p, s_q, s_p


@torch.compile(dynamic=True)
def _overlap_bwd_kernel(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse_q: torch.Tensor,
    lse_p: torch.Tensor,
    s_q: torch.Tensor,
    s_p: torch.Tensor,
    row_scale: torch.Tensor,
    grad_out: torch.Tensor,
    need_q: bool,
    need_p: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    logits_f = logits.float()
    targets_f = targets.float()
    g = (grad_out.float() * row_scale.float()).unsqueeze(-1)
    q = torch.exp(logits_f - lse_q.unsqueeze(-1))
    p = torch.exp(targets_f - lse_p.unsqueeze(-1))
    if need_q:
        ind_q = 0.5 * ((q <= p).float() + (q < p).float())
        grad_logits: torch.Tensor | None = (g * q * (ind_q - s_q.unsqueeze(-1))).to(
            logits.dtype
        )
    else:
        grad_logits = None
    if need_p:
        ind_p = 0.5 * ((p <= q).float() + (p < q).float())
        grad_targets: torch.Tensor | None = (g * p * (ind_p - s_p.unsqueeze(-1))).to(
            targets.dtype
        )
    else:
        grad_targets = None
    return grad_logits, grad_targets


@torch.compile(dynamic=True)
def _lk_hybrid_fwd_kernel(
    logits: torch.Tensor, targets: torch.Tensor, eta: float
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    log_q, log_p, lse_q, lse_p = _log_softmax_pair(logits, targets)
    q = torch.exp(log_q)
    p = torch.exp(log_p)
    kl = (p * (log_p - log_q)).sum(dim=-1)
    overlap = torch.minimum(p, q).sum(dim=-1)
    s_q = 0.5 * ((q * (q <= p)).sum(dim=-1) + (q * (q < p)).sum(dim=-1))
    s_p = 0.5 * ((p * (p <= q)).sum(dim=-1) + (p * (p < q)).sum(dim=-1))
    weight = torch.exp(-eta * overlap)
    loss = weight * kl + (1.0 - weight) * (1.0 - overlap)
    return loss, lse_q, lse_p, kl, weight, s_q, s_p


@torch.compile(dynamic=True)
def _lk_hybrid_bwd_kernel(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse_q: torch.Tensor,
    lse_p: torch.Tensor,
    kl: torch.Tensor,
    weight: torch.Tensor,
    s_q: torch.Tensor,
    s_p: torch.Tensor,
    grad_out: torch.Tensor,
    need_q: bool,
    need_p: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    logits_f = logits.float()
    targets_f = targets.float()
    g = grad_out.float().unsqueeze(-1)
    log_q = logits_f - lse_q.unsqueeze(-1)
    log_p = targets_f - lse_p.unsqueeze(-1)
    q = torch.exp(log_q)
    p = torch.exp(log_p)
    w = weight.unsqueeze(-1)
    one_minus_w = 1.0 - w
    if need_q:
        ind_q = 0.5 * ((q <= p).float() + (q < p).float())
        grad_logits: torch.Tensor | None = (
            g * (w * (q - p) - one_minus_w * q * (ind_q - s_q.unsqueeze(-1)))
        ).to(logits.dtype)
    else:
        grad_logits = None
    if need_p:
        ind_p = 0.5 * ((p <= q).float() + (p < q).float())
        grad_targets: torch.Tensor | None = (
            g
            * (
                w * p * (log_p - log_q - kl.unsqueeze(-1))
                - one_minus_w * p * (ind_p - s_p.unsqueeze(-1))
            )
        ).to(targets.dtype)
    else:
        grad_targets = None
    return grad_logits, grad_targets


class _KLFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_d = logits.detach()
        targets_d = targets.detach()
        with torch.no_grad():
            loss, lse_q, lse_p = _kl_fwd_kernel(logits_d, targets_d)
        ctx.save_for_backward(logits_d, targets_d, lse_q, lse_p, loss)
        return loss

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        logits_d, targets_d, lse_q, lse_p, kl = ctx.saved_tensors
        with torch.no_grad():
            return _kl_bwd_kernel(
                logits_d,
                targets_d,
                lse_q,
                lse_p,
                kl,
                grad_out.detach(),
                ctx.needs_input_grad[0],
                ctx.needs_input_grad[1],
            )


class _RKLFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_d = logits.detach()
        targets_d = targets.detach()
        with torch.no_grad():
            loss, lse_q, lse_p = _rkl_fwd_kernel(logits_d, targets_d)
        ctx.save_for_backward(logits_d, targets_d, lse_q, lse_p, loss)
        return loss

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        logits_d, targets_d, lse_q, lse_p, rkl = ctx.saved_tensors
        with torch.no_grad():
            return _rkl_bwd_kernel(
                logits_d,
                targets_d,
                lse_q,
                lse_p,
                rkl,
                grad_out.detach(),
                ctx.needs_input_grad[0],
                ctx.needs_input_grad[1],
            )


class _JSDFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_d = logits.detach()
        targets_d = targets.detach()
        with torch.no_grad():
            loss, lse_q, lse_p, kl_q, kl_p = _jsd_fwd_kernel(logits_d, targets_d)
        ctx.save_for_backward(logits_d, targets_d, lse_q, lse_p, kl_q, kl_p)
        return loss

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        logits_d, targets_d, lse_q, lse_p, kl_q, kl_p = ctx.saved_tensors
        with torch.no_grad():
            return _jsd_bwd_kernel(
                logits_d,
                targets_d,
                lse_q,
                lse_p,
                kl_q,
                kl_p,
                grad_out.detach(),
                ctx.needs_input_grad[0],
                ctx.needs_input_grad[1],
            )


class _TVFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_d = logits.detach()
        targets_d = targets.detach()
        with torch.no_grad():
            overlap, lse_q, lse_p, s_q, s_p = _overlap_fwd_kernel(
                logits_d, targets_d, True
            )
        ctx.save_for_backward(logits_d, targets_d, lse_q, lse_p, s_q, s_p)
        return 1.0 - overlap

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        logits_d, targets_d, lse_q, lse_p, s_q, s_p = ctx.saved_tensors
        row_scale = torch.full_like(grad_out, -1.0)
        with torch.no_grad():
            return _overlap_bwd_kernel(
                logits_d,
                targets_d,
                lse_q,
                lse_p,
                s_q,
                s_p,
                row_scale,
                grad_out.detach(),
                ctx.needs_input_grad[0],
                ctx.needs_input_grad[1],
            )


class _NLAFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_d = logits.detach()
        targets_d = targets.detach()
        with torch.no_grad():
            overlap, lse_q, lse_p, s_q, s_p = _overlap_fwd_kernel(
                logits_d, targets_d, True
            )
        clamped = overlap.clamp_min(_NLA_EPS)
        ctx.save_for_backward(
            logits_d, targets_d, lse_q, lse_p, s_q, s_p, overlap, clamped
        )
        return -torch.log(clamped)

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        logits_d, targets_d, lse_q, lse_p, s_q, s_p, overlap, clamped = (
            ctx.saved_tensors
        )
        row_scale = torch.where(overlap > _NLA_EPS, -1.0 / clamped, 0.0)
        with torch.no_grad():
            return _overlap_bwd_kernel(
                logits_d,
                targets_d,
                lse_q,
                lse_p,
                s_q,
                s_p,
                row_scale,
                grad_out.detach(),
                ctx.needs_input_grad[0],
                ctx.needs_input_grad[1],
            )


class _LKHybridFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, logits: torch.Tensor, targets: torch.Tensor, eta: float
    ) -> torch.Tensor:
        logits_d = logits.detach()
        targets_d = targets.detach()
        with torch.no_grad():
            loss, lse_q, lse_p, kl, weight, s_q, s_p = _lk_hybrid_fwd_kernel(
                logits_d, targets_d, eta
            )
        ctx.save_for_backward(logits_d, targets_d, lse_q, lse_p, kl, weight, s_q, s_p)
        return loss

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        logits_d, targets_d, lse_q, lse_p, kl, weight, s_q, s_p = ctx.saved_tensors
        with torch.no_grad():
            grad_logits, grad_targets = _lk_hybrid_bwd_kernel(
                logits_d,
                targets_d,
                lse_q,
                lse_p,
                kl,
                weight,
                s_q,
                s_p,
                grad_out.detach(),
                ctx.needs_input_grad[0],
                ctx.needs_input_grad[1],
            )
        return grad_logits, grad_targets, None


def _should_use_fused_autograd(logits: torch.Tensor, targets: torch.Tensor) -> bool:
    return (
        not torch.compiler.is_compiling() and logits.numel() > 0 and targets.numel() > 0
    )


def kl_div_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position KL divergence from draft logits to target logits.

    Args:
        logits: Draft model logits (log-softmax applied internally).
        targets: Target model logits (softmax applied internally).

    Returns:
        Per-position KL divergence with shape [1, seq_len].
    """
    if _should_use_fused_autograd(logits, targets):
        if torch.is_grad_enabled() and (logits.requires_grad or targets.requires_grad):
            return _KLFn.apply(logits, targets)
        with torch.no_grad():
            loss, _, _ = _kl_fwd_kernel(logits.detach(), targets.detach())
        return loss

    log_q, log_p, _, _ = _log_softmax_pair(logits, targets)
    return (torch.exp(log_p) * (log_p - log_q)).sum(dim=-1)


def reverse_kl_div_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position reverse KL divergence from draft logits to target logits.

    Args:
        logits: Draft model logits (log-softmax applied internally).
        targets: Target model logits (log-softmax applied internally).

    Returns:
        Per-position reverse KL divergence with shape [1, seq_len].
    """
    if _should_use_fused_autograd(logits, targets):
        if torch.is_grad_enabled() and (logits.requires_grad or targets.requires_grad):
            return _RKLFn.apply(logits, targets)
        with torch.no_grad():
            loss, _, _ = _rkl_fwd_kernel(logits.detach(), targets.detach())
        return loss

    log_q, log_p, _, _ = _log_softmax_pair(logits, targets)
    return (torch.exp(log_q) * (log_q - log_p)).sum(dim=-1)


def js_div_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position Jensen-Shannon divergence between draft and target.

    ``JSD(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m)`` with ``m = (p + q) / 2``.
    Symmetric and bounded by ``log 2`` (Lin 1991, "Divergence measures based on
    the Shannon entropy"), it balances forward KL's mass-covering pull with
    reverse KL's mode-seeking pull and keeps gradients finite where either
    distribution assigns near-zero probability. Compared to plain KL, this
    avoids unbounded penalties on tokens the target barely supports; compared
    to TV, it provides smoother, better-conditioned gradients for draft
    training.

    Args:
        logits: Draft model logits (log-softmax applied internally).
        targets: Target model logits (log-softmax applied internally).

    Returns:
        Per-position JS divergence with shape [1, seq_len].
    """
    if _should_use_fused_autograd(logits, targets):
        if torch.is_grad_enabled() and (logits.requires_grad or targets.requires_grad):
            return _JSDFn.apply(logits, targets)
        with torch.no_grad():
            loss, _, _, _, _ = _jsd_fwd_kernel(logits.detach(), targets.detach())
        return loss

    log_q, log_p, _, _ = _log_softmax_pair(logits, targets)
    log_m = torch.logaddexp(log_q, log_p) - _LOG2
    kl_q = (torch.exp(log_q) * (log_q - log_m)).sum(dim=-1)
    kl_p = (torch.exp(log_p) * (log_p - log_m)).sum(dim=-1)
    return 0.5 * (kl_q + kl_p)


def ce_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position cross-entropy loss using argmax of target logits as labels.

    Args:
        logits: Draft model logits.
        targets: Target model logits (argmax taken to produce hard labels).

    Returns:
        Per-position cross-entropy loss with shape [1, seq_len].
    """
    batch_size, seq_len, draft_vocab_size = logits.shape
    target_ids = torch.argmax(targets, dim=-1)  # shape: [1, seq_len]

    elementwise_loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, draft_vocab_size),
        target_ids.reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).reshape(batch_size, seq_len)

    return elementwise_loss  # noqa: RET504


def tv_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position total variation (TV) distance from draft to target.

    The rejection-sampling acceptance rate of speculative decoding equals the
    distributional overlap between target and draft,
    ``alpha = sum_v min(p_v, q_v) = 1 - d_TV(p, q)``. Minimizing this TV distance
    therefore directly optimizes the acceptance rate, whereas cross-entropy and
    KL only optimize it indirectly (KL is a loose upper bound on TV via Pinsker).

    Args:
        logits: Draft model logits (softmax applied internally to form q).
        targets: Target model logits (softmax applied internally to form p).

    Returns:
        Per-position TV distance with shape [1, seq_len].
    """
    if _should_use_fused_autograd(logits, targets):
        if torch.is_grad_enabled() and (logits.requires_grad or targets.requires_grad):
            return _TVFn.apply(logits, targets)
        with torch.no_grad():
            overlap, _, _, _, _ = _overlap_fwd_kernel(
                logits.detach(), targets.detach(), False
            )
        return 1.0 - overlap

    log_q, log_p, _, _ = _log_softmax_pair(logits, targets)
    overlap = torch.minimum(torch.exp(log_p), torch.exp(log_q)).sum(dim=-1)
    return 1.0 - overlap


def neg_log_acceptance_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
):
    """Compute per-position negative log-acceptance (LK) loss.

    The speculative-decoding acceptance rate equals the draft/target distribution
    overlap, ``alpha = sum_v min(p_v, q_v)`` (the same quantity computed in
    ``tv_loss``). This loss is ``-log(alpha)``. Its gradient is
    ``(1 / alpha) * grad(TV)``: the ``1 / alpha`` factor amplifies the otherwise
    vanishing TV gradient when overlap is low (early training), giving TV's
    acceptance-optimal target a usable gradient from a cold start. When the target
    is a point mass, this loss reduces to cross-entropy.

    Args:
        logits: Draft model logits (softmax applied internally to form q).
        targets: Target model logits (softmax applied internally to form p).

    Returns:
        Per-position negative log-acceptance with shape [1, seq_len].
    """
    if _should_use_fused_autograd(logits, targets):
        if torch.is_grad_enabled() and (logits.requires_grad or targets.requires_grad):
            return _NLAFn.apply(logits, targets)
        with torch.no_grad():
            overlap, _, _, _, _ = _overlap_fwd_kernel(
                logits.detach(), targets.detach(), False
            )
        return -torch.log(overlap.clamp_min(_NLA_EPS))

    log_q, log_p, _, _ = _log_softmax_pair(logits, targets)
    overlap = torch.minimum(torch.exp(log_p), torch.exp(log_q)).sum(dim=-1)
    return -torch.log(overlap.clamp_min(_NLA_EPS))


def lk_hybrid_loss(
    logits: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    targets: torch.Tensor,  # shape: [1, seq_len, draft_vocab_size]
    eta: float = 3.0,
):
    """Compute per-position hybrid LK loss (adaptive KL/TV blend).

    Blends KL divergence and total variation per position:
    ``L = lambda * KL(p||q) + (1 - lambda) * TV(p, q)`` with adaptive weight
    ``lambda = exp(-eta * sg[alpha])``, where ``alpha = sum_v min(p_v, q_v)`` is the
    acceptance rate (overlap) and ``sg`` is stop-gradient. When overlap is low
    (early training, misaligned draft) ``lambda -> 1`` and the loss leans on KL's
    strong gradient; as overlap grows ``lambda -> 0`` and it shifts to TV, which
    optimizes acceptance directly. This gives TV's acceptance-optimal target a
    usable gradient from a cold start.

    ``alpha`` in the weight is detached: it controls the blend but is not
    differentiated through; gradients flow only through the KL and TV terms.

    Source: Samarin et al., "LK Losses: Direct Acceptance Rate Optimization for
    Speculative Decoding" (arXiv 2602.23881), hybrid objective.

    Args:
        logits: Draft model logits (softmax applied internally to form q).
        targets: Target model logits (softmax applied internally to form p).
        eta: Blend temperature; larger shifts toward TV sooner. Default 3.0
            (the paper's best hybrid setting).

    Returns:
        Per-position hybrid loss with shape [1, seq_len].
    """
    if _should_use_fused_autograd(logits, targets):
        if torch.is_grad_enabled() and (logits.requires_grad or targets.requires_grad):
            return _LKHybridFn.apply(logits, targets, eta)
        with torch.no_grad():
            loss, _, _, _, _, _, _ = _lk_hybrid_fwd_kernel(
                logits.detach(), targets.detach(), eta
            )
        return loss

    log_q, log_p, _, _ = _log_softmax_pair(logits, targets)
    q = torch.exp(log_q)
    p = torch.exp(log_p)
    kl = (p * (log_p - log_q)).sum(dim=-1)
    overlap = torch.minimum(p, q).sum(dim=-1)
    weight = torch.exp(-eta * overlap.detach())
    return weight * kl + (1.0 - weight) * (1.0 - overlap)

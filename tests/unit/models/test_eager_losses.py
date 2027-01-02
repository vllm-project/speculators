"""Tests for compiled PyTorch-native eager losses (speculators.losses.eager)."""

import math

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from speculators.losses import eager

_LOSSES = [
    ("kl_div", eager.kl_div_loss),
    ("rkl", eager.reverse_kl_div_loss),
    ("jsd", eager.js_div_loss),
    ("tv", eager.tv_loss),
    ("nla", eager.neg_log_acceptance_loss),
    ("lk_hybrid", eager.lk_hybrid_loss),
]


def _ref_kl(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_q = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    p = F.softmax(targets, dim=-1, dtype=torch.float32)
    return F.kl_div(log_q, p, reduction="none", log_target=False).sum(dim=-1)


def _ref_rkl(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_q = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    log_p = F.log_softmax(targets, dim=-1, dtype=torch.float32)
    return F.kl_div(log_p, log_q, reduction="none", log_target=True).sum(dim=-1)


def _ref_jsd(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_q = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    log_p = F.log_softmax(targets, dim=-1, dtype=torch.float32)
    log_m = torch.logaddexp(log_q, log_p) - math.log(2.0)
    kl_p = F.kl_div(log_m, log_p, reduction="none", log_target=True).sum(dim=-1)
    kl_q = F.kl_div(log_m, log_q, reduction="none", log_target=True).sum(dim=-1)
    return 0.5 * (kl_p + kl_q)


def _ref_tv(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    q = F.softmax(logits, dim=-1, dtype=torch.float32)
    p = F.softmax(targets, dim=-1, dtype=torch.float32)
    return 1.0 - torch.minimum(p, q).sum(dim=-1)


def _ref_nla(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    q = F.softmax(logits, dim=-1, dtype=torch.float32)
    p = F.softmax(targets, dim=-1, dtype=torch.float32)
    overlap = torch.minimum(p, q).sum(dim=-1)
    return -torch.log(overlap.clamp_min(1e-5))


def _ref_lk_hybrid(
    logits: torch.Tensor, targets: torch.Tensor, eta: float = 3.0
) -> torch.Tensor:
    q = F.softmax(logits, dim=-1, dtype=torch.float32)
    p = F.softmax(targets, dim=-1, dtype=torch.float32)
    overlap = torch.minimum(p, q).sum(dim=-1)
    tv = 1.0 - overlap
    kl = _ref_kl(logits, targets)
    weight = torch.exp(-eta * overlap.detach())
    return weight * kl + (1.0 - weight) * tv


_REF_LOSSES = [
    ("kl_div", eager.kl_div_loss, _ref_kl),
    ("rkl", eager.reverse_kl_div_loss, _ref_rkl),
    ("jsd", eager.js_div_loss, _ref_jsd),
    ("tv", eager.tv_loss, _ref_tv),
    ("nla", eager.neg_log_acceptance_loss, _ref_nla),
    ("lk_hybrid", eager.lk_hybrid_loss, _ref_lk_hybrid),
]


def _make_extreme_inputs(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    logits = torch.randn(1, 12, 128) * 3.0
    targets = torch.randn(1, 12, 128) * 3.0
    # Identical distribution row
    targets[0, 0] = logits[0, 0]
    # Saturated point-mass rows (agreeing and disagreeing)
    logits[0, 1:3] = -60.0
    targets[0, 1:3] = -60.0
    logits[0, 1:3, 0] = 60.0
    targets[0, 1, 0] = 60.0
    targets[0, 2, 7] = 60.0
    # Low-overlap row below _NLA_EPS (overlap ~ exp(-15) < 1e-5)
    logits[0, 3] = 0.0
    logits[0, 3, 0] = 0.0
    targets[0, 3] = 0.0
    targets[0, 3, 1] = 15.0
    # Moderate low-overlap row above _NLA_EPS
    logits[0, 4] = 0.0
    logits[0, 4, 0] = 2.0
    targets[0, 4] = 0.0
    targets[0, 4, 1] = 2.0
    return logits.to(dtype), targets.to(dtype)


def _ref_kl_logspace(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_q = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    log_p = F.log_softmax(targets, dim=-1, dtype=torch.float32)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)


def _ref_lk_hybrid_logspace(
    logits: torch.Tensor, targets: torch.Tensor, eta: float = 3.0
) -> torch.Tensor:
    log_q = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    log_p = F.log_softmax(targets, dim=-1, dtype=torch.float32)
    q = log_q.exp()
    p = log_p.exp()
    overlap = torch.minimum(p, q).sum(dim=-1)
    kl = (p * (log_p - log_q)).sum(dim=-1)
    weight = torch.exp(-eta * overlap.detach())
    return weight * kl + (1.0 - weight) * (1.0 - overlap)


@pytest.mark.parametrize(("name", "opt_fn", "ref_fn"), _REF_LOSSES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("rg_q", "rg_p"),
    [(True, False), (False, True), (True, True)],
    ids=["grad_q", "grad_p", "grad_qp"],
)
def test_eager_loss_matches_reference_forward_and_backward(
    name, opt_fn, ref_fn, dtype, rg_q, rg_p
):
    logits, targets = _make_extreme_inputs(dtype)
    # PyTorch's F.kl_div(..., log_target=False) differentiates log(p) directly
    # and produces NaN when p underflows to 0 on +-60 rows; compare against the
    # log-space reference for target-grad cases so exact 0 gradients are checked.
    active_ref = ref_fn
    if rg_p and name == "kl_div":
        active_ref = _ref_kl_logspace
    elif rg_p and name == "lk_hybrid":
        active_ref = _ref_lk_hybrid_logspace

    a_ref = logits.clone().detach().requires_grad_(rg_q)
    b_ref = targets.clone().detach().requires_grad_(rg_p)
    a_opt = logits.clone().detach().requires_grad_(rg_q)
    b_opt = targets.clone().detach().requires_grad_(rg_p)

    out_ref = active_ref(a_ref, b_ref)
    out_opt = opt_fn(a_opt, b_opt)

    assert out_opt.dtype == torch.float32
    assert out_opt.shape == out_ref.shape

    torch.manual_seed(1)
    grad_out = torch.randn_like(out_ref)
    grad_out[:, ::4] = 0.0
    (out_ref * grad_out).sum().backward()
    (out_opt * grad_out).sum().backward()

    tol = 1e-4 if dtype == torch.float32 else 5e-3
    rtol = 1e-4 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(out_opt, out_ref, atol=tol, rtol=rtol)
    if rg_q:
        assert a_opt.grad is not None
        assert a_ref.grad is not None
        torch.testing.assert_close(a_opt.grad, a_ref.grad, atol=tol, rtol=rtol)
    else:
        assert a_opt.grad is None
    if rg_p:
        assert b_opt.grad is not None
        assert b_ref.grad is not None
        torch.testing.assert_close(b_opt.grad, b_ref.grad, atol=tol, rtol=rtol)
    else:
        assert b_opt.grad is None


def test_nla_clamped_row_has_zero_gradient():
    logits = torch.zeros(1, 2, 16)
    targets = torch.zeros(1, 2, 16)
    # Row 0: disjoint with overlap ~ exp(-15) < _NLA_EPS -> clamped, grad == 0.
    logits[0, 0, 0] = 15.0
    targets[0, 0, 1] = 15.0
    # Row 1: identical -> overlap == 1, grad == 0.
    logits[0, 1, 3] = 5.0
    targets[0, 1, 3] = 5.0
    logits.requires_grad_(True)
    targets.requires_grad_(True)

    loss = eager.neg_log_acceptance_loss(logits, targets)
    loss.sum().backward()

    assert logits.grad is not None
    assert targets.grad is not None
    assert torch.isfinite(loss).all()
    assert torch.isfinite(logits.grad).all()
    assert torch.isfinite(targets.grad).all()
    assert torch.count_nonzero(logits.grad[0, 0]) == 0
    assert torch.count_nonzero(targets.grad[0, 0]) == 0


@pytest.mark.parametrize("eta", [0.0, 1.5, 3.0, 8.0])
def test_lk_hybrid_eta_variants(eta):
    logits, targets = _make_extreme_inputs(torch.float32)
    a_ref = logits.clone().requires_grad_(True)
    b_ref = targets.clone().requires_grad_(True)
    a_opt = logits.clone().requires_grad_(True)
    b_opt = targets.clone().requires_grad_(True)

    out_ref = _ref_lk_hybrid_logspace(a_ref, b_ref, eta=eta)
    out_opt = eager.lk_hybrid_loss(a_opt, b_opt, eta=eta)
    out_ref.sum().backward()
    out_opt.sum().backward()

    torch.testing.assert_close(out_opt, out_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(a_opt.grad, a_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(b_opt.grad, b_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(("name", "opt_fn", "ref_fn"), _REF_LOSSES)
def test_eager_loss_no_grad_non_contiguous_and_empty(name, opt_fn, ref_fn):
    logits, targets = _make_extreme_inputs(torch.float32)
    # Non-contiguous transposed views
    nc_logits = logits.transpose(1, 2).contiguous().transpose(1, 2)
    nc_targets = targets.transpose(1, 2).contiguous().transpose(1, 2)
    assert not nc_logits.is_contiguous()
    with torch.no_grad():
        torch.testing.assert_close(
            opt_fn(nc_logits, nc_targets),
            ref_fn(nc_logits, nc_targets),
            atol=1e-4,
            rtol=1e-4,
        )

    # Empty sequence and empty vocab tensors
    for shape in [(1, 0, 32), (1, 4, 0)]:
        e_logits = torch.empty(shape, dtype=torch.float32, requires_grad=True)
        e_targets = torch.empty(shape, dtype=torch.float32, requires_grad=True)
        out_opt = opt_fn(e_logits, e_targets)
        out_ref = ref_fn(e_logits, e_targets)
        assert out_opt.shape == out_ref.shape
        assert out_opt.dtype == torch.float32
        out_opt.sum().backward()
        assert e_logits.grad is not None
        assert e_targets.grad is not None


@pytest.mark.parametrize(("name", "opt_fn"), _LOSSES)
def test_eager_loss_compiles_fullgraph(name, opt_fn):
    torch.manual_seed(2)
    logits = torch.randn(1, 8, 64, requires_grad=True)
    targets = torch.randn(1, 8, 64, requires_grad=True)

    compiled = torch.compile(lambda a, b: opt_fn(a, b).sum(), fullgraph=True)
    loss = compiled(logits, targets)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert targets.grad is not None
    assert torch.isfinite(targets.grad).all()

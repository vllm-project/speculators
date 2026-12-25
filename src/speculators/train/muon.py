"""``torch.optim.Muon`` whose Newton-Schulz Gram products skip the mirrored half.

``A = X @ X.T`` and ``B = b * A + c * A @ A`` are symmetric, so only the upper
block-triangle is computed and mirrored. Rectangular matrices iterate on the
short-side Gram matrix instead (Gram Newton-Schulz, Zhang et al. 2026), whose
products are symmetric too. Matrices too small or unaligned for the split,
DTensors, and CUDA builds without Triton take ``torch.optim._muon``'s
reference path.
"""

# ruff: noqa: N803

from typing import Any

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.optim._muon import (
    DEFAULT_A,
    DEFAULT_B,
    DEFAULT_C,
    _adjust_lr,
    _to_scalar,
    _zeropower_via_newtonschulz,
)

__all__ = ["Muon", "zeropower_via_newtonschulz"]

# Triton is optional (``losses/utils.py`` guards the fused losses the same way),
# but ``optimizers.py`` imports ``Muon`` at module scope for every optimizer
# choice -- importing Triton here would make an AdamW-only run fail at import on
# a build without it. CUDA without Triton takes the reference path; see
# ``_mirror_lower_blocks``.
try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover -- only on a build without Triton
    HAS_TRITON = False

# Row blocks per Gram product. Four is the measured optimum on H100 for a
# [4096, 12288] update; eight loses to the narrower trailing GEMMs.
SYMMETRIC_BLOCKS = 4
# First row count where the split beats a dense GEMM at both square and 3:1
# aspect ratios (H100). A Qwen3-1.7B draft is built from 2048-row matrices.
_MIN_SYMMETRIC_ROWS = 4096
_MIRROR_TILE = 64
# Row blocks for the square [n, n] products of Gram Newton-Schulz; two beat four
# at 4096 (H100).
_SQUARE_SYMMETRIC_BLOCKS = 2
# Long-to-short side ratio from which Gram Newton-Schulz beats iterating on X.
# On H100, 3:1 [4096, 12288] takes 4.95 ms against 6.54 ms; square matrices are
# slower in the Gram form (3.9 ms against 3.3 ms).
_GRAM_MIN_ASPECT = 2
# Gram Newton-Schulz folds the accumulated transform back into X once, before
# this step, so rounding errors in the Gram iterates do not compound.
_GRAM_RESTART_STEP = 2
_GRAM_MAX_NS_STEPS = 5
# float16's range is only established for torch's default coefficients, under
# which |Q| stays near 40; other coefficients keep the bf16 path.
_GRAM_COEFFICIENTS = (DEFAULT_A, DEFAULT_B, DEFAULT_C)

# Input validation mirroring ``torch.optim._muon._zeropower_via_newtonschulz``.
_MATRIX_NDIM = 2
_MAX_NS_STEPS = 100
_NS_COEFFICIENT_COUNT = 3


if HAS_TRITON:

    @triton.jit
    def _mirror_lower_blocks_kernel(A, stride, block_rows, TILE: tl.constexpr):
        """Mirror the upper off-diagonal blocks into the lower half."""
        ti = tl.program_id(0)
        tj = tl.program_id(1)
        # Diagonal blocks were computed whole; leave them.
        if (ti * TILE) // block_rows <= (tj * TILE) // block_rows:
            return
        rows = ti * TILE + tl.arange(0, TILE)
        cols = tj * TILE + tl.arange(0, TILE)
        upper = tl.load(A + cols[None, :] * stride + rows[:, None])
        tl.store(A + rows[:, None] * stride + cols[None, :], upper)


def _mirror_lower_blocks(out: Tensor, block_rows: int) -> None:
    """Copy the upper off-diagonal blocks into the lower half, in place.

    The kernel does this in one launch at 1.8 TB/s on H100 at 4096 rows and
    2.4-2.6 from 8192 on, against a flat ~0.5 TB/s for the block-copy loop
    below -- 3x at 2048 rows rising to 5x from 8192 on. The loop is the CPU
    path. It is also correct on CUDA, but the crossover in
    :func:`_use_symmetric` was measured against the kernel and does not survive
    the swap (4096 square: 2.94 ms dense, 2.64 ms split, 3.21 ms split with the
    loop), so a Triton-less CUDA build takes the reference path, not this one.
    """
    size = out.size(0)
    if out.is_cuda and HAS_TRITON:
        grid = (size // _MIRROR_TILE, size // _MIRROR_TILE)
        _mirror_lower_blocks_kernel[grid](
            out, out.stride(0), block_rows, TILE=_MIRROR_TILE
        )
        return
    for start in range(block_rows, size, block_rows):
        out[start : start + block_rows, :start].copy_(
            out[:start, start : start + block_rows].T
        )


def _symmetric_gram(
    x: Tensor,
    out: Tensor,
    blocks: int,
    *,
    bias: Tensor | None = None,
    beta: float = 0.0,
    alpha: float = 1.0,
) -> Tensor:
    """``out = beta * bias + alpha * x @ x.T`` for a symmetric ``bias``."""
    block_rows = x.size(0) // blocks
    for i in range(blocks):
        start, end = i * block_rows, (i + 1) * block_rows
        upper = out[start:end, start:]
        if bias is None:
            torch.mm(x[start:end], x[start:].T, out=upper)
        else:
            torch.addmm(
                bias[start:end, start:],
                x[start:end],
                x[start:].T,
                beta=beta,
                alpha=alpha,
                out=upper,
            )
    _mirror_lower_blocks(out, block_rows)
    return out


def _symmetric_product(
    a: Tensor, b: Tensor, out: Tensor, blocks: int, *, bias: Tensor, beta: float
) -> Tensor:
    """``out = beta * bias + a @ b`` where ``a @ b`` and ``bias`` are symmetric.

    Holds for the commuting polynomials in the Gram matrix that Gram
    Newton-Schulz multiplies.
    """
    block_rows = a.size(0) // blocks
    for i in range(blocks):
        start, end = i * block_rows, (i + 1) * block_rows
        torch.addmm(
            bias[start:end, start:],
            a[start:end],
            b[:, start:],
            beta=beta,
            out=out[start:end, start:],
        )
    _mirror_lower_blocks(out, block_rows)
    return out


def _gram_newtonschulz(
    x: Tensor, ns_coefficients: tuple[float, float, float], ns_steps: int
) -> Tensor:
    """Newton-Schulz on the Gram matrix of a normalized, wide ``x``.

    Each step ``X <- a X + (b A + c A^2) X`` with ``A = X X^T`` is
    ``X <- (a I + Z) X`` for ``Z = b R + c R^2``, so the steps accumulate
    ``Q`` and advance ``R`` on the ``[n, n]`` side and touch ``X`` only at the
    restart and at the end. See https://github.com/Dao-AILab/gram-newton-schulz.
    """
    a, b, c = ns_coefficients
    rows = x.size(0)
    gram, z, rz, q, scratch = (x.new_empty(rows, rows) for _ in range(5))
    _symmetric_gram(x, gram, SYMMETRIC_BLOCKS)
    q_is_identity = True
    for step in range(ns_steps):
        if step == _GRAM_RESTART_STEP:
            x = q @ x
            _symmetric_gram(x, gram, SYMMETRIC_BLOCKS)
            q_is_identity = True
        _symmetric_gram(gram, z, _SQUARE_SYMMETRIC_BLOCKS, bias=gram, beta=b, alpha=c)
        if q_is_identity:
            q.copy_(z).diagonal().add_(a)
            q_is_identity = False
        else:
            _symmetric_product(q, z, scratch, _SQUARE_SYMMETRIC_BLOCKS, bias=q, beta=a)
            q, scratch = scratch, q
        if step == ns_steps - 1 or step + 1 == _GRAM_RESTART_STEP:
            # R is not read again before it is recomputed.
            continue
        _symmetric_product(gram, z, rz, _SQUARE_SYMMETRIC_BLOCKS, bias=gram, beta=a)
        _symmetric_product(z, rz, scratch, _SQUARE_SYMMETRIC_BLOCKS, bias=rz, beta=a)
        gram, scratch = scratch, gram
    return q @ x


def _use_gram(
    rows: int,
    cols: int,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
) -> bool:
    return (
        cols >= _GRAM_MIN_ASPECT * rows
        and tuple(ns_coefficients) == _GRAM_COEFFICIENTS
        and ns_steps <= _GRAM_MAX_NS_STEPS
        and _use_symmetric(rows)
    )


def _use_symmetric(rows: int) -> bool:
    return rows >= _MIN_SYMMETRIC_ROWS and rows % (SYMMETRIC_BLOCKS * _MIRROR_TILE) == 0


def zeropower_via_newtonschulz(
    grad: Tensor, ns_coefficients: tuple[float, float, float], ns_steps: int, eps: float
) -> Tensor:
    """``torch.optim._muon._zeropower_via_newtonschulz`` with symmetric Gram GEMMs.

    Falls back to the reference implementation for DTensors, for matrices whose
    short side is too small (or not tile-aligned) for the split to pay, and on
    CUDA without Triton, where the mirror the crossover was measured against is
    unavailable.
    """
    if (
        isinstance(grad, DTensor)
        or (grad.is_cuda and not HAS_TRITON)
        or not _use_symmetric(min(grad.shape))
    ):
        return _zeropower_via_newtonschulz(grad, ns_coefficients, ns_steps, eps)
    if ns_steps >= _MAX_NS_STEPS:
        raise ValueError(
            "Number of steps must be less than 100 for computational efficiency"
        )
    if len(grad.shape) != _MATRIX_NDIM:
        raise ValueError("Input tensor gradient must be a 2D matrix")
    if len(ns_coefficients) != _NS_COEFFICIENT_COUNT:
        raise ValueError("Coefficients must be a tuple of exactly 3 values")
    a, b, c = ns_coefficients
    ortho_grad = grad.bfloat16()
    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    ortho_grad.div_(ortho_grad.norm().clamp(min=eps))
    rows, cols = ortho_grad.shape
    if _use_gram(rows, cols, ns_coefficients, ns_steps):
        # Normalized in bf16 above, so float16's range holds R (|entries| <= 1)
        # and Q (|entries| ~ 40), and its mantissa makes it more accurate.
        ortho_grad = _gram_newtonschulz(
            ortho_grad.half(), ns_coefficients, ns_steps
        ).bfloat16()
        if grad.size(0) > grad.size(1):
            ortho_grad = ortho_grad.T
        return ortho_grad
    gram = ortho_grad.new_empty(rows, rows)
    gram_update = torch.empty_like(gram)
    for _ in range(ns_steps):
        _symmetric_gram(ortho_grad, gram, SYMMETRIC_BLOCKS)
        _symmetric_gram(gram, gram_update, SYMMETRIC_BLOCKS, bias=gram, beta=b, alpha=c)
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)

    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    return ortho_grad


def _step_group(
    group: dict[str, Any],
    params: list[Tensor],
    grads: list[Tensor],
    momentum_bufs: list[Tensor],
) -> None:
    """Upstream ``_single_tensor_muon`` over :func:`zeropower_via_newtonschulz`."""
    lr = _to_scalar(group["lr"])
    momentum = group["momentum"]
    for param, grad, buf in zip(params, grads, momentum_bufs, strict=True):
        if grad.ndim != _MATRIX_NDIM:
            raise ValueError("Param gradient must be a 2D matrix")
        buf.lerp_(grad, 1 - momentum)
        update = grad.lerp(buf, momentum) if group["nesterov"] else buf
        update = zeropower_via_newtonschulz(
            update, group["ns_coefficients"], group["ns_steps"], group["eps"]
        )
        param.mul_(1 - lr * group["weight_decay"])
        param.add_(update, alpha=-_adjust_lr(lr, group["adjust_lr_fn"], param.shape))


class Muon(torch.optim.Muon):
    """``torch.optim.Muon`` using :func:`zeropower_via_newtonschulz`.

    State layout and update rule are adapted from PyTorch's ``_muon.py``:
    https://github.com/pytorch/pytorch/blob/v2.15.0/torch/optim/_muon.py
    """

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params: list[Tensor] = []
            grads: list[Tensor] = []
            momentum_bufs: list[Tensor] = []
            if self._init_group(group, params, grads, momentum_bufs):
                raise ValueError("Complex parameters are not supported")
            _step_group(group, params, grads, momentum_bufs)
        return loss

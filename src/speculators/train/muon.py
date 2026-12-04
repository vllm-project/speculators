"""``torch.optim.Muon`` whose Newton-Schulz Gram products skip the mirrored half.

``A = X @ X.T`` and ``B = b * A + c * A @ A`` are symmetric, so only the upper
block-triangle is computed and mirrored, and the momentum blend and the weight
update each run as one Triton kernel rather than several full-tensor passes. Both
stay bitwise equal to ``torch.optim.Muon``. Matrices too small or unaligned for
the split, DTensors, and CUDA builds without Triton take ``torch.optim._muon``'s
reference path.
"""

# ruff: noqa: N803

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.optim._muon import (
    _adjust_lr,
    _to_scalar,
    _zeropower_via_newtonschulz,
)

__all__ = ["Muon", "zeropower_via_newtonschulz"]

# Triton is optional (``losses/utils.py`` guards the fused losses the same way),
# but ``optimizers.py`` imports ``Muon`` at module scope for every optimizer
# choice -- importing Triton here would make an AdamW-only run fail at import on
# a build without it. CUDA without Triton takes the reference path; see
# ``_mirror_lower_blocks``. The fused elementwise path needs Triton too; see
# ``_fusable``.
try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover -- only on a build without Triton
    HAS_TRITON = False

# Elements per program of the fused momentum kernel, and the tile of the fused
# apply kernel (2D so a transposed update still reads in coalesced runs).
_MOMENTUM_BLOCK = 4096
_APPLY_TILE = 64
# Below this many elements a step is launch-bound: Triton's host-side launcher
# costs more than the four ATen kernels it replaces, so fusing loses time.
_MIN_FUSED_NUMEL = 4 * 1024 * 1024

# Rows per Gram-product block. Four 1024-row blocks were the measured optimum on
# H100 for a [4096, 12288] update; larger blocks lose to the narrower trailing
# GEMMs and smaller ones to launch overhead. Hold that block height as the row
# count grows, so a 5120-row draft uses five blocks rather than four wider ones.
_TARGET_SYMMETRIC_ROWS = 1024
# First row count where the split beats a dense GEMM at both square and 3:1
# aspect ratios (H100). A Qwen3-1.7B draft is built from 2048-row matrices.
_MIN_SYMMETRIC_ROWS = 4096
_MIRROR_TILE = 64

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
    if out.is_cuda:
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


def _symmetric_blocks(rows: int) -> int:
    return max(1, rows // _TARGET_SYMMETRIC_ROWS)


def _use_symmetric(rows: int) -> bool:
    return (
        rows >= _MIN_SYMMETRIC_ROWS
        and rows % (_symmetric_blocks(rows) * _MIRROR_TILE) == 0
    )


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
    rows = ortho_grad.size(0)
    blocks = _symmetric_blocks(rows)
    gram = ortho_grad.new_empty(rows, rows)
    gram_update = torch.empty_like(gram)
    for _ in range(ns_steps):
        _symmetric_gram(ortho_grad, gram, blocks)
        _symmetric_gram(gram, gram_update, blocks, bias=gram, beta=b, alpha=c)
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)

    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    return ortho_grad


if HAS_TRITON:

    @triton.jit
    def _nesterov_momentum_kernel(
        GRAD,
        BUF,
        UPDATE,
        numel,
        weight,
        momentum,
        BLOCK: tl.constexpr,
        NESTEROV: tl.constexpr,
    ):
        """``buf.lerp_(grad, weight)``; ``update = grad.lerp(buf, momentum)`` in bf16.

        Follows torch's lerp kernel so the result is bitwise equal:
        ``weight < 0.5`` from the start, ``momentum >= 0.5`` back from the end
        with ``1 - momentum`` in fp32.
        """
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        grad = tl.load(GRAD + offs, mask=mask)
        buf = tl.load(BUF + offs, mask=mask)
        buf = buf + weight * (grad - buf)
        tl.store(BUF + offs, buf, mask=mask)
        update = buf - (buf - grad) * (1.0 - momentum) if NESTEROV else buf
        tl.store(UPDATE + offs, update.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _apply_update_kernel(
        PARAM,
        UPDATE,
        rows,
        cols,
        update_row_stride,
        update_col_stride,
        decay,
        step_size,
        TILE: tl.constexpr,
    ):
        """``param.mul_(decay).add_(update, alpha=step_size)`` for a strided update."""
        r = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
        c = tl.program_id(1).to(tl.int64) * TILE + tl.arange(0, TILE)
        mask = (r[:, None] < rows) & (c[None, :] < cols)
        param_ptrs = PARAM + r[:, None] * cols + c[None, :]
        param = tl.load(param_ptrs, mask=mask)
        update = tl.load(
            UPDATE + r[:, None] * update_row_stride + c[None, :] * update_col_stride,
            mask=mask,
        )
        # Round the decay before the FMA, as torch's mul_ then add_ do.
        decayed = param * decay
        tl.store(
            param_ptrs, tl.fma(update.to(tl.float32), step_size, decayed), mask=mask
        )


def _fusable(param: Tensor, grad: Tensor, buf: Tensor) -> bool:
    return (
        HAS_TRITON
        and param.is_cuda
        and param.numel() >= _MIN_FUSED_NUMEL
        and not isinstance(param, DTensor)
        and param.dtype == grad.dtype == buf.dtype == torch.float32
        and param.is_contiguous()
        and grad.is_contiguous()
        and buf.is_contiguous()
    )


def _momentum_update(
    grad: Tensor, buf: Tensor, momentum: float, nesterov: bool
) -> Tensor:
    """Momentum step returning the bf16 Newton-Schulz input in one pass."""
    update = torch.empty_like(grad, dtype=torch.bfloat16)
    numel = grad.numel()
    grid = (triton.cdiv(numel, _MOMENTUM_BLOCK),)
    _nesterov_momentum_kernel[grid](
        grad,
        buf,
        update,
        numel,
        1 - momentum,
        momentum,
        BLOCK=_MOMENTUM_BLOCK,
        NESTEROV=nesterov,
    )
    return update


def _apply_update(
    param: Tensor, update: Tensor, decay: float, step_size: float
) -> None:
    rows, cols = param.shape
    grid = (triton.cdiv(rows, _APPLY_TILE), triton.cdiv(cols, _APPLY_TILE))
    _apply_update_kernel[grid](
        param,
        update,
        rows,
        cols,
        update.stride(0),
        update.stride(1),
        decay,
        step_size,
        TILE=_APPLY_TILE,
    )


def _muon_update(
    params: list[Tensor],
    grads: list[Tensor],
    muon_momentum_bufs: list[Tensor],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
    has_complex: bool,
) -> None:
    """Upstream's ``_single_tensor_muon`` over :func:`zeropower_via_newtonschulz`.

    The elementwise halves are fused where the tensors allow it.
    """
    lr = _to_scalar(lr)
    if has_complex:
        raise ValueError("Complex parameters are not supported")

    for i, param in enumerate(params):
        grad = grads[i]
        if grad.ndim != _MATRIX_NDIM:
            raise ValueError("Param gradient must be a 2D matrix")

        buf = muon_momentum_bufs[i]
        fused = _fusable(param, grad, buf)
        if fused:
            update = _momentum_update(grad, buf, momentum, nesterov)
        else:
            buf.lerp_(grad, 1 - momentum)
            update = grad.lerp(buf, momentum) if nesterov else buf

        update = zeropower_via_newtonschulz(update, ns_coefficients, ns_steps, eps)

        adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)

        if fused:
            _apply_update(param, update, 1 - lr * weight_decay, -adjusted_lr)
        else:
            param.mul_(1 - lr * weight_decay)
            param.add_(update, alpha=-adjusted_lr)


class Muon(torch.optim.Muon):
    """``torch.optim.Muon`` using :func:`zeropower_via_newtonschulz`.

    State layout and update rule are upstream's; on CUDA the momentum blend and
    the weight update each run as one Triton kernel.

    """

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params: list[Tensor] = []
            grads: list[Tensor] = []
            momentum_bufs: list[Tensor] = []
            has_complex = self._init_group(group, params, grads, momentum_bufs)

            _muon_update(
                params,
                grads,
                momentum_bufs,
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                momentum=group["momentum"],
                nesterov=group["nesterov"],
                ns_coefficients=group["ns_coefficients"],
                ns_steps=group["ns_steps"],
                eps=group["eps"],
                adjust_lr_fn=group["adjust_lr_fn"],
                has_complex=has_complex,
            )
        return loss

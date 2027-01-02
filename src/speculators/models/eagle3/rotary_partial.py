"""Patch HF rotary helper to match vLLM partial-neox behavior.

HF ``apply_rotary_pos_emb`` rotates by splitting at ``head_dim/2``.
vLLM partial MRoPE rotates only the first ``rotary_dim`` channels and
keeps the tail unchanged. This file aligns HF training with that runtime
behavior, while keeping full-rotation paths unchanged.
"""

from __future__ import annotations

from typing import Any

import torch

__all__ = [
    "install_partial_neox_rotary",
    "partial_neox_apply_rotary_pos_emb",
]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """HF/neox "rotate_half" — splits the last dim in half and swaps."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_neox_rotary_pair_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rotary_dim = cos.shape[-1]
    half = rotary_dim // 2
    cos1 = cos[..., :half]
    cos2 = cos[..., half:rotary_dim]
    sin1 = sin[..., :half]
    sin2 = sin[..., half:rotary_dim]

    q1 = q[..., :half]
    q2 = q[..., half:rotary_dim]
    qo1 = (q1 * cos1) + ((-q2) * sin1)
    qo2 = (q2 * cos2) + (q1 * sin2)

    k1 = k[..., :half]
    k2 = k[..., half:rotary_dim]
    ko1 = (k1 * cos1) + ((-k2) * sin1)
    ko2 = (k2 * cos2) + (k1 * sin2)

    if rotary_dim == q.shape[-1]:
        return torch.cat((qo1, qo2), dim=-1), torch.cat((ko1, ko2), dim=-1)
    return (
        torch.cat((qo1, qo2, q[..., rotary_dim:]), dim=-1),
        torch.cat((ko1, ko2, k[..., rotary_dim:]), dim=-1),
    )


@torch.compile(dynamic=True)
def _apply_neox_rotary_pair_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rotary_dim = cos.shape[-1]
    half = rotary_dim // 2
    cos1 = cos[..., :half]
    cos2 = cos[..., half:rotary_dim]
    sin1 = sin[..., :half]
    sin2 = sin[..., half:rotary_dim]

    q1 = q[..., :half]
    q2 = q[..., half:rotary_dim]
    qo1 = (q1 * cos1) + ((-q2) * sin1)
    qo2 = (q2 * cos2) + (q1 * sin2)

    k1 = k[..., :half]
    k2 = k[..., half:rotary_dim]
    ko1 = (k1 * cos1) + ((-k2) * sin1)
    ko2 = (k2 * cos2) + (k1 * sin2)

    return (
        torch.cat((qo1, qo2, q[..., rotary_dim:]), dim=-1),
        torch.cat((ko1, ko2, k[..., rotary_dim:]), dim=-1),
    )


class _PartialNeoxRotaryFn(torch.autograd.Function):
    """Single-kernel forward/backward wrapper for fused partial/full Neox RoPE.

    Detaching inputs inside ``forward`` and ``backward`` keeps ``requires_grad``
    constant across both directions so forward and backward reuse the same
    compiled kernel instead of compiling duplicate graphs.
    """

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(cos, sin)
        with torch.no_grad():
            return _apply_neox_rotary_pair_fused(
                q.detach(), k.detach(), cos.detach(), sin.detach()
            )

    @staticmethod
    def backward(
        ctx: Any,
        grad_q: torch.Tensor | None,
        grad_k: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        if grad_q is None and grad_k is None:
            return None, None, None, None
        cos, sin = ctx.saved_tensors
        half = sin.shape[-1] // 2
        # Inverse rotation uses sin_bwd = (-sin2, -sin1) so that
        # dx1 = g1*cos1 + g2*sin2 and dx2 = g2*cos2 - g1*sin1.
        sin_bwd = torch.cat((-sin[..., half:], -sin[..., :half]), dim=-1)
        with torch.no_grad():
            cos_d = cos.detach()
            sin_d = sin_bwd.detach()
            if grad_q is not None and grad_k is not None:
                dq, dk = _apply_neox_rotary_pair_fused(
                    grad_q.detach(), grad_k.detach(), cos_d, sin_d
                )
                return dq, dk, None, None
            if grad_q is not None:
                gq_d = grad_q.detach()
                dq, _ = _apply_neox_rotary_pair_fused(gq_d, gq_d, cos_d, sin_d)
                return dq, None, None, None
            if grad_k is not None:
                gk_d = grad_k.detach()
                _, dk = _apply_neox_rotary_pair_fused(gk_d, gk_d, cos_d, sin_d)
                return None, dk, None, None
            return None, None, None, None


def partial_neox_apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HF-compatible rotary helper with partial-neox fallback.

    - If ``cos`` covers full head dim, behavior matches HF.
    - If ``cos`` is shorter, rotate only the first ``rotary_dim`` channels
      and keep the remaining channels unchanged.
    """
    rotary_dim = cos.shape[-1]
    if rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be even, got {rotary_dim}")
    if cos.shape != sin.shape:
        raise ValueError(
            f"cos and sin must have the same shape, got {tuple(cos.shape)} and "
            f"{tuple(sin.shape)}"
        )
    head_dim = q.shape[-1]
    if k.shape[-1] != head_dim:
        raise ValueError(
            f"q and k must have the same head_dim, got {head_dim} and {k.shape[-1]}"
        )
    if rotary_dim > head_dim:
        raise ValueError(
            f"cos last dim ({rotary_dim}) exceeds q last dim "
            f"({head_dim}); rotary tables larger than head_dim are "
            "unsupported by this partial-neox replacement."
        )
    if rotary_dim == 0:
        return q.clone(), k.clone()

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    if (
        torch.compiler.is_compiling()
        or cos.requires_grad
        or sin.requires_grad
        or q.numel() == 0
        or k.numel() == 0
    ):
        return _apply_neox_rotary_pair_eager(q, k, cos, sin)

    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
        return _PartialNeoxRotaryFn.apply(q, k, cos, sin)

    with torch.no_grad():
        return _apply_neox_rotary_pair_fused(
            q.detach(), k.detach(), cos.detach(), sin.detach()
        )


_PATCH_STATE = {"installed": False}
_ORIGINAL_APPLY_ATTR = "_speculators_original_apply_rotary_pos_emb"


def install_partial_neox_rotary() -> None:
    """Patch ``apply_rotary_pos_emb`` in HF ``llama`` and ``qwen3`` modules.

    Idempotent. Full-rotation paths keep original behavior.
    """
    if _PATCH_STATE["installed"]:
        return

    # Local imports — keep transformers a soft dep at module import time.
    from transformers.models.llama import modeling_llama  # noqa: PLC0415
    from transformers.models.qwen3 import modeling_qwen3  # noqa: PLC0415

    for module in (modeling_llama, modeling_qwen3):
        original = module.apply_rotary_pos_emb  # type: ignore[attr-defined]
        # Cache original for tests / debugging — and to allow uninstall.
        if not hasattr(module, _ORIGINAL_APPLY_ATTR):
            setattr(module, _ORIGINAL_APPLY_ATTR, original)
        module.apply_rotary_pos_emb = partial_neox_apply_rotary_pos_emb  # type: ignore[attr-defined]

    _PATCH_STATE["installed"] = True


def uninstall_partial_neox_rotary() -> None:
    """Restore HF's original ``apply_rotary_pos_emb``. Test/debug helper."""
    if not _PATCH_STATE["installed"]:
        return
    from transformers.models.llama import modeling_llama  # noqa: PLC0415
    from transformers.models.qwen3 import modeling_qwen3  # noqa: PLC0415

    for module in (modeling_llama, modeling_qwen3):
        original = getattr(module, _ORIGINAL_APPLY_ATTR, None)
        if original is not None:
            module.apply_rotary_pos_emb = original  # type: ignore[attr-defined]
    _PATCH_STATE["installed"] = False

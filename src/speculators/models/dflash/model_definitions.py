from typing import Any

import torch
from torch import nn
from transformers import PretrainedConfig
from transformers.cache_utils import Cache
from transformers.models.qwen3.modeling_qwen3 import (
    FlashAttentionKwargs,
    GradientCheckpointingLayer,
    Qwen3Config,
    Qwen3MLP,
    Qwen3RMSNorm,
    eager_attention_forward,
)
from typing_extensions import Unpack

from speculators.models.attention import ALL_ATTENTION_FUNCTIONS


def _run_attention(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Execute projected Q/K/V through the configured attention backend."""
    implementation = module.config._attn_implementation or "eager"  # noqa: SLF001
    if implementation == "eager":
        attention_fn = eager_attention_forward
    else:
        attention_fn = ALL_ATTENTION_FUNCTIONS[implementation]
        kwargs["sliding_window"] = module.sliding_window
    return attention_fn(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=module.attention_dropout if module.training else 0.0,
        scaling=module.scaling,
        **kwargs,
    )


# Local copy of rotate_half to avoid dependency on internal transformers functions
def _rotate_half(x):
    """Rotates half the hidden dims of the input (local implementation)."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_single_eager(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    seq_len = x.size(-2)
    if seq_len == 0 or seq_len == cos.size(-2):
        cos_x = cos
        sin_x = sin
    else:
        cos_x = cos[..., -seq_len:, :]
        sin_x = sin[..., -seq_len:, :]
    half = cos_x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    xo1 = (x1 * cos_x[..., :half]) - (x2 * sin_x[..., :half])
    xo2 = (x2 * cos_x[..., half:]) + (x1 * sin_x[..., half:])
    if 2 * half == x.shape[-1]:
        return torch.cat((xo1, xo2), dim=-1)
    return torch.cat((xo1, xo2, x[..., 2 * half :]), dim=-1)


def _apply_rotary_pair_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    return _apply_rotary_single_eager(q, cos_u, sin_u), _apply_rotary_single_eager(
        k, cos_u, sin_u
    )


@torch.compile(dynamic=True)
def _apply_rotary_pair_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = cos_k.shape[-1] // 2
    cq1 = cos_q.unsqueeze(1)[..., :half]
    cq2 = cos_q.unsqueeze(1)[..., half : 2 * half]
    sq1 = sin_q.unsqueeze(1)[..., :half]
    sq2 = sin_q.unsqueeze(1)[..., half : 2 * half]
    ck1 = cos_k.unsqueeze(1)[..., :half]
    ck2 = cos_k.unsqueeze(1)[..., half : 2 * half]
    sk1 = sin_k.unsqueeze(1)[..., :half]
    sk2 = sin_k.unsqueeze(1)[..., half : 2 * half]

    q1 = q[..., :half]
    q2 = q[..., half : 2 * half]
    qo1 = (q1 * cq1) - (q2 * sq1)
    qo2 = (q2 * cq2) + (q1 * sq2)

    k1 = k[..., :half]
    k2 = k[..., half : 2 * half]
    ko1 = (k1 * ck1) - (k2 * sk1)
    ko2 = (k2 * ck2) + (k1 * sk2)

    return (
        torch.cat((qo1, qo2, q[..., 2 * half :]), dim=-1),
        torch.cat((ko1, ko2, k[..., 2 * half :]), dim=-1),
    )


@torch.compile(dynamic=True)
def _apply_rotary_single_fused(
    x: torch.Tensor,
    cos_x: torch.Tensor,
    sin_x: torch.Tensor,
) -> torch.Tensor:
    half = cos_x.shape[-1] // 2
    c1 = cos_x.unsqueeze(1)[..., :half]
    c2 = cos_x.unsqueeze(1)[..., half : 2 * half]
    s1 = sin_x.unsqueeze(1)[..., :half]
    s2 = sin_x.unsqueeze(1)[..., half : 2 * half]

    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    xo1 = (x1 * c1) - (x2 * s1)
    xo2 = (x2 * c2) + (x1 * s2)
    return torch.cat((xo1, xo2, x[..., 2 * half :]), dim=-1)


def _slice_q_rotary_tables(
    cos: torch.Tensor, sin: torch.Tensor, q_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if q_len == cos.size(-2):
        return cos, sin
    return cos[..., -q_len:, :], sin[..., -q_len:, :]


def _invert_rotary_sin(sin: torch.Tensor) -> torch.Tensor:
    half = sin.shape[-1] // 2
    return torch.cat((-sin[..., half:], -sin[..., :half]), dim=-1)


class _DFlashRotaryFn(torch.autograd.Function):
    """Single-kernel forward/backward wrapper for fused DFlash RoPE.

    Detaching inputs inside ``forward`` and ``backward`` keeps ``requires_grad``
    constant across both directions so forward and backward reuse the compiled
    kernels without duplicate Dynamo graphs.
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
        ctx.q_len = q.size(-2)
        with torch.no_grad():
            cos_d = cos.detach()
            sin_d = sin.detach()
            cos_q, sin_q = _slice_q_rotary_tables(cos_d, sin_d, ctx.q_len)
            return _apply_rotary_pair_fused(
                q.detach(), k.detach(), cos_q, sin_q, cos_d, sin_d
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
        q_len: int = ctx.q_len
        with torch.no_grad():
            cos_d = cos.detach()
            sin_bwd = _invert_rotary_sin(sin.detach())
            cos_q, sin_q_bwd = _slice_q_rotary_tables(cos_d, sin_bwd, q_len)
            if grad_q is not None and grad_k is not None:
                dq, dk = _apply_rotary_pair_fused(
                    grad_q.detach(),
                    grad_k.detach(),
                    cos_q,
                    sin_q_bwd,
                    cos_d,
                    sin_bwd,
                )
                return dq, dk, None, None
            if grad_q is not None:
                return (
                    _apply_rotary_single_fused(grad_q.detach(), cos_q, sin_q_bwd),
                    None,
                    None,
                    None,
                )
            if grad_k is not None:
                return (
                    None,
                    _apply_rotary_single_fused(grad_k.detach(), cos_d, sin_bwd),
                    None,
                    None,
                )
            return None, None, None, None


def apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids=None,  # noqa: ARG001
    unsqueeze_dim=1,
):
    """Apply rotary position embeddings (local implementation)."""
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
            f"({head_dim}); rotary tables larger than head_dim are unsupported."
        )
    if rotary_dim == 0:
        return q.clone(), k.clone()

    if (
        unsqueeze_dim != 1
        or torch.compiler.is_compiling()
        or cos.requires_grad
        or sin.requires_grad
        or q.numel() == 0
        or k.numel() == 0
    ):
        if unsqueeze_dim != 1:
            cos = cos.unsqueeze(unsqueeze_dim)
            sin = sin.unsqueeze(unsqueeze_dim)
            return _apply_rotary_single_eager(q, cos, sin), _apply_rotary_single_eager(
                k, cos, sin
            )
        return _apply_rotary_pair_eager(q, k, cos, sin)

    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
        return _DFlashRotaryFn.apply(q, k, cos, sin)

    with torch.no_grad():
        cos_d = cos.detach()
        sin_d = sin.detach()
        cos_q, sin_q = _slice_q_rotary_tables(cos_d, sin_d, q.size(-2))
        return _apply_rotary_pair_fused(
            q.detach(), k.detach(), cos_q, sin_q, cos_d, sin_d
        )


class Qwen3DFlashAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    # Implements the custom attention which injects the target models
    # hidden states into the kv cache.
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(
            config,
            "head_dim",
            config.hidden_size // config.num_attention_heads,  # type: ignore[operator]
        )
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads  # type: ignore[operator]
        )
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = False
        self.q_proj = nn.Linear(
            config.hidden_size,  # type: ignore[arg-type]
            config.num_attention_heads * self.head_dim,  # type: ignore[operator]
            bias=config.attention_bias,  # type: ignore[arg-type]
        )
        self.k_proj = nn.Linear(
            config.hidden_size,  # type: ignore[arg-type]
            config.num_key_value_heads * self.head_dim,  # type: ignore[operator]
            bias=config.attention_bias,  # type: ignore[arg-type]
        )
        self.v_proj = nn.Linear(
            config.hidden_size,  # type: ignore[arg-type]
            config.num_key_value_heads * self.head_dim,  # type: ignore[operator]
            bias=config.attention_bias,  # type: ignore[arg-type]
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,  # type: ignore[operator]
            config.hidden_size,  # type: ignore[arg-type]
            bias=config.attention_bias,  # type: ignore[arg-type]
        )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # type: ignore[arg-type]
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # type: ignore[arg-type]
        self.sliding_window = (
            config.sliding_window
            if hasattr(config, "layer_types")
            and config.layer_types is not None
            and config.layer_types[layer_idx] == "sliding_attention"  # type: ignore[index]
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Instead of computing the k and v matricies from the hidden states,
        # the target_hidden is injected into the kv cache, (shape is context
        # length + block size)
        bsz, q_len = hidden_states.shape[:-1]
        ctx_len = target_hidden.shape[1]
        q = self.q_proj(hidden_states)
        q = q.view(bsz, q_len, -1, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        # This is the main difference from the usual attention mechanism.
        k_ctx = self.k_proj(target_hidden)
        k_noise = self.k_proj(hidden_states)
        v_ctx = self.v_proj(target_hidden)
        v_noise = self.v_proj(hidden_states)
        k = torch.cat([k_ctx, k_noise], dim=1).view(
            bsz, ctx_len + q_len, -1, self.head_dim
        )
        # note the length becomes context length + block size
        v = torch.cat([v_ctx, v_noise], dim=1).view(
            bsz, ctx_len + q_len, -1, self.head_dim
        )
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)
        attn_output, attn_weights = _run_attention(
            self, q, k, v, attention_mask, **kwargs
        )
        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class DFlashDecoderLayer(GradientCheckpointingLayer):
    """Shared dense block; concrete decoders supply dual-source attention."""

    attention_class: type[nn.Module]

    def __init__(self, config: PretrainedConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = self.attention_class(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # type: ignore[arg-type]
        self.post_attention_layernorm = Qwen3RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,  # type: ignore[arg-type]
        )

    def forward(
        self,
        target_hidden: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: Cache | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        # necessary, but kept here for BC
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.Tensor:
        # The main difference between this method and the qwen 3 layer it is
        # built from is that it
        # passes the extra hidden states to the self attention from the verifier model.
        # Note that target_hidden is not modified here.
        assert hidden_states is not None  # noqa: S101
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            target_hidden=target_hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )[0]
        hidden_states = residual + hidden_states  # type: ignore[operator]
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states  # type: ignore[operator]


class Qwen3DFlashDecoderLayer(DFlashDecoderLayer):
    """DFlash dense block with grouped-query attention."""

    attention_class = Qwen3DFlashAttention

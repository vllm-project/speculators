"""Building blocks of the DNeo parallel drafter (arXiv:2611.21925)."""

from typing import TYPE_CHECKING

import torch
from torch import nn
from transformers.cache_utils import Cache
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    FlashAttentionKwargs,
    Qwen3Config,
    eager_attention_forward,
)
from typing_extensions import Unpack

from speculators.models.dflash.model_definitions import (
    Qwen3DFlashAttention,
    _rotate_half,
)
from speculators.models.dflash2.model_definitions import Qwen3DFlash2DecoderLayer

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "DNeoCausalHead",
    "FeatureEncoder",
    "Qwen3DNeoAttention",
    "Qwen3DNeoDecoderLayer",
    "create_prefix_only_mask_mod",
    "dneo_target_layer_ids",
]


def dneo_target_layer_ids(num_layers: int, num_features: int) -> list[int]:
    """The DNeo layer-selection protocol, as the reference release applies it:
    the first target layer's input (the embeddings), then ``num_features - 1``
    layer inputs spaced evenly from the middle of the target to its last layer,
    where the hidden states most useful for drafting are.

    Ids follow speculators' convention for ``aux_hidden_state_layer_ids``: id ``i``
    is the hidden state after ``i`` decoder layers, i.e. the input of layer ``i``
    counted from 0. For Qwen3-4B (36 layers) and 7 features this gives the
    release's ``[0, 17, 21, 24, 28, 31, 35]``.
    """
    if num_features < 2:  # noqa: PLR2004
        raise ValueError(f"num_features must be >= 2, got {num_features}")
    start, end = num_layers // 2 - 1, num_layers - 1
    if start < 1 or end - start + 1 < num_features - 1:
        raise ValueError(
            f"a {num_layers}-layer target has too few layers in its second half "
            f"for {num_features} features"
        )
    if num_features == 2:  # noqa: PLR2004
        return [0, end]  # linspace's one point would be `start`
    later = torch.linspace(start, end, num_features - 1).round().long().tolist()
    return [0, *later]


class FeatureEncoder(nn.Module):
    """Mixture-of-Features Attention: fuse the selected target layers' normalized
    attention inputs into one context feature with one softmax weight per layer
    (``layer_logits``), without mixing hidden coordinates.

    Each layer's hidden state is first normalized with that layer's own frozen
    attention-input RMSNorm gain (``input_norm_weight``, loaded from the verifier
    as the effective gain, so ``1 + w`` for Gemma-style norms), so the encoder
    fuses the inputs the target's attention layers consume and needs no norm
    after it.
    """

    input_norm_weight: torch.Tensor

    def __init__(self, num_layers: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.num_layers, self.hidden_size, self.eps = num_layers, hidden_size, eps
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        self.register_buffer("input_norm_weight", torch.ones(num_layers, hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.view(
            *hidden_states.shape[:-1], self.num_layers, self.hidden_size
        )
        xf = x.float()
        # each layer's RMSNorm, rounded to the input dtype as the target does
        normed = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(
            x.dtype
        ) * self.input_norm_weight.to(x.dtype)
        weights = self.layer_logits.softmax(-1).to(x.dtype)
        return (normed * weights[:, None]).sum(-2)


def create_prefix_only_mask_mod(
    document_ids: torch.Tensor,
    total_seq_len: int,
    anchor_positions: torch.Tensor,
    block_size: int,
    sliding_window: int | None = None,
    memory_blocks: torch.Tensor | None = None,
):
    """Flex-attention mask mod for prefix-only attention.

    Query block ``j`` (``block_size`` draft positions for ``anchor_positions[j]``)
    attends to the context positions of its document before the anchor, within
    ``sliding_window`` if given, and to its own block's first slot (the anchor
    token), as the reference release does; never to the other draft positions.

    With rejection memory, ``memory_blocks[m]`` is the block that memory row ``m``
    belongs to (-1: none): block ``j`` also attends to its own memory rows, the
    verifier's features at the previous round's rejected positions.

    KV holds ``[context | memory | one anchor slot per block]``, so
    ``kv_len == total_seq_len + num_memory + num_anchors``. Every row sees at
    least its anchor slot, so none is empty.

    Returns:
        mask_mod, q_len, kv_len
    """
    anchor_positions = anchor_positions.to(
        device=document_ids.device, dtype=torch.long
    ).contiguous()
    if anchor_positions.ndim != 1:
        raise ValueError(
            f"anchor_positions must be 1D, got shape {tuple(anchor_positions.shape)}"
        )
    num_anchors = anchor_positions.numel()
    q_len = num_anchors * block_size
    query_anchor_positions = torch.repeat_interleave(anchor_positions, block_size)
    if memory_blocks is None:
        memory_blocks = torch.empty(0, dtype=torch.long, device=document_ids.device)
    memory_blocks = memory_blocks.to(device=document_ids.device, dtype=torch.long)
    num_memory = memory_blocks.numel()
    memory_start = total_seq_len
    anchors_start = total_seq_len + num_memory
    # a padded lookup: index 0 when there is no memory
    memory_lookup = torch.cat([memory_blocks, memory_blocks.new_full((1,), -1)])

    def prefix_mod(_b, _h, q_idx, kv_idx):
        q_anchor = query_anchor_positions[q_idx]
        q_block = q_idx // block_size
        is_context = kv_idx < memory_start
        context_idx = torch.where(is_context, kv_idx, 0)
        q_doc = document_ids[q_anchor]
        same_doc = (q_doc == document_ids[context_idx]) & (q_doc != -1)
        visible = is_context & same_doc & (kv_idx < q_anchor)
        if sliding_window is not None:
            query_position = q_anchor + q_idx % block_size
            visible = visible & (kv_idx > query_position - sliding_window)
        is_memory = (kv_idx >= memory_start) & (kv_idx < anchors_start)
        memory_idx = torch.where(is_memory, kv_idx - memory_start, num_memory)
        own_memory = is_memory & (memory_lookup[memory_idx] == q_block)
        own_anchor = (kv_idx >= anchors_start) & (kv_idx - anchors_start == q_block)
        return visible | own_memory | own_anchor

    return prefix_mod, q_len, anchors_start + num_anchors


class Qwen3DNeoAttention(Qwen3DFlashAttention):
    """DFlash attention with prefix-only keys: draft positions query the context
    features and their block's anchor slot, so keys and values are computed only
    for the context and the first slot of each ``block_size`` block."""

    block_size: int

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        cache_position: torch.LongTensor | None = None,  # noqa: ARG002
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if past_key_values is not None:
            raise NotImplementedError("DNeo prefix-only attention keeps no KV cache")
        bsz, q_len = hidden_states.shape[:-1]
        ctx_len = target_hidden.shape[1]
        q = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        # keys and values over [context | each block's anchor slot]
        kv_states = torch.cat(
            [target_hidden, hidden_states[:, :: self.block_size]], dim=1
        )
        kv_len = kv_states.shape[1]
        k = self.k_proj(kv_states).view(bsz, kv_len, -1, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = self.v_proj(kv_states).view(bsz, kv_len, -1, self.head_dim)
        v = v.transpose(1, 2)
        # position_embeddings cover [context | draft block]: the queries take the
        # draft positions, the keys the context and anchor-slot positions.
        cos, sin = (t.unsqueeze(1) for t in position_embeddings)
        q_cos, q_sin = cos[..., -q_len:, :], sin[..., -q_len:, :]
        k_cos = torch.cat(
            [cos[..., :ctx_len, :], q_cos[..., :: self.block_size, :]], -2
        )
        k_sin = torch.cat(
            [sin[..., :ctx_len, :], q_sin[..., :: self.block_size, :]], -2
        )
        q = q * q_cos + _rotate_half(q) * q_sin
        k = k * k_cos + _rotate_half(k) * k_sin
        attn_fn: Callable = eager_attention_forward
        if (
            self.config._attn_implementation is not None  # noqa: SLF001
            and self.config._attn_implementation != "eager"  # noqa: SLF001
        ):
            attn_fn = ALL_ATTENTION_FUNCTIONS[
                self.config._attn_implementation  # noqa: SLF001
            ]
        attn_output, attn_weights = attn_fn(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        attn_output = self.o_proj(attn_output.reshape(bsz, q_len, -1))
        return attn_output, attn_weights


class Qwen3DNeoDecoderLayer(Qwen3DFlash2DecoderLayer):
    """DFlash-2 decoder layer (2-tap convolutions around attention and MLP),
    optionally with prefix-only attention."""

    def __init__(
        self,
        config: Qwen3Config,
        layer_idx: int,
        *,
        block_size: int,
        conv_kernel_size: int,
        conv_group_size: int,
        prefix_only_attention: bool,
    ) -> None:
        super().__init__(
            config=config,
            layer_idx=layer_idx,
            block_size=block_size,
            conv_kernel_size=conv_kernel_size,
            conv_group_size=conv_group_size,
        )
        if prefix_only_attention:
            self.self_attn = Qwen3DNeoAttention(config=config, layer_idx=layer_idx)
            self.self_attn.block_size = block_size


class DNeoCausalHead(nn.Module):
    """The fused DNeo causal head, as the reference release folds it: a
    previous-token-conditioned correction for each draft position.

    Two terms are combined with position-dependent scales ``a`` (DSpark) and ``b``
    (DFlash-2) in a shared rank-``rank`` latent space:

    - DSpark's term, an embedding of the previous token (``markov_w1``);
    - DFlash-2's context-aware term, the previous token's code times
      a projection of the position's hidden state, mapped into the latent space
      (``latent_projection``). Projected through the shared output factor it
      scores the whole vocabulary rather than a top-k.

    The corrected logits are ``(a + b) * base + markov_w2(latent)``. ``a`` starts
    at 1 and ``b`` at 0, so training starts from a pure DSpark head.
    """

    def __init__(
        self,
        *,
        verifier_vocab_size: int,
        draft_vocab_size: int,
        hidden_size: int,
        rank: int,
        block_size: int,
        initializer_range: float = 0.02,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        # DSpark's names for its vocabulary factors: the optimizers route them to
        # AdamW, as embeddings and an output head.
        self.markov_w1 = nn.Embedding(verifier_vocab_size, rank)
        self.predecessor_codebook = nn.Embedding(verifier_vocab_size, rank)
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)
        self.latent_projection = nn.Linear(rank, rank, bias=False)
        self.markov_w2 = nn.Linear(rank, draft_vocab_size, bias=False)
        self.markov_scale = nn.Parameter(torch.ones(block_size))
        self.context_scale = nn.Parameter(torch.zeros(block_size))
        nn.init.normal_(self.markov_w1.weight, std=0.01)
        nn.init.normal_(self.predecessor_codebook.weight, std=initializer_range)
        nn.init.normal_(self.hidden_projection.weight, std=initializer_range)
        nn.init.normal_(self.latent_projection.weight, std=initializer_range)

    def _scales(self, block: int, dtype: torch.dtype):
        a = self.markov_scale[:block].to(dtype)[:, None]
        b = self.context_scale[:block].to(dtype)[:, None]
        return a, b

    def latent(
        self, prev_token_ids: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """``[N, block, rank]`` fused latent code for previous tokens
        ``[N, block]`` and hidden states ``[N, block, hidden]``."""
        prev = self.markov_w1(prev_token_ids.long())
        projected = self.hidden_projection(hidden_states).to(prev.dtype)
        interaction = self.predecessor_codebook(prev_token_ids.long()) * projected
        context = self.latent_projection(
            interaction.to(self.latent_projection.weight.dtype)
        )
        a, b = self._scales(prev_token_ids.shape[-1], prev.dtype)
        return a * prev + b * context.to(prev.dtype)

    def step_latent(
        self,
        prev_token_ids: torch.Tensor,  # [N]
        hidden_states: torch.Tensor,  # [N, hidden]
        slot: int,
    ) -> torch.Tensor:
        """One slot's latent code ``[N, rank]``: ``latent`` at a single slot, for
        drafting left to right."""
        prev = self.markov_w1(prev_token_ids.long())
        projected = self.hidden_projection(hidden_states).to(prev.dtype)
        interaction = self.predecessor_codebook(prev_token_ids.long()) * projected
        context = self.latent_projection(
            interaction.to(self.latent_projection.weight.dtype)
        ).to(prev.dtype)
        a = self.markov_scale[slot].to(prev.dtype)
        b = self.context_scale[slot].to(prev.dtype)
        return a * prev + b * context

    def base_scale(self, slot: int) -> torch.Tensor:
        """``a + b`` at a slot: the base logits' weight."""
        return self.markov_scale[slot] + self.context_scale[slot]

    def forward(
        self,
        prev_token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        base_logits: torch.Tensor,
    ) -> torch.Tensor:
        """``[N, block, draft_vocab]`` corrected logits for the backbone's
        ``base_logits`` of the same shape."""
        latent = self.latent(prev_token_ids, hidden_states)
        correction = self.markov_w2(latent.to(self.markov_w2.weight.dtype))
        a, b = self._scales(prev_token_ids.shape[-1], base_logits.dtype)
        return (a + b) * base_logits + correction.to(base_logits.dtype)

"""Qwen4 MoE MTP layer with native QSA sparse attention and indexer training."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from transformers.masking_utils import build_selection_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRMSNorm,
    apply_rotary_pos_emb,
    eager_attention_forward,
    prepare_compression_groups,
    repeat_kv,
    select_compression_indices,
)

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["Qwen4MTPLayer", "build_qsa_compression_mask"]

# Query rows per chunk when computing the detached main-attention target
# distribution for QSA indexer KL distillation (bounds peak memory to
# O(chunk * seq_len) for long contexts).
_INDEXER_KL_CHUNK = 128


def build_qsa_compression_mask(doc: torch.Tensor, group_size: int) -> torch.Tensor:
    """Build a 1-D QSA compression mask for a packed batch with ``-1`` padding.

    Matches transformers' ``_create_varlen_compression_mask`` convention: each
    contiguous valid document starts at a new multiple of ``group_size`` with
    at least one unused slot between documents so ``select_compression_indices``
    resets document boundaries on count jumps > 1, while padding tokens
    (``doc == -1``) repeat the previous count (increment 0) and are masked out.
    """
    device = doc.device
    seq_len = doc.shape[0]
    valid = doc != -1
    if seq_len == 0 or not valid.any():
        return torch.zeros(seq_len + 1, dtype=torch.long, device=device)

    prev_doc = torch.cat([doc.new_full((1,), -2), doc[:-1]])
    is_run_start = valid & (doc != prev_doc)

    positions = torch.arange(seq_len, device=device)
    run_starts = torch.cummax(torch.where(is_run_start, positions, 0), dim=0).values
    run_pos = positions - run_starts

    is_run_end = valid & torch.cat(
        [doc[1:] != doc[:-1], torch.ones(1, dtype=torch.bool, device=device)]
    )
    run_lens = run_pos + 1
    run_slot_span = torch.where(
        is_run_end,
        (run_lens // group_size + 1) * group_size,
        torch.zeros_like(run_lens),
    )
    cum_span = run_slot_span.cumsum(dim=0)
    prev_cum_span = torch.cat([cum_span.new_zeros(1), cum_span[:-1]])
    base_offset = prev_cum_span[run_starts]
    raw_counts = base_offset + run_pos + 1

    counts = torch.cummax(torch.where(valid, raw_counts, 0), dim=0).values
    max_count = int(counts[-1].item())
    capacity = max(0, max_count - seq_len)
    return torch.cat(
        [torch.arange(-capacity, 1, dtype=torch.long, device=device), counts],
        dim=0,
    )


def _group_bounds_from_comp_mask(
    comp_mask: torch.Tensor, seq_len: int, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract per-query ``(first_group, complete_groups)`` and per-KV ``kv_group``.

    Padding KV positions have ``kv_group == -1``.
    """
    counts = comp_mask[-(seq_len + 1) :]
    increments = counts.diff()
    query_counts = counts[1:].masked_fill(increments == 0, 0)
    sequence_starts = (
        torch.where(increments > 1, query_counts - 1, 0).cummax(dim=0).values
    )
    first_group = sequence_starts // group_size
    complete_groups = query_counts // group_size
    kv_group = torch.where(
        increments > 0,
        (counts[1:] - 1) // group_size,
        torch.full_like(increments, -1),
    )
    return first_group, complete_groups, kv_group


@torch.compiler.disable
def _compute_indexer_kl_loss(
    q_states: torch.Tensor,
    k0_states: torch.Tensor,
    indexer_scores: torch.Tensor,
    comp_mask: torch.Tensor,
    group_size: int,
    scaling: float,
    valid_query_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute summed KL(p_attn || softmax(indexer_scores)) over complete groups.

    The target distribution ``p_attn`` is computed under ``torch.no_grad()`` in
    query chunks so gradients flow exclusively into the QSA indexer parameters
    (``index_qk_proj``, ``q_layernorm``, ``k_layernorm``) without pushing main
    attention Q/K or exceeding bounded memory on long sequences.
    """
    seq_len = q_states.shape[2]
    num_groups = indexer_scores.shape[-1]
    device = indexer_scores.device
    if num_groups == 0 or seq_len == 0:
        return indexer_scores.float().sum() * 0.0

    first_group, complete_groups, kv_group = _group_bounds_from_comp_mask(
        comp_mask, seq_len, group_size
    )
    has_groups = complete_groups > first_group
    if valid_query_mask is not None:
        has_groups = has_groups & valid_query_mask.to(device=device, dtype=torch.bool)
    if not has_groups.any():
        return indexer_scores.float().sum() * 0.0

    # Detach main attention inputs so distillation only updates the indexer.
    with torch.no_grad():
        q_det = q_states.detach().float()
        num_kv_groups = q_states.shape[1] // k0_states.shape[1]
        k_det = repeat_kv(k0_states.detach(), num_kv_groups).float()
        safe_kv_group = kv_group.clamp_min(0)
        kv_valid = kv_group >= 0

    group_ids = torch.arange(num_groups, device=device)
    total_kl = indexer_scores.float().sum() * 0.0

    for start in range(0, seq_len, _INDEXER_KL_CHUNK):
        end = min(start + _INDEXER_KL_CHUNK, seq_len)
        active = has_groups[start:end]
        if not active.any():
            continue

        fg = first_group[start:end][active]
        cg = complete_groups[start:end][active]
        valid_g = (group_ids.unsqueeze(0) >= fg.unsqueeze(1)) & (
            group_ids.unsqueeze(0) < cg.unsqueeze(1)
        )

        with torch.no_grad():
            valid_kv = (
                kv_valid.unsqueeze(0)
                & (kv_group.unsqueeze(0) >= fg.unsqueeze(1))
                & (kv_group.unsqueeze(0) < cg.unsqueeze(1))
            )
            q_chunk = q_det[:, :, start:end, :][:, :, active, :]
            # [1, H_q, n_active, T]
            logits = torch.matmul(q_chunk, k_det.transpose(-1, -2)) * scaling
            logits = logits.masked_fill(
                ~valid_kv.unsqueeze(0).unsqueeze(0), float("-inf")
            )
            # [n_active, T]
            attn_probs = nn.functional.softmax(logits, dim=-1).sum(dim=1).squeeze(0)
            group_probs = attn_probs.new_zeros(attn_probs.shape[0], num_groups)
            group_probs.scatter_add_(
                -1, safe_kv_group.unsqueeze(0).expand_as(attn_probs), attn_probs
            )
            p_target = group_probs / group_probs.sum(dim=-1, keepdim=True).clamp_min(
                1e-12
            )
            log_p = torch.where(p_target > 0, p_target.clamp_min(1e-12).log(), 0.0)

        scores_chunk = indexer_scores[0, start:end, :][active].float()
        masked_scores = scores_chunk.masked_fill(~valid_g, float("-inf"))
        log_q = nn.functional.log_softmax(masked_scores, dim=-1)
        kl = torch.where(valid_g, p_target * (log_p - log_q), 0.0).sum(dim=-1)
        total_kl = total_kl + kl.sum()

    return total_kl


class Qwen4MTPLayer(Qwen4MoeTextDecoderLayer):
    """Native Qwen4 MoE MTP layer preserving QSA sparse attention and indexer."""

    def __init__(self, config, layer_idx: int = 0) -> None:
        config = copy.deepcopy(config)
        num_mtp = getattr(config, "num_mtp_layers", None)
        if num_mtp is None:
            num_mtp = getattr(config, "mtp_num_hidden_layers", 1)
        if num_mtp != 1 or getattr(config, "mtp_use_dedicated_embeddings", False):
            raise ValueError("Qwen4 MTP requires one layer and shared embeddings")
        config.layer_types = ["indexed_attention"]
        config.ple_layer_ids = []
        if config._attn_implementation in (None, "simple_flex_attention"):  # noqa: SLF001
            config._attn_implementation = "sdpa"  # noqa: SLF001
        super().__init__(config, layer_idx)
        self.config = config
        self.width = config.hidden_size
        self.stream_width = self.width * config.hc_count
        self.hidden_layernorm = Qwen4MoeTextRMSNorm(
            self.stream_width, eps=config.rms_norm_eps
        )
        self.token_layernorm = Qwen4MoeTextRMSNorm(self.width, eps=config.rms_norm_eps)
        self.fc_hidden = nn.Linear(self.width, self.width, bias=False)
        self.fc_embedding = nn.Linear(self.width, self.width, bias=False)
        self.hyper_connection_mixer = Qwen4MoeTextGatedResidual(
            config, use_combine=False
        )

    def _run_qsa_attention(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        *,
        doc: torch.Tensor,
        comp_mask: torch.Tensor,
        prefix_k: tuple[torch.Tensor, ...],
        prefix_v: tuple[torch.Tensor, ...],
        prefix_topk_indices: torch.Tensor | None,
        compute_indexer_loss: bool,
        indexer_query_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = self.self_attn
        indexer = attn.indexer
        input_shape = hidden_states.shape[:-1]
        batch_size, seq_len, _ = hidden_states.shape
        hidden_shape = (*input_shape, -1, attn.head_dim)

        query_states, gate = torch.chunk(
            attn.q_proj(hidden_states).view(*input_shape, -1, attn.head_dim * 2),
            2,
            dim=-1,
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = attn.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        new_k = attn.k_norm(attn.k_proj(hidden_states).view(hidden_shape)).transpose(
            1, 2
        )
        new_v = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, new_k = apply_rotary_pos_emb(query_states, new_k, cos, sin)

        if prefix_k:
            key_states = torch.cat([*prefix_k, new_k], dim=-2)
            value_states = torch.cat([*prefix_v, new_v], dim=-2)
        else:
            key_states, value_states = new_k, new_v

        # Following the Qwen4 technical report (arXiv:2608.30320v1), step 0 runs
        # the QSA indexer and subsequent draft steps reuse its top-k indices
        # (equivalent to vLLM's index_share_for_mtp_iteration=True).
        scores: torch.Tensor | None = None
        if prefix_topk_indices is None:
            idx_hidden_shape = (batch_size, seq_len, -1, indexer.index_head_dim)
            qk = indexer.index_qk_proj(hidden_states)
            iq, ik = torch.split(
                qk,
                [
                    indexer.index_n_heads * indexer.index_head_dim,
                    indexer.index_kv_heads * indexer.index_head_dim,
                ],
                dim=-1,
            )
            iq = indexer.q_layernorm(iq.reshape(*idx_hidden_shape))
            iq = apply_rotary_pos_emb(iq, cos=cos, sin=sin, unsqueeze_dim=2)
            ik = ik.reshape(*idx_hidden_shape).squeeze(2)
            rope_dim = cos.shape[-1]
            states = torch.cat(
                (
                    ik,
                    cos.expand(batch_size, -1, -1),
                    sin.expand(batch_size, -1, -1),
                ),
                dim=-1,
            )
            groups, _tail = prepare_compression_groups(
                states, comp_mask, group_size=indexer.compress_ratio, tail=None
            )
            keys, cos_groups, sin_groups = groups.split(
                [indexer.index_head_dim, rope_dim, rope_dim], dim=-1
            )
            k_comp = indexer.k_layernorm(keys.float().mean(dim=2).to(ik.dtype))
            k_comp = apply_rotary_pos_emb(
                k_comp.unsqueeze(2),
                cos=cos_groups[:, :, 0],
                sin=sin_groups[:, :, 0],
                unsqueeze_dim=2,
            ).squeeze(2)
            scores = torch.matmul(
                iq.float(), k_comp.transpose(-1, -2).float().unsqueeze(1)
            )
            scores = scores.relu().sum(dim=-2) / math.sqrt(indexer.index_head_dim)
            topk_indices = select_compression_indices(
                scores,
                comp_mask,
                indexer.token_budget,
                group_size=indexer.compress_ratio,
            )
        else:
            topk_indices = prefix_topk_indices

        # Build sparse selection mask over step-0 KV [0, seq_len), then append
        # diagonal blocks for each anchor's own draft-step KV (TTT pattern).
        # [1, seq_len, seq_len]
        step0_mask = build_selection_mask(topk_indices, seq_len)
        num_steps_total = len(prefix_k) + 1
        diag = torch.eye(seq_len, dtype=torch.bool, device=hidden_states.device)
        if num_steps_total > 1:
            valid_diag = diag & (doc != -1).unsqueeze(1)
            draft_blocks = valid_diag.unsqueeze(0).expand(batch_size, -1, -1)
            # Always keep the current step's self entry active on padding rows
            # so softmax never produces NaN during forward/backward.
            curr_block = diag.unsqueeze(0).expand(batch_size, -1, -1)
            extra = [draft_blocks] * (num_steps_total - 2) + [curr_block]
            bool_mask = torch.cat([step0_mask, *extra], dim=-1).unsqueeze(1)
        else:
            empty_rows = ~step0_mask.any(dim=-1, keepdim=True)
            step0_mask = step0_mask | (empty_rows & diag.unsqueeze(0))
            bool_mask = step0_mask.unsqueeze(1)

        attn_impl = attn.config._attn_implementation  # noqa: SLF001
        if attn_impl == "sdpa":
            attn_mask: torch.Tensor = bool_mask
        else:
            min_dtype = torch.finfo(query_states.dtype).min
            zero = torch.full(
                (), 0.0, device=query_states.device, dtype=query_states.dtype
            )
            attn_mask = torch.where(bool_mask, zero, min_dtype)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            attn_impl, eager_attention_forward
        )
        attn_output, _ = attention_interface(
            attn,
            query_states,
            key_states,
            value_states,
            attn_mask,
            dropout=0.0 if not attn.training else attn.attention_dropout,
            scaling=attn.scaling,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        attn_output = attn.o_proj(attn_output)

        if compute_indexer_loss and scores is not None:
            k0_states = prefix_k[0] if prefix_k else new_k
            indexer_loss = _compute_indexer_kl_loss(
                query_states,
                k0_states,
                scores,
                comp_mask,
                indexer.compress_ratio,
                attn.scaling,
                valid_query_mask=indexer_query_mask,
            )
        else:
            indexer_loss = hidden_states.new_zeros((), dtype=torch.float32)

        return attn_output, new_k, new_v, topk_indices, indexer_loss

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_embeddings: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        *,
        doc: torch.Tensor,
        comp_mask: torch.Tensor,
        prefix_k: tuple[torch.Tensor, ...] = (),
        prefix_v: tuple[torch.Tensor, ...] = (),
        prefix_topk_indices: torch.Tensor | None = None,
        compute_indexer_loss: bool = False,
        indexer_query_mask: torch.Tensor | None = None,
        **kwargs: Any,  # noqa: ARG002
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if hidden_states.size(-1) != self.stream_width:
            raise ValueError(
                f"Qwen4 MTP requires {self.stream_width} pre-mixer features per token"
            )
        streams = self.hidden_layernorm(hidden_states).unflatten(-1, (-1, self.width))
        token = self.fc_embedding(self.token_layernorm(token_embeddings))
        fused = (self.fc_hidden(streams) + token.unsqueeze(-2)).flatten(-2)

        mixed, hyper_input, injection_weights = self.attn_hyper_connection(fused)
        attn_out, new_k, new_v, topk_indices, indexer_loss = self._run_qsa_attention(
            mixed,
            position_embeddings,
            doc=doc,
            comp_mask=comp_mask,
            prefix_k=prefix_k,
            prefix_v=prefix_v,
            prefix_topk_indices=prefix_topk_indices,
            compute_indexer_loss=compute_indexer_loss,
            indexer_query_mask=indexer_query_mask,
        )
        injection = attn_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        streams = hyper_input + injection.flatten(-2)

        mixed, hyper_input, injection_weights = self.mlp_hyper_connection(streams)
        mlp_out = self.mlp(mixed)
        injection = mlp_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        streams = hyper_input + injection.flatten(-2)

        return (
            self.hyper_connection_mixer(streams),
            streams,
            new_k,
            new_v,
            topk_indices,
            indexer_loss,
        )

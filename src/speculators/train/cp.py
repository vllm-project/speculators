"""Context Parallel (CP) for DSpark training — anchor-dimension split.

Inert unless CP_SIZE env is set (>1). Design (2026-11-23, cp-128k 方案):

- CP 组: 连续 rank 对/组, 必须完整落在单节点内 (world % CP == 0 且
  local_world % CP == 0, 同 chenhao mtp_train_8n 参考约束);
- 数据分配: 同一 CP 组的成员拿到**同一样本** (dataloader 采样器按
  rank//CP 分片), 各自只计算 anchor 子集 (i % CP == cp_rank);
- 精确性: anchor 块彼此独立 (block-diagonal attention), loss 是
  masked mean — 外组 anchor 在 loss_mask 置零后原 chunk 循环自动跳过;
  组内 all_reduce(loss*w, w) 后归一 = 全 anchor 精确 loss;
- DDP: CP 对内梯度互补 (和 = 全样本梯度), DDP 48 rank 均值 == 24 样本
  均值, 与非 CP 语义一致;
- 收益: 每 rank 的 fwd/bwd 计算 (含 gradient-checkpointing 重计算) ~减半
  (实测基线 bwd 占 step 75-80%)。

v1 边界: 每 rank 独立 mooncake get (双份流量, ThreadedPrefetch 可掩蔽);
fc_output 各 rank 全量计算 (不 sharding)。shared-pack 取数与 fc 分片
留作 v2 (cp-128k/cp_shared_pack.py 已有原型)。
"""
from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_CP_GROUP = None
_CP_RANK = 0
_CP_SIZE = 1


def get_cp_size() -> int:
    try:
        return max(int(os.environ.get("CP_SIZE", "1") or "1"), 1)
    except ValueError:
        return 1


def init_cp_groups() -> None:
    """Build contiguous CP groups. Called from train/distributed.py after
    init_process_group. No-op unless CP_SIZE>1."""
    global _CP_GROUP, _CP_RANK, _CP_SIZE
    _CP_SIZE = get_cp_size()
    if _CP_SIZE <= 1:
        return
    world = dist.get_world_size()
    rank = dist.get_rank()
    if world % _CP_SIZE:
        raise ValueError(
            f"world size ({world}) must be divisible by CP_SIZE ({_CP_SIZE})"
        )
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    if local_world % _CP_SIZE:
        raise ValueError(
            f"local_world ({local_world}) must be divisible by CP_SIZE "
            f"({_CP_SIZE}) — CP group must stay within one node"
        )
    for first in range(0, world, _CP_SIZE):
        group = dist.new_group(list(range(first, first + _CP_SIZE)))
        if first <= rank < first + _CP_SIZE:
            _CP_GROUP = group
    _CP_RANK = rank % _CP_SIZE
    logger.info(
        "CP initialized: size=%d world=%d cp_rank=%d data_world=%d",
        _CP_SIZE, world, _CP_RANK, world // _CP_SIZE,
    )


def _zero_foreign_anchors(loss_mask, anchor_positions, block, cp, cp_rank):
    """Zero anchor blocks owned by other CP members — the original chunk
    loop's ``if w_c <= 0: continue`` then skips exactly those chunks."""
    masked = loss_mask.clone()
    for i in range(anchor_positions.shape[0]):
        if i % cp != cp_rank:
            base = int(anchor_positions[i].item())
            masked[:, base:base + block] = 0
    return masked


def forward_chunked_cp(
    self,
    hidden_states, input_ids, loss_mask,
    verifier_last_hidden_states, document_ids,
    position_ids=None,
    *,
    loss_config=None, tv_loss_fn=None, gamma=4.0,
    max_anchors=3072, anchors_per_chunk=512,
    confidence_head_alpha=1.0, per_position_loss_weight="fixed-exp-decay",
    dpace_alpha=0.5, **kwargs,
):
    """CP-aware port of DSparkDraftModel._forward_chunked (faithful, with
    anchor partitioning + cross-CP merge). Only active when CP_SIZE>1."""
    from speculators.models.dflash.utils import (
        get_base_indices_for_anchored_blocks,
        select_anchors,
    )
    from speculators.models.dspark.metrics import compute_metrics
    from speculators.models.dspark.core import _DEFAULT_LOSS_CONFIG
    if tv_loss_fn is None:
        from speculators.losses.utils import tv_loss as tv_loss_fn

    device = hidden_states.device
    block = self.block_size
    total_seq_len = loss_mask.shape[1]

    anchor_positions, anchor_valid = select_anchors(loss_mask, max_anchors, block)
    if _CP_SIZE > 1:
        loss_mask = _zero_foreign_anchors(
            loss_mask, anchor_positions, block, _CP_SIZE, _CP_RANK
        )
    fc_output = self.hidden_norm(self.fc(hidden_states))
    if position_ids is None:
        position_ids = torch.arange(
            total_seq_len, dtype=torch.long, device=device
        ).unsqueeze(0)
    anchored_block_indices = get_base_indices_for_anchored_blocks(
        anchor_positions, block
    )

    n_chunks = (max_anchors + anchors_per_chunk - 1) // anchors_per_chunk
    loss = None
    metrics: dict = {}
    w_total = torch.zeros((), device=device, dtype=torch.float32)

    for c in range(n_chunks):
        a0, a1 = c * anchors_per_chunk, min((c + 1) * anchors_per_chunk, max_anchors)
        count = a1 - a0
        if count <= 0:
            continue
        cap = anchor_positions[a0:a1]
        cav = anchor_valid[a0:a1]
        cbi = anchored_block_indices[a0 * block: a1 * block]

        alm = loss_mask.clone()[:, cbi] * (
            cav.repeat_interleave(block).unsqueeze(0).to(loss_mask.dtype)
        )
        if not self.config.sample_from_anchor:
            alm[:, ::block] = 0
        w_c = alm.sum().to(torch.float32)
        if w_c.item() <= 0:
            continue  # CP-zeroed foreign chunks land here

        full_attn_mask = sliding_attn_mask = None
        if self.uses_full_attn:
            full_attn_mask = self._create_attention_mask(
                document_ids=document_ids,
                total_seq_len=total_seq_len,
                anchor_positions=cap,
                device=device,
                sliding_window=None,
            )
        if self.uses_sliding_window_attn:
            sliding_attn_mask = self._create_attention_mask(
                document_ids=document_ids,
                total_seq_len=total_seq_len,
                anchor_positions=cap,
                sliding_window=self.sliding_window,
                sliding_window_non_causal=self.sliding_window_non_causal,
            )

        mask_token_ids = torch.full(
            (1, count * block), self.mask_token_id, dtype=torch.long, device=device
        )
        mask_token_ids[:, ::block] = input_ids[0, cap]
        noise_embedding = self.embed_tokens(mask_token_ids)
        mask_position_ids = get_base_indices_for_anchored_blocks(
            position_ids[0, cap], block
        )
        chunk_pos_ids = torch.cat(
            [position_ids, mask_position_ids.unsqueeze(0)], dim=1
        )
        position_embeddings = self.rotary_emb(hidden_states, chunk_pos_ids)

        x = noise_embedding
        for layer_idx, layer in enumerate(self.layers):
            x = layer(
                hidden_states=x,
                target_hidden=fc_output,
                attention_mask=sliding_attn_mask
                if layer_idx in self.sliding_window_indices
                else full_attn_mask,
                position_ids=chunk_pos_ids,
                use_cache=False,
                position_embeddings=position_embeddings,
            )
        hidden = self.norm(x)
        logits = self.lm_head(hidden)

        with torch.no_grad():
            if self.config.sample_from_anchor:
                t_idx = cbi
            else:
                t_idx = (cbi - 1) % total_seq_len
            targets = self.verifier_lm_head(
                self.verifier_norm(verifier_last_hidden_states[:, t_idx])
            )

        block_tokens = input_ids[0, cbi].view(count, block)
        if self.config.sample_from_anchor:
            prev_token_ids = block_tokens
        else:
            prev_token_ids = torch.cat(
                [block_tokens[:, :1], block_tokens[:, :-1]], dim=1
            )
        hidden_blocks = hidden.view(count, block, -1)

        confidence_logits = None
        prev_emb = None
        if self.markov_head is not None:
            prev_emb = self.markov_head.prev_embeddings(prev_token_ids)
            markov_bias = self.markov_head.block_bias(
                prev_token_ids=prev_token_ids,
                hidden_states=hidden_blocks,
                prev_emb=prev_emb,
            )
            logits = (logits.view(count, block, -1) + markov_bias).view(
                1, count * block, -1
            )
        if self.confidence_head is not None:
            if self.config.confidence_head_with_markov and prev_emb is not None:
                conf_features = torch.cat(
                    [hidden_blocks, prev_emb.to(hidden_blocks.dtype)], dim=-1
                )
            else:
                conf_features = hidden_blocks
            confidence_logits = self.confidence_head(conf_features).reshape(
                1, count * block
            )

        loss_c, metrics_c = compute_metrics(
            logits, targets, confidence_logits, alm, block,
            loss_config=loss_config or _DEFAULT_LOSS_CONFIG,
            tv_loss_fn=tv_loss_fn, gamma=gamma,
            confidence_head_alpha=confidence_head_alpha,
            per_position_loss_weight=per_position_loss_weight,
            dpace_alpha=dpace_alpha,
            sample_from_anchor=self.config.sample_from_anchor,
        )
        loss = loss_c * w_c if loss is None else loss + loss_c * w_c
        w_total = w_total + w_c

        for k, v in metrics_c.items():
            if k.endswith("_sum") and (k == "loss_sum" or k.endswith("_loss_sum")):
                metrics[k] = metrics.get(k, 0.0) + v * w_c
            elif k.endswith("_total") and (
                k == "loss_total" or k.endswith("_loss_total")
            ):
                metrics[k] = torch.ones((), device=device)
            else:
                metrics[k] = metrics.get(k, 0.0) + v

    if loss is None:  # this CP member got zero valid anchors (degenerate tail)
        loss = hidden_states.sum() * 0.0
        metrics["loss_sum"] = loss.detach().clone()
        metrics["loss_total"] = torch.ones((), device=device)
        w_total = torch.zeros((), device=device)

    if _CP_SIZE > 1:
        # cross-CP merge: (loss*w, w) sum-reduce then normalize == exact
        # full-anchor loss; metric numerators add directly.
        dist_loss = torch.stack([
            (loss * w_total).to(torch.float32), w_total,
        ])
        dist.all_reduce(dist_loss, group=_CP_GROUP)
        w_total = dist_loss[1]
        loss = dist_loss[0] / w_total.clamp_min(1e-8)
        for k, v in metrics.items():
            v32 = torch.as_tensor(v, dtype=torch.float32, device=device)
            dist.all_reduce(v32, group=_CP_GROUP)
            metrics[k] = v32
    else:
        loss = loss / w_total.clamp_min(1e-8)

    return loss, metrics


def install_cp(model) -> None:
    """Bind the CP-aware chunked forward. Called from trainer.py before the
    DDP wrap; no-op unless CP_SIZE>1 (init_cp_groups must have run)."""
    if _CP_SIZE <= 1 or _CP_GROUP is None:
        raise RuntimeError("install_cp requires CP_SIZE>1 and init_cp_groups()")
    import types
    model._forward_chunked = types.MethodType(forward_chunked_cp, model)
    logger.info("CP forward installed on %s", type(model).__name__)

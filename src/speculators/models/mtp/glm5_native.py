"""Native GLM-5.3-Flash MTP with bounded activation and vocabulary memory."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import distributed, nn
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
from torch.nn import functional
from torch.utils.checkpoint import checkpoint
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextTextAttention,
    Glm5NextTextIndexer,
    Glm5NextTextMLP,
    Glm5NextTextRMSNorm,
    Glm5NextTextTopkRouter,
)

from .glm5_attention_replay import AttentionReplay
from .glm5_context_parallel import (
    context_shard_sizes,
    gather_context,
    heads_to_sequence,
    sequence_to_heads,
)
from .glm5_expert_parallel import dispatch_experts, expert_partition
from .glm5_prefix_attention import StatsPrefixAttention
from .glm5_prefix_grad import PrefixAttention

F = functional

PACKED_INPUT_NDIM = 2
MTP5_STEPS = 5


class ChunkedGlm5NextTextIndexer(Glm5NextTextIndexer):
    """GLM5 DSA indexer that bounds the query-by-pool score workspace."""

    def __init__(self, config, layer_idx, score_chunk_size=128):
        super().__init__(config, layer_idx)
        if score_chunk_size < 1:
            raise ValueError("score_chunk_size must be positive")
        self.score_chunk_size = score_chunk_size

    @torch.no_grad()
    def forward(
        self,
        hidden_states,
        q_resid,
        attention_mask,
        past_key_values,
        context_group=None,
        context_sizes=None,
    ):
        batch_size, seq_len = hidden_states.shape[:2]
        hidden_shape = (batch_size, seq_len, -1, self.head_dim)

        q = self.wq_b(q_resid).view(hidden_shape)
        k = self.k_norm(self.wk(hidden_states)).view(hidden_shape).squeeze(2)
        gate_scores = F.linear(hidden_states, self.index_kpool_compress_gate)
        valid_channel = attention_mask.to(k.dtype)[..., None]
        packed_states = torch.cat([k, gate_scores, valid_channel], dim=-1)

        kv_len = seq_len
        current_length = seq_len
        if past_key_values is not None:
            cache_layer = past_key_values.layers[self.layer_idx]
            packed_states = past_key_values.update_indexer(
                packed_states, self.layer_idx
            )
            kv_len = cache_layer.keys.shape[-2]
            current_length = cache_layer.get_seq_length()

        if context_group is not None:
            if past_key_values is not None:
                raise ValueError("Context parallel indexer does not support a KV cache")
            packed_states = gather_context(packed_states, context_sizes, context_group)
            kv_len = sum(context_sizes)
            context_rank = distributed.get_rank(context_group)
            current_length = sum(context_sizes[: context_rank + 1])

        valid_keys = packed_states[..., -1].bool()
        pool_keys, pool_indices, pool_valid = self.get_pooled_states(
            packed_states=packed_states
        )
        weights = self.weights_proj(
            hidden_states.to(self.weights_proj.weight.dtype)
        ).float() * (self.n_heads**-0.5)

        pool_end = pool_indices[..., -1].clamp(0, kv_len - 1)
        pool_end_valid = valid_keys.gather(-1, pool_end)
        query_positions = (
            current_length
            - seq_len
            + torch.arange(seq_len, device=hidden_states.device)
        )
        append_tail = self.index_kpool_always_select_tail and self.index_kpool > 1
        if append_tail:
            # Prefix counts recover the number of visible valid keys at each query.
            key_prefix = F.pad(valid_keys.long().cumsum(-1), (1, 0))
            visible_count = key_prefix.index_select(
                -1, (query_positions + 1).clamp(0, valid_keys.shape[-1])
            )
            tail_count = visible_count.remainder(self.index_kpool)
            first_key = torch.where(
                valid_keys.any(-1), valid_keys.long().argmax(-1), valid_keys.shape[-1]
            )
            tail_offsets = torch.arange(
                self.index_kpool - 1, device=hidden_states.device
            )
            tail_start = first_key[:, None] + visible_count - tail_count
        select_k = min(self.index_topk // self.index_kpool, pool_indices.shape[-2])
        output_width = self.index_topk
        if self.index_kpool_always_select_tail:
            output_width += self.index_kpool - 1
        batch_idx = torch.arange(batch_size, device=hidden_states.device)[:, None, None]
        chunks = []

        for start in range(0, seq_len, self.score_chunk_size):
            stop = min(start + self.score_chunk_size, seq_len)
            q_chunk = q[:, start:stop]
            score_chunk = torch.matmul(
                q_chunk.float(), pool_keys.transpose(-1, -2).float().unsqueeze(1)
            )
            score_chunk = F.relu(score_chunk * self.softmax_scale)
            index_scores = torch.matmul(
                weights[:, start:stop].unsqueeze(-2), score_chunk
            ).squeeze(-2)

            positions = query_positions[None, start:stop, None]
            pool_visible = (pool_end[:, None, :] <= positions) & pool_end_valid[
                :, None, :
            ]
            valid_candidates = pool_visible & pool_valid[:, None, :]
            index_scores.masked_fill_(
                ~valid_candidates, torch.finfo(index_scores.dtype).min
            )

            selected = index_scores.topk(select_k, dim=-1).indices
            selected_valid = valid_candidates.gather(-1, selected)
            selected_indices = pool_indices[batch_idx, selected]
            topk_indices = selected_indices.flatten(-2)
            topk_indices = topk_indices.masked_fill(
                ~selected_valid[..., None].expand_as(selected_indices).flatten(-2),
                -1,
            )
            if append_tail:
                tail = tail_start[:, start:stop, None] + tail_offsets
                safe_tail = tail.clamp(0, valid_keys.shape[-1] - 1)
                tail_key_valid = valid_keys.gather(
                    -1, safe_tail.reshape(batch_size, -1)
                ).reshape_as(tail)
                tail_valid = (
                    (tail_offsets < tail_count[:, start:stop, None])
                    & (tail < valid_keys.shape[-1])
                    & (tail <= positions)
                    & tail_key_valid
                )
                topk_indices = torch.cat(
                    [topk_indices, tail.masked_fill(~tail_valid, -1)], dim=-1
                )
            topk_indices = F.pad(
                topk_indices,
                (0, output_width - topk_indices.shape[-1]),
                value=-1,
            )
            topk_indices = topk_indices[..., :output_width]
            topk_indices = topk_indices.masked_fill(
                ~attention_mask[:, start:stop, None], -1
            )
            chunks.append(topk_indices.to(torch.int32))

        return torch.cat(chunks, dim=1)


class NativeAttention(Glm5NextTextAttention):
    def __init__(
        self, config, layer_idx, attention_chunk_size=256, indexer_chunk_size=128
    ):
        super().__init__(config, layer_idx)
        self.indexer = ChunkedGlm5NextTextIndexer(config, layer_idx, indexer_chunk_size)
        if attention_chunk_size < 1:
            raise ValueError("attention_chunk_size must be positive")
        self.attention_chunk_size = attention_chunk_size
        self.context_group = None

    def forward(
        self,
        hidden_states,
        lengths,
        previous_indices=None,
        attention_replay=None,
        keep_attention_stats=True,
    ):
        if self.context_group is not None:
            return self.context_forward(
                hidden_states,
                lengths,
                previous_indices,
                attention_replay,
                keep_attention_stats,
            )
        query_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query = (
            self.q_b_proj(query_latent)
            .view(1, -1, self.num_heads, self.qk_head_dim)
            .transpose(1, 2)
        )
        compressed = self.kv_a_proj_with_mqa(hidden_states)
        latent, rotary = compressed.split(
            [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        latent = self.kv_a_layernorm(latent).unsqueeze(1)
        key, value = self.expand_kv(latent, rotary.unsqueeze(1))
        outputs = []
        indices = []
        offset = 0
        for document, length in enumerate(lengths):
            section = slice(offset, offset + length)
            selected = None if previous_indices is None else previous_indices[document]
            if selected is None:
                selected = self.indexer(
                    hidden_states[:, section],
                    query_latent[:, section],
                    torch.ones(
                        (1, length), dtype=torch.bool, device=hidden_states.device
                    ),
                    None,
                )
            query_doc = query[:, :, section]
            key_doc = key[:, :, section]
            value_doc = value[:, :, section]
            # Project bounded blocks before collecting the output across the document.
            # The projected output is much narrower than the concatenated heads.
            for block_start in range(0, length, 512):
                block_stop = min(block_start + 512, length)
                output_chunks = []
                for start in range(block_start, block_stop, self.attention_chunk_size):
                    stop = min(start + self.attention_chunk_size, block_stop)
                    query_chunk = query_doc[:, :, start:stop]
                    selected_chunk = selected[:, start:stop]
                    mask = self.build_attention_mask_from_topk(
                        selected_chunk, query_chunk, length
                    )
                    output_chunks.append(
                        functional.scaled_dot_product_attention(
                            query_chunk,
                            key_doc,
                            value_doc,
                            attn_mask=mask,
                            dropout_p=0.0,
                            scale=self.scaling,
                        )
                    )
                output = (
                    torch.cat(output_chunks, dim=2)
                    .transpose(1, 2)
                    .reshape(1, -1, self.num_heads * self.v_head_dim)
                )
                outputs.append(self.o_proj(output))
            indices.append(selected)
            offset += length
        return torch.cat(outputs, dim=1), indices

    def context_forward(
        self,
        hidden_states,
        lengths,
        previous_indices,
        attention_replay=None,
        keep_attention_stats=True,
    ):
        group = self.context_group
        size = distributed.get_world_size(group)
        rank = distributed.get_rank(group)
        if self.num_heads % size:
            raise ValueError(
                "Attention heads must be divisible by context parallel size"
            )
        query_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query = (
            self.q_b_proj(query_latent)
            .view(1, -1, self.num_heads, self.qk_head_dim)
            .transpose(1, 2)
        )
        latent, rotary = self.kv_a_proj_with_mqa(hidden_states).split(
            [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        latent = self.kv_a_layernorm(latent).unsqueeze(1)
        key, value = self.expand_kv(latent, rotary.unsqueeze(1))
        outputs = []
        indices = []
        offset = 0
        for document, length in enumerate(lengths):
            sizes = context_shard_sizes(length, size)
            section = slice(offset, offset + sizes[rank])
            local_indices = (
                None if previous_indices is None else previous_indices[document]
            )
            if local_indices is None:
                local_indices = self.indexer(
                    hidden_states[:, section],
                    query_latent[:, section],
                    torch.ones(
                        (1, sizes[rank]), dtype=torch.bool, device=hidden_states.device
                    ),
                    None,
                    group,
                    sizes,
                )
            indices.append(local_indices)
            selected = gather_context(local_indices, sizes, group)
            q, k, v = (
                sequence_to_heads(tensor[:, :, section], sizes, group)
                for tensor in (query, key, value)
            )
            if (
                self.training
                and torch.is_grad_enabled()
                and q.dtype in (torch.bfloat16, torch.float16)
            ):
                attended = StatsPrefixAttention.apply(
                    q,
                    k,
                    v,
                    selected,
                    self.attention_chunk_size,
                    self.build_attention_mask_from_topk,
                    self.scaling,
                    attention_replay,
                    keep_attention_stats,
                )
            elif self.training and torch.is_grad_enabled():
                attended = PrefixAttention.apply(
                    q,
                    k,
                    v,
                    selected,
                    self.attention_chunk_size,
                    self.attend_context_chunk,
                )
            else:
                chunks = []
                for start in range(0, length, self.attention_chunk_size):
                    stop = min(start + self.attention_chunk_size, length)
                    chunks.append(
                        self.attend_context_chunk(
                            q[:, :, start:stop],
                            k[:, :, :stop],
                            v[:, :, :stop],
                            selected[:, start:stop],
                        )
                    )
                attended = torch.cat(chunks, dim=2)
            returned = heads_to_sequence(attended, sizes, rank, group)
            for block in returned.split(512, dim=1):
                outputs.append(self.o_proj(block))
            offset += sizes[rank]
        return torch.cat(outputs, dim=1), indices

    def attend_context_chunk(self, query, key, value, indices):
        mask = self.build_attention_mask_from_topk(indices, query, key.shape[2])
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=0.0, scale=self.scaling
        )


class NativeExpertGroup(nn.Module):
    def __init__(self, config, start, stop):
        super().__init__()
        self.experts = nn.ModuleDict(
            {
                str(index): Glm5NextTextMLP(config, config.moe_intermediate_size)
                for index in range(start, stop)
            }
        )

    def forward(self, flat, weights=None, selected=None, *, expert_counts=None):
        if expert_counts is not None:
            return torch.cat(
                [
                    expert(section)
                    for expert, section in zip(
                        self.experts.values(), flat.split(expert_counts), strict=True
                    )
                ],
                dim=0,
            )
        output = torch.zeros_like(flat)
        for name, expert in self.experts.items():
            expert_id = int(name)
            tokens, slots = torch.where(selected == expert_id)
            contribution = expert(flat[tokens]) * weights[tokens, slots, None].to(
                flat.dtype
            )
            output = output.index_add(0, tokens, contribution.to(output.dtype))
        return output


class NativeMoE(nn.Module):
    def __init__(
        self,
        config,
        recompute,
        expert_group_size,
        expert_parallel_size,
        expert_parallel_rank,
    ):
        super().__init__()
        self.recompute = recompute
        self.expert_parallel_size = expert_parallel_size
        self.expert_process_group = None
        self.num_experts = config.n_routed_experts
        start_expert, stop_expert = (
            expert_partition(
                self.num_experts,
                expert_parallel_size,
                expert_parallel_rank,
                expert_group_size,
            )
            if expert_parallel_size > 1
            else (0, self.num_experts)
        )
        self.gate = Glm5NextTextTopkRouter(config)
        self.groups = nn.ModuleDict(
            {
                str(start // expert_group_size): NativeExpertGroup(
                    config,
                    start,
                    min(start + expert_group_size, stop_expert),
                )
                for start in range(start_expert, stop_expert, expert_group_size)
            }
        )
        self.shared_experts = Glm5NextTextMLP(
            config, config.moe_intermediate_size * config.n_shared_experts
        )

    def forward(self, hidden_states):
        original_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, original_shape[-1])
        _, weights, selected = self.gate(flat)
        if self.recompute and self.training and torch.is_grad_enabled():
            output = checkpoint(self.shared_experts, flat, use_reentrant=False)
        else:
            output = self.shared_experts(flat)
        if self.expert_parallel_size > 1:
            if self.expert_process_group is None:
                raise RuntimeError(
                    "The expert parallel process group is not configured"
                )
            routed = dispatch_experts(
                flat,
                weights,
                selected,
                self.groups.values(),
                self.num_experts,
                self.expert_process_group,
                self.recompute and self.training,
            )
            return (output + routed).view(original_shape)
        for group in self.groups.values():
            if self.recompute and self.training and torch.is_grad_enabled():
                contribution = checkpoint(
                    group, flat, weights, selected, use_reentrant=False
                )
            else:
                contribution = group(flat, weights, selected)
            output = output + contribution
        return output.view(original_shape)


class SharedHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm = Glm5NextTextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)


class Glm5NativeMTP(nn.Module):
    def __init__(
        self,
        config,
        recompute=True,
        loss_chunk_size=128,
        expert_group_size=12,
        attention_chunk_size=256,
        indexer_chunk_size=128,
        expert_parallel_size=1,
        expert_parallel_rank=0,
    ):
        super().__init__()
        if config.qk_rope_head_dim != 0 or config.num_nextn_predict_layers != 1:
            raise ValueError(
                "This implementation requires the one-layer, no-RoPE GLM-5.3-Flash MTP"
            )
        if loss_chunk_size < 1:
            raise ValueError("loss_chunk_size must be positive")
        if expert_group_size < 1:
            raise ValueError("expert_group_size must be positive")
        if attention_chunk_size < 1:
            raise ValueError("attention_chunk_size must be positive")
        config.update({"_attn_implementation": "sdpa"})
        self.config = config
        self.recompute = recompute
        self.loss_chunk_size = loss_chunk_size
        self.attention_stats_steps = ()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.enorm = Glm5NextTextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.hnorm = Glm5NextTextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.input_layernorm = Glm5NextTextRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.post_attention_layernorm = Glm5NextTextRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.self_attn = NativeAttention(
            config, 0, attention_chunk_size, indexer_chunk_size
        )
        self.mlp = NativeMoE(
            config,
            recompute,
            expert_group_size,
            expert_parallel_size,
            expert_parallel_rank,
        )
        self.shared_head = SharedHead(config)
        self.embed_tokens.requires_grad_(False)
        self.shared_head.head.requires_grad_(False)
        self.self_attn.indexer.requires_grad_(False)

    def load_native(self, model_path):
        self.mlp.gate.e_score_correction_bias = (
            self.mlp.gate.e_score_correction_bias.float()
        )
        path = Path(model_path)
        index_path = path / "quant_model_weights.safetensors.index.json"
        if not index_path.exists():
            index_path = path / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())["weight_map"]
        prefix = f"model.language_model.layers.{self.config.num_hidden_layers}."
        expected = {
            self.native_name(name): tensor for name, tensor in self.state_dict().items()
        }
        native = {
            key[len(prefix) :]: value
            for key, value in index.items()
            if key.startswith(prefix)
        }
        missing = set(expected) - set(native)
        if missing:
            raise ValueError(f"Native MTP mismatch: missing={missing}")
        native = {
            name: filename for name, filename in native.items() if name in expected
        }
        tensors_loaded = 0
        with torch.no_grad():
            for shard in sorted(set(native.values())):
                with safe_open(path / shard, framework="pt", device="cpu") as reader:
                    for name, filename in native.items():
                        if filename != shard:
                            continue
                        tensor = reader.get_tensor(prefix + name)
                        if tensor.shape != expected[name].shape:
                            raise ValueError(
                                f"Shape mismatch: {name}: {tensor.shape} "
                                f"!= {expected[name].shape}"
                            )
                        expected[name].copy_(tensor)
                        tensors_loaded += 1
        return tensors_loaded

    @staticmethod
    def native_name(name):
        if name.startswith("mlp.groups."):
            return "mlp." + ".".join(name.split(".")[3:])
        return name

    def _call(self, module, *args, keep_attention_stats=True):
        if self.recompute and self.training and torch.is_grad_enabled():
            if isinstance(module, NativeAttention) and module.context_group is not None:
                if not keep_attention_stats:
                    return checkpoint(
                        module, *args, use_reentrant=False, keep_attention_stats=False
                    )
                replay = AttentionReplay()
                return checkpoint(
                    module,
                    *args,
                    use_reentrant=False,
                    context_fn=replay.contexts,
                    attention_replay=replay,
                )
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args, keep_attention_stats=keep_attention_stats)

    def step(
        self,
        hidden_states,
        token_ids,
        lengths,
        previous_indices=None,
        keep_attention_stats=True,
    ):
        embeddings = self.embed_tokens(token_ids)
        projected = self.eh_proj(
            torch.cat([self.enorm(embeddings), self.hnorm(hidden_states)], dim=-1)
        )
        attention, indices = self._call(
            self.self_attn,
            self.input_layernorm(projected),
            lengths,
            previous_indices,
            keep_attention_stats=keep_attention_stats,
        )
        residual = projected + attention
        feedforward = self.mlp(self.post_attention_layernorm(residual))
        return self.shared_head.norm(residual + feedforward), indices

    def _loss_chunk(self, hidden, targets, mask):
        logits = self.shared_head.head(hidden).float()
        losses = functional.cross_entropy(logits, targets, reduction="none")
        loss = (losses * mask).sum()
        correct = ((logits.argmax(-1) == targets) & mask.bool()).sum().detach()
        return loss, correct

    def forward(  # noqa: C901
        self,
        input_ids,
        hidden_states,
        loss_mask,
        lengths,
        num_steps=3,
        beta=0.6,
        hidden_is_local=False,
        global_token_loss=False,
        recompute_mtp_step=False,
    ):
        if (
            sum(lengths) != input_ids.numel()
            or input_ids.ndim != PACKED_INPUT_NDIM
            or input_ids.shape[0] != 1
        ):
            raise ValueError("Expected one packed sequence and exact document lengths")
        if num_steps < 1 or any(length < num_steps + 2 for length in lengths):
            raise ValueError(
                "Every document must contain enough tokens for all MTP steps"
            )
        if beta <= 0:
            raise ValueError("beta must be positive")
        valid_lengths = [length - num_steps - 1 for length in lengths]
        offsets = []
        offset = 0
        for length in lengths:
            offsets.append(offset)
            offset += length

        group = self.self_attn.context_group
        if group is not None:
            size = distributed.get_world_size(group)
            rank = distributed.get_rank(group)
            for doc, length in enumerate(valid_lengths):
                sizes = context_shard_sizes(length, size)
                if min(sizes) == 0:
                    raise ValueError(
                        "Each document needs at least one valid position per CP rank"
                    )
                offsets[doc] += sum(sizes[:rank])
            local_lengths = [
                context_shard_sizes(length, size)[rank] for length in valid_lengths
            ]
        else:
            local_lengths = valid_lengths
        if hidden_is_local and hidden_states.shape[1] != sum(local_lengths):
            raise ValueError("Local hidden states do not match the context shard")

        def gather(tensor, shift):
            return torch.cat(
                [
                    tensor[:, start + shift : start + shift + count]
                    for start, count in zip(offsets, local_lengths, strict=True)
                ],
                dim=1,
            )

        hidden = hidden_states if hidden_is_local else gather(hidden_states, 0)
        total_loss = hidden.new_zeros((), dtype=torch.float32)
        metrics = []
        indices = None
        denominator = sum(beta**step for step in range(num_steps))
        for step in range(num_steps):
            step_input = gather(input_ids, step + 1)
            if recompute_mtp_step and self.training and torch.is_grad_enabled():
                hidden, current_indices = checkpoint(
                    self.step,
                    hidden,
                    step_input,
                    valid_lengths,
                    indices,
                    use_reentrant=False,
                )
            else:
                hidden, current_indices = self.step(
                    hidden,
                    step_input,
                    valid_lengths,
                    indices,
                    keep_attention_stats=num_steps != MTP5_STEPS
                    or step + 1 in self.attention_stats_steps,
                )
            if self.config.index_share_for_mtp_iteration:
                indices = current_indices
            targets = gather(input_ids, step + 2).reshape(-1)
            mask = gather(loss_mask, step + 2).reshape(-1)
            flat = hidden.reshape(-1, hidden.shape[-1])
            loss_sum = total_loss.new_zeros(())
            correct = total_loss.new_zeros(())
            for start in range(0, targets.numel(), self.loss_chunk_size):
                section = slice(start, start + self.loss_chunk_size)
                chunk_loss, chunk_correct = checkpoint(
                    self._loss_chunk,
                    flat[section],
                    targets[section],
                    mask[section],
                    use_reentrant=False,
                )
                loss_sum = loss_sum + chunk_loss
                correct = correct + chunk_correct
            count = mask.sum()
            denominator_count = count.clamp_min(1)
            step_loss = loss_sum / denominator_count
            objective = step_loss
            if global_token_loss or group is not None:
                global_count = count.detach().clone()
                distributed.all_reduce(global_count)
                # FSDP averages the parameter gradients across the full world.
                objective = (
                    loss_sum * distributed.get_world_size() / global_count.clamp_min(1)
                )
            total_loss = total_loss + (beta**step / denominator) * objective
            metrics.append(
                torch.stack([step_loss.detach(), correct / denominator_count, count])
            )
        return total_loss, torch.stack(metrics)

    def configure_fsdp(
        self, mesh, cpu_offload=False, *, expert_process_group=None, shared_mesh=None
    ):
        policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        )
        options = (
            {"offload_policy": CPUOffloadPolicy(pin_memory=False)}
            if cpu_offload
            else {}
        )
        use_ep = self.mlp.expert_parallel_size > 1
        if use_ep and (expert_process_group is None or shared_mesh is None):
            raise ValueError(
                "Expert parallelism requires an EP group and a shared FSDP mesh"
            )
        for group in self.mlp.groups.values():
            fully_shard(
                group,
                mesh=mesh,
                mp_policy=policy,
                reshard_after_forward=True,
                **options,
            )
        if use_ep:
            self.mlp.expert_process_group = expert_process_group
            device = shared_mesh.device_type
            if device != "cpu":
                device = torch.device(device, torch.accelerator.current_device_index())
            # The frozen lookup tables are excluded from the EP FSDP wrappers.
            self.embed_tokens.to(device)
            self.shared_head.head.to(device)
            for module in (
                self.enorm,
                self.hnorm,
                self.eh_proj,
                self.input_layernorm,
                self.post_attention_layernorm,
                self.self_attn,
                self.mlp.gate,
                self.mlp.shared_experts,
                self.shared_head.norm,
            ):
                fully_shard(
                    module,
                    mesh=shared_mesh,
                    mp_policy=policy,
                    reshard_after_forward=True,
                    **options,
                )
            return
        for module in [self.self_attn, self.mlp]:
            fully_shard(
                module,
                mesh=mesh,
                mp_policy=policy,
                reshard_after_forward=True,
                **options,
            )
        fully_shard(self, mesh=mesh, mp_policy=policy, **options)

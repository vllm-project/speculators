"""Qwen3 branch prefill: one request scores a committed sequence followed by
branches forking from it, given as ``kv_transfer_params.branches = [[fork,
length], ...]``. Branch ``b`` takes the positions ``fork_b, fork_b + 1, ...`` and
attends to ``committed[:fork_b]`` and to itself only. FlexAttention only.

Registered with vLLM by the DNeo plugin (``hs_connectors.plugins.dneo``)
only with ``HS_CONNECTORS_BRANCH_PREFILL=1``; serve with
``--hf-overrides '{"architectures": ["Qwen3ForBranchPrefill"]}'
--attention-backend FLEX_ATTENTION``."""

import numpy as np
import torch
from torch.nn.attention.flex_attention import and_masks
from vllm.logger import init_logger
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.v1.attention.backends.flex_attention import FlexAttentionMetadata
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

_NO_FORK = np.iinfo(np.int32).max
_RECOMPILE_LIMIT = 64

logger = init_logger(f"vllm.{__name__}")  # under vLLM's configured logger


def _layout(prompt_len: int, branches: list[list[int]]):
    """Per prompt index: RoPE position, its branch's fork and its branch (committed
    tokens: ``_NO_FORK``, -1)."""
    positions = np.arange(prompt_len)
    fork_of = np.full(prompt_len, _NO_FORK, dtype=np.int32)
    branch_of = np.full(prompt_len, -1, dtype=np.int32)
    committed = start = prompt_len - sum(n for _, n in branches)
    for b, (fork, n) in enumerate(branches):
        if not 0 < fork <= committed or n <= 0:
            raise ValueError(f"bad branches {branches} for {prompt_len} tokens")
        positions[start : start + n] = np.arange(fork, fork + n)
        fork_of[start : start + n] = fork
        branch_of[start : start + n] = b
        start += n
    return positions, fork_of, branch_of


def _branch_allowed(fork_of, branch_of, q, kv):
    """ANDed with the causal mask: a branch token sees ``committed[:fork]`` and its
    own branch."""
    return (kv < fork_of[q]) | (branch_of[kv] == branch_of[q])


class Qwen3BranchPrefillModelState(DefaultModelState):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.layouts: dict[str, tuple[np.ndarray, ...]] = {}
        # FlexAttention compiles once per new shape (query and KV lengths, decode
        # vs prefill) until dynamo marks the dimension dynamic; past dynamo's
        # recompile limit (16 in vLLM's engine) it would fall back to the
        # unfused, dense path. Split masked requests bring more shapes.
        config = torch._dynamo.config  # noqa: SLF001 (dynamo's documented config)
        if config.recompile_limit < _RECOMPILE_LIMIT:
            logger.info(
                "Branch prefill: dynamo recompile_limit %d -> %d",
                config.recompile_limit,
                _RECOMPILE_LIMIT,
            )
            config.recompile_limit = _RECOMPILE_LIMIT
        # Fixed shapes and one mask_mod for every batch: the branch mask adds no
        # compiles of its own.
        shape = (self.max_num_reqs, self.max_model_len)
        self.fork_of = torch.full(
            shape, _NO_FORK, dtype=torch.int32, device=self.device
        )
        self.branch_of = torch.full(shape, -1, dtype=torch.int32, device=self.device)

    def add_request(self, req_index, new_req_data) -> None:
        super().add_request(req_index, new_req_data)
        params = new_req_data.sampling_params
        extra = (params.extra_args or {}) if params is not None else {}
        branches = (extra.get("kv_transfer_params") or {}).get("branches")
        if branches:
            prompt_len = len(new_req_data.prompt_token_ids)
            self.layouts[new_req_data.req_id] = _layout(prompt_len, branches)

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self.layouts.pop(req_id, None)

    def _batch_layouts(self, input_batch):
        for i, req_id in enumerate(input_batch.req_ids[: input_batch.num_reqs]):
            if (layout := self.layouts.get(req_id)) is not None:
                yield i, layout

    def prepare_inputs(self, input_batch, req_states):
        out = super().prepare_inputs(input_batch, req_states)
        rows, values = [], []
        for i, (positions, _, _) in self._batch_layouts(input_batch):
            first = int(input_batch.num_computed_tokens_np[i])
            # prompt tokens only: a step can also run the request's decode
            new = positions[first : first + int(input_batch.num_scheduled_tokens[i])]
            start = int(input_batch.query_start_loc_np[i])
            rows.append(np.arange(start, start + len(new)))
            values.append(new)
        if rows:
            positions = input_batch.positions[: input_batch.num_tokens_after_padding]
            positions = positions.clone()
            index = torch.from_numpy(np.concatenate(rows)).to(positions.device)
            positions[index] = torch.from_numpy(np.concatenate(values)).to(positions)
            out["positions"] = positions
        return out

    def prepare_attn(self, input_batch, *args, for_capture=False, **kwargs):
        attn_metadata = super().prepare_attn(
            input_batch, *args, for_capture=for_capture, **kwargs
        )
        if for_capture:
            return attn_metadata
        self.fork_of[: input_batch.num_reqs] = _NO_FORK
        for i, (_, fork_of, branch_of) in self._batch_layouts(input_batch):
            self.fork_of[i, : len(fork_of)] = torch.from_numpy(fork_of)
            self.branch_of[i, : len(branch_of)] = torch.from_numpy(branch_of)
        flex = {
            id(m): m
            for m in attn_metadata.values()
            if isinstance(m, FlexAttentionMetadata)
        }
        if not flex:
            raise ValueError("branch prefill needs --attention-backend FLEX_ATTENTION")
        for m in flex.values():
            # AND into the backend's mask; it rebuilds the mask from get_mask_mod
            m.get_mask_mod = lambda base=m.get_mask_mod, m=m: and_masks(
                base(), self._mask_mod(m)
            )
            m.mask_mod = m.get_mask_mod()
            m.block_mask = (
                m._build_block_mask_direct()  # noqa: SLF001
                if m.direct_build
                else m.build_block_mask()
            )
        return attn_metadata

    def _mask_mod(self, metadata: FlexAttentionMetadata):
        width = self.fork_of.shape[1]

        def mask_mod(_b, _h, q_idx, physical_kv_idx):
            _, q, kv = metadata._convert_physical_to_logical(  # noqa: SLF001
                metadata.doc_ids, q_idx, physical_kv_idx
            )
            req = metadata.doc_ids[q_idx]
            q, kv = q.clamp(0, width - 1), kv.clamp(0, width - 1)
            return _branch_allowed(self.fork_of[req], self.branch_of[req], q, kv)

        return mask_mod


class Qwen3ForBranchPrefill(Qwen3ForCausalLM):
    @staticmethod
    def get_model_state_cls() -> type[Qwen3BranchPrefillModelState]:
        return Qwen3BranchPrefillModelState

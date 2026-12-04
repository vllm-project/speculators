"""Branch prefill for Qwen3: one request scores a committed sequence and
several branches forking from it, each branch seeing only its own prefix.

A request's prompt is ``committed + branch_1 + branch_2 + ...`` and its
``kv_transfer_params`` carry ``branches = [[fork, length], ...]`` in prompt order.
Branch ``b`` continues ``committed[:fork_b]``: its tokens take the positions
``fork_b, fork_b + 1, ...`` and attend to ``committed[:fork_b]`` and to their own
branch causally, never to the other branches or to ``committed[fork_b:]``. This is
the rejection memory of a speculative decoding round (the target's features at the
rejected drafts) computed for many rounds in one forward, e.g. by
extract_hidden_states with ``dump_from = len(committed)``.

Positions only feed RoPE: KV slots stay in prompt order. The mask is set on the
FlexAttention metadata. Registered with vLLM by this package's plugin
(``hs_connectors.vllm_plugin``); serve with ``--hf-overrides
'{"architectures": ["Qwen3ForBranchPrefill"]}' --attention-backend FLEX_ATTENTION``.
"""

from typing import Any

import numpy as np
import torch
from torch.nn.attention.flex_attention import and_masks
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.v1.attention.backends.flex_attention import FlexAttentionMetadata
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

_NO_FORK = np.iinfo(np.int32).max


class _Branches:
    """One request's layout: ``committed`` tokens, then its branches."""

    def __init__(self, prompt_len: int, branches: list[list[int]]):
        lengths = [int(n) for _, n in branches]
        self.committed = prompt_len - sum(lengths)
        if self.committed <= 0 or any(n <= 0 for n in lengths):
            raise ValueError(f"bad branches {branches} for a {prompt_len}-token prompt")
        forks = [int(f) for f, _ in branches]
        if any(not 0 < f <= self.committed for f in forks):
            raise ValueError(f"branch forks {forks} outside the committed sequence")
        # per prompt index: its RoPE position, its branch (-1: committed)
        self.positions = np.arange(prompt_len, dtype=np.int64)
        self.branch_of = np.full(prompt_len, -1, dtype=np.int32)
        start = self.committed
        for b, (fork, n) in enumerate(zip(forks, lengths, strict=True)):
            self.positions[start : start + n] = np.arange(fork, fork + n)
            self.branch_of[start : start + n] = b
            start += n
        self.forks = np.asarray(forks, dtype=np.int32)
        self.fork_of = np.full(prompt_len, _NO_FORK, dtype=np.int32)
        branch = self.branch_of >= 0
        self.fork_of[branch] = self.forks[self.branch_of[branch]]


class Qwen3BranchPrefillModelState(DefaultModelState):
    """DefaultModelState plus branch prefill for requests that carry branches."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._branches: dict[str, _Branches] = {}
        # per batch row and prompt index: the fork of the token's branch (int max:
        # committed, or no branches) and its branch. Fixed shapes and one mask_mod
        # for every batch, so FlexAttention compiles once.
        shape = (self.max_num_reqs, self.max_model_len)
        self._fork_of = torch.full(
            shape, _NO_FORK, dtype=torch.int32, device=self.device
        )
        self._branch_of = torch.full(shape, -1, dtype=torch.int32, device=self.device)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        params = new_req_data.sampling_params
        extra = (params.extra_args or {}) if params is not None else {}
        branches = (extra.get("kv_transfer_params") or {}).get("branches")
        if branches:
            assert new_req_data.prompt_token_ids is not None
            self._branches[new_req_data.req_id] = _Branches(
                len(new_req_data.prompt_token_ids), branches
            )

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self._branches.pop(req_id, None)

    def _batch_branches(self, input_batch: InputBatch) -> list[_Branches | None]:
        return [
            self._branches.get(r) for r in input_batch.req_ids[: input_batch.num_reqs]
        ]

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        out = super().prepare_inputs(input_batch, req_states)
        layouts = self._batch_branches(input_batch)
        if not any(layouts):
            return out
        # RoPE positions: the batch's own, with branch tokens moved to their fork
        rows, values = [], []
        starts = input_batch.query_start_loc_np
        for i, layout in enumerate(layouts):
            if layout is None:
                continue
            first = int(input_batch.num_computed_tokens_np[i])
            # prompt tokens only: a step can run past the prompt (its decode)
            n = min(
                int(input_batch.num_scheduled_tokens[i]),
                len(layout.positions) - first,
            )
            if n <= 0:
                continue
            rows.append(np.arange(starts[i], starts[i] + n))
            values.append(layout.positions[first : first + n])
        if not rows:
            return out
        positions = input_batch.positions[: input_batch.num_tokens_after_padding]
        new = positions.clone()
        device = new.device
        new[torch.from_numpy(np.concatenate(rows)).to(device)] = torch.from_numpy(
            np.concatenate(values)
        ).to(device, new.dtype)
        out["positions"] = new
        return out

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        attn_metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            **kwargs,
        )
        if for_capture:
            return attn_metadata
        self._fill_tables(self._batch_branches(input_batch))
        # one metadata per attention group; others (e.g. extract_hidden_states'
        # cache-only layer) are not attention over the sequence
        groups = {id(m): m for m in attn_metadata.values()}.values()
        flex = [m for m in groups if isinstance(m, FlexAttentionMetadata)]
        if not flex:
            raise ValueError("branch prefill needs --attention-backend FLEX_ATTENTION")
        for metadata in flex:
            # wrap get_mask_mod: the backend rebuilds the mask from it
            base = metadata.get_mask_mod
            branch = _branch_mask_mod(metadata, self._fork_of, self._branch_of)
            metadata.get_mask_mod = lambda base=base, branch=branch: and_masks(
                base(), branch
            )
            metadata.mask_mod = metadata.get_mask_mod()
            metadata.block_mask = (
                metadata._build_block_mask_direct()  # noqa: SLF001
                if metadata.direct_build
                else metadata.build_block_mask()
            )
        return attn_metadata

    def _fill_tables(self, layouts: list[_Branches | None]) -> None:
        self._fork_of[: len(layouts)].fill_(_NO_FORK)
        for i, layout in enumerate(layouts):
            if layout is not None:
                n = len(layout.fork_of)
                self._fork_of[i, :n].copy_(torch.from_numpy(layout.fork_of))
                self._branch_of[i, :n].copy_(torch.from_numpy(layout.branch_of))


def _branch_mask_mod(metadata: FlexAttentionMetadata, fork_of, branch_of):
    """ANDed with the causal mask: a branch token sees ``committed[:fork]`` and its
    own branch only; other tokens are unrestricted."""
    width = fork_of.shape[1]

    def mask_mod(_b, _h, q_idx, physical_kv_idx):
        _, q, kv = metadata._convert_physical_to_logical(  # noqa: SLF001
            metadata.doc_ids, q_idx, physical_kv_idx
        )
        req = metadata.doc_ids[q_idx]
        q, kv = q.clamp(0, width - 1), kv.clamp(0, width - 1)
        return (kv < fork_of[req, q]) | (branch_of[req, kv] == branch_of[req, q])

    return mask_mod


class Qwen3ForBranchPrefill(Qwen3ForCausalLM):
    @staticmethod
    def get_model_state_cls() -> type[Qwen3BranchPrefillModelState]:
        return Qwen3BranchPrefillModelState

"""Suffix-saving sibling of vLLM's ``ExampleHiddenStatesConnector``.

A request may set ``kv_transfer_params["dump_from"]``: hidden states are then
saved only from the block holding that token on, instead of for the whole
sequence. Requests that extend a prefix the client already has (served by the
prefix cache, its features extracted earlier) thus save only their new rows,
e.g. the rejected-draft branches of DNeo rejection-memory training. The dump
starts at most ``block_size - 1`` tokens early and always ends at the prompt's
end, so clients take its tail. Requests without ``dump_from`` are saved whole,
as by the parent.

Everything else is inherited unchanged; only ``request_finished`` (the
scheduler-side hook recording what to save) is extended. If the parent's
bookkeeping is not what this expects, the whole sequence is saved.

Loaded out-of-tree via ``kv_connector_module_path``; must be used with the
``extract_hidden_states`` speculative method.
"""

from __future__ import annotations

from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1 import (
    example_hidden_states_connector as _eh_mod,
)


class SuffixHiddenStatesConnector(_eh_mod.ExampleHiddenStatesConnector):
    def request_finished(
        self, request: Any, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        delay, params = super().request_finished(request, block_ids)
        start = int((request.kv_transfer_params or {}).get("dump_from", 0))
        pending = getattr(self, "_pending_saves", {}).get(request.request_id)
        block_size = getattr(self, "_block_size", None)
        if start > 0 and pending is not None and block_size:
            skip = min(start, pending.token_ids.shape[0]) // block_size
            pending.block_ids = pending.block_ids[skip:]
            pending.token_ids = pending.token_ids[skip * block_size :]
        return delay, params

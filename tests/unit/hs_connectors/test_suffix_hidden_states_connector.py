"""SuffixHiddenStatesConnector saves from the block holding ``dump_from``."""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from hs_connectors.suffix_hidden_states_connector import (
    SuffixHiddenStatesConnector,
)


def _connector(block_size=4):
    # the parent's request_finished state, without a vLLM server around it
    connector = SuffixHiddenStatesConnector.__new__(SuffixHiddenStatesConnector)
    connector._block_size = block_size
    connector._request_filenames = {"r": "/tmp/r.safetensors"}
    connector._pending_saves = {}
    return connector


@pytest.mark.parametrize(
    ("dump_from", "first_block", "first_token"),
    [(None, 0, 0), (0, 0, 0), (3, 0, 0), (4, 1, 4), (9, 2, 8), (10, 2, 8), (99, 2, 8)],
)
def test_saves_from_the_block_holding_dump_from(dump_from, first_block, first_token):
    connector = _connector()
    params = {} if dump_from is None else {"dump_from": dump_from}
    request = SimpleNamespace(
        request_id="r", kv_transfer_params=params, prompt_token_ids=list(range(10))
    )
    delay, out = connector.request_finished(request, [7, 8, 9])
    assert delay
    assert out == {"hidden_states_path": "/tmp/r.safetensors"}
    pending = connector._pending_saves["r"]
    assert pending.block_ids == [7, 8, 9][first_block:]
    assert pending.token_ids.tolist() == list(range(first_token, 10))

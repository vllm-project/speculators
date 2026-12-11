"""DNeo rejection memory: the trace contract, simulated rounds, branch features
through extract_hidden_states (against a stand-in server), and the memory attached
to a batch. The contract and the broken-replay checks follow
seongyun1104/dneo-rejection-memory."""

import time
from typing import cast

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from speculators.losses import resolve_loss_config
from speculators.models.dneo import DNeoDraftModel
from speculators.train.rejection_memory import (
    Branch,
    ExtractedBranchFeatures,
    _server_max_model_len,
    branches_from_trace,
)
from speculators.train.simulated_memory import SimulatedMemory, _visited, walk_rounds
from tests.unit.models.test_dneo import _fake_verifier_weights, _inputs, _tiny_config
from tests.unit.train import _replay_reference as reference


def _record(anchor, proposed, accepted):
    fork = anchor + 1 + accepted
    return {
        "anchor_index": anchor,
        "proposed": proposed,
        "accepted": accepted,
        "memory_positions": list(range(fork, anchor + 1 + len(proposed))),
    }


# -- trace contract ----------------------------------------------------------


def test_branches_follow_the_acceptance_boundary():
    sequence = list(range(100, 120))
    trace = [
        _record(2, [103, 104, 9, 9], 2),  # fork 5, rejects (9, 9)
        _record(5, [9, 9], 0),  # fork 6
        _record(6, [107, 108, 109], 3),  # fully accepted: no branch
    ]
    assert branches_from_trace(sequence, trace) == [
        Branch(0, 5, (9, 9)),
        Branch(1, 6, (9, 9)),
    ]
    assert list(Branch(0, 5, (9, 9)).positions) == [5, 6]


def test_trace_checks_raise():
    sequence = list(range(100, 120))
    with pytest.raises(ValueError, match="not in the committed sequence"):
        branches_from_trace(sequence, [_record(2, [103, 7, 9], 2)])
    bad = _record(2, [103, 104, 9], 2)
    bad["memory_positions"] = [6]  # off by one
    with pytest.raises(ValueError, match="memory positions"):
        branches_from_trace(sequence, [bad])
    # a sequence ending inside an accepted run is allowed (partial check)
    assert (
        branches_from_trace(list(range(100, 104)), [_record(2, [103, 104, 105], 3)])
        == []
    )


# -- simulated rounds --------------------------------------------------------


def test_walk_accepts_while_drafts_match_and_anchors_at_the_first_miss():
    tokens = list(range(100, 120))
    drafts = {
        2: [103, 104, 9, 9],  # accepts 2, rejects at 5 -> next anchor 5
        5: [9, 9, 9, 9],  # accepts 0 -> next anchor 6
        6: [107, 108, 109, 110],  # accepts all -> next anchor 11, no rejection
        11: [112, 9, 9, 9],
    }
    trace = walk_rounds(tokens, 2, 20, drafts)
    assert [(r["anchor_index"], r["accepted"]) for r in trace] == [
        (2, 2),
        (5, 0),
        (6, 4),
        (11, 1),
    ]
    assert branches_from_trace(tokens, trace) == [
        Branch(0, 5, (9, 9)),
        Branch(1, 6, (9, 9, 9, 9)),
        Branch(3, 13, (9, 9, 9)),
    ]


def test_walk_stops_at_the_document_end_and_at_undrafted_anchors():
    tokens = list(range(100, 110))
    # drafts reaching past the end: accepted up to the end, nothing rejected
    (r,) = walk_rounds(tokens, 6, 10, {6: [107, 108, 109, 1]})
    assert (r["accepted"], r["memory_positions"]) == (3, [])
    # the next anchor (4) was not drafted: the walk ends there
    assert [r["anchor_index"] for r in walk_rounds(tokens, 2, 10, {2: [103, 9]})] == [2]


# -- branch features through a stand-in extract_hidden_states server ----------

_LAYERS = [0, 1, 2]  # captured layer inputs (the server adds the final state)


@pytest.fixture(scope="module")
def target():
    torch.manual_seed(0)
    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
    )
    return Qwen3ForCausalLM(config).eval()


def _features(target, ids, branches=None):
    """``[len(ids), len(_LAYERS) + 1, H]``: what extract_hidden_states captures.
    With ``branches`` (``[[fork, length], ...]``, after the committed tokens), the
    forward is the branch prefill, masked by seongyun1104's reference
    (``masked_prefill_inputs``)."""
    kw = {}
    if branches:
        committed = len(ids) - sum(length for _, length in branches)
        start, layout = committed, []
        for b, (fork, length) in enumerate(branches):
            layout.append(reference.Branch(b, fork, tuple(ids[start : start + length])))
            start += length
        ref_ids, positions, mask = reference.masked_prefill_inputs(
            ids[:committed], layout, torch.float32
        )
        assert ref_ids[0].tolist() == list(ids)
        kw = {"attention_mask": mask, "position_ids": positions}
    with torch.no_grad():
        out = target.model(torch.tensor([ids]), output_hidden_states=True, **kw)
    states = [out.hidden_states[i] for i in _LAYERS] + [out.hidden_states[-1]]
    return torch.stack(states, 2)[0]


class _Server:
    """A transport doing what extract_hidden_states does: a causal forward of the
    prompt, saving rows from ``dump_from`` (or all of them, as a server without
    ``dump_from``), like ExampleHiddenStatesConnector; with ``branches``, the
    branch prefill forward."""

    def __init__(self, target, tmp_path, honor_dump_from=True):
        self.target, self.tmp_path, self.honor = target, tmp_path, honor_dump_from
        self.requests = []

    def fetch(self, requests):
        out = []
        for prompt, params in requests:
            start = params["dump_from"] if self.honor else 0
            if self.honor == "block":  # SuffixHiddenStatesConnector, block size 4
                start -= start % 4
            self.requests.append((list(prompt), params))
            path = self.tmp_path / f"req{len(self.requests)}.safetensors"
            save_file(
                {
                    "hidden_states": _features(
                        self.target, prompt, params.get("branches")
                    )[start:].contiguous(),
                    "token_ids": torch.tensor(prompt[start:]),
                },
                str(path),
            )
            out.append((str(path), 0.0, 0.0))
        return out


def _client(target, tmp_path, **kw):
    return ExtractedBranchFeatures(
        "http://unused", "m", len(_LAYERS), transport=_Server(target, tmp_path, **kw)
    )


def _oracle(target, sequence, branch):
    """An independent causal forward of ``sequence[:fork] + branch``: its rows."""
    ids = list(sequence[: branch.fork]) + list(branch.token_ids)
    return _features(target, ids)[branch.fork :, : len(_LAYERS)]


_SEQ = [5, 9, 13, 2, 40, 41, 7, 8, 30, 31, 32, 33]
_BRANCHES = [Branch(0, 4, (11, 12)), Branch(1, 7, (50,)), Branch(2, 7, (51, 52, 53))]


@pytest.mark.parametrize("honor_dump_from", [True, False, "block"])
def test_branch_features_equal_independent_forwards(target, tmp_path, honor_dump_from):
    features = _client(target, tmp_path, honor_dump_from=honor_dump_from)
    rows = features(_SEQ, _BRANCHES)
    for branch, got in zip(_BRANCHES, rows, strict=True):
        assert got.shape == (len(branch.token_ids), len(_LAYERS), 32)
        torch.testing.assert_close(got, _oracle(target, _SEQ, branch))
    # one request per branch: the committed prefix then the branch, saved from fork
    assert cast("_Server", features.transport).requests[0] == (
        _SEQ[:4] + [11, 12],
        {"dump_from": 4},
    )
    # dumps were consumed
    assert not list(tmp_path.glob("*.safetensors"))


@pytest.mark.parametrize("honor_dump_from", [True, False, "block"])
def test_masked_branch_features_equal_independent_forwards(
    target, tmp_path, honor_dump_from
):
    features = ExtractedBranchFeatures(
        "http://unused",
        "m",
        len(_LAYERS),
        masked=True,
        transport=_Server(target, tmp_path, honor_dump_from=honor_dump_from),
    )
    rows = features(_SEQ, _BRANCHES)
    for branch, got in zip(_BRANCHES, rows, strict=True):
        torch.testing.assert_close(got, _oracle(target, _SEQ, branch))
    # one request: the committed tokens up to the last fork, then every branch
    prompt, params = cast("_Server", features.transport).requests[0]
    assert len(cast("_Server", features.transport).requests) == 1
    assert prompt == _SEQ[:7] + [11, 12, 50, 51, 52, 53]
    assert params == {"dump_from": 7, "branches": [[4, 2], [7, 1], [7, 3]]}


def test_masked_requests_fit_the_prompt_budget(target, tmp_path):
    # budget 11: [4, 2] + [7, 1] (7 committed + 3), then [7, 3] (7 + 3)
    features = ExtractedBranchFeatures(
        "http://unused",
        "m",
        len(_LAYERS),
        masked=True,
        max_prompt_tokens=11,
        transport=_Server(target, tmp_path),
    )
    rows = features(_SEQ, _BRANCHES)
    for branch, got in zip(_BRANCHES, rows, strict=True):
        torch.testing.assert_close(got, _oracle(target, _SEQ, branch))
    prompts = [prompt for prompt, _ in cast("_Server", features.transport).requests]
    assert prompts == [_SEQ[:7] + [11, 12, 50], _SEQ[:7] + [51, 52, 53]]
    with pytest.raises(ValueError, match="prompt budget"):
        ExtractedBranchFeatures(
            "http://unused",
            "m",
            len(_LAYERS),
            masked=True,
            max_prompt_tokens=8,
            transport=_Server(target, tmp_path),
        )(_SEQ, _BRANCHES)


def _off_by_one(sequence, branch):
    ids = list(sequence[: branch.fork + 1]) + list(branch.token_ids)
    return ids, {"dump_from": branch.fork + 1}


def _sees_later_committed(sequence, branch):
    ids = list(sequence[: branch.fork + 2]) + list(branch.token_ids)
    return ids, {"dump_from": branch.fork + 2}


def _no_prefix(sequence, branch):
    return list(branch.token_ids), {"dump_from": 0}


@pytest.mark.parametrize("broken", [_off_by_one, _sees_later_committed, _no_prefix])
def test_broken_branch_requests_are_detected(target, tmp_path, monkeypatch, broken):
    monkeypatch.setattr(ExtractedBranchFeatures, "_request", staticmethod(broken))
    rows = _client(target, tmp_path)(_SEQ, _BRANCHES)
    differs = [
        not torch.allclose(got, _oracle(target, _SEQ, b), atol=1e-5)
        for b, got in zip(_BRANCHES, rows, strict=True)
    ]
    assert all(differs)


def test_a_dump_of_other_tokens_raises(target, tmp_path, monkeypatch):
    # the server saved rows that are not the branch's (here: from past the fork)
    monkeypatch.setattr(
        ExtractedBranchFeatures,
        "_request",
        staticmethod(
            lambda s, b: (
                list(s[: b.fork]) + list(b.token_ids),
                {"dump_from": b.fork + 1},
            )
        ),
    )
    with pytest.raises(ValueError, match="dump holds"):
        _client(target, tmp_path)(_SEQ, _BRANCHES[:1])


# -- memory attached to a training batch --------------------------------------


def _model():
    torch.manual_seed(0)
    return _fake_verifier_weights(DNeoDraftModel(_tiny_config())).eval()


@pytest.mark.parametrize("max_branches", [64, 2])
def test_simulated_memory_attaches_each_rejection_to_the_next_round(max_branches):
    model = _model()
    inputs = _inputs(model, "cpu", torch.float32, seq_len=32)
    inputs["loss_mask"][0, :6] = 0  # a 6-token prompt
    inputs["position_ids"] = torch.arange(32).view(1, -1)
    hidden_size = model.config.transformer_layer_config.hidden_size
    requests = []

    def features(ids, branches):  # stands in for ExtractedBranchFeatures
        requests.append((ids, branches))
        return [torch.ones(len(b.token_ids), 3, hidden_size) for b in branches]

    sim = SimulatedMemory(features, max_rows=512, max_branches=max_branches)
    out = sim(model, inputs)
    ((ids, branches),) = requests
    assert ids == inputs["input_ids"][0].tolist()
    assert 0 < len(branches) <= max_branches
    assert branches == sorted(branches, key=lambda b: b.fork)
    assert branches[0].fork > 6  # forks after the first anchor (6)
    anchors = out["memory_anchors"]
    real = anchors >= 0
    n = int(real.sum())
    assert n == sum(len(b.token_ids) for b in branches) == sim.stats["sim/memory_rows"]
    # each row belongs to the block anchored at its branch's fork, at its position
    assert anchors[real].tolist() == [b.fork for b in branches for _ in b.token_ids]
    assert out["memory_positions"][0, :n].tolist() == [
        p for b in branches for p in b.positions
    ]
    assert out["memory_hidden_states"].shape == (1, 512, 3 * hidden_size)
    assert sim.stats["sim/al"] >= 1.0
    # the batch then trains with its memory
    _, loss, _ = model(
        **out, max_anchors=8, loss_config=resolve_loss_config("kl_div", "eager")
    )
    assert torch.isfinite(loss)


def test_simulated_rounds_equal_those_of_fully_completed_drafts():
    model = _model()
    inputs = _inputs(model, "cpu", torch.float32, seq_len=32)
    inputs["loss_mask"][0, :6] = 0
    sim = SimulatedMemory(lambda ids, branches: [], max_rows=64)
    # a rollout accepting the first round's drafts: the walk skips anchors
    _, (first,) = model.greedy_drafts(
        inputs["hidden_states"],
        inputs["input_ids"],
        inputs["loss_mask"],
        inputs["document_ids"],
        torch.tensor([6]),
    )
    inputs["input_ids"][0, 7 : 7 + first.numel()] = first
    tokens = inputs["input_ids"][0].tolist()
    documents = sim._documents(inputs["document_ids"], inputs["loss_mask"])
    traces = sim._traces(model, inputs, tokens, documents)
    assert traces[0][0]["accepted"] == first.numel()
    complete = model.greedy_drafts

    def every_anchor_completed(*args, select=None, **kwargs):
        return complete(*args, **kwargs)

    model.greedy_drafts = every_anchor_completed
    assert sim._traces(model, inputs, tokens, documents) == traces


@pytest.mark.parametrize("anchors", ["walk", "sampled"])
def test_lookahead_returns_each_batch_one_call_late_with_its_memory(anchors):
    model = _model()
    hidden_size = model.config.transformer_layer_config.hidden_size

    def batch(seed):
        torch.manual_seed(seed)
        b = _inputs(model, "cpu", torch.float32, seq_len=32)
        b["loss_mask"][0, :6] = 0
        b["position_ids"] = torch.arange(32).view(1, -1)
        return b

    def features(ids, branches):
        return [torch.ones(len(b.token_ids), 3, hidden_size) for b in branches]

    sim = SimulatedMemory(
        features, max_rows=512, max_branches=4, anchors=anchors, lookahead=True
    )
    b1, b2 = batch(1), batch(2)
    first = sim(model, b1)
    assert first is b1  # no memory yet
    assert "memory_anchors" not in first
    second = sim(model, b2)
    assert torch.equal(second["input_ids"], b1["input_ids"])  # b1, a call late
    assert "memory_anchors" in second or sim.stats["sim/memory_rows"] == 0
    if anchors == "sampled":  # one round per sampled anchor, at most 4
        assert sim.stats["sim/rounds"] <= 4


def test_process_transport_against_an_http_stand_in(tmp_path):
    """The real transport (spawned process, asyncio, httpx) against a local HTTP
    server that saves rows from ``dump_from`` as the connector does, and drops the
    first connection without answering (the client retries)."""
    import json  # noqa: PLC0415
    import threading  # noqa: PLC0415
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: PLC0415

    seen = []
    dropped: list = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not dropped:  # a connection closed under the client
                dropped.append(True)
                self.close_connection = True
                return
            prompt, start = body["prompt"], body["kv_transfer_params"]["dump_from"]
            seen.append((self.path, start))
            path = tmp_path / f"d{len(seen)}_{start}.safetensors"
            rows = torch.tensor(prompt, dtype=torch.float32)[:, None, None].expand(
                -1, 3, 4
            )
            save_file(
                {
                    "hidden_states": rows[start:].contiguous(),
                    "token_ids": torch.tensor(prompt[start:]),
                },
                str(path),
            )
            data = json.dumps({"kv_transfer_params": {"hidden_states_path": str(path)}})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data.encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        features = ExtractedBranchFeatures(
            f"http://127.0.0.1:{server.server_port}/v1", "m", 2, timeout=30
        )
        rows = features(_SEQ, _BRANCHES)
    finally:
        server.shutdown()
    assert dropped
    assert sorted(p for p, _ in seen) == ["/v1/completions"] * len(_BRANCHES)
    assert sorted(start for _, start in seen) == sorted(b.fork for b in _BRANCHES)
    for branch, got in zip(_BRANCHES, rows, strict=True):
        want = torch.tensor(branch.token_ids, dtype=torch.float32)[:, None, None]
        torch.testing.assert_close(got, want.expand(-1, 2, 4))
    assert len(features.timings) == len(_BRANCHES)
    assert not list(tmp_path.glob("*.safetensors"))


def test_server_max_model_len_from_models():
    import json  # noqa: PLC0415
    import threading  # noqa: PLC0415
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: PLC0415

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == "/v1/models"
            data = json.dumps(
                {
                    "data": [
                        {"id": "other", "max_model_len": 1},
                        {"id": "m", "max_model_len": 4096},
                    ]
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        assert _server_max_model_len(url, "m", 10) == 4096
    finally:
        server.shutdown()


def test_dead_transport_process_fails_fast():
    from speculators.train.rejection_memory import _ProcessTransport  # noqa: PLC0415

    transport = _ProcessTransport("http://127.0.0.1:9/v1", "m", 1, timeout=600)
    transport._process.terminate()
    transport._process.join()
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="transport process exited"):
        transport.fetch([([1, 2], {"dump_from": 1})])
    assert time.monotonic() - start < 30


def test_no_visited_anchors_is_a_boolean_mask():
    empty = torch.zeros(0, dtype=torch.long)
    keep = _visited(empty, empty, [(0, 1, 8)])
    assert keep.dtype == torch.bool
    assert not (keep & (empty < 3)).numel()

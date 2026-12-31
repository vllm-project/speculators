"""Real, dependency-light tests for the response-regeneration script.

No live model or external service: the script's seams are exercised against
the real downstream ``_preprocess_batch`` and local fake endpoints.
"""

import asyncio
import copy
import json
import time
from importlib import import_module
from typing import Any

import pytest
import typer
from aiohttp import web
from aiohttp.test_utils import TestServer

from speculators.cli.regenerate_responses import (
    _post_chat,
    _primary_identifier,
    _sample_from_response,
    _validate_dataset,
    _worker,
    build_boundary_sample,
    extract_conversation,
    extract_tools,
    load_input_dataset,
    load_seen,
    prepare_row,
    regenerate_conversation,
    regenerate_responses,
)
from speculators.data_generation import vllm_client
from speculators.data_generation.configs import DATASET_CONFIGS, DatasetConfig
from speculators.data_generation.preprocessing import _preprocess_batch
from speculators.data_generation.vllm_client import InvalidResponseError

# `speculators.cli` re-exports the command function under the module's name.
regen_module = import_module("speculators.cli.regenerate_responses")


@pytest.fixture(autouse=True)
def _no_retry_backoff(monkeypatch):
    # with_retries sleeps RETRY_BACKOFF_BASE ** attempt between retries; zero it
    # so the retry tests don't actually sleep.
    monkeypatch.setattr(vllm_client, "RETRY_BACKOFF_BASE", 0)


# ---------------------------------------------------------------------------
# 1. extract_conversation over the real dataset shapes
# ---------------------------------------------------------------------------

# HuggingFaceH4/ultrachat_200k: full conversation in `messages` (role/content).
_ULTRACHAT_ROW = {
    "prompt": "Tell me about photosynthesis.",
    "messages": [
        {"role": "user", "content": "Tell me about photosynthesis."},
        {"role": "assistant", "content": "<original answer to drop>"},
        {"role": "user", "content": "Now summarize it in one line."},
        {"role": "assistant", "content": "<original answer to drop>"},
    ],
}

# A conversation that carries a system prompt (sharegpt / open-perfectblend style).
_SYSTEM_PROMPTED_ROW = {
    "conversations": [
        {"from": "system", "value": "You are a terse assistant."},
        {"from": "human", "value": "Hi"},
        {"from": "gpt", "value": "<original answer to drop>"},
    ],
}

# Magpie-Pro carries BOTH a scalar `instruction` and a `conversations` list.
_MAGPIE_ROW = {
    "instruction": "Solve 2+2.",
    "response": "4",
    "conversations": [
        {"from": "human", "value": "Solve 2+2."},
        {"from": "gpt", "value": "4"},
    ],
}

# mlabonne/open-perfectblend: `conversations` (from/value), genuinely multi-turn.
_OPEN_PERFECTBLEND_ROW = {
    "source": "blend",
    "conversations": [
        {"from": "human", "value": "h1"},
        {"from": "gpt", "value": "g1"},
        {"from": "human", "value": "h2"},
        {"from": "gpt", "value": "g2"},
    ],
}

# openai/gsm8k: no conversation field; only a scalar prompt column.
_GSM8K_ROW = {"question": "What is 6*7?", "answer": "42"}


_EXTRACT_CASES = [
    pytest.param(
        _ULTRACHAT_ROW,
        "prompt",
        [
            {"role": "user", "content": "Tell me about photosynthesis."},
            {"role": "user", "content": "Now summarize it in one line."},
        ],
        id="ultrachat_messages_multiturn_drops_assistant",
    ),
    pytest.param(
        _SYSTEM_PROMPTED_ROW,
        "prompt",
        [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Hi"},
        ],
        id="system_prompt_preserved",
    ),
    pytest.param(
        _MAGPIE_ROW,
        "instruction",
        [{"role": "user", "content": "Solve 2+2."}],
        id="magpie_uses_conversations_not_instruction",
    ),
    pytest.param(
        _OPEN_PERFECTBLEND_ROW,
        "missing_field",
        [
            {"role": "user", "content": "h1"},
            {"role": "user", "content": "h2"},
        ],
        id="open_perfectblend_from_value_multiturn",
    ),
    pytest.param(
        _GSM8K_ROW,
        "question",
        [{"role": "user", "content": "What is 6*7?"}],
        id="gsm8k_single_prompt_fallback",
    ),
    pytest.param(
        {"messages": [], "prompt": "fallback prompt"},
        "prompt",
        [{"role": "user", "content": "fallback prompt"}],
        id="empty_messages_falls_back_to_prompt",
    ),
    pytest.param(
        {"prompt": [{"role": "assistant", "content": "old answer"}]},
        "prompt",
        [],
        id="message_list_prompt_without_user_skipped",
    ),
    pytest.param(
        {"messages": ["not-a-dict", {"role": "user", "content": "ok"}]},
        "prompt",
        [{"role": "user", "content": "ok"}],
        id="non_dict_turn_element_skipped",
    ),
    pytest.param(
        {"conversations": [{"role": "user", "content": "c1"}]},
        "prompt",
        [{"role": "user", "content": "c1"}],
        id="conversations_role_content_schema",
    ),
    pytest.param(
        {"messages": [{"role": "system", "content": "S"}], "prompt": "P"},
        "prompt",
        [{"role": "system", "content": "S"}, {"role": "user", "content": "P"}],
        id="system_only_falls_back_to_prompt",
    ),
    pytest.param(
        {
            "messages": [
                {"role": "developer", "content": "You are a coding tutor."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "<original answer to drop>"},
            ]
        },
        "prompt",
        [
            {"role": "developer", "content": "You are a coding tutor."},
            {"role": "user", "content": "Hello"},
        ],
        id="developer_prompt_preserved",
    ),
    pytest.param(
        {
            "conversations": [
                {"from": "developer", "value": "Be concise."},
                {"from": "human", "value": "Hi"},
                {"from": "gpt", "value": "<original answer to drop>"},
            ]
        },
        "prompt",
        [
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
        ],
        id="developer_from_value_preserved",
    ),
    pytest.param(
        {"messages": [{"role": "developer", "content": "D"}], "prompt": "P"},
        "prompt",
        [{"role": "developer", "content": "D"}, {"role": "user", "content": "P"}],
        id="developer_only_falls_back_to_prompt",
    ),
    pytest.param(
        {
            "messages": [
                {"role": "user", "content": ""},
                {"role": "user", "content": "u"},
            ]
        },
        "prompt",
        [{"role": "user", "content": "u"}],
        id="empty_content_turn_skipped",
    ),
]


@pytest.mark.parametrize(("row", "prompt_field", "expected"), _EXTRACT_CASES)
def test_extract_conversation_turns(row, prompt_field, expected):
    assert extract_conversation(row, prompt_field)[0] == expected


def test_extract_conversation_no_usable_input_returns_empty():
    # No conversation field and no prompt_field value -> nothing to regenerate.
    assert extract_conversation({"answer": "orphan"}, "question")[0] == []


# ---------------------------------------------------------------------------
# 2. The generation boundary is the loss mask; speculator-format rows pass through.
# ---------------------------------------------------------------------------


def test_build_boundary_sample_is_the_mask():
    input_ids, loss_mask = build_boundary_sample([10, 11, 12, 13], [20, 21, 22])
    assert input_ids == [10, 11, 12, 13, 20, 21, 22]
    assert loss_mask == [0, 0, 0, 0, 1, 1, 1]


def test_pretokenized_rows_pass_through_preprocessing():
    # A speculator-format regeneration row reaches training already masked: no
    # processor, no re-masking, and the review-only `conversations` field is
    # dropped.
    input_ids, loss_mask = build_boundary_sample([10, 11, 12], [20, 21])
    out = _preprocess_batch(
        {
            "input_ids": [input_ids],
            "loss_mask": [loss_mask],
            "conversations": [[{"role": "user", "content": "2+2?"}]],
        },
        is_multimodal=False,  # passthrough returns before this is read
        max_length=2048,
        render_endpoint=None,
    )
    assert out["input_ids"][0].tolist() == input_ids
    assert out["loss_mask"][0].tolist() == loss_mask
    assert "conversations" not in out


def test_pretokenized_passthrough_truncates_and_filters():
    # Truncation can cut the completion span away (all-zero mask); such a row must
    # be dropped by minimum_valid_tokens, like the tokenized path.
    kept = build_boundary_sample([1, 2], [3, 4])  # fits max_length=4
    cut = build_boundary_sample([1, 2, 3, 4], [5, 6])  # completion truncated off
    out = _preprocess_batch(
        {"input_ids": [kept[0], cut[0]], "loss_mask": [kept[1], cut[1]]},
        is_multimodal=False,  # passthrough returns before this is read
        max_length=4,
        render_endpoint=None,
        minimum_valid_tokens=1,
    )
    assert [t.tolist() for t in out["input_ids"]] == [[1, 2, 3, 4]]
    assert [m.tolist() for m in out["loss_mask"]] == [[0, 0, 1, 1]]


def test_pretokenized_passthrough_rejects_length_mismatch():
    # The passthrough accepts rows from any dataset carrying both columns. A row
    # whose mask is shorter than its ids must fail loudly here: the collator packs
    # each key independently, so it would otherwise shift the mask silently.
    with pytest.raises(ValueError, match="shape mismatch"):
        _preprocess_batch(
            {"input_ids": [[1, 2, 3, 4, 5]], "loss_mask": [[0, 0, 1]]},
            is_multimodal=False,  # passthrough returns before this is read
            max_length=2048,
            render_endpoint=None,
        )


# ---------------------------------------------------------------------------
# 3. Stable resume identity.
#
# The prior resume keyed rows on ``uuid or idx`` (idx = streaming enumeration
# index), which is unstable across --limit/--language-filter/order changes and
# never matched the emitted output. A conversation now fans out to one row per
# target generation, so the row ``id`` is generation-suffixed and cannot itself
# be the resume key; each row carries the conversation's ``primary_id`` for that.
# ---------------------------------------------------------------------------


def test_primary_identifier_prefers_explicit_id_over_uuid():
    assert _primary_identifier({"id": "abc", "uuid": "zzz"}) == "abc"


def test_primary_identifier_uuid_when_no_id():
    assert _primary_identifier({"uuid": "u1"}) == "u1"


def test_primary_identifier_ignores_empty_values():
    # An empty-string id is not "present"; resolution falls through to uuid.
    assert _primary_identifier({"id": "", "uuid": "u"}) == "u"


def test_primary_identifier_falls_back_to_content_hash():
    # No explicit id/uuid -> deterministic content hash. Nested metadata ids are
    # intentionally not consulted (the inputs that need this have no id at all).
    row = {"question": "What is 6*7?", "answer": "42"}
    reordered = {"answer": "42", "question": "What is 6*7?"}
    pid = _primary_identifier(row)

    assert pid.startswith("hash_")
    # Same content, different key order -> same key (JSON is sorted).
    assert _primary_identifier(reordered) == pid
    # Different content -> different key.
    assert _primary_identifier({"question": "other"}) != pid
    # A nested metadata id is not used as a source.
    assert _primary_identifier({"metadata": {"sample_id": 7}}).startswith("hash_")


def test_load_seen_missing_file_returns_empty(tmp_path):
    assert load_seen(str(tmp_path / "nope.jsonl")) == set()


def test_load_seen_reads_id_and_skips_malformed_lines(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text(
        "not json\n" + json.dumps({"id": "P"}) + "\n",
        encoding="utf-8",
    )
    assert load_seen(str(out)) == {"P"}


def test_load_seen_ignores_rows_without_id(tmp_path):
    # A record without a top-level id contributes no resume key.
    out = tmp_path / "out.jsonl"
    out.write_text(
        json.dumps({"conversations": [], "metadata": {"idx": 3}}) + "\n",
        encoding="utf-8",
    )
    assert load_seen(str(out)) == set()


def test_resume_roundtrip_hash_only_row(tmp_path):
    # A row with no explicit id resolves to a content hash; the written output
    # stores that hash as the top-level id, and load_seen must recover it so a
    # re-run skips the row. This is the exact case the old resume missed.
    row = {"question": "What is 6*7?", "answer": "42"}
    primary_id = _primary_identifier(row)

    out = tmp_path / "out.jsonl"
    out.write_text(
        json.dumps(
            {
                "id": primary_id,
                "conversations": [],
                "metadata": {"idx": 0},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert primary_id in load_seen(str(out))


# ---------------------------------------------------------------------------
# 4. Retry / backoff around a single request.
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, *, ok, status, text, payload):
        self.ok = ok
        self.status = status
        self._text = text
        self._payload = payload

    async def text(self):
        return self._text

    async def json(self):
        return self._payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeSession:
    """Minimal aiohttp.ClientSession stand-in: hands out queued responses."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def post(self, endpoint, json):
        self.calls += 1
        return self._responses.pop(0)


def test_post_chat_retries_transient_failure_then_succeeds():
    ok_payload = {"choices": [{"message": {"content": "hi"}}]}
    session = _FakeSession(
        [
            _FakeResponse(ok=False, status=503, text="busy", payload={}),
            _FakeResponse(ok=False, status=503, text="busy", payload={}),
            _FakeResponse(ok=True, status=200, text="", payload=ok_payload),
        ]
    )

    async def scenario():
        return await _post_chat(
            session,
            "http://x/v1/chat/completions",
            {"model": "m"},
            max_retries=3,
        )

    assert asyncio.run(scenario()) == ok_payload
    assert session.calls == 3


def test_post_chat_raises_after_exhausting_retries():
    session = _FakeSession(
        [_FakeResponse(ok=False, status=500, text="err", payload={}) for _ in range(3)]
    )

    async def scenario():
        with pytest.raises(RuntimeError, match="HTTP 500"):
            await _post_chat(
                session,
                "http://x/v1/chat/completions",
                {"model": "m"},
                max_retries=2,
            )

    asyncio.run(scenario())
    assert session.calls == 3


def test_post_chat_fails_fast_on_permanent_status():
    # A permanent (non-transient) status raises InvalidResponseError, which
    # with_retries never retries: one attempt only.
    session = _FakeSession(
        [_FakeResponse(ok=False, status=404, text="nope", payload={})]
    )

    async def scenario():
        with pytest.raises(InvalidResponseError, match="HTTP 404"):
            await _post_chat(
                session,
                "http://x/v1/chat/completions",
                {"model": "m"},
                max_retries=3,
            )

    asyncio.run(scenario())
    assert session.calls == 1


# ---------------------------------------------------------------------------
# 5. worker() end to end over a fake endpoint.
# ---------------------------------------------------------------------------


class _Args:
    model = "m"
    max_tokens = 16
    max_retries = 0
    sampling_params: dict[str, Any] = {}


class _NullProgress:
    def set_postfix(self, ordered_dict=None, **kwargs): ...
    def update(self, n): ...


_TWO_TURN_ITEM = {
    "idx": 41,
    "primary_id": "conv-abc",
    "turns": [
        {"role": "user", "content": "2+2?"},
        {"role": "user", "content": "3+3?"},
    ],
}


def _ok(prompt_token_ids, completion_token_ids, text):
    payload = {
        "choices": [
            {
                "message": {"content": text},
                "token_ids": completion_token_ids,
                "finish_reason": "stop",
            }
        ],
        "prompt_token_ids": prompt_token_ids,
    }
    return _FakeResponse(ok=True, status=200, text="", payload=payload)


def _run_worker(responses, tmp_path, stem):
    out_path, err_path = tmp_path / f"{stem}.jsonl", tmp_path / f"{stem}.errors.jsonl"

    async def scenario(out_fh, err_fh):
        queue: asyncio.Queue = asyncio.Queue()
        await queue.put(_TWO_TURN_ITEM)
        await queue.put(None)
        stats = {
            "ok": 0,
            "errors": 0,
            "truncated": 0,
            "requests": 0,
            "completion_tokens": 0,
            "total_request_s": 0.0,
            "start_time": time.perf_counter(),
        }
        await _worker(
            _FakeSession(responses),  # type: ignore[arg-type]  # fake stands in for ClientSession
            queue,
            model=_Args.model,
            max_tokens=_Args.max_tokens,
            endpoint="http://x/v1/chat/completions",
            sampling_params=_Args.sampling_params,
            max_retries=_Args.max_retries,
            out_fh=out_fh,
            err_fh=err_fh,
            progress=_NullProgress(),
            stats=stats,
            detokenize=_detok,
        )
        return stats

    with (
        out_path.open("w", encoding="utf-8") as out_fh,
        err_path.open("w", encoding="utf-8") as err_fh,
    ):
        stats = asyncio.run(scenario(out_fh, err_fh))
    return stats, out_path, err_path


def test_worker_row_identity_and_all_or_nothing_writes(tmp_path):
    # Two assistant turns -> two rows. `primary_id` is the queue item's stable id
    # (never the streaming `idx`); `id` is that id plus a generation suffix; and
    # resume keys on the former, so a re-run of this conversation is skipped.
    stats, out_path, _ = _run_worker(
        [_ok([1, 2], [3, 4], "four"), _ok([1, 2, 3, 4, 5], [6], "six")],
        tmp_path,
        "ok",
    )
    assert stats["ok"] == 1
    assert stats["errors"] == 0
    assert stats["truncated"] == 0
    assert stats["requests"] > 0
    assert stats["total_request_s"] > 0.0
    rows = [json.loads(line) for line in out_path.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["conv-abc_gen0", "conv-abc_gen1"]
    assert {r["primary_id"] for r in rows} == {"conv-abc"}
    # The boundary is the mask: prompt 0s then completion 1s.
    assert rows[0]["input_ids"] == [1, 2, 3, 4]
    assert rows[0]["loss_mask"] == [0, 0, 1, 1]
    assert load_seen(str(out_path)) == {"conv-abc"}

    # Turn 2 fails: turn 1's sample is discarded rather than half-written, which
    # is what lets load_seen treat one row as a finished conversation.
    stats, out_path, err_path = _run_worker(
        [
            _ok([1, 2], [3, 4], "four"),
            _FakeResponse(ok=False, status=404, text="nope", payload={}),
        ],
        tmp_path,
        "fail",
    )
    assert stats["ok"] == 0
    assert stats["errors"] == 1
    assert stats["truncated"] == 0
    assert out_path.read_text() == ""
    assert load_seen(str(out_path)) == set()
    error = json.loads(err_path.read_text())
    assert error["id"] == "conv-abc"
    # The failed conversation still reports the row it had completed.
    assert error["metadata"]["generations_completed"] == 1


# ---------------------------------------------------------------------------
# 3. Tool-call regeneration: tools/results are carried in, tool-call tokens are
#    regenerated on-policy, and cached results are spliced back positionally.
# ---------------------------------------------------------------------------


def _tool_call(call_id="call_1", name="get_weather", arguments='{"city": "Tokyo"}'):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _response(
    *, prompt_token_ids, token_ids, content=None, tool_calls=None, finish="stop"
):
    """A vLLM chat-completion response with ``return_token_ids`` populated."""
    return {
        "choices": [
            {
                "message": {"content": content, "tool_calls": tool_calls},
                "finish_reason": finish,
                "token_ids": token_ids,
            }
        ],
        "prompt_token_ids": prompt_token_ids,
        "usage": {"completion_tokens": len(token_ids)},
    }


def _detok(token_ids):
    """Test stand-in for ``tokenizer.decode`` -- deterministic and readable."""
    return " ".join(str(t) for t in token_ids)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint_path", ["/v1", "/v1/", "/v1/chat/completions"])
async def test_regenerate_responses_accepts_api_base_url(
    tmp_path, monkeypatch, endpoint_path
):
    async def list_models(_request):
        return web.json_response({"data": [{"id": "test-model"}]})

    async def complete(request):
        payload = await request.json()
        assert payload["model"] == "test-model"
        return web.json_response(
            _response(prompt_token_ids=[1, 2], token_ids=[3], content="answer")
        )

    module = import_module(regenerate_responses.__module__)
    monkeypatch.setattr(module, "build_detokenizer", lambda _: _detok)
    dataset = tmp_path / "prompts.jsonl"
    await asyncio.to_thread(
        dataset.write_text, '{"prompt": "Hello"}\n', encoding="utf-8"
    )
    output = tmp_path / "responses.jsonl"
    app = web.Application()
    app.router.add_get("/proxy/v1/models", list_models)
    app.router.add_post("/proxy/v1/chat/completions", complete)
    async with TestServer(app) as server:
        await asyncio.to_thread(
            regenerate_responses,
            endpoint=str(server.make_url(f"/proxy{endpoint_path}")),
            dataset=str(dataset),
            outfile=str(output),
            max_retries=0,
        )
    contents = await asyncio.to_thread(output.read_text, encoding="utf-8")
    assert json.loads(contents)["input_ids"] == [1, 2, 3]


def _fake_post(responses):
    """A post_fn returning canned responses in order and recording sent payloads."""
    sent = []

    async def post(payload):
        sent.append(copy.deepcopy(payload))
        return responses[len(sent) - 1]

    return post, sent


def _regen(
    item,
    responses,
    *,
    model="m",
    max_tokens=64,
    endpoint="ep",
    sampling_params=None,
    reasoning_effort=None,
    temperature=None,
):
    post, sent = _fake_post(responses)
    samples: list = []
    truncated = asyncio.run(
        regenerate_conversation(
            post,
            item,
            model=model,
            max_tokens=max_tokens,
            endpoint=endpoint,
            sampling_params=sampling_params or {},
            samples=samples,
            detokenize=_detok,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
        )
    )
    return samples, truncated, sent


# --- ingestion: tools + tool results carried out of the raw row ---


def test_extract_tools_passthrough_and_json_string():
    tools = [{"type": "function", "function": {"name": "f"}}]
    # A list passes through; a JSON-string column (the Hermes shape) is decoded.
    assert extract_tools({"tools": tools}) == tools
    assert extract_tools({"tools": json.dumps(tools)}) == tools
    # Absent / empty -> None (tool-free datasets unchanged).
    assert extract_tools({"prompt": "hi"}) is None
    assert extract_tools({"tools": []}) is None


def test_extract_tools_raises_when_declared_but_unusable():
    # A row that advertises a tools field we cannot read as a list must fail
    # loud, not silently regenerate tool-free.
    with pytest.raises(ValueError):
        extract_tools({"tools": {"name": "f"}})  # present but not a list
    with pytest.raises(ValueError):
        extract_tools({"tools": "not json"})  # present but not a list
    # Absent or explicitly empty stays tool-free.
    assert extract_tools({}) is None
    assert extract_tools({"tools": []}) is None
    assert extract_tools({"tools": ""}) is None


def test_extract_conversation_collects_ordered_results():
    # role=tool results without a <tool_response> wrapper -> content, no names.
    row = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "tool_calls": [_tool_call()]},
            {"role": "tool", "content": "r1"},
            {"role": "user", "content": "q2"},
            {"role": "tool", "content": "r2"},
        ]
    }
    assert extract_conversation(row, None)[1] == [("r1", []), ("r2", [])]
    # from/value schema (the Hermes shape), non-dict elements skipped.
    conv = {
        "conversations": [
            {"from": "human", "value": "q"},
            "x",
            {"from": "tool", "value": "r"},
        ]
    }
    assert extract_conversation(conv, None)[1] == [("r", [])]
    # Tool-free row -> no results.
    only_user = {"messages": [{"role": "user", "content": "q"}]}
    assert extract_conversation(only_user, None)[1] == []


def test_extract_conversation_pairs_hermes_results_with_tool_names():
    # Hermes shape: the tool turn's <tool_response> embeds the answering tool's
    # name, which the result carries for the splice name-match guard.
    row = {
        "conversations": [
            {"from": "system", "value": "sys"},
            {"from": "human", "value": "weather?"},
            {"from": "gpt", "value": '<tool_call>{"name": "get_weather"}</tool_call>'},
            {
                "from": "tool",
                "value": '<tool_response>\n{"name": "get_weather", "content": "15C"}\n'
                "</tool_response>",
            },
            {"from": "gpt", "value": "It is 15C."},
        ]
    }
    turns, results = extract_conversation(row, None)
    assert turns == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "weather?"},
    ]
    assert len(results) == 1
    content, names = results[0]
    assert names == ["get_weather"]
    assert "<tool_response>" in content


# --- per-response validation guards (the empty-content-is-a-tool-call bug fix) ---


def test_sample_from_response_keeps_reasoning_cutoff_length_truncation():
    """Thinking-only output cut by max_tokens is kept, flagged reasoning_cutoff."""

    resp = {
        "choices": [
            {
                "message": {"content": None, "reasoning": "let me think..."},
                "finish_reason": "length",
                "token_ids": [7, 8],
            }
        ],
        "prompt_token_ids": [1, 2, 3],
        "usage": {"completion_tokens": 2},
    }
    sample, assistant_msg, tool_calls = _sample_from_response(
        resp,
        detokenize=_detok,
        conv_id="c",
        sample_index=0,
        idx=0,
        endpoint="ep",
        sampling_params={},
    )

    assert sample["metadata"]["reasoning_cutoff"] is True
    assert sample["loss_mask"] == [0, 0, 0, 1, 1]
    # The reasoning text keeps the multi-turn prefix coherent.
    assert assistant_msg == {"role": "assistant", "content": "let me think..."}
    assert tool_calls is None


def test_sample_from_response_still_rejects_reasoning_without_truncation():
    """Empty content with finish=stop stays an error (nothing usable)."""

    resp = {
        "choices": [
            {
                "message": {"content": None, "reasoning": "partial thought"},
                "finish_reason": "stop",
                "token_ids": [7, 8],
            }
        ],
        "prompt_token_ids": [1, 2, 3],
        "usage": {"completion_tokens": 2},
    }
    with pytest.raises(ValueError, match="empty assistant generation"):
        _sample_from_response(
            resp,
            detokenize=_detok,
            conv_id="c",
            sample_index=0,
            idx=0,
            endpoint="ep",
            sampling_params={},
        )


def test_sample_from_response_rejects_empty_and_missing_token_ids():
    # Neither content nor tool_calls -> empty generation.
    with pytest.raises(ValueError, match="empty assistant generation"):
        _sample_from_response(
            _response(prompt_token_ids=[1], token_ids=[2], content=None),
            detokenize=_detok,
            conv_id="c",
            sample_index=0,
            idx=0,
            endpoint="ep",
            sampling_params={},
        )
    # Content present but the endpoint returned no token ids.
    bad = {
        "choices": [{"message": {"content": "hi"}, "token_ids": []}],
        "prompt_token_ids": [],
    }
    with pytest.raises(ValueError, match="return_token_ids"):
        _sample_from_response(
            bad,
            detokenize=_detok,
            conv_id="c",
            sample_index=0,
            idx=0,
            endpoint="ep",
            sampling_params={},
        )


# --- the tool-call loop: splice, truncate, and the unchanged plain path ---


def test_sampling_params_reach_the_request_and_metadata():
    item = {"idx": 0, "primary_id": "u", "turns": [{"role": "user", "content": "hi"}]}
    responses = [_response(prompt_token_ids=[1, 2], token_ids=[3], content="hello")]
    # `max_tokens` is ours to own: a user-supplied value must not win.
    params = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 1}
    samples, _, sent = _regen(item, responses, max_tokens=64, sampling_params=params)

    assert sent[0]["temperature"] == 0.6
    assert sent[0]["top_p"] == 0.95
    assert sent[0]["max_tokens"] == 64
    # Recorded for reproducibility of the generated row.
    assert samples[0]["metadata"]["sampling_params"] == params


def test_reasoning_effort_reaches_request_and_metadata():
    item = {"idx": 0, "primary_id": "u", "turns": [{"role": "user", "content": "hi"}]}
    responses = [_response(prompt_token_ids=[1, 2], token_ids=[3], content="hello")]
    params = {"temperature": 0.6}
    samples, _, sent = _regen(
        item, responses, sampling_params=params, reasoning_effort="high"
    )

    assert sent[0]["reasoning_effort"] == "high"
    assert samples[0]["metadata"]["sampling_params"] == {
        "temperature": 0.6,
        "reasoning_effort": "high",
    }


def test_reasoning_effort_absent_by_default():
    item = {"idx": 0, "primary_id": "u", "turns": [{"role": "user", "content": "hi"}]}
    responses = [_response(prompt_token_ids=[1, 2], token_ids=[3], content="hello")]
    samples, _, sent = _regen(item, responses)

    assert "reasoning_effort" not in sent[0]
    assert "reasoning_effort" not in samples[0]["metadata"]["sampling_params"]


def test_temperature_reaches_request_and_metadata():
    item = {"idx": 0, "primary_id": "u", "turns": [{"role": "user", "content": "hi"}]}
    responses = [_response(prompt_token_ids=[1, 2], token_ids=[3], content="hello")]
    params = {"top_p": 0.95}
    samples, _, sent = _regen(item, responses, sampling_params=params, temperature=0.6)

    assert sent[0]["temperature"] == 0.6
    assert samples[0]["metadata"]["sampling_params"] == {
        "top_p": 0.95,
        "temperature": 0.6,
    }


def test_temperature_absent_by_default():
    item = {"idx": 0, "primary_id": "u", "turns": [{"role": "user", "content": "hi"}]}
    responses = [_response(prompt_token_ids=[1, 2], token_ids=[3], content="hello")]
    samples, _, sent = _regen(item, responses)

    assert "temperature" not in sent[0]
    assert "temperature" not in samples[0]["metadata"]["sampling_params"]


def test_temperature_and_reasoning_effort_both_recorded():
    item = {"idx": 0, "primary_id": "u", "turns": [{"role": "user", "content": "hi"}]}
    responses = [_response(prompt_token_ids=[1, 2], token_ids=[3], content="hello")]
    samples, _, sent = _regen(item, responses, reasoning_effort="high", temperature=0.8)

    assert sent[0]["reasoning_effort"] == "high"
    assert sent[0]["temperature"] == 0.8
    assert samples[0]["metadata"]["sampling_params"] == {
        "reasoning_effort": "high",
        "temperature": 0.8,
    }


def test_regenerate_plain_conversation_is_unchanged_and_sends_no_tools():
    item = {"idx": 0, "primary_id": "u", "turns": [{"role": "user", "content": "hi"}]}
    responses = [_response(prompt_token_ids=[1, 2], token_ids=[3], content="hello")]
    samples, truncated, sent = _regen(item, responses)

    assert not truncated
    assert len(samples) == 1
    assert samples[0]["metadata"]["is_tool_call"] is False
    # Tool-free path must not advertise tools to the endpoint.
    assert "tools" not in sent[0]


def test_regenerate_conversation_preserves_developer_prefix():
    item = {
        "idx": 0,
        "primary_id": "dev0",
        "turns": [
            {"role": "developer", "content": "You are a coding tutor."},
            {"role": "user", "content": "Hello"},
            {"role": "developer", "content": "Be terse."},
            {"role": "user", "content": "Bye"},
        ],
    }
    responses = [
        _response(prompt_token_ids=[1, 2], token_ids=[3], content="Hi!"),
        _response(prompt_token_ids=[1, 2, 3, 4, 5], token_ids=[6], content="Done."),
    ]
    samples, truncated, sent = _regen(item, responses)

    assert not truncated
    assert len(samples) == 2
    assert len(sent) == 2
    assert sent[0]["messages"] == [
        {"role": "developer", "content": "You are a coding tutor."},
        {"role": "user", "content": "Hello"},
    ]
    assert sent[1]["messages"] == [
        {"role": "developer", "content": "You are a coding tutor."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
        {"role": "developer", "content": "Be terse."},
        {"role": "user", "content": "Bye"},
    ]


def test_regenerate_splices_cached_result_after_regenerated_call():
    item = {
        "idx": 1,
        "primary_id": "u1",
        "turns": [{"role": "user", "content": "weather?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        "tool_results": [("15C", ["get_weather"])],
    }
    responses = [
        _response(  # target regenerates a tool call (empty content)
            prompt_token_ids=[1, 2],
            token_ids=[3, 4],
            tool_calls=[_tool_call(call_id="call_1")],
            finish="tool_calls",
        ),
        _response(  # target's final answer, conditioned on prompt+call+result
            prompt_token_ids=[1, 2, 3, 4, 5, 6],
            token_ids=[7, 8],
            content="It is 15C.",
        ),
    ]
    samples, truncated, sent = _regen(item, responses)

    assert not truncated
    assert len(samples) == 2
    # Row 0 is the on-policy tool call: its generated tokens get loss_mask 1.
    assert samples[0]["loss_mask"] == [0, 0, 1, 1]
    assert samples[0]["metadata"]["is_tool_call"] is True
    # The second request replays the regenerated call and the spliced cached result.
    assert sent[0]["tool_choice"] == "auto"
    assert sent[1]["messages"][-2]["tool_calls"] == [_tool_call(call_id="call_1")]
    assert sent[1]["messages"][-1] == {
        "role": "tool",
        "content": "15C",
        "tool_call_id": "call_1",
    }


@pytest.mark.parametrize(
    ("tool_calls", "tool_results"),
    [
        ([_tool_call()], []),  # no cached result left to splice
        # parallel call: no 1:1 pairing (result shape is (content, names))
        ([_tool_call("a"), _tool_call("b")], [("r", [])]),
    ],
    ids=["no_cached_result", "parallel_calls"],
)
def test_regenerate_truncates_but_keeps_committed_call_row(tool_calls, tool_results):
    item = {
        "idx": 2,
        "primary_id": "u",
        "turns": [{"role": "user", "content": "q"}],
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_results": tool_results,
    }
    responses = [
        _response(
            prompt_token_ids=[1],
            token_ids=[2],
            tool_calls=tool_calls,
            finish="tool_calls",
        )
    ]
    samples, truncated, sent = _regen(item, responses)

    assert truncated
    assert len(samples) == 1  # committed tool-call row kept; continuation stopped
    assert len(sent) == 1  # no follow-up request once we cannot continue coherently


def test_regenerate_truncates_on_tool_name_mismatch():
    # The cached result answers `get_weather`; the target regenerates a call for
    # a different tool, so it cannot be spliced coherently -> truncate.
    item = {
        "idx": 3,
        "primary_id": "u",
        "turns": [{"role": "user", "content": "q"}],
        "tools": [{"type": "function", "function": {"name": "get_time"}}],
        "tool_results": [("<tool_response>15C</tool_response>", ["get_weather"])],
    }
    responses = [
        _response(
            prompt_token_ids=[1],
            token_ids=[2],
            tool_calls=[_tool_call(call_id="c", name="get_time")],
            finish="tool_calls",
        )
    ]
    samples, truncated, sent = _regen(item, responses)

    assert truncated
    assert len(samples) == 1  # the committed call row is kept
    assert len(sent) == 1  # no splice, no follow-up request


# ---------------------------------------------------------------------------
# 6. Every text-only shared-registry preset works in on-policy regeneration.
# ---------------------------------------------------------------------------


def test_prepare_row_normalizes_like_off_policy():
    # nemotron rows only become extractable through the preset's normalize_fn.
    row = {
        "input": [{"role": "user", "content": "Hi"}],
        "output": "<original answer to drop>",
    }
    result = prepare_row(row, DATASET_CONFIGS["nemotron"])
    assert result is not None
    _, turns, _ = result
    assert turns == [{"role": "user", "content": "Hi"}]


def test_prepare_row_applies_filter_fn():
    config = DatasetConfig(
        name="t",
        hf_path="t",
        split="train",
        filter_fn=lambda row: row["keep"],
    )
    row = {"keep": False, "conversations": [{"role": "user", "content": "Hi"}]}
    assert prepare_row(row, config) is None
    result = prepare_row(row | {"keep": True}, config)
    assert result is not None
    _, turns, _ = result
    assert turns == [{"role": "user", "content": "Hi"}]


def test_prepare_row_merges_normalize_output_over_raw_row():
    # HF map merges columns: normalize output must not clobber the raw fallback.
    config = DatasetConfig(
        name="t",
        hf_path="t",
        split="train",
        normalize_fn=lambda row: {"conversations": []},
        prompt_field="prompt",
    )
    result = prepare_row({"prompt": "Hi"}, config)
    assert result is not None
    _, turns, _ = result
    assert turns == [{"role": "user", "content": "Hi"}]


def test_dataset_choice_rejects_multimodal_with_a_reason():
    with pytest.raises(typer.BadParameter, match="does not support images"):
        _validate_dataset("sharegpt4v_coco")
    assert _validate_dataset("ultrachat") == "ultrachat"


def test_validate_dataset_accepts_local_file(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.touch()
    assert _validate_dataset(str(path)) == str(path)


def test_validate_dataset_rejects_missing_or_unsupported_file(tmp_path):
    with pytest.raises(typer.BadParameter, match="not a supported dataset"):
        _validate_dataset("prompts.txt")
    with pytest.raises(typer.BadParameter, match="does not exist"):
        _validate_dataset(str(tmp_path / "missing.jsonl"))


@pytest.mark.parametrize(
    ("filename", "data"),
    [
        pytest.param(
            "prompts.jsonl",
            {"prompt": [{"role": "user", "content": "local prompt"}]},
            id="jsonl-message-list-prompt",
        ),
        pytest.param(
            "prompts.jsonl",
            {"prompt": "local prompt"},
            id="jsonl-string-prompt",
        ),
        pytest.param(
            "prompts.json",
            [{"prompt": "local prompt"}],
            id="json-string-prompt",
        ),
    ],
)
def test_load_input_dataset_from_local_file(tmp_path, filename, data):
    path = tmp_path / filename
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")

    config, dataset, split = load_input_dataset(str(path), None, None)
    assert (config.name, config.prompt_field, split) == ("prompts", "prompt", "train")
    prepared = prepare_row(next(iter(dataset)), config)
    assert prepared is not None
    assert prepared[1] == [{"role": "user", "content": "local prompt"}]


def test_tools_and_results_are_read_from_the_normalized_row():
    # Under a normalize_fn preset the conversation only appears in `messages`
    # after normalization; reading tools off the raw row regenerates tool-free.
    config = DatasetConfig(
        name="toolcalls",
        hf_path="t",
        split="train",
        normalize_fn=lambda row: {"messages": row["input"]},
    )
    row = {
        "input": [
            {"role": "user", "content": "weather in Tokyo?"},
            {"role": "tool", "content": "sunny"},
        ],
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
    }

    result = prepare_row(row, config)
    assert result is not None
    normalized, _, tool_results = result

    assert extract_tools(normalized) == [
        {"type": "function", "function": {"name": "get_weather"}}
    ]
    assert tool_results == [("sunny", [])]
    # the raw row hides the conversation behind `input`: results would be lost
    assert extract_conversation(row, None)[1] == []


@pytest.mark.parametrize("prompt", ["P", "", None, []])
@pytest.mark.parametrize("schema", ["messages", "conversations"])
def test_instruction_fallback_preserves_roles_and_discards_tool_results(prompt, schema):
    messages = [
        {"role": "system", "content": "S"},
        {"role": "developer", "content": "D"},
        {"role": "assistant", "content": "old"},
        {"role": "tool", "content": "stale"},
    ]
    if schema == "conversations":
        messages = [{"from": m["role"], "value": m["content"]} for m in messages]
    turns, results = extract_conversation(
        {schema: messages, "prompt": prompt}, "prompt"
    )
    expected = (
        [
            {"role": "system", "content": "S"},
            {"role": "developer", "content": "D"},
            {"role": "user", "content": "P"},
        ]
        if prompt == "P"
        else []
    )
    assert turns == expected
    assert results == []


# ---------------------------------------------------------------------------
# _run exit status over a real local HTTP server
# ---------------------------------------------------------------------------


async def _run_against_404_server(
    tmp_path, monkeypatch, *, resume, row=None, language_filter=None
):
    # The tokenizer is only used for the review-only `text` field.
    monkeypatch.setattr(regen_module, "build_detokenizer", lambda _: str)
    row = {"prompt": "hi"} if row is None else row
    dataset = tmp_path / "prompts.jsonl"
    dataset.write_text(
        "".join(json.dumps({"id": f"p{i}", **row}) + "\n" for i in range(3))
    )
    outfile = tmp_path / "out.jsonl"
    if resume:
        outfile.write_text(
            "".join(json.dumps({"primary_id": f"p{i}"}) + "\n" for i in range(3))
        )

    # No routes: every POST gets a 404, as when --endpoint is the /v1 base URL.
    runner = web.AppRunner(web.Application())
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        await regen_module._run(
            endpoint=f"http://127.0.0.1:{port}/v1",
            model="m",
            dataset_name=str(dataset),
            split=None,
            subset=None,
            limit=None,
            concurrency=2,
            max_tokens=8,
            sampling_params={},
            outfile=str(outfile),
            resume=resume,
            language_filter=language_filter,
            max_retries=0,
            reasoning_effort_dist=None,
            temperature_dist=None,
            seed=None,
        )
    finally:
        await runner.cleanup()
    return tmp_path / "out.errors.jsonl"


def test_run_exits_nonzero_when_every_conversation_fails(tmp_path, monkeypatch):
    with pytest.raises(typer.Exit) as exc_info:
        asyncio.run(_run_against_404_server(tmp_path, monkeypatch, resume=False))

    assert exc_info.value.exit_code == 1
    errors = (tmp_path / "out.errors.jsonl").read_text().splitlines()
    assert len(errors) == 3
    assert "HTTP 404" in json.loads(errors[0])["metadata"]["error"]


def test_run_with_nothing_left_to_do_exits_cleanly(tmp_path, monkeypatch):
    # --resume over a finished output file sends no requests: not a failure.
    error_file = asyncio.run(
        _run_against_404_server(tmp_path, monkeypatch, resume=True)
    )

    assert error_file.read_text() == ""


@pytest.mark.parametrize(
    ("row", "language_filter"),
    [
        ({"instruction": "hi"}, None),  # no column the prompt can come from
        ({"prompt": "hi"}, "EN"),  # rows have no language field
    ],
)
def test_run_exits_nonzero_when_no_row_is_sent(
    tmp_path, monkeypatch, row, language_filter
):
    # Every row is skipped before a request, so the output stays empty.
    with pytest.raises(typer.Exit) as exc_info:
        asyncio.run(
            _run_against_404_server(
                tmp_path,
                monkeypatch,
                resume=False,
                row=row,
                language_filter=language_filter,
            )
        )

    assert exc_info.value.exit_code == 1
    assert (tmp_path / "out.jsonl").read_text() == ""
    assert (tmp_path / "out.errors.jsonl").read_text() == ""

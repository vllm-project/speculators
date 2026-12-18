"""Exact-token conversion tests for Pi traces and vLLM stream captures."""

import json
from typing import cast

import pytest

from speculators.data_generation.agentic_trace_events import read_completed_pi_messages
from speculators.data_generation.agentic_traces import (
    TOKEN_IDS_FILENAME,
    TokenCaptureError,
    rows_from_pi_trace,
)
from speculators.data_generation.preprocessing import ProcessorLike


def _assistant(response_id, stop_reason="stop"):
    return {"role": "assistant", "responseId": response_id, "stopReason": stop_reason}


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def _write_trace(tmp_path, runs, chunks):
    trace = tmp_path / "pi.jsonl"
    _write_jsonl(trace, runs)
    _write_jsonl(trace.with_name(TOKEN_IDS_FILENAME), chunks)
    return trace


def _chunks(response_id, prompt, completion):
    return [
        {"id": response_id, "prompt_token_ids": prompt},
        {"id": response_id, "token_ids": completion[:-1]},
        {"id": response_id, "token_ids": completion[-1:], "finish_reason": "stop"},
    ]


class _Processor:
    def decode(self, input_ids):
        return str(input_ids)


def _rows(trace, seq_length=128):
    return rows_from_pi_trace(
        trace,
        processor=cast("ProcessorLike", _Processor()),
        seq_length=seq_length,
        primary_id="case",
    )


def test_exact_ids_across_tool_call_and_retry(tmp_path):
    context = {"role": "user", "content": "test prompt"}
    tool_call = _assistant("tool", "toolUse")
    tool_result = {"role": "toolResult", "content": []}
    failed = _assistant("partial", "error")
    final = _assistant("completed")
    trace = _write_trace(
        tmp_path,
        [
            {
                "type": "agent_end",
                "messages": [context, tool_call, tool_result, failed],
                "willRetry": True,
            },
            {"type": "agent_start"},
            {"type": "agent_end", "messages": [context, final]},
        ],
        [
            *_chunks("tool", [7, 8], [90, 91, 92]),
            {"id": "partial", "prompt_token_ids": [7, 10], "token_ids": [99]},
            *_chunks("completed", [7, 10, 11], [93, 94]),
        ],
    )
    assert read_completed_pi_messages(trace) == [context, tool_call, tool_result, final]
    rows = _rows(trace)
    assert [row["metadata"]["response_id"] for row in rows] == ["tool", "completed"]
    assert [row["id"] for row in rows] == ["case_0", "case_1"]
    assert [row["input_ids"] for row in rows] == [
        [7, 8, 90, 91, 92],
        [7, 10, 11, 93, 94],
    ]
    assert [row["loss_mask"] for row in rows] == [[0, 0, 1, 1, 1], [0, 0, 0, 1, 1]]
    assert all(type(bit) is int for row in rows for bit in row["loss_mask"])
    assert rows[0]["text"] == "[7, 8, 90, 91, 92]"


def test_seq_length_does_not_turn_prompt_into_supervision(tmp_path):
    trace = _write_trace(
        tmp_path,
        [{"type": "agent_end", "messages": [_assistant("long"), _assistant("short")]}],
        [*_chunks("long", [1, 2, 3], [10]), *_chunks("short", [1, 2], [20, 21])],
    )
    rows = _rows(trace, seq_length=3)
    assert len(rows) == 1
    assert rows[0]["input_ids"] == [1, 2, 20]
    assert rows[0]["loss_mask"] == [0, 0, 1]


@pytest.mark.parametrize(
    ("trace_id", "chunks", "error"),
    [
        (None, [], "missing a response ID"),
        ("r", _chunks("other", [0], [1]), "missing prompt"),
        ("r", _chunks("r", [0], [1])[:-1], "finish chunk"),
        (
            "r",
            [{"id": "r", "prompt_token_ids": [0], "finish_reason": "stop"}],
            "completion token IDs",
        ),
        ("r", _chunks("r", [True], [1]), "invalid prompt_token_ids"),
        ("r", _chunks("r", [0], [1]) + [{"id": "r", "token_ids": [2]}], "after finish"),
    ],
)
def test_rejects_missing_or_invalid_capture(tmp_path, trace_id, chunks, error):
    trace = _write_trace(
        tmp_path, [{"type": "agent_end", "messages": [_assistant(trace_id)]}], chunks
    )
    with pytest.raises(TokenCaptureError, match=f"(?i){error}"):
        _rows(trace)


def test_capture_must_match_reported_completion_token_count(tmp_path):
    assistant = {**_assistant("r"), "usage": {"output": 2}}
    trace = _write_trace(
        tmp_path,
        [{"type": "agent_end", "messages": [assistant]}],
        _chunks("r", [1], [2]),
    )
    with pytest.raises(TokenCaptureError, match="vLLM reported 2 output tokens"):
        _rows(trace)


def test_old_trace_without_capture_is_not_re_rendered(tmp_path):
    trace = tmp_path / "pi.jsonl"
    _write_jsonl(trace, [{"type": "agent_end", "messages": [_assistant("r")]}])
    with pytest.raises(TokenCaptureError, match="Could not read captured token IDs"):
        _rows(trace)


@pytest.mark.parametrize("stop", ["error", "aborted"])
def test_rejects_failed_final_response(tmp_path, stop):
    trace = _write_trace(
        tmp_path, [{"type": "agent_end", "messages": [_assistant("r", stop)]}], []
    )
    with pytest.raises(ValueError, match=stop):
        _rows(trace)


def test_failed_retry_without_a_completed_run_is_rejected(tmp_path):
    trace = _write_trace(
        tmp_path,
        [
            {
                "type": "agent_end",
                "willRetry": True,
                "messages": [_assistant("failed", "error")],
            }
        ],
        [],
    )
    with pytest.raises(ValueError, match="No completed agent_end"):
        _rows(trace)


@pytest.mark.parametrize("result", [None, {"summary": "shorter"}])
def test_compaction_events(tmp_path, result):
    trace = _write_trace(
        tmp_path,
        [
            {"type": "compaction_end", "result": result},
            {"type": "agent_end", "messages": [_assistant("r")]},
        ],
        _chunks("r", [1], [2]),
    )
    if result:
        with pytest.raises(ValueError, match="compacted"):
            _rows(trace)
    else:
        assert _rows(trace)[0]["input_ids"] == [1, 2]

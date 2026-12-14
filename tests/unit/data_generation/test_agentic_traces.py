"""Tests for Pi trace conversion into speculator-format rows."""

import json
from typing import TYPE_CHECKING, cast

import httpx
import pytest

from speculators.data_generation import agentic_traces, render_client
from speculators.data_generation.agentic_traces import (
    pi_messages_to_conversation,
    rows_from_pi_trace,
)

if TYPE_CHECKING:
    from speculators.data_generation.preprocessing import ProcessorLike


def _pi_messages():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a command",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    return [
        {
            "role": "system",
            "content": "",
            "sections": {
                "preamble": "You are pi.",
                "tools": "<tools>bash</tools>",
                "rules": "<rules>be brief</rules>",
            },
            "toolsAdded": tools,
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "text", "text": "!"},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "think"},
                {"type": "text", "text": "running"},
                {
                    "type": "toolCall",
                    "id": "call_1",
                    "name": "bash",
                    "arguments": {"command": "ls"},
                },
                {
                    "type": "toolCall",
                    "id": "call_2",
                    "name": "bash",
                    "arguments": {"command": "pwd"},
                },
            ],
        },
        {
            "role": "toolResult",
            "toolCallId": "call_1",
            "toolName": "bash",
            "content": [{"type": "text", "text": "a.py"}],
        },
        {
            "role": "toolResult",
            "toolCallId": "call_2",
            "toolName": "bash",
            "content": [{"type": "text", "text": "/testbed"}],
        },
    ]


def test_pi_messages_to_conversation_flattens_everything():
    conversation, tools = pi_messages_to_conversation(_pi_messages())

    assert [turn["role"] for turn in conversation] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert conversation[0]["content"] == (
        "You are pi.\n\n<tools>bash</tools>\n\n<rules>be brief</rules>"
    )
    assert conversation[1]["content"] == "hello!"
    assert tools == _pi_messages()[0]["toolsAdded"]

    assistant = conversation[2]
    assert assistant["content"] == "running"
    assert assistant["thinking"] == "think"
    assert assistant["reasoning_content"] == "think"
    assert [call["id"] for call in assistant["tool_calls"]] == ["call_1", "call_2"]
    assert all(call["type"] == "function" for call in assistant["tool_calls"])
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {
        "command": "ls"
    }
    assert assistant["tool_calls"][1]["function"]["name"] == "bash"

    assert conversation[3] == {
        "role": "tool",
        "content": "a.py",
        "tool_call_id": "call_1",
    }
    assert conversation[4]["content"] == "/testbed"


def test_pi_messages_to_conversation_wraps_pi_tool_schema():
    messages = [
        {
            "role": "system",
            "content": "sys",
            "toolsAdded": [
                {
                    "name": "read",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        }
    ]
    _, tools = pi_messages_to_conversation(messages)
    assert tools == [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]


def test_pi_messages_to_conversation_without_tools():
    conversation, tools = pi_messages_to_conversation(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    )
    assert tools is None
    assert conversation == [{"role": "user", "content": "hi"}]


class _FakeProcessor:
    def decode(self, input_ids):
        return f"<{len(input_ids)} tokens>"


def _capture_conversations(tmp_path, monkeypatch, events):
    """Capture the conversation sent to the shared renderer."""
    trace_path = tmp_path / "pi.jsonl"
    trace_path.write_text("\n".join(json.dumps(e) for e in events) + "\n")

    captured: list[dict] = []

    def render(conversation, *args):
        captured.extend(conversation)
        return []

    monkeypatch.setattr(agentic_traces, "_render_conversation_rows", render)
    rows_from_pi_trace(
        trace_path,
        processor=cast("ProcessorLike", _FakeProcessor()),
        render_endpoint="http://localhost:8000",
        seq_length=64,
        primary_id="inst.abc",
    )
    return captured


@pytest.mark.parametrize(
    ("row_mode", "second_history_token", "seq_length", "merged"),
    [
        ("per_turn", 13, 8, False),
        ("per_trace", 13, 8, True),
        ("per_trace", 13, 6, True),
        ("per_trace", 99, 8, False),
    ],
)
def test_trace_row_modes_use_rendered_prefixes(
    tmp_path, monkeypatch, row_mode, second_history_token, seq_length, merged
):
    trace_path = tmp_path / "pi.jsonl"
    messages = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": [{"type": "text", "text": "answer"}]},
        {"role": "user", "content": "follow-up"},
        {"role": "assistant", "content": [{"type": "text", "text": "response"}]},
    ]
    trace_path.write_text(
        json.dumps({"type": "agent_end", "messages": messages}) + "\n"
    )
    renders = [
        [11, 12],
        [11, 12, 13],
        [11, 12, second_history_token, 21, 22],
        [11, 12, second_history_token, 21, 22, 23, 24],
    ]
    requests: list[int] = []

    def post(url, *, json, timeout):
        size = len(json["messages"])
        requests.append(size)
        assert json["truncate_prompt_tokens"] == seq_length
        assert json["add_generation_prompt"] is (size % 2 == 1)
        return httpx.Response(200, json={"token_ids": renders[size - 1][:seq_length]})

    monkeypatch.setattr(render_client, "_post", post)
    rows = rows_from_pi_trace(
        trace_path,
        processor=cast("ProcessorLike", _FakeProcessor()),
        render_endpoint="http://localhost:8000",
        seq_length=seq_length,
        primary_id="inst.abc",
        row_mode=row_mode,
    )

    assert requests == [1, 2, 3, 4]  # No extra renders on fallback.
    if merged:
        assert [row["id"] for row in rows] == ["inst.abc_trace"]
        assert rows[0]["input_ids"] == renders[-1][:seq_length]
        assert rows[0]["loss_mask"] == [0, 0, 1, 0, 0, 1, 1][:seq_length]
        assert rows[0]["metadata"]["row_mode"] == "per_trace"
    else:
        assert [row["input_ids"] for row in rows] == [renders[1], renders[3]]
        assert [row["loss_mask"] for row in rows] == [[0, 0, 1], [0, 0, 0, 0, 0, 1, 1]]
        if row_mode == "per_trace":
            assert all(
                row["metadata"]["row_mode"] == "per_turn_fallback" for row in rows
            )


def test_rows_from_pi_trace_rejects_unknown_row_mode(tmp_path):
    trace_path = tmp_path / "pi.jsonl"
    trace_path.write_text("{}\n")

    with pytest.raises(ValueError, match="unsupported row_mode"):
        rows_from_pi_trace(
            trace_path,
            processor=cast("ProcessorLike", _FakeProcessor()),
            render_endpoint="http://localhost:8000",
            seq_length=64,
            primary_id="inst.abc",
            row_mode="bad",
        )


def test_rows_from_pi_trace_accumulates_runs(tmp_path, monkeypatch):
    first_run = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "step one"}],
            "stopReason": "toolUse",
        },
        {"role": "toolResult", "toolCallId": "call_1", "content": "ok"},
    ]
    # A follow-up run can re-emit the system and user prompt.
    second_run = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "step two"}],
            "stopReason": "stop",
        },
    ]
    events = [
        {"type": "agent_start"},
        {"type": "agent_end", "messages": first_run, "willRetry": False},
        {"type": "agent_start"},
        {"type": "agent_end", "messages": second_run, "willRetry": False},
    ]

    conversation = _capture_conversations(tmp_path, monkeypatch, events)

    assert [(turn["role"], turn["content"]) for turn in conversation] == [
        ("system", "sys"),
        ("user", "task"),
        ("assistant", "step one"),
        ("tool", "ok"),
        ("assistant", "step two"),
    ]


@pytest.mark.parametrize("compaction_result", [{"summary": "earlier context"}, None])
def test_rows_from_pi_trace_handles_compaction_events(
    tmp_path, monkeypatch, compaction_result
):
    events = [
        {"type": "compaction_end", "result": compaction_result},
        {"type": "agent_end", "messages": _pi_messages()},
    ]
    if compaction_result is not None:
        with pytest.raises(ValueError, match="compacted Pi trace"):
            _capture_conversations(tmp_path, monkeypatch, events)
    else:
        assert _capture_conversations(tmp_path, monkeypatch, events)


def test_rows_from_pi_trace_keeps_prompt_from_failed_retry_attempt(
    tmp_path, monkeypatch
):
    # A retry continues the previous run, so its agent_end only carries the new
    # assistant message. The prompt from the failed attempt must survive.
    events = [
        {
            "type": "agent_end",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "", "stopReason": "error"},
            ],
            "willRetry": True,
        },
        {
            "type": "agent_end",
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "answer"}],
                    "stopReason": "stop",
                }
            ],
            "willRetry": False,
        },
    ]

    conversation = _capture_conversations(tmp_path, monkeypatch, events)

    assert [turn["content"] for turn in conversation] == ["sys", "task", "answer"]


def test_rows_from_pi_trace_rejects_failed_final_response(tmp_path, monkeypatch):
    events = [
        {
            "type": "agent_end",
            "messages": [
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "", "stopReason": "error"},
            ],
            "willRetry": False,
        }
    ]

    with pytest.raises(ValueError, match="stopReason='error'"):
        _capture_conversations(tmp_path, monkeypatch, events)


def test_rows_from_pi_trace_rejects_aborted_final_response(tmp_path, monkeypatch):
    events = [
        {
            "type": "agent_end",
            "messages": [
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "", "stopReason": "aborted"},
            ],
            "willRetry": False,
        }
    ]

    with pytest.raises(ValueError, match="stopReason='aborted'"):
        _capture_conversations(tmp_path, monkeypatch, events)


def test_rows_from_pi_trace_requires_the_final_retry_to_complete(tmp_path, monkeypatch):
    events = [
        {"type": "agent_end", "messages": _pi_messages()},
        {
            "type": "agent_end",
            "messages": [{"role": "assistant", "content": "", "stopReason": "error"}],
            "willRetry": True,
        },
    ]

    with pytest.raises(ValueError, match="No completed agent_end run"):
        _capture_conversations(tmp_path, monkeypatch, events)


def test_rows_from_pi_trace_rejects_prompt_without_assistant(tmp_path, monkeypatch):
    events = [
        {
            "type": "agent_end",
            "messages": [{"role": "user", "content": "task"}],
            "willRetry": False,
        }
    ]

    with pytest.raises(ValueError, match="No assistant response"):
        _capture_conversations(tmp_path, monkeypatch, events)


def test_rows_from_pi_trace_keeps_other_stop_reasons(tmp_path, monkeypatch):
    events = [
        {
            "type": "agent_end",
            "messages": [
                {"role": "user", "content": "task"},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "partial"}],
                    "stopReason": "length",
                },
            ],
            "willRetry": False,
        }
    ]

    conversation = _capture_conversations(tmp_path, monkeypatch, events)

    assert conversation[-1]["content"] == "partial"


def test_rows_from_pi_trace_formats_rendered_turns(tmp_path, monkeypatch):
    trace_path = tmp_path / "pi.jsonl"
    events = [
        {"type": "agent_start"},
        {"type": "agent_end", "messages": _pi_messages()[:2]},
        {"type": "agent_end", "messages": _pi_messages()},
    ]
    trace_path.write_text("\n".join(json.dumps(e) for e in events) + "\n")

    def render(conversation, tools, index, render_endpoint, max_length):
        assert max_length == 64
        assert render_endpoint == "http://localhost:8000"
        # Both agent_end events re-emit the system and user prompts.
        assert [turn["role"] for turn in conversation] == [
            "system",
            "user",
            "assistant",
            "tool",
            "tool",
        ]
        assert tools == _pi_messages()[0]["toolsAdded"]
        return [
            {"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]},
            {"input_ids": [1, 4], "loss_mask": [0, 1]},
        ]

    monkeypatch.setattr(agentic_traces, "_render_conversation_rows", render)

    rows = rows_from_pi_trace(
        trace_path,
        processor=cast("ProcessorLike", _FakeProcessor()),
        render_endpoint="http://localhost:8000",
        seq_length=64,
        primary_id="inst.abc",
    )

    assert [row["id"] for row in rows] == ["inst.abc_gen0", "inst.abc_gen1"]
    assert [row["primary_id"] for row in rows] == ["inst.abc", "inst.abc"]
    assert rows[0]["input_ids"] == [1, 2, 3]
    assert rows[0]["loss_mask"] == [0, 1, 1]
    assert rows[1]["loss_mask"] == [0, 1]
    assert rows[0]["text"] == "<3 tokens>"
    assert rows[0]["metadata"] == {"instance_id": "inst.abc", "source": "pi"}


def test_rows_from_pi_trace_preserves_heterogeneous_tools(tmp_path, monkeypatch):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "offset": {"type": "integer"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"},
                    },
                },
            },
        },
    ]
    messages = [
        {"role": "system", "content": "sys", "toolsAdded": tools},
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
    ]
    trace_path = tmp_path / "pi.jsonl"
    trace_path.write_text(
        json.dumps({"type": "agent_end", "messages": messages}) + "\n"
    )

    def post(url, *, json, timeout):
        assert json["tools"] == tools
        ids = [1, 2] if json["add_generation_prompt"] else [1, 2, 3]
        return httpx.Response(200, json={"token_ids": ids})

    monkeypatch.setattr(render_client, "_post", post)
    assert rows_from_pi_trace(
        trace_path,
        processor=cast("ProcessorLike", _FakeProcessor()),
        render_endpoint="http://localhost:8000",
        seq_length=64,
        primary_id="inst.abc",
    )

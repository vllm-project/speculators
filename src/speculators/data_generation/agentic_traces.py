"""Convert agentic (Pi) event traces into speculator training rows.

Pi records a session as a JSONL event stream. Each ``agent_end`` event closes
one low-level run; retries and follow-up work can start more runs. This module
concatenates messages from completed runs, rejects compacted traces, and applies
the regular speculator preprocessing pipeline's render-boundary loss masks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from speculators.data_generation.agentic_trace_events import read_completed_pi_messages
from speculators.data_generation.preprocessing import (
    BoundaryRow,
    ProcessorLike,
    _render_conversation_rows,
)

__all__ = ["pi_messages_to_conversation", "rows_from_pi_trace"]


def _system_content(message: dict) -> str:
    """Flatten Pi's structured system message sections into one string."""
    sections = message.get("sections")
    if isinstance(sections, dict) and sections:
        parts = [str(value) for value in sections.values() if value]
        return "\n\n".join(parts)

    content = message.get("content", "")
    if isinstance(content, str):
        return content
    return "\n\n".join(
        str(block.get("text", ""))
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def _tool_to_openai(tool: dict) -> dict:
    """Wrap a Pi tool definition in the OpenAI function-tool envelope."""
    if tool.get("type") == "function" or "function" in tool:
        return tool
    return {
        "type": "function",
        "function": {
            "name": tool.get("name"),
            "description": tool.get("description", ""),
            "parameters": tool.get("parameters")
            or {"type": "object", "properties": {}},
        },
    }


def _block_text(content: Any) -> str:
    """Join the text blocks of a Pi content list, or pass a string through."""
    if isinstance(content, str):
        return content
    return "".join(
        str(block.get("text", ""))
        for block in content or []
        if isinstance(block, dict) and block.get("type") == "text"
    )


def pi_messages_to_conversation(
    messages: list[dict],
) -> tuple[list[dict], list[dict] | None]:
    """Convert Pi's ordered message list to an OpenAI-style conversation and tools.

    The converter keeps multiple ``toolCall`` blocks in one assistant message as
    separate ``tool_calls`` entries. Thinking blocks populate both ``thinking``
    and ``reasoning_content`` so either consumer convention works.
    """
    conversation: list[dict] = []
    tools: list[dict] | None = None

    for message in messages:
        role = message.get("role")

        if role == "system":
            conversation.append({"role": "system", "content": _system_content(message)})
            added = message.get("toolsAdded")
            if added:
                tools = [_tool_to_openai(tool) for tool in added]

        elif role == "user":
            conversation.append(
                {"role": "user", "content": _block_text(message.get("content"))}
            )

        elif role == "assistant":
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[dict] = []

            for block in message.get("content") or []:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type == "text":
                    text_parts.append(str(block.get("text", "")))
                elif block_type == "thinking":
                    thinking_parts.append(str(block.get("thinking", "")))
                elif block_type == "toolCall":
                    tool_calls.append(
                        {
                            "id": block.get("id"),
                            "type": "function",
                            "function": {
                                "name": block.get("name"),
                                "arguments": json.dumps(block.get("arguments") or {}),
                            },
                        }
                    )

            turn: dict = {"role": "assistant", "content": "".join(text_parts)}
            if thinking_parts:
                thinking = "".join(thinking_parts)
                turn["thinking"] = thinking
                turn["reasoning_content"] = thinking
            if tool_calls:
                turn["tool_calls"] = tool_calls
            conversation.append(turn)

        elif role == "toolResult":
            conversation.append(
                {
                    "role": "tool",
                    "content": _block_text(message.get("content")),
                    "tool_call_id": message.get("toolCallId"),
                }
            )

    return conversation, tools


def _single_trace_row(
    boundaries: list[BoundaryRow],
    *,
    processor: ProcessorLike,
    seq_length: int,
    primary_id: str,
) -> dict | None:
    """Merge the turn masks only when every turn has the same token history."""
    if not boundaries:
        return None
    input_ids = boundaries[-1]["input_ids"][:seq_length]
    loss_mask = [0] * len(input_ids)
    for row in boundaries:
        prefix = row["input_ids"][:seq_length]
        if input_ids[: len(prefix)] != prefix:
            return None
        for index, value in enumerate(row["loss_mask"][:seq_length]):
            if value:
                loss_mask[index] = 1
    if not any(loss_mask):
        return None
    return {
        "id": f"{primary_id}_trace",
        "primary_id": primary_id,
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "text": processor.decode(input_ids),
        "metadata": {
            "instance_id": primary_id,
            "source": "pi",
            "row_mode": "per_trace",
        },
    }


def rows_from_pi_trace(
    trace_path: str | Path,
    *,
    processor: ProcessorLike,
    render_endpoint: str,
    seq_length: int,
    primary_id: str,
    row_mode: str = "per_turn",
) -> list[dict]:
    """Convert one Pi JSONL trace into speculator-format training rows."""
    if row_mode not in ("per_turn", "per_trace"):
        raise ValueError(f"unsupported row_mode: {row_mode}")
    messages = read_completed_pi_messages(Path(trace_path))
    conversation, tools = pi_messages_to_conversation(messages)

    # Render directly: a one-trace Dataset.map adds a worker process and can
    # fork from the background incremental render thread.
    boundaries = (
        _render_conversation_rows(conversation, tools, 0, render_endpoint, seq_length)
        or []
    )
    if row_mode == "per_trace":
        merged_row = _single_trace_row(
            boundaries,
            processor=processor,
            seq_length=seq_length,
            primary_id=primary_id,
        )
        if merged_row is not None:
            return [merged_row]

    # Reuse the same renders when the template changes earlier turns.
    rows: list[dict] = []
    for row in boundaries:
        input_ids = row["input_ids"][:seq_length]
        loss_mask = [bool(value) for value in row["loss_mask"][:seq_length]]
        if not any(loss_mask):
            continue
        rows.append(
            {
                "id": f"{primary_id}_gen{len(rows)}",
                "primary_id": primary_id,
                "input_ids": input_ids,
                "loss_mask": loss_mask,
                "text": processor.decode(input_ids),
                "metadata": {
                    "instance_id": primary_id,
                    "source": "pi",
                    **(
                        {"row_mode": "per_turn_fallback"}
                        if row_mode == "per_trace"
                        else {}
                    ),
                },
            }
        )
    return rows

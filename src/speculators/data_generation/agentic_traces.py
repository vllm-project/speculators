"""Build training rows from the vLLM token IDs captured during Pi rollouts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from speculators.data_generation.agentic_trace_events import read_completed_pi_messages

if TYPE_CHECKING:
    from speculators.data_generation.preprocessing import ProcessorLike

TOKEN_IDS_FILENAME = "token_ids.jsonl"  # noqa: S105

# Load explicitly with Pi's --extension. The provider events expose the parsed
# SSE chunks before the OpenAI adapter normalizes text and tool calls.
CAPTURE_EXTENSION = r"""
import { appendFileSync } from 'node:fs';

export default function (pi) {
  pi.on('before_provider_request', ({ payload }) => ({
    ...payload,
    return_token_ids: true,
  }));
  pi.on('provider_stream_event', ({ api, data }) => {
    if (api !== 'openai-completions' || typeof data?.id !== 'string') return;
    const choice = data.choices?.find(({ index }) => index === 0);
    const { prompt_token_ids } = data;
    const token_ids = choice?.token_ids;
    const finish_reason = choice?.finish_reason ?? undefined;
    if (prompt_token_ids == null && token_ids == null && finish_reason == null) return;
    appendFileSync('/tmp/speculators-token-ids.jsonl', JSON.stringify({
      id: data.id, prompt_token_ids, token_ids, finish_reason,
    }) + '\n');
  });
}
"""


class TokenCaptureError(ValueError):
    """A completed response cannot be matched to its captured token IDs."""


def _token_ids(value: object, *, response_id: str, field: str) -> list[int]:
    if not isinstance(value, list) or any(
        type(token) is not int or token < 0 for token in value
    ):
        raise TokenCaptureError(f"Invalid {field} for Pi response {response_id!r}")
    return value


def _read_turn(chunks: list[dict], response_id: str) -> tuple[list[int], list[int]]:
    prompt: list[int] | None = None
    completion: list[int] = []
    finished = False
    for chunk in chunks:
        if finished:
            raise TokenCaptureError(
                f"Unexpected token chunk after finish for Pi response {response_id!r}"
            )
        if chunk.get("prompt_token_ids") is not None:
            ids = _token_ids(
                chunk["prompt_token_ids"],
                response_id=response_id,
                field="prompt_token_ids",
            )
            if prompt is not None and prompt != ids:
                raise TokenCaptureError(
                    f"Conflicting prompt token IDs for Pi response {response_id!r}"
                )
            prompt = ids
        if chunk.get("token_ids") is not None:
            completion.extend(
                _token_ids(
                    chunk["token_ids"], response_id=response_id, field="token_ids"
                )
            )
        if chunk.get("finish_reason") is not None:
            finished = chunk["finish_reason"] != "error"

    if not prompt or not completion or not finished:
        raise TokenCaptureError(
            f"Missing prompt/completion token IDs or finish chunk for Pi response "
            f"{response_id!r}; verify that --pi-endpoint supports streaming "
            "return_token_ids"
        )
    return prompt, completion


def read_pi_token_turns(trace_path: Path) -> list[tuple[str, list[int], list[int]]]:
    """Join completed assistant turns to captured token IDs by response ID."""
    messages = read_completed_pi_messages(trace_path)
    output_counts: dict[str, int | None] = {}
    for message in messages:
        if message.get("role") != "assistant" or message.get("stopReason") in (
            "error",
            "aborted",
        ):
            continue
        response_id = message.get("responseId")
        if not isinstance(response_id, str) or not response_id:
            raise TokenCaptureError(
                f"Completed assistant turn is missing a response ID: {trace_path}"
            )
        usage = message.get("usage")
        # Pi initializes usage to zero when the provider does not report it.
        count = usage.get("output") if isinstance(usage, dict) else None
        output_counts[response_id] = count if type(count) is int and count > 0 else None

    sidecar = trace_path.with_name(TOKEN_IDS_FILENAME)
    chunks: dict[str, list[dict]] = {response_id: [] for response_id in output_counts}
    try:
        with sidecar.open(encoding="utf-8") as handle:
            for line in handle:
                chunk = json.loads(line)
                if not isinstance(chunk, dict) or not isinstance(chunk.get("id"), str):
                    raise TokenCaptureError(
                        f"Invalid token capture record in {sidecar}"
                    )
                if chunk["id"] in chunks:
                    chunks[chunk["id"]].append(chunk)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TokenCaptureError(
            f"Could not read captured token IDs at {sidecar}: {exc}"
        ) from exc
    turns = []
    for response_id, events in chunks.items():
        prompt, completion = _read_turn(events, response_id)
        expected = output_counts[response_id]
        if expected is not None and len(completion) != expected:
            raise TokenCaptureError(
                f"Captured {len(completion)} completion IDs for Pi response "
                f"{response_id!r}; vLLM reported {expected} output tokens"
            )
        turns.append((response_id, prompt, completion))
    return turns


def rows_from_pi_trace(
    trace_path: str | Path,
    *,
    processor: ProcessorLike,
    seq_length: int,
    primary_id: str,
) -> list[dict]:
    """Build per-turn rows without re-rendering any prompt or completion."""
    rows = []
    for turn, (response_id, prompt, completion) in enumerate(
        read_pi_token_turns(Path(trace_path))
    ):
        available = seq_length - len(prompt)
        if available <= 0:
            continue
        kept_completion = completion[:available]
        input_ids = prompt + kept_completion
        rows.append(
            {
                "id": f"{primary_id}_{turn}",
                "primary_id": primary_id,
                "input_ids": input_ids,
                "loss_mask": [0] * len(prompt) + [1] * len(kept_completion),
                "text": processor.decode(input_ids),
                "metadata": {
                    "instance_id": primary_id,
                    "source": "pi",
                    "response_id": response_id,
                },
            }
        )
    return rows

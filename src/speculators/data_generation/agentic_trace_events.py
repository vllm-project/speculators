"""Read and validate the Pi JSONL events shared by rollout and conversion."""

import json
from pathlib import Path


def read_completed_pi_messages(trace_path: Path) -> list[dict]:
    """Return messages from a non-compacted trace with a completed response.

    Each ``agent_end`` carries only the new messages for its run. A run with
    ``willRetry`` ends in a failed assistant turn: drop that turn, but retain
    its context for the next run. Drop re-emitted system and user messages.
    """
    messages: list[dict] = []
    seen_context: set[tuple[str, str]] = set()
    final_run: list[dict] | None = None

    with trace_path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            event_type = event.get("type")
            if event_type == "compaction_end" and event.get("result") is not None:
                raise ValueError(
                    f"Cannot reconstruct a compacted Pi trace: {trace_path}"
                )
            if event_type == "agent_start":
                final_run = None
            if event_type != "agent_end":
                continue
            run_messages = event.get("messages") or []
            will_retry = event.get("willRetry")
            final_run = None if will_retry else run_messages
            if (
                will_retry
                and run_messages
                and run_messages[-1].get("role") == "assistant"
            ):
                run_messages = run_messages[:-1]
            for message in run_messages:
                role = message.get("role")
                if role in ("system", "user"):
                    key = (role, json.dumps(message, sort_keys=True))
                    if key in seen_context:
                        continue
                    seen_context.add(key)
                messages.append(message)

    if final_run is None:
        raise ValueError(f"No completed agent_end run in Pi trace: {trace_path}")
    final = next((m for m in reversed(final_run) if m.get("role") == "assistant"), None)
    if final is None:
        raise ValueError(f"No assistant response in final Pi run: {trace_path}")
    stop_reason = final.get("stopReason")
    if stop_reason in ("error", "aborted"):
        raise ValueError(
            f"Pi trace ended with assistant stopReason={stop_reason!r}: {trace_path}"
        )
    return messages

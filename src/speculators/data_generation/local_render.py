"""In-process renderer: the vLLM ``/render`` endpoint without the server.

vLLM's render endpoint applies the serving chat template and tokenizes; it
never runs the model. Its implementation lives in the tokenizer, so the same
render can be reproduced in-process with ``transformers`` alone: vLLM calls
``tokenizer.apply_chat_template(tokenize=True)`` and truncates to
``truncate_prompt_tokens``, after normalizing request messages to the shape
chat templates expect (tool_calls ``arguments`` parsed from their JSON
string to a dict, empty ``tool_calls`` dropped, typed text-part content
joined with ``"\\n"`` for every role, and ``developer`` turns converted to
``system`` when the template lacks developer support). This module applies the
same normalization (:func:`_normalize_messages`) before rendering. For string-format templates, typed text-part content is joined before rendering; for templates that iterate over `message.content` (OpenAI content format), text-part lists are preserved as dicts.

Pass ``--render-endpoint local`` to ``prepare-data`` to use this instead of a
running vLLM server. Multimodal conversations still require a server: the
in-process path has no multimodal processor.
"""

import json
import os
from functools import lru_cache
from typing import Literal

from transformers import AutoTokenizer

from speculators.data_generation.render_client import RenderRouteError
from speculators.data_generation.vllm_client import (
    InvalidResponseError,
    has_multimodal_content,
)

__all__ = [
    "LOCAL_RENDER_ENDPOINT",
    "configure_local_render",
    "ensure_local_render",
    "get_local_render_config",
    "render_conversation",
]

#: Sentinel ``--render-endpoint`` value selecting this in-process renderer.
LOCAL_RENDER_ENDPOINT = "local"

# Fork safety: ``datasets.map`` workers are forked processes, and the
# tokenizer/processor must not be shared across a fork (thread pools inside
# fast tokenizers do not survive it). Keep only picklable config in module
# state -- inherited by every fork -- and build the renderer lazily per PID.
_config: dict | None = None
_renderer: tuple[int, object] | None = None


def configure_local_render(model_path: str, *, trust_remote_code: bool = False) -> None:
    """Set the model the in-process renderer will load, in the parent process.

    Must run before ``datasets.map`` forks its workers; the forked children
    inherit the configuration and build their own renderer on first use.
    Reconfiguring drops any renderer already built in this process.
    """
    global _config, _renderer  # noqa: PLW0603
    _config = {
        "model_path": model_path,
        "trust_remote_code": trust_remote_code,
    }
    _renderer = None


def get_local_render_config() -> tuple[str, bool] | None:
    """Return the picklable parent-process local-render config, if any.

    Callers that configure local rendering via ``configure_local_render`` and
    then invoke ``build_speculator_training_dataset`` can use this to thread
    the config into ``datasets.map`` workers under ``spawn``/``forkserver``,
    where module state is not inherited from the parent process.
    """
    if _config is None:
        return None
    return _config["model_path"], _config["trust_remote_code"]


def ensure_local_render(
    model_path: str | None, *, trust_remote_code: bool = False
) -> None:
    """Idempotent ``configure_local_render``, for use inside map workers.

    Forked ``datasets.map`` workers inherit the parent's module state and
    start configured; under start methods like ``forkserver``/``spawn`` the
    worker's module state is fresh, so the configuration must be
    re-established inside the worker from picklable args. Calling this with
    the already-active configuration is free; a different path rebuilds the
    renderer on next use. ``None`` is a no-op (legacy fork-only callers).
    """
    global _config  # noqa: PLW0603
    if model_path is None:
        return
    if (
        _config is not None
        and _config["model_path"] == model_path
        and _config["trust_remote_code"] == trust_remote_code
    ):
        return
    configure_local_render(model_path, trust_remote_code=trust_remote_code)


def _load_renderer():
    """Build (and cache per-PID) the tokenizer used for rendering."""
    global _renderer  # noqa: PLW0603
    pid = os.getpid()
    if _renderer is not None and _renderer[0] == pid:
        return _renderer[1]

    if _config is None:
        raise RenderRouteError(
            "Local render was selected (render_endpoint="
            f"'{LOCAL_RENDER_ENDPOINT}') but never configured; call "
            "configure_local_render(model_path) in the parent process before "
            "dataset preprocessing."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        _config["model_path"], trust_remote_code=_config["trust_remote_code"]
    )
    if getattr(tokenizer, "chat_template", None) is None:
        raise RenderRouteError(
            f"Tokenizer for {_config['model_path']} has no chat template, so "
            f"'{LOCAL_RENDER_ENDPOINT}' render cannot apply the serving "
            "template. Pass a --render-endpoint to a running vLLM server "
            "instead."
        )
    _renderer = (pid, tokenizer)
    return tokenizer


def _normalize_tool_call(item: dict) -> dict:
    """Normalize one assistant tool_call the way vLLM's endpoint does."""
    function = item.get("function")
    if item.get("type", "function") != "function" or not isinstance(function, dict):
        raise InvalidResponseError(
            "chat completions only support assistant tool_calls of type 'function'."
        )
    item = dict(item)
    function = dict(function)
    item["function"] = function

    arguments = function.get("arguments")
    if isinstance(arguments, dict):
        return item

    # Parse OpenAI-format JSON-string arguments. Malformed JSON, valid-but-
    # non-object JSON, and empty arguments all coerce to {} -- a failure here
    # must not fail every subsequent turn of the conversation.
    parsed = None
    if arguments:
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError:
                parsed = None
        else:
            parsed = arguments
    if not isinstance(parsed, dict):
        parsed = {}
    function["arguments"] = parsed
    return item


def _consolidate_system_messages(messages: list[dict]) -> list[dict]:
    """Merge system messages into one leading system message like vLLM."""
    system_contents: list[str] = []
    non_system: list[dict] = []
    needs_consolidation = False
    for i, msg in enumerate(messages):
        if msg.get("role") == "system":
            if i > 0 or system_contents:
                needs_consolidation = True
            content = msg.get("content", "")
            if isinstance(content, list):
                parts = [
                    part.get("text", "") if isinstance(part, dict) else part
                    for part in content
                    if (isinstance(part, dict) and "text" in part)
                    or isinstance(part, str)
                ]
                content = "\n".join(parts)
            if content:
                system_contents.append(content)
        else:
            non_system.append(msg)
    if not needs_consolidation:
        return messages
    return [{"role": "system", "content": "\n\n".join(system_contents)}, *non_system]


@lru_cache(maxsize=8)
def _template_uses_openai_content_format(chat_template: str | None) -> bool:
    """Return True when the template iterates over message content parts.

    Mirrors vLLM's content-format detection: templates with a
    ``for ... in message.content`` loop expect OpenAI-style content part
    dicts (``openai`` format). Templates without such a loop use the
    ``string`` format, where text parts are joined before rendering.
    """
    if not chat_template:
        return False
    try:
        from jinja2 import Environment, nodes
    except Exception:
        return False
    try:
        ast = Environment().parse(chat_template)
    except Exception:
        return False
    for node in ast.find_all(nodes.For):
        iter_node = node.iter
        if isinstance(iter_node, nodes.Getattr) and iter_node.attr == "content":
            return True
        if isinstance(iter_node, nodes.Getitem):
            key = iter_node.arg
            if isinstance(key, nodes.Const) and key.value == "content":
                return True
    return False


def _normalize_messages(
    messages: list[dict], chat_template: str | None = None
) -> list[dict]:
    """Replicate vLLM's server-side message normalization before the template.

    The render endpoint does not hand the request messages straight to the
    chat template: ``_postprocess_messages`` and the message parser first
    coerce them to the shape templates expect (see vLLM
    ``entrypoints/chat_utils.py`` and ``renderers/hf.py``). The same coercion
    must happen in-process, or the two backends render the same conversation
    differently -- e.g. GLM templates call ``arguments.items()``, so
    tool_calls arguments that arrive as a JSON string (the OpenAI wire format)
    fail locally but render fine through the server, which parses them to a
    dict first.

    For string-format templates, text-part content is joined with ``"\\n"``
    for every role (matching vLLM's default string content format). For
    templates that iterate over ``message.content`` (OpenAI content format),
    text-part lists are preserved as dicts. Structured (multimodal) parts are
    left for the template in either case. When a ``developer`` turn is present
    and the chat template does not mention ``developer``, vLLM converts it to
    ``system`` and consolidates system messages.

    Returns a shallow copy of every message so the caller's data (reused
    across the per-turn renders) is never mutated.
    """
    openai_content_format = _template_uses_openai_content_format(chat_template)
    normalized = []
    for message in messages:
        msg = dict(message)
        role = msg.get("role")

        # Typed text parts become a plain string for string-format templates;
        # OpenAI content-format templates iterate over the part dicts.
        content = msg.get("content")
        if isinstance(content, list) and not openai_content_format:
            has_non_text = any(
                not (
                    (isinstance(item, dict) and item.get("type") == "text")
                    or isinstance(item, str)
                )
                for item in content
            )
            if not has_non_text:
                texts = [
                    item.get("text", "") if isinstance(item, dict) else item
                    for item in content
                ]
                msg["content"] = "\n".join(texts)

        if role == "assistant":
            # A `reasoning` field is aliased to `reasoning_content`, the key
            # interleaved-thinking templates read.
            reasoning = msg.get("reasoning")
            if reasoning is not None:
                msg["reasoning_content"] = reasoning
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                if not tool_calls:
                    # Drop empty tool_calls to keep templates on the normal
                    # assistant path.
                    msg.pop("tool_calls", None)
                else:
                    msg["tool_calls"] = [_normalize_tool_call(tc) for tc in tool_calls]

        normalized.append(msg)

    if (
        chat_template is not None
        and any(msg.get("role") == "developer" for msg in normalized)
        and not (
            '"developer"' in chat_template or "'developer'" in chat_template
        )
    ):
        converted: list[dict] = []
        for msg in normalized:
            if msg.get("role") == "developer":
                new_msg = dict(msg)
                new_msg["role"] = "system"
                new_msg.pop("tools", None)
                converted.append(new_msg)
            else:
                converted.append(msg)
        normalized = _consolidate_system_messages(converted)
    return normalized


def _truncate(
    token_ids: list[int],
    truncate_prompt_tokens: int | None,
    truncation_side: Literal["left", "right"] | None,
) -> list[int]:
    """Truncate like the render endpoint: right keeps the prefix, left the tail."""
    if truncate_prompt_tokens is None or len(token_ids) <= truncate_prompt_tokens:
        return token_ids
    side = truncation_side or "right"
    if side == "right":
        return token_ids[:truncate_prompt_tokens]
    return token_ids[-truncate_prompt_tokens:]


def render_conversation(
    messages: list[dict],
    *,
    add_generation_prompt: bool,
    tools: list[dict] | None = None,
    chat_template_kwargs: dict | None = None,
    truncate_prompt_tokens: int | None = None,
    truncation_side: Literal["left", "right"] | None = None,
) -> list[int]:
    """Render a conversation in-process and return its token ids.

    Mirrors :func:`speculators.data_generation.render_client.render_conversation`
    (same request fields, same ``list[int]`` return, same error types) so the
    boundary-derivation logic is unchanged. A chat template that rejects a
    conversation raises :class:`InvalidResponseError`, so the caller skips that
    conversation as it would a 4xx from the endpoint.
    """
    if has_multimodal_content(messages):
        raise InvalidResponseError(
            "Local render does not support multimodal content; start a vLLM "
            "server and pass its URL as --render-endpoint to render image/"
            "video/audio inputs."
        )

    tokenizer = _load_renderer()
    try:
        token_ids = tokenizer.apply_chat_template(
            _normalize_messages(messages, getattr(tokenizer, "chat_template", None)),
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            tokenize=True,
            return_dict=False,
            **(chat_template_kwargs or {}),
        )
    except Exception as e:  # templates raise arbitrary types
        raise InvalidResponseError(
            f"Chat template rejected the conversation: {type(e).__name__}: {e}"
        ) from e

    # transformers>=5 returns a dict unless told otherwise; vLLM forces
    # return_dict=False for the same flat-token-list contract.
    if isinstance(token_ids, dict):
        token_ids = token_ids["input_ids"]
    return _truncate(list(token_ids), truncate_prompt_tokens, truncation_side)

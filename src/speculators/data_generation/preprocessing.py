import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Literal, TypedDict

import torch
from datasets import Dataset as HFDataset
from datasets import List, Value, concatenate_datasets, load_dataset
from huggingface_hub import hf_hub_download
from transformers import (
    AutoProcessor,
    PreTrainedTokenizerBase,
    ProcessorMixin,
)

from speculators.data_generation.local_render import (
    LOCAL_RENDER_ENDPOINT,
    configure_local_render,
    ensure_local_render,
    get_local_render_config,
)
from speculators.data_generation.local_render import (
    render_conversation as render_conversation_local,
)
from speculators.data_generation.logging_utils import PipelineLogger
from speculators.data_generation.render_client import (
    RenderRouteError,
    render_conversation,
)
from speculators.data_generation.torch_utils import set_default_torch_num_threads
from speculators.data_generation.vllm_client import has_multimodal_content
from speculators.train.vocab_mapping import save_token_frequency_distribution

__all__ = [
    "build_speculator_training_dataset",
    "default_preprocessing_workers",
    "load_and_preprocess_dataset",
    "load_raw_dataset",
]

log = PipelineLogger(__name__)

_warned_roles: set[str] = set()

# Account for both the preprocessing workers and the vLLM front end in one
# budget. A preprocessing worker is estimated at 3 CPUs, and every four of
# them share one API server estimated at 4 CPUs: 3 + 4 / 4 = 4 CPUs per
# preprocessing worker. Leave 25% of the available CPUs for native runtime
# threads and other application work.
CPU_BUDGET_FRACTION = 0.75
MAX_PREPROCESSING_WORKERS = 128
EFFECTIVE_CPUS_PER_PREPROCESSING_WORKER = 4


def usable_cpu_count() -> int:
    """Return the CPUs available to this process, respecting affinity."""
    if hasattr(os, "process_cpu_count"):  # Python 3.13+
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):  # Linux
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def default_preprocessing_workers(cpus: int | None = None) -> int:
    """Choose preprocessing workers within the shared render CPU budget."""
    if cpus is None:
        cpus = usable_cpu_count()
    return max(
        1,
        min(
            MAX_PREPROCESSING_WORKERS,
            int(cpus * CPU_BUDGET_FRACTION) // EFFECTIVE_CPUS_PER_PREPROCESSING_WORKER,
        ),
    )


ProcessorLike = PreTrainedTokenizerBase | ProcessorMixin


def _visualize_sample(preprocessed: HFDataset, processor: ProcessorLike, idx: int = 0):
    """Visualize a single sample with color-coded trainable regions."""
    # Get preprocessed sample
    prep_sample = preprocessed[idx]
    input_ids = prep_sample["input_ids"].tolist()
    loss_mask = prep_sample["loss_mask"].tolist()

    log.info(f"SAMPLE #{idx}")
    log.info("HIGHLIGHTED TEXT (BLUE = trainable, GREY = masked)")

    # Create color-highlighted text
    blue = "\033[38;5;153m"  # Very light blue text for trainable tokens
    grey = "\033[90m"  # Grey text for masked tokens
    reset = "\033[0m"  # Reset color

    output = []
    prev_state = None

    for i in range(len(input_ids)):
        is_train = loss_mask[i] == 1
        token = processor.decode([input_ids[i]])
        assert isinstance(token, str)

        # Switch colors when state changes
        if is_train != prev_state:
            output.append(blue if is_train else grey)
            prev_state = is_train

        output.append(token)

    output.append(reset)
    highlighted = "".join(output)

    log.info(highlighted)


def _normalize_conversation(
    conv: list[dict],
) -> list[dict]:
    """Normalize conversation to standard format with role/content keys.

    Args:
        conv: Raw conversation turns

    Returns:
        Normalized conversation
    """
    normalized = []
    for turn in conv:
        role = turn.get("from") or turn.get("role") or ""
        content = turn.get("value") or turn.get("content") or ""

        # Map various role names to standard user/assistant
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant"):
            role = "assistant"
        elif role == "system":
            role = "system"
        elif role == "developer":
            role = "developer"
        elif role == "tool":
            role = "tool"
        else:
            # Treat unknown roles (e.g. model names in on-policy data) as assistant.
            if role not in _warned_roles:
                _warned_roles.add(role)
                log.warning(f"Mapping unknown role '{role}' → 'assistant'")
            role = "assistant"

        # Build normalized turn with role and content
        normalized_turn = {"role": role, "content": content}

        # Preserve tool_calls and tool_call_id if present
        if turn.get("tool_calls"):
            normalized_turn["tool_calls"] = turn["tool_calls"]
        if turn.get("tool_call_id"):
            normalized_turn["tool_call_id"] = turn["tool_call_id"]

        thinking = turn.get("thinking") or turn.get("reasoning_content")
        if thinking:
            normalized_turn["thinking"] = thinking
            normalized_turn["reasoning_content"] = thinking

        normalized.append(normalized_turn)

    return normalized


def _adapt_part_for_vllm(part: str | dict):
    if isinstance(part, str):
        return {"type": "text", "text": part}

    part_type = part["type"]

    if part_type == "text":
        return {"type": "text", "text": part["text"]}

    for modality in ("image", "video", "audio"):
        if part_type == modality:
            if local_path := part.get("path"):
                file_url = f"file://{Path(local_path).absolute()}"
                return {"type": f"{modality}_url", f"{modality}_url": {"url": file_url}}
            if url := part.get("url"):
                return {"type": f"{modality}_url", f"{modality}_url": {"url": url}}

            if part.get("base64"):
                expr = {"type": modality, "base64": "..."}
                raise ValueError(
                    f"Content part {expr} is not supported. To avoid copying "
                    f"the {modality} when saving the preprocessed dataset, "
                    f"please express {modality} inputs using file paths or URLs."
                )
            if part.get(modality):
                expr = {"type": modality, modality: "..."}
                raise ValueError(
                    f"Content part {expr} is not supported. To avoid copying "
                    f"the {modality} when saving the preprocessed dataset, "
                    f"please express {modality} inputs using file paths or URLs."
                )

            expr = {"type": modality} | {k: "..." for k in part if k != "type"}
            raise NotImplementedError(f"Unknown content part: {expr}")

    expr = dict.fromkeys(part.keys(), "...")
    raise NotImplementedError(f"Unknown content part: {expr}")


def _adapt_turn_for_vllm(turn: dict):
    if isinstance(turn["content"], str):
        return turn

    return turn | {"content": [_adapt_part_for_vllm(part) for part in turn["content"]]}


def _adapt_conv_for_vllm(normalized_conv: list[dict]):
    return [_adapt_turn_for_vllm(turn) for turn in normalized_conv]


class BoundaryUnstableError(ValueError):
    """The chat template is not prefix-stable at an assistant turn boundary."""


class BoundaryRow(TypedDict):
    input_ids: list[int]
    loss_mask: list[int]
    conv: list[dict]  # prefix through this turn; multimodal rows re-send it


def _encode_render(
    conv_prefix: list[dict],
    render_endpoint: str,
    *,
    add_generation_prompt: bool,
    max_length: int,
    tools: list[dict] | None = None,
) -> list[int]:
    """Render a conversation prefix, bounded to the training window.

    ``render_endpoint`` is a vLLM server base URL, or ``local`` to render
    in-process with the target model's tokenizer instead (see
    :mod:`speculators.data_generation.local_render`).
    """
    messages = _adapt_conv_for_vllm(conv_prefix)
    if render_endpoint == LOCAL_RENDER_ENDPOINT:
        return render_conversation_local(
            messages,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            truncate_prompt_tokens=max_length,
            truncation_side="right",
        )
    return render_conversation(
        render_endpoint,
        messages,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
        truncate_prompt_tokens=max_length,
        truncation_side="right",
    )


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    length = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        length += 1
    return length


def _render_boundary_rows(
    normalized_conv: list[dict],
    render_endpoint: str,
    max_length: int,
    *,
    tools: list[dict] | None = None,
) -> list[BoundaryRow]:
    """Build one training row per assistant turn, masked at its render boundary.

    For assistant turn ``j``, the boundary is where the ``conv[:j+1]`` full render
    extends the ``conv[:j]`` generation-prompt render: earlier tokens are context
    (mask 0), later ones supervised (mask 1). If the generation prompt itself
    diverges -- a pre-filled ``<think>`` scaffold vs recorded reasoning, as in
    DeepSeek-R1 distills and Qwen3.5 with reasoning content -- the boundary falls
    back to the common prefix, valid only if history agrees.

    Every turn gets its own row, carrying the history re-rendered the way
    inference would see it. Trailing non-assistant messages are dropped, and a
    turn whose context alone fills ``max_length`` is skipped -- only that turn,
    since a later one can fit again once the template drops history reasoning.

    Raises:
        BoundaryUnstableError: the renders diverge inside history.
    """
    rows: list[BoundaryRow] = []

    for j, turn in enumerate(normalized_conv):
        # j == 0 has no preceding context to bound against; keep it as context only.
        if turn["role"] != "assistant" or j == 0:
            continue

        prompt_ids = _encode_render(
            normalized_conv[:j],
            render_endpoint,
            add_generation_prompt=True,
            max_length=max_length,
            tools=tools,
        )
        if len(prompt_ids) >= max_length:
            # Not a break: templates that strip history reasoning (Qwen3,
            # DeepSeek-R1) shrink the context, so a later turn can fit again.
            continue

        full_ids = _encode_render(
            normalized_conv[: j + 1],
            render_endpoint,
            add_generation_prompt=False,
            max_length=max_length,
            tools=tools,
        )
        if full_ids[: len(prompt_ids)] == prompt_ids:
            boundary = len(prompt_ids)
        else:
            # Generation prompt diverges (scaffold vs recorded reasoning): use
            # the common prefix, valid only if history itself agrees (below).
            boundary = _common_prefix_len(prompt_ids, full_ids)
            hist_ids = _encode_render(
                normalized_conv[:j],
                render_endpoint,
                add_generation_prompt=False,
                max_length=max_length,
                tools=tools,
            )
            if full_ids[: len(hist_ids)] != hist_ids or boundary < len(hist_ids):
                raise BoundaryUnstableError(
                    f"prompt and full renders diverge inside history at "
                    f"assistant turn {j}; cannot derive a boundary loss mask"
                )

        rows.append(
            {
                "input_ids": full_ids,
                "loss_mask": [0] * boundary + [1] * (len(full_ids) - boundary),
                "conv": normalized_conv[: j + 1],
            }
        )

    return rows


def _parse_conv_tools(conv_tools: object, idx: int) -> list | None:
    """Parse the tools JSON string for one conversation; warn and return None
    on invalid JSON or unexpected types."""
    if not conv_tools:
        return None
    if isinstance(conv_tools, list):
        return conv_tools
    if not isinstance(conv_tools, str):
        log.warning(
            f"Non-string value in tools column for conversation {idx}: "
            f"{type(conv_tools).__name__}, proceeding without tools"
        )
        return None
    try:
        return json.loads(conv_tools)
    except json.JSONDecodeError as e:
        log.warning(
            f"Invalid JSON in tools column for conversation {idx}: {e}, "
            "proceeding without tools"
        )
        return None


def _render_conversation_rows(
    conv: list[dict],
    conv_tools: object,
    idx: int,
    render_endpoint: str,
    max_length: int,
) -> list[BoundaryRow] | None:
    """Render one valid conversation; return ``None`` when it is unusable."""
    if not conv or not isinstance(conv, list):
        return None

    normalized_conv = _normalize_conversation(conv)
    if not normalized_conv:
        return None

    parsed_tools = _parse_conv_tools(conv_tools, idx)
    try:
        return _render_boundary_rows(
            normalized_conv,
            render_endpoint,
            max_length,
            tools=parsed_tools,
        )
    except RenderRouteError:
        raise
    # One row the render endpoint or boundary derivation can't handle must
    # not kill the run. The failure modes can't be enumerated -- templates
    # are swappable and raise arbitrary types -- so catch broadly and skip.
    except Exception as e:
        log.error(f"Failed to process conversation {idx}: {type(e).__name__}: {e}")
        return []


def _append_row(
    results: dict[str, list],
    input_ids: list[int],
    loss_mask: list[int],
    max_length: int,
    minimum_valid_tokens: int | None,
) -> Literal["kept", "unsupervised", "filtered"]:
    """Clip to the window, filter, and tensorize a row into ``results``.

    Returns "unsupervised" (no supervised tokens in-window), "filtered" (below
    ``minimum_valid_tokens``), or "kept".
    """
    input_ids = input_ids[:max_length]
    loss_mask = loss_mask[:max_length]
    num_valid_tokens = sum(loss_mask)
    if num_valid_tokens == 0:
        return "unsupervised"
    if minimum_valid_tokens is not None and num_valid_tokens < minimum_valid_tokens:
        return "filtered"
    results["input_ids"].append(torch.tensor(input_ids, dtype=torch.long))
    results["loss_mask"].append(torch.tensor(loss_mask, dtype=torch.bool))
    results["seq_len"].append(len(input_ids))
    return "kept"


def _append_boundary_rows(
    results: dict[str, list],
    rows: list[BoundaryRow],
    max_length: int,
    minimum_valid_tokens: int | None,
) -> tuple[int, int, int]:
    """Append rendered rows and return kept, unsupervised, and
    maybe-truncated counts.
    """
    num_kept = 0
    num_unsupervised = 0
    num_maybe_truncated = 0

    for row in rows:
        # vLLM applies the requested right-side truncation before returning the
        # render. A row at the limit may therefore have been truncated, but the
        # render response does not expose the original length.
        maybe_truncated = len(row["input_ids"]) >= max_length
        status = _append_row(
            results,
            row["input_ids"],
            row["loss_mask"],
            max_length,
            minimum_valid_tokens,
        )
        num_unsupervised += status == "unsupervised"
        num_maybe_truncated += maybe_truncated and status == "kept"
        if status == "kept":
            num_kept += 1
            if "messages" in results:
                messages = _adapt_conv_for_vllm(row["conv"])
                results["messages"].append(messages)
                results["is_multimodal"].append(has_multimodal_content(messages))

    return num_kept, num_unsupervised, num_maybe_truncated


def _warn_seq_length(
    num_unsupervised: int,
    num_maybe_truncated: int,
    max_length: int,
) -> None:
    """Warn when ``--seq-length`` cost supervision: all of it, or just the tail."""
    if num_unsupervised:
        log.warning(
            f"Dropped {num_unsupervised} rows with no supervised tokens. "
            f"If unexpected, consider increasing --seq-length to avoid "
            f"truncating assistant responses."
        )
    if num_maybe_truncated:
        log.warning(
            f"{num_maybe_truncated} rows may have been truncated because "
            f"their seq_length==max_seq_length ({max_length}). The assistant "
            "turn may be cut mid-response. Raise --seq-length to reduce truncation."
        )


def _passthrough_pretokenized(
    examples: dict, max_length: int, minimum_valid_tokens: int | None = None
) -> dict[str, list]:
    """Carry speculator-format ``(input_ids, loss_mask)`` rows through.

    The producer already recorded which target-model tokens are supervised, so
    these rows only need truncation and filtering.
    """
    results: dict[str, list] = {"input_ids": [], "loss_mask": [], "seq_len": []}
    num_unsupervised = 0
    num_maybe_truncated = 0
    for ids, mask in zip(examples["input_ids"], examples["loss_mask"], strict=True):
        # A per-row length skew survives strict= column pairing; the collator
        # packs each key independently and would shift the mask silently.
        if len(ids) != len(mask):
            raise ValueError(
                f"Speculator-format row shape mismatch: "
                f"input_ids={len(ids)}, loss_mask={len(mask)}"
            )
        status = _append_row(results, ids, mask, max_length, minimum_valid_tokens)
        num_unsupervised += status == "unsupervised"
        # Kept-but-truncated only: a row clipped past its boundary reports as
        # unsupervised above, and would otherwise be counted twice.
        num_maybe_truncated += status == "kept" and len(ids) > max_length
    _warn_seq_length(num_unsupervised, num_maybe_truncated, max_length)
    return results


def _preprocess_batch(
    examples: dict,
    is_multimodal: bool,
    render_endpoint: str | None,
    max_length: int,
    minimum_valid_tokens: int | None = None,
    local_render_model_path: str | None = None,
    local_render_trust_remote_code: bool = False,
) -> dict[str, list]:
    """Convert on-policy conversations or speculator-format rows for training."""

    # Re-establish the local-render configuration inside this process. Under
    # the fork start method workers inherit the parent's module state; under
    # forkserver/spawn they do not, so the (picklable) model path is threaded
    # through the map closure and applied here. Free no-op when unchanged.
    if render_endpoint == LOCAL_RENDER_ENDPOINT:
        ensure_local_render(
            local_render_model_path, trust_remote_code=local_render_trust_remote_code
        )

    # Speculator-format rows already carry their supervision mask; pass them
    # through instead of re-rendering.
    if "input_ids" in examples and "loss_mask" in examples:
        return _passthrough_pretokenized(examples, max_length, minimum_valid_tokens)

    if render_endpoint is None:
        raise ValueError(
            "render_endpoint is required to convert natural-language "
            "conversations to speculator training rows"
        )

    results: dict[str, list] = {"input_ids": [], "loss_mask": [], "seq_len": []}
    conversations: list[list[dict]] = examples.get("conversations", [])

    # MM inputs are extracted via the Chat Completions API, which needs the
    # original messages -- token ids alone cannot carry the images.
    if is_multimodal:
        results["messages"] = []
        results["is_multimodal"] = []

    if not conversations:
        log.warning(f"No conversations key found. Keys: {list(examples.keys())}")
        return results

    tools_col = examples.get("tools")
    if tools_col is not None and len(tools_col) != len(conversations):
        log.warning(
            f"Tools column length ({len(tools_col)}) does not match "
            f"conversations length ({len(conversations)}), proceeding without tools"
        )
        tools_col = None

    num_unsupervised = 0
    num_maybe_truncated = 0
    num_convs_in = 0
    num_convs_empty = 0

    for idx, conv in enumerate(conversations):
        conv_tools = tools_col[idx] if tools_col is not None else None
        rows = _render_conversation_rows(
            conv,
            conv_tools,
            idx,
            render_endpoint,
            max_length,
        )
        if rows is None:
            continue

        num_convs_in += 1
        num_kept, row_unsupervised, row_maybe_truncated = _append_boundary_rows(
            results,
            rows,
            max_length,
            minimum_valid_tokens,
        )
        num_unsupervised += row_unsupervised
        num_maybe_truncated += row_maybe_truncated
        num_convs_empty += num_kept == 0

    _warn_seq_length(
        num_unsupervised,
        num_maybe_truncated,
        max_length,
    )
    if num_convs_empty:
        log.warning(
            f"{num_convs_empty}/{num_convs_in} conversations produced no training "
            f"rows (no assistant turn with context, unstable template, or fully "
            f"truncated)"
        )
    num_rows = len(results["input_ids"])
    if num_rows > num_convs_in:
        log.info(f"Per-turn fan-out: {num_convs_in} conversations -> {num_rows} rows")

    return results


def _unify_conversation_column(ds: HFDataset) -> HFDataset:
    """Unifying ``messages`` and ``conversations`` from dataset, right after loading.

    A dataset with only ``messages`` is renamed to ``conversations``. When
    both columns exist, each row picks the ``messages`` value when
    non-empty and falls back to its ``conversations`` value. Datasets
    without a ``messages`` column (pretokenized rows, presets) pass
    through untouched. On-disk mixes of the two formats are not supported,
    so pass each source as a separate ``--data`` argument instead.
    """
    cols = set(ds.column_names)
    if "messages" not in cols:
        return ds
    if "conversations" not in cols:
        return ds.rename_column("messages", "conversations")
    ds = ds.map(lambda row: {"conversations": row["messages"] or row["conversations"]})
    return ds.remove_columns("messages")


def build_speculator_training_dataset(
    dataset: HFDataset,
    processor: ProcessorLike,
    max_length: int = 2048,
    num_proc: int = 8,
    *,
    render_endpoint: str | None = None,
    minimum_valid_tokens: int | None = None,
    local_render_model_path: str | None = None,
    local_render_trust_remote_code: bool = False,
) -> HFDataset:
    """Build a speculator training dataset with render-boundary loss masks.

    Both accepted representations contain responses produced by the target
    model. Natural-language conversations are tokenized by the vLLM ``/render``
    endpoint and masked at each assistant-turn boundary, fanning out to one row
    per assistant turn. Rendering only converts representation; it does not
    generate responses or make arbitrary data on-policy. Speculator-format rows
    already carry ``input_ids`` and ``loss_mask`` and pass straight through.

    Args:
        dataset: On-policy natural-language conversations, or speculator-format
            rows containing ``input_ids`` and ``loss_mask``.
        processor: Processor, used to detect multimodal inputs and to decode.
        max_length: Maximum sequence length.
        num_proc: Number of worker processes; each renders concurrently.
        render_endpoint: Base URL of a vLLM server, or ``local`` to render
            in-process with the target model's tokenizer (no server). Required
            unless the dataset is already in speculator format.
        minimum_valid_tokens: Minimum supervised tokens for a row to be kept.
        local_render_model_path: Target model path for ``render_endpoint='local'``.
            Defaults to the configuration installed by ``configure_local_render``
            in the parent process so it can be pickled into map workers under
            spawn/forkserver start methods.
        local_render_trust_remote_code: Whether to trust remote code when
            loading the local renderer tokenizer.
    """
    # Under spawn/forkserver, map workers do not inherit module state from the
    # parent. Carry the configured local-render path through the picklable map
    # closure so _preprocess_batch can reconfigure itself in each worker.
    if render_endpoint == LOCAL_RENDER_ENDPOINT and local_render_model_path is None:
        configured = get_local_render_config()
        if configured is not None:
            model_path, trust_remote_code = configured
            local_render_model_path = model_path
            local_render_trust_remote_code = (
                local_render_trust_remote_code or trust_remote_code
            )

    # Unify the conversation and message column right after dataset loading
    dataset = _unify_conversation_column(dataset)

    original_cols = dataset.column_names
    # These rows carry their supervision mask, so _preprocess_batch passes them
    # through without rendering or boundary derivation.
    pretokenized = {"input_ids", "loss_mask"} <= set(original_cols)
    # Multimodal rows keep their `messages` so the images survive to hidden-state
    # extraction. Compute once here rather than pickling the heavyweight processor
    # into every map worker just to recheck it.
    is_multimodal = isinstance(processor, ProcessorMixin)

    if pretokenized:
        log.info("Speculator-format rows: using their loss mask, skipping render")
        # Dataset.map otherwise preserves an existing integer mask schema.
        dataset = dataset.cast_column("loss_mask", List(Value("bool")))
    elif render_endpoint is None:
        raise ValueError(
            "render_endpoint is required to convert natural-language "
            "conversations to speculator training rows. Pass --render-endpoint "
            "pointing at the target model's vLLM server."
        )
    else:
        log.info("Deriving loss masks from vLLM render boundaries")

    # Avoid CPU contention for MM processing:
    # https://github.com/vllm-project/vllm/pull/31879
    with set_default_torch_num_threads() if is_multimodal else nullcontext():
        dataset = dataset.map(
            lambda examples: _preprocess_batch(
                examples,
                is_multimodal,
                render_endpoint,
                max_length,
                minimum_valid_tokens,
                local_render_model_path,
                local_render_trust_remote_code,
            ),
            batched=True,
            num_proc=num_proc,
            # Small batches bound worker peak memory: a batched map call holds
            # ALL rows of every conversation in the batch at once, and at
            # large max_length (250k) one giant multi-turn conversation alone
            # yields >1GB of token-id lists. batch_size=1000 at seq_length=
            # 250000 OOM-killed workers on a 1TB host; 50 keeps the worst
            # batch in the single-digit GB without changing total work.
            batch_size=50,
            remove_columns=original_cols,
            keep_in_memory=True,  # skip caching
        )

    dataset = _drop_unused_messages(dataset)
    dataset.set_format(type="torch")
    return dataset


def _drop_unused_messages(dataset: HFDataset) -> HFDataset:
    """Drop the ``messages`` column when no row is multimodal.

    Processor-based models write ``messages`` for every row, but the trainer
    only forwards it for multimodal rows, so a text-only dataset would store
    the full conversation text unused. Decided after ``map`` rather than per
    batch so every map shard keeps the same schema.
    """
    if "is_multimodal" not in dataset.column_names:
        return dataset
    drop = ["is_multimodal"]
    if not any(dataset["is_multimodal"]):
        log.info("No multimodal rows: not storing the messages column")
        drop.append("messages")
    return dataset.remove_columns(drop)


def _load_hf_dataset(spec: str) -> tuple[HFDataset, None]:
    """Load an arbitrary HuggingFace dataset from an ``hf:`` spec.

    Args:
        spec: ``hf:<dataset_id>[:<subset>:<split>]``. The split defaults to
            ``train``. A single suffix (``hf:<id>:<split>``) selects a split
            without a subset; both can be given as ``hf:<id>:<subset>:<split>``.

    Returns:
        Tuple of (raw_dataset, None). No normalize_fn is applied: the dataset
        must already be in conversations or messages format (unified to
        ``conversations`` right after loading).

    Raises:
        ValueError: If the spec is malformed or the loaded dataset has no
            ``conversations`` column.
    """
    subset: str | None
    match spec.removeprefix("hf:").split(":"):
        case [hf_id]:
            subset, split = None, "train"
        case [hf_id, split]:
            subset = None
        case [hf_id, subset, split]:
            pass
        case _:
            raise ValueError(
                f"Invalid hf: spec '{spec}'. "
                f"Expected hf:<dataset_id>[:<subset>:<split>]."
            )

    if not hf_id:
        raise ValueError(f"Invalid hf: spec '{spec}': missing dataset id.")
    if subset == "":
        raise ValueError(f"Invalid hf: spec '{spec}': empty subset.")
    if not split:
        raise ValueError(f"Invalid hf: spec '{spec}': empty split.")

    raw_dataset = load_dataset(hf_id, name=subset, split=split)

    columns = set(raw_dataset.column_names)
    if (
        not columns & {"conversations", "messages"}
        and not {"input_ids", "loss_mask"} <= columns
    ):
        raise ValueError(
            f"HuggingFace dataset '{hf_id}' (split '{split}') is not in "
            "a supported format: expected a conversations format with a "
            "'conversations' or 'messages' column or a pre-tokenized format "
            f"'input_ids' and 'loss_mask', but found {raw_dataset.column_names}. "
            "Pass a dataset in one of those formats."
        )

    return raw_dataset, None


def _load_hf_jsonl_file(spec: str) -> tuple[HFDataset, None]:
    """Download and load one JSON/JSONL file from a Hugging Face dataset repo.

    The URI form is ``hf://datasets/<org>/<repo>/<path>``. Keeping the
    download here means the normal prepare-data path still handles rendering,
    pretokenized pass-through, and output caching uniformly.
    """
    match spec.removeprefix("hf://datasets/").split("/", 2):
        case [organization, dataset, filename] if all(
            (organization, dataset, filename)
        ):
            pass
        case _:
            raise ValueError(
                f"Invalid Hugging Face JSONL URI '{spec}'. Expected "
                "hf://datasets/<organization>/<dataset>/<file>.jsonl."
            )

    repo_id = f"{organization}/{dataset}"
    if not filename.endswith((".json", ".jsonl")):
        raise ValueError(
            f"Hugging Face source '{spec}' must point to a .json or .jsonl file."
        )
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
    )
    return load_dataset("json", data_files=local_path, split="train"), None


def load_raw_dataset(
    train_data_path: str,
) -> tuple[HFDataset, None]:
    """Load a raw dataset from one of several source types.

    Resolution order:
        1. ``hf://datasets/<org>/<repo>/<file>.jsonl`` Hugging Face JSONL URI.
        2. Local ``.json``/``.jsonl`` file.
        3. Local directory: recursively load all ``*.json``/``*.jsonl`` files
           as a single dataset.
        4. ``hf:<id>[:<subset>:<split>]`` for an arbitrary HuggingFace dataset.

    Args:
        train_data_path: File path, directory path, or ``hf:`` spec.

    Returns:
        Tuple of (raw_dataset, None).

    Raises:
        ValueError: If the source cannot be resolved or a local directory
            contains no ``.json``/``.jsonl`` files.
    """
    # 1. Hugging Face dataset repository JSONL file.
    if train_data_path.startswith("hf://datasets/"):
        return _load_hf_jsonl_file(train_data_path)

    # 2. Local file
    if train_data_path.endswith((".jsonl", ".json")):
        return load_dataset("json", data_files=train_data_path, split="train"), None

    # 3. Local directory
    path = Path(train_data_path)
    if path.is_dir():
        data_files = sorted(
            str(p) for p in (*path.rglob("*.json"), *path.rglob("*.jsonl"))
        )
        if not data_files:
            raise ValueError(
                f"No .json/.jsonl files found in directory: {train_data_path}"
            )
        return load_dataset("json", data_files=data_files, split="train"), None

    # 4. Arbitrary HuggingFace dataset
    if train_data_path.startswith("hf:"):
        return _load_hf_dataset(train_data_path)

    raise ValueError(
        f"Unsupported dataset: {train_data_path}. Supported: local .json/.jsonl "
        "file, hf://datasets/<org>/<repo>/<file>.jsonl, local directory of "
        ".json/.jsonl files, or hf:<id>[:<subset>:<split>]. "
        "Use `speculators regenerate-responses` for raw presets, "
        "then pass its generated JSONL to prepare-data."
    )


def get_tokenizer(processor: ProcessorLike):
    if isinstance(processor, ProcessorMixin):
        return processor.tokenizer  # type: ignore[attr-defined]

    return processor


def _resolve_pad_token(processor: ProcessorLike):
    tokenizer = get_tokenizer(processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def load_processor(target_model_path: str, *, trust_remote_code: bool = False):
    processor = AutoProcessor.from_pretrained(
        target_model_path,
        trust_remote_code=trust_remote_code,
    )
    _resolve_pad_token(processor)

    return processor


def load_and_preprocess_dataset(
    target_model_path: str,
    train_data_paths: list[str],
    *,
    seq_length: int,
    build_dataset_num_proc: int = 8,
    seed: int = 0,
    max_samples: int | None = None,
    token_freq_path: Path | str = "./token_freq.pt",  # noqa: S107
    render_endpoint: str | None = None,
    minimum_valid_tokens: int | None = None,
    allow_empty_output: bool = False,
    trust_remote_code: bool = False,
    skip_token_freq: bool = True,
) -> tuple[HFDataset, ProcessorLike]:
    """Load, tokenize, and preprocess a dataset for speculator training.

    Natural-language conversations containing target-model responses are
    tokenized by a vLLM ``/render`` endpoint and masked at each assistant-turn
    boundary. Speculator-format rows pass straight through. Rendering converts
    representation; it does not generate or validate response provenance.
    Caching is handled automatically by HuggingFace datasets.

    Args:
        target_model_path: HuggingFace model ID or local path
        train_data_path: Dataset name or path to JSON/JSONL file
        seq_length: Maximum sequence length
        build_dataset_num_proc: Number of processes for dataset building
        seed: Random seed for shuffling
        max_samples: Optional limit on number of samples
        token_freq_path: Path to save token frequency distribution
        cache_dir: Directory to cache HuggingFace datasets (optional)
        render_endpoint: Base URL of a running vLLM server (e.g.
            ``http://localhost:8000``) used to render conversations, or
            ``local`` to render in-process with the target model's tokenizer
            (no server; text-only). Required unless every dataset is already
            in speculator format.
        minimum_valid_tokens: Number of tokens to consider for a valid sample
        allow_empty_output: If True, allow returning an empty dataset instead of
                          raising when no samples survive preprocessing.
        trust_remote_code: If True, allows executing code from HF Hub.

    Returns:
        Tuple of (preprocessed_dataset, processor)
    """
    if minimum_valid_tokens is not None and minimum_valid_tokens < 0:
        raise ValueError("minimum_valid_tokens must be >= 0")
    log.section("Starting dataset preprocessing")
    if minimum_valid_tokens is not None:
        log.info(
            f"Filtering samples with fewer than {minimum_valid_tokens} valid tokens"
        )

    log.subsection("Loading processor")
    processor = load_processor(target_model_path, trust_remote_code=trust_remote_code)

    processor_has_chat_template = (
        hasattr(processor, "apply_chat_template")
        and getattr(processor, "chat_template", None) is not None
    )

    if render_endpoint is not None:
        if render_endpoint == LOCAL_RENDER_ENDPOINT:
            log.info(
                "Rendering conversations in-process with the target model's "
                "tokenizer (no vLLM server)"
            )
            # Configure before the dataset map forks workers; each worker
            # builds its own renderer from the inherited configuration.
            configure_local_render(
                target_model_path, trust_remote_code=trust_remote_code
            )
        else:
            log.info(f"Rendering conversations via vLLM endpoint: {render_endpoint}")

    processed_datasets = []
    for train_data_path in train_data_paths:
        log.subsection(f"Processing {train_data_path}")
        raw_dataset, _ = load_raw_dataset(train_data_path)
        raw_dataset = raw_dataset.shuffle(seed=seed)

        if max_samples is not None and len(raw_dataset) > 3 * max_samples:
            # Reduce size to 3 * max_samples to reduce processing
            # This will then be reduced further to max_samples
            # after combining datasets and shuffling
            raw_dataset = raw_dataset.select(range(3 * max_samples))

        pretokenized = {"input_ids", "loss_mask"} <= set(raw_dataset.column_names)
        # With a remote render endpoint the chat template is applied
        # server-side, so a local processor without a chat_template attribute
        # is fine. The in-process renderer applies it locally, so there it is
        # required.
        if (
            not pretokenized
            and not processor_has_chat_template
            and (render_endpoint is None or render_endpoint == LOCAL_RENDER_ENDPOINT)
        ):
            raise ValueError(
                f"Processor for {target_model_path} does not support chat templates. "
                "Please use a model with a pre-configured chat template, provide "
                "pre-tokenized input_ids and loss_mask columns, or pass "
                "--render-endpoint so vLLM renders conversations server-side."
            )

        log.info(f"Loaded {len(raw_dataset)} samples")

        preprocessed_dataset = build_speculator_training_dataset(
            dataset=raw_dataset,
            processor=processor,
            max_length=seq_length,
            num_proc=build_dataset_num_proc,
            render_endpoint=render_endpoint,
            minimum_valid_tokens=minimum_valid_tokens,
            local_render_model_path=(
                target_model_path
                if render_endpoint == LOCAL_RENDER_ENDPOINT
                else None
            ),
            local_render_trust_remote_code=trust_remote_code,
        )
        if minimum_valid_tokens is not None:
            log.info(f"Kept {len(preprocessed_dataset)} samples after filtering")
        processed_datasets.append(preprocessed_dataset)

    combined_dataset = concatenate_datasets(processed_datasets)
    combined_dataset = combined_dataset.shuffle(seed=seed)
    if max_samples is not None and len(combined_dataset) > max_samples:
        combined_dataset = combined_dataset.select(range(max_samples))

    if len(combined_dataset) == 0 and not allow_empty_output:
        raise ValueError(
            "No samples remain after preprocessing. Check the dataset schema, "
            "assistant masking, and --minimum-valid-tokens. Pass "
            "--allow-empty-output if an empty dataset is intentional."
        )

    if not skip_token_freq:
        log.subsection("Computing token frequency distribution")
        save_token_frequency_distribution(
            dataset=combined_dataset,
            output_path=token_freq_path,
        )

    if len(combined_dataset) == 0:
        log.warning("No samples remain after preprocessing; skipping visualization")
    else:
        log.subsection("Visualizing sample")
        _visualize_sample(combined_dataset, processor, idx=0)

    log.section("Dataset preprocessing complete")

    return combined_dataset, processor

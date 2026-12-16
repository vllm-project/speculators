"""Vocabulary mapping utilities for draft model training."""

import logging
from collections import Counter
from collections.abc import Iterable
from numbers import Integral
from pathlib import Path
from typing import Any, SupportsIndex

import torch
from datasets import Dataset as HFDataset
from tqdm import tqdm  # type: ignore[import-untyped]
from transformers import AutoConfig

logger = logging.getLogger("speculators")

__all__ = [
    "build_vocab_mappings_from_distribution",
    "combine_token_frequency_distributions",
    "get_reserved_token_ids",
    "get_target_vocab_size",
    "save_token_frequency_distribution",
]


def save_token_frequency_distribution(
    dataset: HFDataset,
    output_path: Path | str = "./token_freq.pt",
) -> Path:
    """Save token frequency distribution from the dataset.

    Args:
        dataset: HuggingFace dataset with input_ids and loss_mask
        output_path: Path where to save the token frequency distribution

    Returns:
        Path to the saved frequency distribution file
    """
    path = Path(output_path)
    if path.exists():
        logger.warning(
            f"Reusing existing token frequency distribution at '{path}' without "
            "recounting. The d2t/t2d vocab mappings derived from it will reflect "
            "the dataset and tokenizer of the run that wrote that file; delete "
            "it (or pass a different output path) when the dataset or target "
            "model changed."
        )
        return path

    token_freq: Counter[int] = Counter()
    for item in tqdm(dataset, desc="Counting token frequencies"):
        input_ids = item["input_ids"]
        loss_mask = item["loss_mask"]
        # Only count tokens where loss_mask is 1 (assistant tokens)
        masked_token_ids = input_ids[loss_mask.to(torch.bool)]
        unique_ids, counts = masked_token_ids.unique(return_counts=True)
        batch_token_freq = dict(zip(unique_ids.tolist(), counts.tolist(), strict=True))
        token_freq.update(batch_token_freq)

    token_freq_dict = dict(token_freq)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(token_freq_dict, path)
    return path


def combine_token_frequency_distributions(
    token_freq_paths: list[str | Path],
    output_path: str | Path,
):
    """Combine multiple token frequency distributions into a single file."""
    token_freq_dicts = [
        torch.load(path, weights_only=True) for path in token_freq_paths
    ]
    combined_token_freq: Counter[int] = Counter()
    for token_freq_dict in token_freq_dicts:
        combined_token_freq.update(token_freq_dict)
    combined_token_freq_dict = dict(combined_token_freq)
    torch.save(combined_token_freq_dict, output_path)


def _chat_template_text(tokenizer: Any) -> str:
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str):
        return template
    if isinstance(template, dict):
        return "\n".join(v for v in template.values() if isinstance(v, str))
    if isinstance(template, list):
        parts = [
            item["template"]
            for item in template
            if isinstance(item, dict) and isinstance(item.get("template"), str)
        ]
        return "\n".join(parts)
    return ""


def _as_valid_token_id(tid: Any, target_vocab_size: int) -> int | None:
    if isinstance(tid, bool) or not isinstance(tid, Integral):
        return None
    value = int(tid)
    return value if 0 <= value < target_vocab_size else None


def get_reserved_token_ids(
    tokenizer: Any,
    target_vocab_size: int,
) -> list[int]:
    """Return sorted special and chat-template added token IDs within target vocab.

    Covers both ``all_special_ids`` and added tokens referenced in
    ``chat_template`` (such as ``<tool_call>`` or ``<think>`` on tokenizers
    that register them with ``special=False``) without pinning unused reserved
    placeholder slots.
    """
    reserved: set[int] = set()

    raw_special_ids = getattr(tokenizer, "all_special_ids", None)
    if raw_special_ids is not None:
        for tid in raw_special_ids:
            valid_id = _as_valid_token_id(tid, target_vocab_size)
            if valid_id is not None:
                reserved.add(valid_id)

    template_text = _chat_template_text(tokenizer)
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if template_text and isinstance(added, dict):
        for tid, token in added.items():
            valid_id = _as_valid_token_id(tid, target_vocab_size)
            if valid_id is None:
                continue
            content = (
                token if isinstance(token, str) else getattr(token, "content", None)
            )
            if (
                isinstance(content, str)
                and len(content) > 1
                and not content.isspace()
                and content in template_text
            ):
                reserved.add(valid_id)

    return sorted(reserved)


def build_vocab_mappings_from_distribution(
    token_freq_dict: dict[int, int],
    draft_vocab_size: int,
    target_vocab_size: int,
    reserved_token_ids: Iterable[SupportsIndex] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build vocabulary mappings for draft model from token frequency distribution.

    When ``reserved_token_ids`` is given, those target token IDs are always kept
    in the draft vocabulary before filling the remaining slots by frequency.
    """
    reserved: set[int] = set()
    if reserved_token_ids is not None:
        for tid in reserved_token_ids:
            valid_id = _as_valid_token_id(tid, target_vocab_size)
            if valid_id is None:
                raise ValueError(
                    f"Reserved token ID {tid!r} is outside [0, {target_vocab_size})"
                )
            reserved.add(valid_id)
        if len(reserved) > draft_vocab_size:
            raise ValueError(
                f"Number of unique reserved tokens ({len(reserved)}) exceeds "
                f"draft_vocab_size ({draft_vocab_size})"
            )

    sorted_tokens = sorted(
        (tid for tid in token_freq_dict if tid not in reserved),
        key=lambda tid: (-token_freq_dict[tid], tid),
    )

    remaining = draft_vocab_size - len(reserved)
    selected_token_ids = sorted(reserved) + sorted_tokens[:remaining]

    if len(selected_token_ids) < draft_vocab_size:
        current_ids = set(selected_token_ids)
        for pad_id in range(target_vocab_size):
            if pad_id not in current_ids:
                selected_token_ids.append(pad_id)
                if len(selected_token_ids) >= draft_vocab_size:
                    break

    selected_token_ids.sort()

    # Store offset: target_token_id = draft_idx + draft_to_target[draft_idx]
    draft_to_target = torch.tensor(selected_token_ids, dtype=torch.long) - torch.arange(
        draft_vocab_size, dtype=torch.long
    )

    target_to_draft = torch.zeros(target_vocab_size, dtype=torch.bool)
    target_to_draft[selected_token_ids] = True

    return draft_to_target, target_to_draft


def get_target_vocab_size(
    target_vocab_size: int | None,
    target_model_path: str | Path | None,
    trust_remote_code: bool = False,
) -> int:
    """Resolve the target vocabulary size.

    Args:
        target_vocab_size: Explicitly configured target vocabulary size, if any.
        target_model_path: HuggingFace model path to read the vocabulary size
            from when ``target_vocab_size`` is not given.
        trust_remote_code: Whether to trust remote code when loading the model
            config.

    Returns:
        The resolved target vocabulary size.

    Raises:
        ValueError: If both or neither of ``target_vocab_size`` and
            ``target_model_path`` are provided.
    """
    has_vocab = target_vocab_size is not None
    has_model = target_model_path is not None

    if has_vocab and has_model:
        raise ValueError("Cannot specify both target-vocab-size and target-model-path")

    if not has_vocab and not has_model:
        raise ValueError("Must specify either target-vocab-size or target-model-path")

    if target_vocab_size is not None:
        return target_vocab_size

    if target_model_path is None:
        # Unreachable: validated above, but needed for mypy narrowing since
        # it cannot narrow through the has_model boolean.
        raise ValueError("Must specify either target-vocab-size or target-model-path")

    config = AutoConfig.from_pretrained(
        target_model_path,
        trust_remote_code=trust_remote_code,
    )

    # For multimodal models (Qwen3VL, etc.), extract text_config
    if hasattr(config, "text_config"):
        config = config.text_config

    return config.vocab_size

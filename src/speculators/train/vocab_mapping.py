"""Vocabulary mapping utilities for draft model training."""

import logging
from collections import Counter
from pathlib import Path

import torch
from datasets import Dataset as HFDataset
from tqdm import tqdm  # type: ignore[import-untyped]
from transformers import AutoConfig

logger = logging.getLogger("speculators")

__all__ = [
    "build_vocab_mappings_from_distribution",
    "build_vocab_mappings_with_language_shares",
    "combine_token_frequency_distributions",
    "get_target_vocab_size",
    "language_token_coverage",
    "save_token_frequency_distribution",
    "select_tokens_with_language_shares",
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


def build_vocab_mappings_from_distribution(
    token_freq_dict: dict[int, int],
    draft_vocab_size: int,
    target_vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build vocabulary mappings for draft model from token frequency distribution."""

    sorted_tokens = sorted(
        token_freq_dict, key=lambda tid: (-token_freq_dict[tid], tid)
    )

    num_tokens_to_select = min(draft_vocab_size, len(sorted_tokens))
    selected_token_ids = sorted_tokens[:num_tokens_to_select]

    if len(selected_token_ids) < draft_vocab_size:
        current_ids = set(selected_token_ids)
        for tid in range(draft_vocab_size):
            if tid not in current_ids:
                selected_token_ids.append(tid)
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


def _language_quotas(
    token_freqs: dict[str, dict[int, int]],
    draft_vocab_size: int,
    reserved_fraction: float,
    reserved_tokens: dict[str, int] | None,
) -> dict[str, int]:
    """Check the arguments and return the number of tokens reserved per language."""
    if not 0.0 <= reserved_fraction <= 1.0:
        raise ValueError(
            f"reserved_fraction must be in [0, 1], got {reserved_fraction}"
        )
    reserved_tokens = reserved_tokens or {}
    unknown = set(reserved_tokens) - set(token_freqs)
    if unknown:
        raise ValueError(f"reserved_tokens names unknown languages: {sorted(unknown)}")
    negative = {lang: n for lang, n in reserved_tokens.items() if n < 0}
    if negative:
        raise ValueError(f"reserved_tokens values must be >= 0, got {negative}")
    even_share = int(reserved_fraction * draft_vocab_size / max(len(token_freqs), 1))
    quotas = {lang: reserved_tokens.get(lang, even_share) for lang in token_freqs}
    if sum(quotas.values()) > draft_vocab_size:
        raise ValueError(
            f"Reserved tokens ({sum(quotas.values())}) exceed draft_vocab_size "
            f"({draft_vocab_size})."
        )
    return quotas


def select_tokens_with_language_shares(
    token_freqs: dict[str, dict[int, int]],
    draft_vocab_size: int,
    reserved_fraction: float = 0.25,
    reserved_tokens: dict[str, int] | None = None,
) -> list[int]:
    """Choose draft token ids so that every language keeps its own frequent tokens.

    Selecting the global top ``draft_vocab_size`` tokens of pooled counts drops the
    tokens of languages that are a small share of the data. Here each language first
    gets its own most frequent tokens not already chosen, then the rest is filled
    from the pooled counts.

    :param token_freqs: Token counts per language, e.g. ``{"en": {...}, "ja": {...}}``.
    :param draft_vocab_size: Number of tokens in the draft vocabulary.
    :param reserved_fraction: Share of ``draft_vocab_size`` reserved for the
        languages, split evenly between them.
    :param reserved_tokens: Optional per-language number of reserved tokens, which
        replaces the even split for the languages it names. Must not be negative.
    :return: Sorted token ids, at most ``draft_vocab_size`` of them.
    """
    quotas = _language_quotas(
        token_freqs, draft_vocab_size, reserved_fraction, reserved_tokens
    )

    pooled: Counter[int] = Counter()
    for counts in token_freqs.values():
        pooled.update(counts)

    chosen: set[int] = set()
    for lang in sorted(token_freqs):
        counts = token_freqs[lang]
        taken = 0
        for tid in sorted(counts, key=lambda t: (-counts[t], t)):
            if taken >= quotas[lang]:
                break
            if tid not in chosen:
                chosen.add(tid)
                taken += 1
    for tid in sorted(pooled, key=lambda t: (-pooled[t], t)):
        if len(chosen) >= draft_vocab_size:
            break
        chosen.add(tid)
    return sorted(chosen)


def build_vocab_mappings_with_language_shares(
    token_freqs: dict[str, dict[int, int]],
    draft_vocab_size: int,
    target_vocab_size: int,
    reserved_fraction: float = 0.25,
    reserved_tokens: dict[str, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(d2t, t2d)`` from per-language token counts.

    See :func:`select_tokens_with_language_shares`. With a single language, or with
    ``reserved_fraction=0``, the result equals
    :func:`build_vocab_mappings_from_distribution` on the pooled counts.
    """
    selected = select_tokens_with_language_shares(
        token_freqs, draft_vocab_size, reserved_fraction, reserved_tokens
    )
    return build_vocab_mappings_from_distribution(
        dict.fromkeys(selected, 1), draft_vocab_size, target_vocab_size
    )


def language_token_coverage(
    token_freqs: dict[str, dict[int, int]], target_to_draft: torch.Tensor
) -> dict[str, float]:
    """Per language, the share of its counted tokens that are in the draft vocabulary.

    A low value means the draft cannot propose most of that language's tokens.
    This is the training-side view of the ``tokens`` column of
    ``vllm bench draft-coverage``; that command also reports character-start
    coverage and the acceptance ceiling on real text.
    """
    in_draft = target_to_draft.bool()
    coverage = {}
    for lang, counts in token_freqs.items():
        total = sum(counts.values())
        covered = sum(
            c for tid, c in counts.items() if tid < len(in_draft) and in_draft[tid]
        )
        coverage[lang] = covered / total if total else 0.0
    return coverage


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

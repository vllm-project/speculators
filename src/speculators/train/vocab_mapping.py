"""Vocabulary mapping utilities for draft model training."""

import logging
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset as HFDataset
from tqdm import tqdm  # type: ignore[import-untyped]
from transformers import AutoConfig

try:
    import pyarrow as pa  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover -- datasets depends on pyarrow
    pa = None  # type: ignore[assignment]

logger = logging.getLogger("speculators")

__all__ = [
    "build_vocab_mappings_from_distribution",
    "combine_token_frequency_distributions",
    "get_target_vocab_size",
    "save_token_frequency_distribution",
]

_INITIAL_VOCAB_CAPACITY = 65_536
# Cap the dense bincount array at ~32 MB (4M int64 slots); token IDs beyond
# this threshold are accumulated sparsely via np.unique so huge/sparse IDs
# never trigger an unbounded allocation.
_MAX_DENSE_VOCAB = 4_000_000
_ARROW_BATCH_SIZE = 4_096
_ITERABLE_FLUSH_TOKENS = 262_144


class _TokenFreqAccumulator:
    """Linear-time dense bincount accumulator with sparse overflow fallback."""

    def __init__(self) -> None:
        self.counts = np.zeros(_INITIAL_VOCAB_CAPACITY, dtype=np.int64)
        self.overflow: Counter[int] = Counter()

    def _add_sparse(self, token_ids: np.ndarray) -> None:
        if token_ids.size == 0:
            return
        unique_ids, batch_counts = np.unique(token_ids, return_counts=True)
        for token_id, count in zip(
            unique_ids.tolist(), batch_counts.tolist(), strict=True
        ):
            self.overflow[token_id] += count

    def _add_dense_int64(self, token_ids: np.ndarray) -> None:
        batch_counts = np.bincount(token_ids)
        if batch_counts.size > self.counts.size:
            new_counts = np.zeros(batch_counts.size, dtype=np.int64)
            new_counts[: self.counts.size] = self.counts
            self.counts = new_counts
        self.counts[: batch_counts.size] += batch_counts

    def _normalize_to_int64(self, token_ids: np.ndarray) -> np.ndarray | None:
        if not np.issubdtype(token_ids.dtype, np.integer):
            return token_ids.astype(np.int64, copy=False)
        if token_ids.dtype == np.uint64:
            # Guard unsigned 64-bit IDs against signed int64 wraparound.
            in_range = token_ids < _MAX_DENSE_VOCAB
            if not in_range.all():
                self._add_sparse(token_ids[~in_range])
                token_ids = token_ids[in_range]
            return token_ids.astype(np.int64, copy=False) if token_ids.size else None
        # NumPy's np.bincount fast path is specialized for intp (int64 on 64-bit);
        # casting narrower int32 buffers avoids a ~30x scalar fallback.
        if token_ids.dtype != np.int64:
            return token_ids.astype(np.int64, copy=False)
        return token_ids

    def add_masked(self, token_ids: np.ndarray) -> None:
        if token_ids.size == 0:
            return

        normalized = self._normalize_to_int64(token_ids)
        if normalized is None or normalized.size == 0:
            return

        if int(normalized.max()) >= _MAX_DENSE_VOCAB:
            in_range = normalized < _MAX_DENSE_VOCAB
            self._add_sparse(normalized[~in_range])
            normalized = normalized[in_range]
            if normalized.size == 0:
                return

        try:
            self._add_dense_int64(normalized)
        except ValueError:
            # Negative token IDs take the sparse path; non-negative IDs are
            # already guaranteed < _MAX_DENSE_VOCAB.
            pos_mask = normalized >= 0
            self._add_sparse(normalized[~pos_mask])
            pos_ids = normalized[pos_mask]
            if pos_ids.size:
                self._add_dense_int64(pos_ids)

    def to_dict(self) -> dict[int, int]:
        nz = np.flatnonzero(self.counts)
        result = dict(zip(nz.tolist(), self.counts[nz].tolist(), strict=True))
        if self.overflow:
            result.update(self.overflow)
        return result


def _extract_arrow_flat_columns(
    ids_col: Any, mask_col: Any
) -> tuple[np.ndarray, np.ndarray] | None:
    """Zero-copy extract aligned flat (input_ids, loss_mask) from Arrow list chunks."""
    if pa is None or not (
        isinstance(ids_col, (pa.ListArray, pa.LargeListArray))
        and isinstance(mask_col, (pa.ListArray, pa.LargeListArray))
    ):
        return None
    if (
        ids_col.null_count > 0
        or ids_col.values.null_count > 0
        or mask_col.null_count > 0
        or mask_col.values.null_count > 0
        or len(ids_col) != len(mask_col)
    ):
        return None
    if len(ids_col) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.bool_)

    ids_off = ids_col.offsets.to_numpy(zero_copy_only=False)
    mask_off = mask_col.offsets.to_numpy(zero_copy_only=False)
    if ids_off[0] != mask_off[0] or not np.array_equal(ids_off[1:], mask_off[1:]):
        return None

    start = int(ids_off[0])
    length = int(ids_off[-1]) - start
    if length == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.bool_)

    # Slice the child arrays before converting to NumPy so sliced Arrow chunks
    # only unpack the current batch instead of the entire backing buffer.
    ids_vals = ids_col.values.slice(start, length).to_numpy(zero_copy_only=False)
    mask_vals = mask_col.values.slice(start, length).to_numpy(zero_copy_only=False)
    return ids_vals, mask_vals


def _as_1d_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        tensor = value if value.device.type == "cpu" else value.detach().cpu()
        return np.asarray(tensor.numpy())
    return np.asarray(value)


def _count_from_iterable(
    dataset: Iterable[Mapping[str, Any]],
    acc: _TokenFreqAccumulator,
) -> None:
    buffered: list[np.ndarray] = []
    buffered_len = 0

    def flush() -> None:
        nonlocal buffered_len
        if not buffered:
            return
        acc.add_masked(buffered[0] if len(buffered) == 1 else np.concatenate(buffered))
        buffered.clear()
        buffered_len = 0

    for item in tqdm(dataset, desc="Counting token frequencies"):
        input_ids = _as_1d_numpy(item["input_ids"])
        loss_mask = _as_1d_numpy(item["loss_mask"])
        mask_bool = (
            loss_mask
            if loss_mask.dtype == np.bool_
            else loss_mask.astype(np.bool_, copy=False)
        )
        # Only count tokens where loss_mask is non-zero (assistant tokens).
        masked = np.extract(mask_bool, input_ids)
        if masked.size == 0:
            continue
        buffered.append(masked)
        buffered_len += masked.size
        if buffered_len >= _ITERABLE_FLUSH_TOKENS:
            flush()
    flush()


def _count_from_hf_dataset(
    dataset: HFDataset,
    acc: _TokenFreqAccumulator,
) -> None:
    arrow_ds = dataset.select_columns(["input_ids", "loss_mask"]).with_format("arrow")
    with tqdm(total=len(dataset), desc="Counting token frequencies") as pbar:
        for table in arrow_ds.iter(batch_size=_ARROW_BATCH_SIZE):
            pbar.update(len(table))
            ids_chunks = table.column("input_ids").chunks
            mask_chunks = table.column("loss_mask").chunks
            for ids_col, mask_col in zip(ids_chunks, mask_chunks, strict=True):
                extracted = _extract_arrow_flat_columns(ids_col, mask_col)
                if extracted is not None:
                    ids_vals, mask_vals = extracted
                    if ids_vals.size == 0:
                        continue
                    mask_bool = (
                        mask_vals
                        if mask_vals.dtype == np.bool_
                        else mask_vals.astype(np.bool_, copy=False)
                    )
                    acc.add_masked(np.extract(mask_bool, ids_vals))
                else:
                    for ids_row, mask_row in zip(
                        ids_col.to_pylist(), mask_col.to_pylist(), strict=True
                    ):
                        ids_arr = np.asarray(ids_row)
                        mask_arr = np.asarray(mask_row, dtype=np.bool_)
                        if ids_arr.size:
                            acc.add_masked(np.extract(mask_arr, ids_arr))


def save_token_frequency_distribution(
    dataset: HFDataset | Iterable[Mapping[str, Any]],
    output_path: Path | str = "./token_freq.pt",
) -> Path:
    """Save token frequency distribution from the dataset.

    Args:
        dataset: HuggingFace dataset (or iterable of mappings) with input_ids
            and loss_mask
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

    acc = _TokenFreqAccumulator()
    if isinstance(dataset, HFDataset):
        _count_from_hf_dataset(dataset, acc)
    else:
        _count_from_iterable(dataset, acc)

    token_freq_dict = acc.to_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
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

"""
MIT License

Copyright (c) 2023 One

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Adapted from https://github.com/imoneoi/multipack_sampler.
"""

# Standard
import heapq
import warnings

import numpy as np

# Third Party
from numpy.typing import ArrayLike, NDArray
from torch.utils.data import Sampler

# Above this slice length, NumPy C quicksort + tolist() outperforms CPython Timsort
# with a key callback.
_NP_SORT_THRESHOLD = 24
_TWO_REPLICAS = 2
_SMALL_HINT_THRESHOLD = 16


def _lpt_two_bins_small(
    lengths_list: list[int], start: int, end: int, max_len: int, target_slot: int
) -> list[int] | None:
    order = sorted(range(start, end), key=lengths_list.__getitem__, reverse=True)
    f0 = lengths_list[order[0]]
    f1 = lengths_list[order[1]]
    if f0 > max_len or f1 > max_len:
        return None
    local_batch = [order[target_slot]]
    for i in range(2, end - start):
        idx = order[i]
        sz = lengths_list[idx]
        if f0 <= f1:
            f0 += sz
            if f0 > max_len:
                return None
            if target_slot == 0:
                local_batch.append(idx)
        else:
            f1 += sz
            if f1 > max_len:
                return None
            if target_slot == 1:
                local_batch.append(idx)
    return local_batch


def _lpt_two_bins_large(
    lengths_arr: NDArray[np.int64], start: int, end: int, max_len: int, target_slot: int
) -> list[int] | None:
    m = end - start
    sub = lengths_arr[start:end]
    np_order = sub.argsort()
    vals = sub[np_order].tolist()
    idxs = np_order.tolist()
    f0, f1 = vals[m - 1], vals[m - 2]
    if f0 > max_len or f1 > max_len:
        return None
    local_batch = [start + idxs[m - 1 if target_slot == 0 else m - 2]]
    for k in range(m - 3, -1, -1):
        sz = vals[k]
        if f0 <= f1:
            f0 += sz
            if f0 > max_len:
                return None
            if target_slot == 0:
                local_batch.append(start + idxs[k])
        else:
            f1 += sz
            if f1 > max_len:
                return None
            if target_slot == 1:
                local_batch.append(start + idxs[k])
    return local_batch


def _lpt_heap_small(
    lengths_list: list[int],
    start: int,
    end: int,
    num_replicas: int,
    target_slot: int,
    is_pow2: bool,
    shift: int,
    mask: int,
    max_key: int,
) -> list[int] | None:
    m = end - start
    order = sorted(range(start, end), key=lengths_list.__getitem__, reverse=True)
    local_batch = [order[target_slot]]
    heappushpop = heapq.heappushpop
    if is_pow2:
        heap = [(lengths_list[order[i]] << shift) | i for i in range(num_replicas)]
        heapq.heapify(heap)
        for i in range(num_replicas, m):
            idx = order[i]
            min_key = heap[0]
            new_key = min_key + (lengths_list[idx] << shift)
            if new_key > max_key:
                return None
            if (min_key & mask) == target_slot:
                local_batch.append(idx)
            heappushpop(heap, new_key)
        return local_batch

    rep = num_replicas
    heap = [lengths_list[order[i]] * rep + i for i in range(rep)]
    heapq.heapify(heap)
    for i in range(rep, m):
        idx = order[i]
        min_key = heap[0]
        new_key = min_key + lengths_list[idx] * rep
        if new_key > max_key:
            return None
        if (min_key % rep) == target_slot:
            local_batch.append(idx)
        heappushpop(heap, new_key)
    return local_batch


def _lpt_heap_large(
    lengths_arr: NDArray[np.int64],
    start: int,
    end: int,
    num_replicas: int,
    target_slot: int,
    is_pow2: bool,
    shift: int,
    mask: int,
    max_key: int,
) -> list[int] | None:
    m = end - start
    sub = lengths_arr[start:end]
    np_order = sub.argsort()
    vals = sub[np_order].tolist()
    idxs = np_order.tolist()
    local_batch = [start + idxs[m - 1 - target_slot]]
    heappushpop = heapq.heappushpop
    if is_pow2:
        heap = [(vals[m - 1 - i] << shift) | i for i in range(num_replicas)]
        heapq.heapify(heap)
        for k in range(m - 1 - num_replicas, -1, -1):
            min_key = heap[0]
            new_key = min_key + (vals[k] << shift)
            if new_key > max_key:
                return None
            if (min_key & mask) == target_slot:
                local_batch.append(start + idxs[k])
            heappushpop(heap, new_key)
        return local_batch

    rep = num_replicas
    heap = [vals[m - 1 - i] * rep + i for i in range(rep)]
    heapq.heapify(heap)
    for k in range(m - 1 - rep, -1, -1):
        min_key = heap[0]
        new_key = min_key + vals[k] * rep
        if new_key > max_key:
            return None
        if (min_key % rep) == target_slot:
            local_batch.append(start + idxs[k])
        heappushpop(heap, new_key)
    return local_batch


## Multipack Distributed Batch Sampler
def _lpt_packed_indices(
    lengths_arr: NDArray[np.int64],
    lengths_list: list[int],
    start: int,
    end: int,
    max_len: int,
    num_replicas: int,
    target_slot: int,
    *,
    is_pow2: bool,
    shift: int,
    mask: int,
    max_key: int,
) -> list[int] | None:
    """Pack ``lengths[start:end]`` into ``num_replicas`` bins of capacity ``max_len``.

    Uses the LPT (Longest Processing Time first) algorithm with packed integer
    keys ``(fill, slot)`` in ``heapq`` and a hybrid Python/NumPy sort.

    Returns:
        ``None`` if the slice cannot fit into ``num_replicas`` bins of capacity
        ``max_len``. Otherwise, the absolute indices assigned to ``target_slot``.
    """
    m = end - start
    if m == num_replicas:
        return (
            [start + target_slot] if max(lengths_list[start:end]) <= max_len else None
        )

    if num_replicas == 1:
        return (
            list(range(start, end)) if sum(lengths_list[start:end]) <= max_len else None
        )

    if num_replicas == _TWO_REPLICAS:
        if m <= _NP_SORT_THRESHOLD:
            return _lpt_two_bins_small(lengths_list, start, end, max_len, target_slot)
        return _lpt_two_bins_large(lengths_arr, start, end, max_len, target_slot)

    if m <= _NP_SORT_THRESHOLD:
        return _lpt_heap_small(
            lengths_list,
            start,
            end,
            num_replicas,
            target_slot,
            is_pow2,
            shift,
            mask,
            max_key,
        )
    return _lpt_heap_large(
        lengths_arr,
        start,
        end,
        num_replicas,
        target_slot,
        is_pow2,
        shift,
        mask,
        max_key,
    )


def _lpt_packed_batch(
    lengths: np.ndarray,
    max_len: int,
    num_replicas: int,
    start_index: int,
    rank: int,
    rotation: int,
) -> None | list:
    """
    Check if lengths can be distributed into `num_replicas` machines with at most
    `max_len` tokens per machine and return this rank's batch.

    Uses the LPT (Longest processing time first scheduling) algorithm
    Time: O(|lengths| log |lengths| + |lengths| log replicas)

    Bins are packed to a token budget, which leaves sample counts skewed: with every
    bin empty the heap tie-breaks on slot id, so slot 0 always takes the largest sample
    and the highest slot absorbs the small ones. `rotation` re-maps slots to ranks so
    that role cycles across batches.

    Returns:
    `None` if unable to find a valid packing. Otherwise, return the batch indices that
    correspond to `rank`.
    """
    if num_replicas <= 0:
        raise ValueError(f"num_replicas must be positive, got {num_replicas}")
    if max_len < 0:
        raise ValueError(f"max_len must be non-negative, got {max_len}")
    lengths_arr = np.asarray(lengths, dtype=np.int64)
    lengths_list = lengths_arr.tolist()
    is_pow2 = (num_replicas & (num_replicas - 1)) == 0
    shift = num_replicas.bit_length() - 1 if is_pow2 else 0
    mask = num_replicas - 1 if is_pow2 else 0
    max_key = (
        ((max_len + 1) << shift) - 1 if is_pow2 else (max_len + 1) * num_replicas - 1
    )
    target_slot = (rank - rotation) % num_replicas
    batch = _lpt_packed_indices(
        lengths_arr,
        lengths_list,
        0,
        len(lengths_list),
        max_len,
        num_replicas,
        target_slot,
        is_pow2=is_pow2,
        shift=shift,
        mask=mask,
        max_key=max_key,
    )
    if batch is None:
        return None
    return [start_index + idx for idx in batch]


def _gallop_upper_bound(
    lengths_arr: NDArray[np.int64],
    lengths_list: list[int],
    ind: int,
    left: int,
    right: int,
    max_len: int,
    replicas: int,
    target_slot: int,
    key_params: tuple[bool, int, int, int],
) -> tuple[int, int, list[int] | None]:
    """Exponentially bracket the largest feasible prefix above ``left``."""
    is_pow2, shift, mask, max_key = key_params
    step = 1 if left < _SMALL_HINT_THRESHOLD else _TWO_REPLICAS
    probe = left + step
    best_batch: list[int] | None = None
    while probe < right:
        batch = _lpt_packed_indices(
            lengths_arr,
            lengths_list,
            ind,
            ind + probe,
            max_len,
            replicas,
            target_slot,
            is_pow2=is_pow2,
            shift=shift,
            mask=mask,
            max_key=max_key,
        )
        if batch is None:
            return left, probe, best_batch
        left = probe
        best_batch = batch
        step <<= 1
        probe = left + step
    return left, right, best_batch


def _find_max_prefix(
    lengths_arr: NDArray[np.int64],
    lengths_list: list[int],
    ind: int,
    right: int,
    max_len: int,
    replicas: int,
    target_slot: int,
    prev_x: int,
    key_params: tuple[bool, int, int, int],
) -> tuple[int, list[int]]:
    """Find the largest feasible prefix in ``[replicas, right)`` and its local batch."""
    is_pow2, shift, mask, max_key = key_params
    left = replicas
    best_batch: list[int] | None = None

    # Probe around the previous batch's optimal prefix size (which depends only
    # on the shared shuffled lengths and is therefore identical on every rank).
    if right > replicas + 1:
        hint = min(max(prev_x, replicas), right - 1)
        if hint > replicas:
            batch = _lpt_packed_indices(
                lengths_arr,
                lengths_list,
                ind,
                ind + hint,
                max_len,
                replicas,
                target_slot,
                is_pow2=is_pow2,
                shift=shift,
                mask=mask,
                max_key=max_key,
            )
            if batch is not None:
                left, right, best_batch = _gallop_upper_bound(
                    lengths_arr,
                    lengths_list,
                    ind,
                    hint,
                    right,
                    max_len,
                    replicas,
                    target_slot,
                    key_params,
                )
                if best_batch is None:
                    best_batch = batch
            else:
                right = hint

    while right - left > 1:
        mid = (left + right) // 2
        batch = _lpt_packed_indices(
            lengths_arr,
            lengths_list,
            ind,
            ind + mid,
            max_len,
            replicas,
            target_slot,
            is_pow2=is_pow2,
            shift=shift,
            mask=mask,
            max_key=max_key,
        )
        if batch is None:
            right = mid
        else:
            left = mid
            best_batch = batch

    if best_batch is None:
        best_batch = _lpt_packed_indices(
            lengths_arr,
            lengths_list,
            ind,
            ind + left,
            max_len,
            replicas,
            target_slot,
            is_pow2=is_pow2,
            shift=shift,
            mask=mask,
            max_key=max_key,
        )
        if best_batch is None:
            raise ValueError(
                f"Failed to pack prefix of length {left} starting at index {ind} "
                f"within max_len={max_len}."
            )
    return left, best_batch


def _assign_to_packed_batches(
    lengths: np.ndarray,
    max_len: int,
    rank: int,
    replicas: int,
    max_batches: int | None = None,
) -> list[NDArray]:
    """Distribute lengths to batches across all ranks, while respecting max_length.
    Uses an adaptive bracketed binary search + LPT algorithm.

    Args:
        lengths (np.ndarray): array of dataset sample lengths
        max_len (int): maximum allowed sum of lengths in batch
        rank (int): global rank to collect batches for
        replicas (int): world size to distribute batches to
        max_batches (int | None): optional cap on generated batches per epoch

    Returns:
        list of index lists containing the indices for each batch on this rank
    """
    if replicas <= 0:
        raise ValueError(f"replicas must be positive, got {replicas}")
    if max_len < 0:
        raise ValueError(f"max_len must be non-negative, got {max_len}")
    if max_batches is not None and max_batches <= 0:
        return []

    lengths_arr = np.asarray(lengths, dtype=np.int64)
    n = len(lengths_arr)
    if n < replicas:
        return []

    lengths_list = lengths_arr.tolist()
    max_sample = max(lengths_list)
    if max_sample > max_len:
        raise ValueError(
            f"Sample length {max_sample} exceeds max_len ({max_len}); "
            "all samples must be <= max_len before packing."
        )
    if min(lengths_list) < 0:
        raise ValueError("Sample lengths must be non-negative.")

    is_pow2 = (replicas & (replicas - 1)) == 0
    shift = replicas.bit_length() - 1 if is_pow2 else 0
    mask = replicas - 1 if is_pow2 else 0
    max_key = ((max_len + 1) << shift) - 1 if is_pow2 else (max_len + 1) * replicas - 1
    key_params = (is_pow2, shift, mask, max_key)

    lengths_so_far = 0
    ind = 0
    result: list = []
    # Keep cumsum as compact int64 ndarray (avoids int32 overflow on large datasets
    # without duplicating the full array into boxed Python ints).
    lengths_cumsum = np.cumsum(lengths_arr, dtype=np.int64)
    prev_x = replicas

    while n - ind >= replicas:
        if max_batches is not None and len(result) >= max_batches:
            break

        # Upper bound on prefix length x from cumulative token capacity.
        right = 1 + int(
            lengths_cumsum[ind:].searchsorted(
                lengths_so_far + max_len * replicas, side="right"
            )
        )

        # Cycle the slot->rank mapping so no rank is permanently the many-samples one.
        rotation = len(result)
        target_slot = (rank - rotation) % replicas

        left, best_batch = _find_max_prefix(
            lengths_arr,
            lengths_list,
            ind,
            right,
            max_len,
            replicas,
            target_slot,
            prev_x,
            key_params,
        )

        ind += left
        prev_x = left
        lengths_so_far = int(lengths_cumsum[ind - 1])

        # append only result for this rank (already filtered in _lpt_packed_indices)
        result.append(best_batch)

    return result


class MultipackDistributedBatchSamplerV2(Sampler):
    def __init__(
        self,
        batch_max_length: int,
        lengths: ArrayLike,
        num_replicas: int,
        rank: int,
        truncate_long_samples: bool = True,
        seed: int = 0,
        max_batches: int | None = None,
    ):
        """Efficient distributed packing sampler for linear attention style models

        Args:
            batch_max_length (int): max number of tokens in a single batch per device
            lengths (ArrayLike[int]): the lengths of each sample in the dataset
            num_replicas (int): The number of replicas to split the dataset across.
            rank (int): The global rank to collect batches for.
            truncate_long_samples (bool, optional): Whether to truncate long samples
            (True) or drop them (False). Default is True.
            seed (int, optional): Seed for RNG, must be the same on all ranks. Default 0
            max_batches (int, optional): Limit batches exposed per epoch. Used by
                bounded benchmarks to prevent workers from prefetching beyond the
                measured run.
        """
        if num_replicas <= 0:
            raise ValueError(f"num_replicas must be positive, got {num_replicas}")
        if not (0 <= rank < num_replicas):
            raise ValueError(f"rank must be in [0, {num_replicas - 1}], got {rank}")
        if batch_max_length < 0:
            raise ValueError(
                f"batch_max_length must be non-negative, got {batch_max_length}"
            )

        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.batch_max_length = batch_max_length
        self.max_batches = max_batches
        # Always store int64 to prevent int16/int32 overflow in cumulative sums.
        self.lengths = np.array(lengths, dtype=np.int64)

        if self.lengths.size > 0 and int(self.lengths.min()) < 0:
            if self.rank == 0:
                warnings.warn(
                    "Found negative sample lengths; clamping them to 0.",
                    stacklevel=1,
                )
            self.lengths = np.clip(self.lengths, 0, self.batch_max_length)

        self.valid_indices = np.nonzero(self.lengths <= self.batch_max_length)[0]
        if len(self.valid_indices) < len(self.lengths):
            if truncate_long_samples:
                msg = (
                    f"Found {len(self.lengths) - len(self.valid_indices)}"
                    f"/{len(self.lengths)} samples longer than batch_max_length. "
                    "These samples will be truncated to batch_max_length."
                )
                self.valid_indices = np.arange(len(self.lengths))
                self.lengths = np.clip(self.lengths, 0, self.batch_max_length)
            else:
                msg = (
                    f"Dropping {len(self.lengths) - len(self.valid_indices)}"
                    f"/{len(self.lengths)} samples longer than batch_max_length. Ensure"
                    " that the right max_batch_length is used during data processing."
                )

            if self.rank == 0:
                warnings.warn(msg, stacklevel=1)

        self._cached_generated_batches: tuple[int, list[NDArray]] = (-1, [])

    def __iter__(self):
        batches = self._generate_batches(self.epoch)
        return iter(batches)

    def __len__(self):
        batches = self._generate_batches(self.epoch)
        return len(batches)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _generate_batches(self, epoch: int) -> list[NDArray]:
        """Generate batches for this rank

        Returns:
            list[NDArray]: list of np.arrays containing the indices for each batch on
            this rank
        """
        if self._cached_generated_batches[0] == epoch:
            return self._cached_generated_batches[1]

        rng = np.random.default_rng(seed=self.seed + epoch)
        indices = rng.permutation(self.valid_indices)

        batches = _assign_to_packed_batches(
            self.lengths[indices],
            self.batch_max_length,
            self.rank,
            self.num_replicas,
            max_batches=self.max_batches,
        )

        # The indices in batches are relative to the shuffled self.lengths[indices]
        # Translate them so that they are instead relative to the overall unshuffled
        # self.lengths array.
        batches = [indices[batch] for batch in batches]
        if self.max_batches is not None:
            batches = batches[: self.max_batches]

        # Cache result
        self._cached_generated_batches = (epoch, batches)
        return batches

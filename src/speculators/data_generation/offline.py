import logging
import os
from pathlib import Path

import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

# Signed 64-bit SWAR (SIMD Within A Register) masks for OCP FP8 non-finite checks:
# - E4M3FN: no infinities; NaN iff (byte & 0x7F) == 0x7F. Adding 0x01 to each
#   7-bit lane sets bit 7 (0x80) without carrying into the next byte iff lane == 0x7F.
# - E5M2: ±inf or NaN iff (byte & 0x7C) == 0x7C. Adding 0x04 to each masked lane
#   sets bit 7 (0x80) without carrying into the next byte iff (lane & 0x7C) == 0x7C.
_SWAR_E4M3FN_MASK = 0x7F7F7F7F7F7F7F7F
_SWAR_E5M2_MASK = 0x7C7C7C7C7C7C7C7C
_SWAR_E4M3FN_INC = 0x0101010101010101
_SWAR_E5M2_INC = 0x0404040404040404
_SWAR_HIGH_BITS = 0x8080808080808080 - (1 << 64)
_FP8_E4M3FN_BYTE_MASK = 0x7F
_FP8_E5M2_BYTE_MASK = 0x7C
_SAFETENSORS_SUFFIX_LEN = len(".safetensors")


@torch.compile(dynamic=True)
def _has_nonfinite_fp8_e4m3fn_swar(words: torch.Tensor) -> torch.Tensor:
    """Detect any OCP float8_e4m3fn NaN across packed int64 words without copies."""
    return (
        (((words & _SWAR_E4M3FN_MASK) + _SWAR_E4M3FN_INC) & _SWAR_HIGH_BITS) != 0
    ).any()


@torch.compile(dynamic=True)
def _has_nonfinite_fp8_e5m2_swar(words: torch.Tensor) -> torch.Tensor:
    """Detect any OCP float8_e5m2 inf/NaN across packed int64 words without widening."""
    return ((((words & _SWAR_E5M2_MASK) + _SWAR_E5M2_INC) & _SWAR_HIGH_BITS) != 0).any()


def _has_nonfinite_fp8_e4m3fn(hs: torch.Tensor) -> bool:
    if not hs.is_contiguous():
        hs = hs.contiguous()
    u8 = hs.view(torch.uint8).reshape(-1)
    n = u8.numel()
    n8 = (n // 8) * 8
    if n8 and bool(_has_nonfinite_fp8_e4m3fn_swar(u8[:n8].view(torch.int64))):
        return True
    return n8 < n and bool(
        ((u8[n8:] & _FP8_E4M3FN_BYTE_MASK) == _FP8_E4M3FN_BYTE_MASK).any()
    )


def _has_nonfinite_fp8_e5m2(hs: torch.Tensor) -> bool:
    if not hs.is_contiguous():
        hs = hs.contiguous()
    u8 = hs.view(torch.uint8).reshape(-1)
    n = u8.numel()
    n8 = (n // 8) * 8
    if n8 and bool(_has_nonfinite_fp8_e5m2_swar(u8[:n8].view(torch.int64))):
        return True
    return n8 < n and bool(
        ((u8[n8:] & _FP8_E5M2_BYTE_MASK) == _FP8_E5M2_BYTE_MASK).any()
    )


def check_hidden_states(data: dict, tokens: list[int]):
    required = {"token_ids", "hidden_states"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"Hidden-state payload is missing keys: {missing}")

    t_ids = data["token_ids"]
    if t_ids.numel() != len(tokens) or t_ids.tolist() != tokens:
        raise ValueError(f"Token ids don't match expected token ids {tokens}")

    hs = data["hidden_states"]
    if not isinstance(hs, torch.Tensor):
        raise ValueError(f"Hidden states must be a tensor, got {type(hs).__name__}")
    if len(tokens) != hs.shape[0]:
        raise ValueError(
            f"Sequence length of hidden states {hs.shape[0]}"
            f" doesn't match num tokens {len(tokens)}"
        )
    if hs.numel() == 0:
        return

    # aminmax has no float8 kernel, and the FP8 connector saves float8 files.
    if hs.dtype == torch.float8_e4m3fn:
        # float8_e4m3fn has no infinities, so NaN is the only non-finite value.
        if not _has_nonfinite_fp8_e4m3fn(hs):
            return
        raise ValueError("Hidden states contain non-finite values (min=nan, max=nan)")

    if hs.dtype == torch.float8_e5m2:
        # Fast byte-level SWAR check avoids allocating a full bfloat16 copy.
        if not _has_nonfinite_fp8_e5m2(hs):
            return
        # bfloat16 holds every float8_e5m2 value exactly, including infinities.
        lo, hi = torch.aminmax(hs.to(torch.bfloat16))
        raise ValueError(
            f"Hidden states contain non-finite values (min={lo}, max={hi})"
        )

    lo, hi = torch.aminmax(hs)
    if bool(torch.isfinite(lo) & torch.isfinite(hi)):
        return

    raise ValueError(f"Hidden states contain non-finite values (min={lo}, max={hi})")


def get_existing_hidden_state_indices(output_path: Path) -> list[int]:
    """Find existing `hs_i.safetensors` files (where i is the file index)"""

    if not output_path.exists():
        return []

    indices: list[int] = []
    with os.scandir(output_path) as entries:
        for entry in entries:
            name = entry.name
            if name.startswith("hs_") and name.endswith(".safetensors"):
                index_str = name[3:-_SAFETENSORS_SUFFIX_LEN]
                if index_str:
                    try:
                        indices.append(int(index_str))
                    except ValueError:
                        continue

    indices.sort()
    # Deduplicate only if non-canonical numeric names collided (e.g. hs_1 and hs_01).
    if len(indices) > 1 and any(
        indices[i] == indices[i + 1] for i in range(len(indices) - 1)
    ):
        return sorted(set(indices))
    return indices


def find_corrupt_hidden_state_indices(
    output_path: Path, indices: list[int]
) -> dict[int, str]:
    """Find cached `hs_i.safetensors` files that cannot be opened.

    Returns a mapping of file index to the reason that file is unreadable.

    ``safe_open`` performs safetensors' own header validation in its constructor
    -- header length, header JSON, offset contiguity, dtype/shape/offset
    consistency, and exact buffer coverage -- without reading any tensor data, so
    the cost scales with the file count rather than the tensor size. Indices
    whose file is absent are skipped; absence is already handled as "not generated".

    Note that this cannot detect corruption that preserves the file's size: the
    format carries no checksum, so bit-rot inside the tensor data still requires
    loading it (see :func:`check_hidden_states`).
    """
    corrupt: dict[int, str] = {}
    base_str = os.fspath(output_path)
    for idx in indices:
        path = os.path.join(base_str, f"hs_{idx}.safetensors")
        try:
            with safe_open(path, framework="pt"):
                pass
        except FileNotFoundError:
            continue
        except Exception as e:
            corrupt[idx] = str(e) or type(e).__name__
    return corrupt


def get_indices_to_process(
    num_samples: int,
    max_samples: int | None,
    existing: list[int],
    world_size: int,
    rank: int,
) -> list[int]:
    """Determines which indices should be processed. If max_samples is None
    returns all dataset indices not in existing. Otherwise gets the first
    `max_samples - len(existing)` samples not already in existing.

    Args:
        num_samples: Total size of preprocessed dataset
        max_samples: (Optional) limit for number of samples to process
        existing: list of ids that have already been processed
        world_size: Number of nodes to generate on
        rank: The rank of the local node

    Returns:
        list of dataset indices to process
    """

    target = min(max_samples, num_samples) if max_samples is not None else num_samples

    if target <= 0:
        return []

    chunk_size = target // world_size
    remainder = target % world_size
    # Distribute remainder across the first `remainder` ranks so chunks differ
    # by at most 1.
    start = rank * chunk_size + min(rank, remainder)
    end = start + chunk_size + (1 if rank < remainder else 0)

    if not existing:
        return list(range(start, end))

    existing_s = set(existing)
    to_process = [i for i in range(start, end) if i not in existing_s]

    if not to_process:
        logger.info("All samples for this rank already processed!")
        return []

    existing_in_chunk = (end - start) - len(to_process)
    if existing_in_chunk > 0:
        logger.info(f"Found {existing_in_chunk} existing samples for rank {rank}.")

    return to_process

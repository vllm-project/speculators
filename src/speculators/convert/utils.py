"""Shared utility functions for checkpoint conversion operations."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from loguru import logger
from safetensors import safe_open


def download_checkpoint_from_hub(model_id: str, cache_dir: str | None = None) -> Path:
    """
    Download a checkpoint from HuggingFace Hub.

    :param model_id: HuggingFace model ID
    :param cache_dir: Optional directory to cache downloads
    :return: Local path to the downloaded checkpoint
    :raises FileNotFoundError: If the checkpoint cannot be downloaded

    :Example:

        >>> path = download_checkpoint_from_hub("yuhuili/EAGLE-LLaMA3.1-Instruct-8B")
        >>> print(path)
        /home/user/.cache/huggingface/hub/models--yuhuili--EAGLE-LLaMA3.1-Instruct-8B/snapshots/...
    """
    logger.info(f"Downloading checkpoint from HuggingFace: {model_id}")
    try:
        local_path = snapshot_download(
            repo_id=model_id,
            allow_patterns=["*.json", "*.safetensors", "*.bin", "*.index.json"],
            cache_dir=cache_dir,
        )
        logger.debug(f"Downloaded to: {local_path}")
        return Path(local_path)
    except Exception as hf_exception:
        logger.error(f"Failed to download checkpoint: {hf_exception}")
        raise FileNotFoundError(f"Checkpoint not found: {model_id}") from hf_exception


def ensure_checkpoint_is_local(
    checkpoint_path: str | Path, cache_dir: str | Path | None = None
) -> Path:
    """
    Ensure we have a local copy of the checkpoint.

    If the path exists locally, return it. Otherwise, treat it as a
    HuggingFace model ID and download it.

    :param checkpoint_path: Local path or HuggingFace model ID
    :param cache_dir: Optional cache directory for downloads
    :return: Path to local checkpoint directory

    :Example:

        >>> # Local path - returned as-is
        >>> local = ensure_checkpoint_is_local("./my_checkpoint")

        >>> # HuggingFace ID - downloaded first
        >>> downloaded = ensure_checkpoint_is_local(
        ...     "yuhuili/EAGLE-LLaMA3.1-Instruct-8B"
        ... )
    """
    checkpoint_path = Path(checkpoint_path)

    if checkpoint_path.exists():
        logger.debug(f"Using local checkpoint: {checkpoint_path}")
        return checkpoint_path

    return download_checkpoint_from_hub(
        model_id=str(checkpoint_path), cache_dir=str(cache_dir) if cache_dir else None
    )


def load_checkpoint_config(checkpoint_dir: Path) -> dict:
    """
    Load the config.json from a checkpoint directory.

    :param checkpoint_dir: Path to checkpoint directory
    :return: Config dictionary
    :raises FileNotFoundError: If config.json is not found

    :Example:

        >>> config = load_checkpoint_config(Path("./checkpoint"))
        >>> print(config["model_type"])
        llama
    """
    config_path = checkpoint_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"No config.json found at {checkpoint_dir}")

    logger.debug(f"Loading config from: {config_path}")
    with config_path.open() as f:
        return json.load(f)


def _resolve_shard_path(
    checkpoint_root: Path, shard_name: str, index_path: Path
) -> Path:
    """Resolve *shard_name* and ensure it stays within *checkpoint_root*."""
    shard_rel = Path(shard_name)
    if shard_rel.is_absolute():
        raise ValueError(
            f"Shard '{shard_name}' referenced by {index_path.name} "
            f"must be a relative path inside {checkpoint_root}."
        )
    resolved_shard = (checkpoint_root / shard_rel).resolve()
    if (
        not resolved_shard.is_relative_to(checkpoint_root)
        or resolved_shard == checkpoint_root
    ):
        raise ValueError(
            f"Shard '{shard_name}' referenced by {index_path.name} "
            f"escapes checkpoint directory {checkpoint_root}."
        )
    return resolved_shard


def _parse_shard_index(
    checkpoint_root: Path, index_path: Path
) -> tuple[dict[str, list[str]], dict[str, Path]]:
    """Load and validate an `*.index.json` shard map."""
    with index_path.open() as f:
        index = json.load(f)
    if not isinstance(index, dict):
        raise ValueError(
            f"Index file {index_path} must contain a JSON object, "
            f"got {type(index).__name__}."
        )
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Index file {index_path} does not contain a 'weight_map'.")

    shard_to_keys: dict[str, list[str]] = {}
    shard_paths: dict[str, Path] = {}
    for key, shard_name in weight_map.items():
        if not isinstance(key, str) or not key:
            raise ValueError(
                f"Index file {index_path} contains an invalid weight key: {key!r}."
            )
        if not isinstance(shard_name, str) or not shard_name:
            raise ValueError(
                f"Index file {index_path} contains an invalid shard name for "
                f"weight '{key}': {shard_name!r}."
            )
        if shard_name not in shard_paths:
            shard_paths[shard_name] = _resolve_shard_path(
                checkpoint_root, shard_name, index_path
            )
        shard_to_keys.setdefault(shard_name, []).append(key)
    return shard_to_keys, shard_paths


def _load_sharded_weights(
    checkpoint_dir: Path, index_path: Path
) -> dict[str, torch.Tensor]:
    """
    Load and merge a sharded checkpoint described by an `*.index.json` file.

    :param checkpoint_dir: Path to checkpoint directory
    :param index_path: Path to the `*.index.json` describing the shards
    :return: Dictionary mapping weight names to tensors
    :raises ValueError: If the index is malformed, has no valid `weight_map`,
        or a mapped weight is absent
    :raises FileNotFoundError: If a referenced shard file is missing
    """
    logger.debug(f"Loading sharded checkpoint from index: {index_path}")
    shard_to_keys, shard_paths = _parse_shard_index(
        checkpoint_dir.resolve(), index_path
    )

    is_safetensors = index_path.name.endswith("safetensors.index.json")

    weights: dict[str, torch.Tensor] = {}
    for shard_name, keys in shard_to_keys.items():
        shard_path = shard_paths[shard_name]
        if not shard_path.exists():
            raise FileNotFoundError(
                f"Shard '{shard_name}' referenced by {index_path.name} "
                f"is missing at {shard_path}."
            )
        if is_safetensors:
            with safe_open(str(shard_path), framework="pt") as f:
                missing = set(keys) - set(f.keys())
                if missing:
                    raise ValueError(
                        f"Shard {shard_name} is missing indexed weight(s): "
                        f"{sorted(missing)[:3]}"
                    )
                for key in keys:
                    weights[key] = f.get_tensor(key)
        else:
            shard_weights = torch.load(
                shard_path, map_location="cpu", weights_only=True
            )
            if not isinstance(shard_weights, dict):
                raise ValueError(
                    f"Shard '{shard_name}' referenced by {index_path.name} "
                    f"must contain a state dict, got {type(shard_weights).__name__}."
                )
            missing = set(keys) - set(shard_weights)
            if missing:
                raise ValueError(
                    f"Shard {shard_name} is missing indexed weight(s): "
                    f"{sorted(missing)[:3]}"
                )
            weights.update({key: shard_weights[key] for key in keys})
    return weights


def load_checkpoint_weights(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    """
    Load model weights from a checkpoint directory.

    Supports single-file and sharded safetensors and PyTorch bin checkpoints.

    :param checkpoint_dir: Path to checkpoint directory
    :return: Dictionary mapping weight names to tensors
    :raises FileNotFoundError: If no weights are found

    :Example:

        >>> weights = load_checkpoint_weights(Path("./checkpoint"))
        >>> print(f"Loaded {len(weights)} weights")
        Loaded 50 weights
    """
    weights = {}

    safetensors_path = checkpoint_dir / "model.safetensors"
    if safetensors_path.exists():
        logger.debug(f"Loading safetensors weights from: {safetensors_path}")
        with safe_open(safetensors_path, framework="pt") as f:
            # safetensors requires iterating over keys() method
            for key in f.keys():  # noqa: SIM118
                weights[key] = f.get_tensor(key)
        return weights

    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.exists():
        return _load_sharded_weights(checkpoint_dir, index_path)

    pytorch_path = checkpoint_dir / "pytorch_model.bin"
    if pytorch_path.exists():
        logger.debug(f"Loading PyTorch weights from: {pytorch_path}")
        loaded_weights = torch.load(pytorch_path, map_location="cpu", weights_only=True)
        if not isinstance(loaded_weights, dict):
            raise ValueError(
                f"PyTorch checkpoint {pytorch_path} must contain a state dict, "
                f"got {type(loaded_weights).__name__}."
            )
        return loaded_weights

    index_path = checkpoint_dir / "pytorch_model.bin.index.json"
    if index_path.exists():
        return _load_sharded_weights(checkpoint_dir, index_path)

    raise FileNotFoundError(f"No weights found at {checkpoint_dir}")

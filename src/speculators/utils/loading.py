import json
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from loguru import logger
from safetensors import safe_open

_WEIGHT_ALIASES: dict[str, list[str]] = {
    "embed_tokens.weight": [
        "tok_embeddings.weight",
        "llm.embed.weight",
        "backbone.embeddings.weight",  # HF Mamba-backbone (NemotronH, Mamba, ...)
        "embed.weight",  # DeepSeek V4
    ],
    "lm_head.weight": ["output.weight", "llm.unembed.weight", "head.weight"],
    "model.norm.weight": [
        "llm.norm.weight",
        # HF Mamba-backbone final norm (NemotronH, Mamba, ...); before bare
        # norm.weight so it beats per-layer backbone.layers.N.norm.weight.
        "backbone.norm_f.weight",
        "norm.weight",
    ],
}


def _resolve_key(name: str, weight_map: dict[str, str]) -> str | None:
    """Try exact match, then dot-bounded suffix match, then known aliases.

    When multiple keys share a suffix, the shortest key wins (most specific).
    """
    for candidate in [name, *_WEIGHT_ALIASES.get(name, [])]:
        if candidate in weight_map:
            return candidate
        dot_suffix = f".{candidate}"
        matches = [k for k in weight_map if k.endswith(dot_suffix)]
        if matches:
            return min(matches, key=len)
    return None


def is_config_only_dir(path: str | Path) -> bool:
    """Return True if ``path`` is a local directory with a ``config.json`` but no
    weight files (``*.safetensors`` / ``*.bin``).

    Used to distinguish a saved speculator *config* (from which a fresh draft is
    initialized) from a full checkpoint whose weights should be loaded.

    :param path: A local directory path. Hub ids and non-directories return False.
    :return: True when the directory holds a config but no weights.
    """
    directory = Path(path)
    if not directory.is_dir():
        return False
    has_config = (directory / "config.json").is_file()
    # Weight files, plus sharded-checkpoint index files (e.g.
    # model.safetensors.index.json) -- the latter end in .json and would not match
    # the *.safetensors / *.bin globs, so a shard manifest must be checked explicitly
    # to avoid treating an incomplete sharded checkpoint as config-only.
    has_weights = (
        any(directory.glob("*.safetensors"))
        or any(directory.glob("*.bin"))
        or any(directory.glob("*.safetensors.index.json"))
        or any(directory.glob("*.bin.index.json"))
    )
    return has_config and not has_weights


def _resolve_safetensors_source(model_path: str | Path) -> tuple[Path, bool]:
    """Resolve the checkpoint index or single safetensors file.

    Preserves standard HuggingFace filename precedence before falling back to
    local-only non-standard globs:

    1. ``model.safetensors.index.json`` (standard sharded index)
    2. ``model.safetensors`` (standard single-file checkpoint)
    3. ``*.safetensors.index.json`` (local-only non-standard sharded index)
    4. ``*.safetensors`` (local-only non-standard single-file checkpoint)

    :param model_path: Local checkpoint directory or HuggingFace repo id.
    :return: ``(resolved_path, is_index)`` tuple.
    """
    try:
        return _resolve_file(model_path, "model.safetensors.index.json"), True
    except (FileNotFoundError, EntryNotFoundError):
        pass

    try:
        return _resolve_file(model_path, "model.safetensors"), False
    except (FileNotFoundError, EntryNotFoundError):
        pass

    try:
        return (
            _resolve_file(
                model_path,
                "model.safetensors.index.json",
                fallback_glob="*.safetensors.index.json",
            ),
            True,
        )
    except (FileNotFoundError, EntryNotFoundError):
        return (
            _resolve_file(
                model_path,
                "model.safetensors",
                fallback_glob="*.safetensors",
            ),
            False,
        )


def list_checkpoint_keys(checkpoint_dir: str | Path) -> list[str]:
    """List all tensor keys in a checkpoint without loading weights.

    Supports sharded safetensors (via index) and single safetensors formats.

    :param checkpoint_dir: Path to a local checkpoint directory.
    :return: List of tensor key names present in the checkpoint.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    source_path, is_index = _resolve_safetensors_source(checkpoint_dir)
    if is_index:
        with source_path.open(encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
        logger.info(
            "Using safetensors index {} ({} keys)", source_path, len(weight_map)
        )
        return list(weight_map.keys())
    with safe_open(str(source_path), framework="pt") as f:
        return list(f.keys())


def load_model_layers(
    layer_names: list[str], model_path: str
) -> dict[str, torch.Tensor]:
    """
    Load one or more named tensors from a local directory or HF repo using
    safetensors checkpoints. Supports both exact keys and suffix pattern matching.

    :param layer_names: list of tensor names or suffix patterns to load, e.g.
    ["model.embed_tokens.weight", "lm_head.weight"]
    :param model_path: local checkpoint directory or HuggingFace repo id
    :return: dict mapping input names/patterns to loaded tensors
    """
    # Resolve index file or build virtual weight map for single-file models
    source_path, is_index = _resolve_safetensors_source(model_path)
    if is_index:
        with source_path.open(encoding="utf-8") as f:
            index = json.load(f)
        weight_map: dict[str, str] = index["weight_map"]
        logger.info(
            "Using safetensors index {} ({} keys)", source_path, len(weight_map)
        )
    else:
        logger.warning(
            "`model.safetensors.index.json` file not found. "
            "Using single safetensors file `{}` instead.",
            source_path.name,
        )
        single_file_name = (
            source_path.name if Path(model_path).is_dir() else "model.safetensors"
        )
        with safe_open(source_path, framework="pt", device="cpu") as f:
            weight_map = dict.fromkeys(f.keys(), single_file_name)

    # Resolve names: try exact match, then suffix match, then known aliases
    name_to_key = {}  # Maps input name to actual checkpoint key
    for name in layer_names:
        key = _resolve_key(name, weight_map)
        if key:
            name_to_key[name] = key
        else:
            logger.warning(f"Tensor '{name}' not found in weight_map.")

    # group requested names by shard filename
    shard_to_names: dict[str, list[tuple[str, str]]] = {}
    for name, key in name_to_key.items():
        shard = weight_map[key]
        shard_to_names.setdefault(shard, []).append((name, key))

    if not shard_to_names:
        raise ValueError("None of the requested tensor names were found in the index.")

    # fetch each required shard and extract only the requested tensors
    out: dict[str, Any] = {}
    for shard_file, name_key_pairs in shard_to_names.items():
        shard_path = _resolve_file(model_path, shard_file) if is_index else source_path
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for name, key in name_key_pairs:
                out[name] = f.get_tensor(key)
    return out


def _resolve_file(
    model_path: str | Path,
    file_name: str,
    fallback_glob: str | None = None,
) -> Path:
    """
    Resolve a file from a local directory or HuggingFace Hub repo.

    Checks ``file_name`` first. When it is absent and ``fallback_glob`` is
    provided, falls back to matching that pattern. Standard safetensors
    filenames also use their corresponding glob when resolving a Hub repo.
    Matching is limited to root-level files and requires a single match.

    :param model_path: local directory or HF repo_id
    :param file_name: exact filename to look for or download
    :param fallback_glob: optional glob pattern tried when ``file_name`` is
        missing
    :return: local path to the resolved file
    """
    model_path_obj = Path(model_path)
    if model_path_obj.is_dir():
        logger.info("Loading from local directory: {}", model_path)
        p = model_path_obj / file_name
        if p.is_file():
            return p
        if fallback_glob is not None:
            matches = sorted(
                m for m in model_path_obj.glob(fallback_glob) if m.is_file()
            )
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                matched = ", ".join(str(m.relative_to(model_path_obj)) for m in matches)
                raise ValueError(
                    f"Multiple files matching '{fallback_glob}' found in "
                    f"{model_path_obj}: {matched}. "
                    "Multiple matching files are not supported."
                )
            raise FileNotFoundError(
                f"Expected local file missing: {p} "
                f"(and no file matching '{fallback_glob}' found in {model_path_obj})"
            )
        raise FileNotFoundError(f"Expected local file missing: {p}")

    # Treat as repo_id on the Hub
    repo_id = str(model_path)
    logger.info(f"Loading from huggingface directory: {repo_id}: {file_name}")
    try:
        return Path(hf_hub_download(repo_id=repo_id, filename=file_name))
    except EntryNotFoundError as error:
        if fallback_glob is None:
            raise

        repo_files = HfApi().list_repo_files(repo_id)
        root_files = [filename for filename in repo_files if "/" not in filename]

        remote_matches = sorted(
            filename for filename in root_files if fnmatchcase(filename, fallback_glob)
        )
        if len(remote_matches) == 1:
            return Path(hf_hub_download(repo_id=repo_id, filename=remote_matches[0]))
        if len(remote_matches) > 1:
            raise ValueError(
                f"Multiple files matching '{fallback_glob}' found in {repo_id}: "
                f"{', '.join(remote_matches)}. "
                "Multiple matching files are not supported."
            ) from error
        raise error

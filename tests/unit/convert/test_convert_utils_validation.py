"""Validation unit tests for speculators.convert.utils checkpoint loading."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from speculators.convert.utils import load_checkpoint_weights

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("payload", ["[]", '"not-an-object"', "123", "null"])
def test_sharded_index_non_object_raises_value_error(tmp_path: Path, payload: str):
    (tmp_path / "model.safetensors.index.json").write_text(payload)

    with pytest.raises(ValueError, match="JSON object"):
        load_checkpoint_weights(tmp_path)


@pytest.mark.parametrize(
    "weight_map",
    [["a"], "shard.safetensors", 42, {}, None],
)
def test_sharded_index_invalid_weight_map_raises_value_error(
    tmp_path: Path, weight_map: object
):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )

    with pytest.raises(ValueError, match="weight_map"):
        load_checkpoint_weights(tmp_path)


@pytest.mark.parametrize(
    ("key", "shard_name"),
    [
        ("", "model-00001.safetensors"),
        (123, "model-00001.safetensors"),
        ("w", ""),
        ("w", "."),
        ("w", 123),
        ("w", ["model-00001.safetensors"]),
    ],
)
def test_sharded_index_invalid_key_or_shard_name_raises_value_error(
    tmp_path: Path, key: object, shard_name: object
):
    (tmp_path / "model.safetensors.index.json").write_text("{}")

    with (
        patch(
            "speculators.convert.utils.json.load",
            return_value={"weight_map": {key: shard_name}},
        ),
        pytest.raises(ValueError, match="invalid"),
    ):
        load_checkpoint_weights(tmp_path)


@pytest.mark.parametrize(
    "shard_name",
    [
        "../outside.safetensors",
        "sub/../../outside.safetensors",
        "/abs/model.safetensors",
    ],
)
def test_sharded_index_rejects_path_traversal_and_absolute_shard(
    tmp_path: Path, shard_name: str
):
    outside = tmp_path / "outside.safetensors"
    save_file({"w": torch.tensor([1.0])}, str(outside))

    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": shard_name}})
    )

    with pytest.raises(ValueError, match="Shard"):
        load_checkpoint_weights(checkpoint_dir)


def test_sharded_index_rejects_symlink_escaping_checkpoint_dir(tmp_path: Path):
    outside = tmp_path / "outside.safetensors"
    save_file({"w": torch.tensor([2.0])}, str(outside))

    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "escaped.safetensors").symlink_to(outside)
    (checkpoint_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "escaped.safetensors"}})
    )

    with pytest.raises(ValueError, match="escapes"):
        load_checkpoint_weights(checkpoint_dir)


@pytest.mark.parametrize("payload", [["w"], "w", torch.tensor([1.0])])
def test_sharded_pytorch_non_dict_shard_raises_value_error(
    tmp_path: Path, payload: object
):
    shard_name = "pytorch_model-00001-of-00001.bin"
    torch.save(payload, tmp_path / shard_name)
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"w": shard_name}})
    )

    with pytest.raises(ValueError, match="state dict"):
        load_checkpoint_weights(tmp_path)


@pytest.mark.parametrize(
    "payload", [[torch.tensor([1.0])], "not-a-dict", torch.tensor([1.0])]
)
def test_single_pytorch_non_dict_raises_value_error(tmp_path: Path, payload: object):
    torch.save(payload, tmp_path / "pytorch_model.bin")

    with pytest.raises(ValueError, match="state dict"):
        load_checkpoint_weights(tmp_path)

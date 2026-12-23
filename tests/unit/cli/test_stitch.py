"""Unit tests for stitching finetuned MTP weights into a verifier checkpoint."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from speculators.cli.stitch import stitch


def _load_dir(path: Path) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    for file in path.glob("*.safetensors"):
        weights.update(load_file(file))
    return weights


def _write_verifier(path: Path, weights: dict[str, torch.Tensor], sharded: bool):
    path.mkdir()
    if not sharded:
        save_file(weights, str(path / "model.safetensors"))
        return
    weight_map = {}
    for i, key in enumerate(sorted(weights)):
        shard = f"model-{i:05d}.safetensors"
        save_file({key: weights[key]}, str(path / shard))
        weight_map[key] = shard
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )


@pytest.fixture
def finetuned(tmp_path) -> Path:
    path = tmp_path / "finetuned"
    path.mkdir()
    save_file(
        {
            "mtp_layers.0.input_proj.weight": torch.ones(4, 8),
            "mtp_layers.0.self_attn.q_proj.weight": torch.ones(4, 4),
            "embed_tokens.weight": torch.ones(16, 4),
        },
        str(path / "model.safetensors"),
    )
    return path


def _verifier_weights() -> dict[str, torch.Tensor]:
    return {
        "mtp.fc.weight": torch.zeros(4, 8),
        "mtp.layers.0.self_attn.q_proj.weight": torch.zeros(4, 4),
        "model.embed_tokens.weight": torch.zeros(16, 4),
    }


@pytest.mark.parametrize("sharded", [False, True])
def test_stitch_replaces_mtp_weights(tmp_path, finetuned, sharded):
    verifier = _verifier_weights()
    _write_verifier(tmp_path / "verifier", verifier, sharded)

    out = stitch(finetuned, tmp_path / "verifier", tmp_path / "out")

    stitched = _load_dir(out)
    assert stitched.keys() == verifier.keys()
    assert torch.equal(stitched["mtp.fc.weight"], torch.ones(4, 8))
    assert torch.equal(
        stitched["mtp.layers.0.self_attn.q_proj.weight"], torch.ones(4, 4)
    )
    assert torch.equal(stitched["model.embed_tokens.weight"], torch.zeros(16, 4))


@pytest.mark.parametrize("sharded", [False, True])
def test_stitch_rejects_key_missing_from_verifier(tmp_path, finetuned, sharded):
    verifier = _verifier_weights()
    verifier["mtp.input_proj.weight"] = verifier.pop("mtp.fc.weight")
    _write_verifier(tmp_path / "verifier", verifier, sharded)

    with pytest.raises(ValueError, match=r"'mtp\.fc\.weight' not found in verifier"):
        stitch(finetuned, tmp_path / "verifier", tmp_path / "out")

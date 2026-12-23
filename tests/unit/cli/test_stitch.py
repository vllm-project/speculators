"""Unit tests for stitching finetuned MTP weights into a verifier checkpoint."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from speculators.cli.stitch import stitch

FINETUNED = {"mtp_layers.0.input_proj.weight": torch.ones(4, 8)}


def _save(path: Path, weights: dict[str, torch.Tensor], sharded: bool = False) -> str:
    """Write a checkpoint directory and return its safetensors file name."""
    name = "model-00001-of-00001.safetensors" if sharded else "model.safetensors"
    path.mkdir()
    save_file(weights, str(path / name))
    if sharded:
        index = {"metadata": {}, "weight_map": dict.fromkeys(weights, name)}
        (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return name


@pytest.mark.parametrize("sharded", [False, True])
def test_stitch_replaces_mtp_weights(tmp_path, sharded):
    _save(tmp_path / "finetuned", FINETUNED)
    name = _save(tmp_path / "verifier", {"mtp.fc.weight": torch.zeros(4, 8)}, sharded)

    out = stitch(tmp_path / "finetuned", tmp_path / "verifier", tmp_path / "out")

    stitched = load_file(out / name)
    assert stitched.keys() == {"mtp.fc.weight"}
    assert torch.equal(stitched["mtp.fc.weight"], torch.ones(4, 8))


@pytest.mark.parametrize("sharded", [False, True])
def test_stitch_rejects_key_missing_from_verifier(tmp_path, sharded):
    _save(tmp_path / "finetuned", FINETUNED)
    _save(tmp_path / "verifier", {"mtp.input_proj.weight": torch.zeros(4, 8)}, sharded)

    with pytest.raises(ValueError, match=r"'mtp\.fc\.weight' not found in verifier"):
        stitch(tmp_path / "finetuned", tmp_path / "verifier", tmp_path / "out")

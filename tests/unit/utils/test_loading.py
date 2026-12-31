"""
Unit tests for the loading module in the Speculators library.
"""

import json
from unittest.mock import patch

import pytest
import torch
from huggingface_hub import constants as hf_constants
from huggingface_hub import hf_hub_download as real_hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from loguru import logger
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

from speculators.utils.loading import (
    _resolve_file,
    _resolve_key,
    is_config_only_dir,
    list_checkpoint_keys,
    load_model_layers,
)

# Test model from HuggingFace
TEST_MODEL_REPO = "nm-testing/tiny-testing-random-weights"
SMALL_MODEL_REPO = "nm-testing/tinysmokellama-3.2"

# is_config_only_dir Tests


@pytest.mark.smoke
def test_is_config_only_dir(tmp_path):
    # Missing directory and a directory without config.json are not config-only.
    assert is_config_only_dir(tmp_path / "does-not-exist") is False
    assert is_config_only_dir(tmp_path) is False

    # config.json present, no weights -> config-only.
    (tmp_path / "config.json").write_text("{}")
    assert is_config_only_dir(tmp_path) is True

    # A weight file makes it a full checkpoint.
    (tmp_path / "model.safetensors").write_text("")
    assert is_config_only_dir(tmp_path) is False


@pytest.mark.smoke
def test_is_config_only_dir_detects_bin_weights(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "pytorch_model.bin").write_text("")

    assert is_config_only_dir(tmp_path) is False


@pytest.mark.smoke
@pytest.mark.parametrize(
    "index_file",
    ["model.safetensors.index.json", "pytorch_model.bin.index.json"],
)
def test_is_config_only_dir_detects_sharded_index(tmp_path, index_file):
    # A sharded-checkpoint manifest ends in .json (so it dodges the *.safetensors /
    # *.bin globs); it must still count as weights, not config-only.
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / index_file).write_text("{}")

    assert is_config_only_dir(tmp_path) is False


# _resolve_key Tests


FAKE_WEIGHT_MAP = {
    "model.embed_tokens.weight": "shard-0.safetensors",
    "model.layers.0.self_attn.q_proj.weight": "shard-0.safetensors",
    "tok_embeddings.weight": "shard-1.safetensors",
    "output.weight": "shard-1.safetensors",
    "norm.weight": "shard-1.safetensors",
}


@pytest.mark.smoke
def test_resolve_key_exact_match():
    assert _resolve_key("model.embed_tokens.weight", FAKE_WEIGHT_MAP) == (
        "model.embed_tokens.weight"
    )


@pytest.mark.smoke
def test_resolve_key_suffix_match():
    assert _resolve_key("self_attn.q_proj.weight", FAKE_WEIGHT_MAP) == (
        "model.layers.0.self_attn.q_proj.weight"
    )


@pytest.mark.smoke
def test_resolve_key_alias_exact():
    wm = {"tok_embeddings.weight": "shard.safetensors"}
    assert _resolve_key("embed_tokens.weight", wm) == "tok_embeddings.weight"


@pytest.mark.smoke
def test_resolve_key_alias_suffix():
    wm = {"model.tok_embeddings.weight": "shard.safetensors"}
    assert _resolve_key("embed_tokens.weight", wm) == "model.tok_embeddings.weight"


@pytest.mark.smoke
def test_resolve_key_all_aliases():
    wm_lm = {"output.weight": "s.safetensors"}
    assert _resolve_key("lm_head.weight", wm_lm) == "output.weight"

    wm_norm = {"norm.weight": "s.safetensors"}
    assert _resolve_key("model.norm.weight", wm_norm) == "norm.weight"


@pytest.mark.smoke
def test_resolve_key_miss():
    assert _resolve_key("nonexistent.weight", FAKE_WEIGHT_MAP) is None


@pytest.mark.smoke
def test_resolve_key_prefers_exact_over_alias():
    wm = {
        "embed_tokens.weight": "shard-0.safetensors",
        "tok_embeddings.weight": "shard-1.safetensors",
    }
    assert _resolve_key("embed_tokens.weight", wm) == "embed_tokens.weight"


@pytest.mark.smoke
def test_resolve_key_prefers_shortest_suffix():
    """When several keys share the searched suffix, the shortest (most specific)
    one wins via ``min(matches, key=len)``.

    None of the keys match an alias here, so resolution falls through to the
    generic ``norm.weight`` suffix scan and the tie-break is exercised directly
    rather than short-circuited by an alias hit (see ``test_resolve_key_llm_aliases``
    for the alias path).
    """
    wm = {
        "model.audio.encoder.norm.weight": "shard-a.safetensors",
        "model.text.norm.weight": "shard-b.safetensors",
    }
    # Both keys end in "norm.weight" (reached via the model.norm.weight ->
    # norm.weight alias); the shorter, more-specific key must win over the audio
    # tower's norm.
    assert _resolve_key("model.norm.weight", wm) == "model.text.norm.weight"


@pytest.mark.smoke
def test_resolve_key_mamba_backbone_embedding():
    """NemotronH, Mamba/Mamba2/FalconMamba use ``backbone.embeddings.weight``."""
    wm = {
        "backbone.embeddings.weight": "shard-0.safetensors",
        "lm_head.weight": "shard-1.safetensors",
    }
    assert _resolve_key("embed_tokens.weight", wm) == "backbone.embeddings.weight"


@pytest.mark.smoke
def test_resolve_key_standard_embed_unaffected_by_mamba_alias():
    """Standard ``model.embed_tokens.weight`` still hits the primary candidate,
    ahead of the new Mamba alias (llama/qwen/gemma, Bamba/Jamba/Zamba2 unchanged)."""
    wm = {
        "model.embed_tokens.weight": "shard-0.safetensors",
        "backbone.embeddings.weight": "shard-1.safetensors",
    }
    assert _resolve_key("embed_tokens.weight", wm) == "model.embed_tokens.weight"


@pytest.mark.smoke
def test_resolve_key_backbone_alias_is_boundary_safe():
    """Aliases are specific, so unrelated ``*_embeddings.weight`` tensors
    (``position_embeddings.weight``, ``word_embeddings.weight``) don't resolve."""
    wm = {
        "position_embeddings.weight": "shard-0.safetensors",
        "encoder.word_embeddings.weight": "shard-1.safetensors",
    }
    assert _resolve_key("embed_tokens.weight", wm) is None


@pytest.mark.smoke
def test_resolve_key_mamba_backbone_final_norm():
    """Mamba-backbone final norm ``backbone.norm_f.weight`` resolves."""
    wm = {
        "backbone.embeddings.weight": "shard-0.safetensors",
        "backbone.norm_f.weight": "shard-1.safetensors",
        "lm_head.weight": "shard-1.safetensors",
    }
    assert _resolve_key("model.norm.weight", wm) == "backbone.norm_f.weight"


@pytest.mark.smoke
def test_resolve_key_final_norm_not_confused_with_per_layer_norm():
    """Final norm must not resolve to a per-layer ``backbone.layers.N.norm.weight``
    (which also ends in ``norm.weight``); the specific alias is tried first."""
    wm = {
        "backbone.layers.0.norm.weight": "shard-0.safetensors",
        "backbone.layers.1.norm.weight": "shard-0.safetensors",
        "backbone.norm_f.weight": "shard-1.safetensors",
    }
    assert _resolve_key("model.norm.weight", wm) == "backbone.norm_f.weight"


@pytest.mark.smoke
def test_resolve_key_standard_final_norm_unaffected_by_mamba_alias():
    """Standard ``model.norm.weight`` still hits the primary candidate (unchanged)."""
    wm = {
        "model.norm.weight": "shard-0.safetensors",
        "backbone.norm_f.weight": "shard-1.safetensors",
    }
    assert _resolve_key("model.norm.weight", wm) == "model.norm.weight"


@pytest.mark.smoke
def test_resolve_key_llm_aliases():
    """Inkling-style keys with llm. prefix resolve correctly."""
    wm = {
        "model.llm.embed.weight": "shard-0.safetensors",
        "model.llm.unembed.weight": "shard-1.safetensors",
        "model.llm.norm.weight": "shard-2.safetensors",
    }
    assert _resolve_key("embed_tokens.weight", wm) == "model.llm.embed.weight"
    assert _resolve_key("lm_head.weight", wm) == "model.llm.unembed.weight"
    assert _resolve_key("model.norm.weight", wm) == "model.llm.norm.weight"


@pytest.mark.smoke
def test_resolve_key_suffix_requires_dot_boundary():
    """Suffix matching must require a path-component (``.``) boundary so
    per-layer ``*layernorm.weight`` or unrelated ``*_embed.weight`` / ``*_head.weight``
    keys do not match ``norm.weight``, ``embed.weight``, or ``head.weight``."""
    wm = {
        "model.layers.0.input_layernorm.weight": "shard-0.safetensors",
        "model.layers.0.post_attention_layernorm.weight": "shard-0.safetensors",
        "vision.patch_embed.weight": "shard-0.safetensors",
        "model.layers.0.attn_head.weight": "shard-0.safetensors",
    }
    assert _resolve_key("model.norm.weight", wm) is None
    assert _resolve_key("embed_tokens.weight", wm) is None
    assert _resolve_key("lm_head.weight", wm) is None


# _resolve_file Tests


@pytest.mark.sanity
def test_resolve_file_hub_download():
    """Test resolving a file from HuggingFace Hub using real model."""
    result = _resolve_file(TEST_MODEL_REPO, "config.json")

    assert result.exists()
    assert result.name == "config.json"


@pytest.mark.smoke
def test_resolve_file_local_fallback_glob(tmp_path):
    """Test local standard-first resolution with fallback_glob edge cases."""
    # Directory matching the glob should be ignored.
    (tmp_path / "dir.safetensors.index.json").mkdir()
    with pytest.raises(FileNotFoundError):
        _resolve_file(
            tmp_path,
            "model.safetensors.index.json",
            fallback_glob="*.safetensors.index.json",
        )

    vendor_index = tmp_path / "quant_model_weights.safetensors.index.json"
    vendor_index.write_text("{}", encoding="utf-8")
    # Without fallback_glob, exact lookup still fails.
    with pytest.raises(FileNotFoundError):
        _resolve_file(tmp_path, "model.safetensors.index.json")

    assert (
        _resolve_file(
            tmp_path,
            "model.safetensors.index.json",
            fallback_glob="*.safetensors.index.json",
        )
        == vendor_index
    )

    # Standard filename takes precedence when both exist.
    standard_index = tmp_path / "model.safetensors.index.json"
    standard_index.write_text("{}", encoding="utf-8")
    assert (
        _resolve_file(
            tmp_path,
            "model.safetensors.index.json",
            fallback_glob="*.safetensors.index.json",
        )
        == standard_index
    )

    # When standard is absent and multiple non-standard files match, raise ValueError.
    standard_index.unlink()
    (tmp_path / "other.safetensors.index.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not supported"):
        _resolve_file(
            tmp_path,
            "model.safetensors.index.json",
            fallback_glob="*.safetensors.index.json",
        )


@pytest.mark.smoke
def test_resolve_file_hub_ignores_fallback_glob(tmp_path):
    """HF Hub resolution downloads exact filenames without repo listing."""
    downloaded = tmp_path / "model.safetensors.index.json"
    downloaded.write_text("{}", encoding="utf-8")

    with (
        patch(
            "huggingface_hub.HfApi.list_repo_files",
            side_effect=AssertionError("list_repo_files should not be called"),
        ),
        patch(
            "speculators.utils.loading.hf_hub_download",
            return_value=str(downloaded),
        ) as mock_download,
    ):
        result = _resolve_file(
            "org/model",
            "model.safetensors.index.json",
            fallback_glob="*.safetensors.index.json",
        )

    assert result == downloaded
    mock_download.assert_called_once_with(
        repo_id="org/model",
        filename="model.safetensors.index.json",
    )


# load_model_layers Tests


@pytest.mark.sanity
@pytest.mark.parametrize(
    "test_model_repo",
    [
        TEST_MODEL_REPO,  # Multi-shard model
        SMALL_MODEL_REPO,  # Single-shard model
    ],
)
def test_load_model(test_model_repo: str):
    """Test loading layers from a model repository."""
    result = load_model_layers(
        ["model.embed_tokens.weight", "lm_head.weight"],
        test_model_repo,
    )

    assert len(result) == 2
    assert "model.embed_tokens.weight" in result
    assert "lm_head.weight" in result
    assert isinstance(result["model.embed_tokens.weight"], torch.Tensor)
    assert isinstance(result["lm_head.weight"], torch.Tensor)
    # Both should have same vocab dimension
    assert (
        result["model.embed_tokens.weight"].shape[0]
        == result["lm_head.weight"].shape[0]
    )
    # Verify CPU device
    assert result["model.embed_tokens.weight"].device.type == "cpu"


@pytest.mark.sanity
def test_load_model_layers_matches_full_model():
    """Test that tensors loaded via utility match those from full model loading."""
    # Load full model
    full_model = AutoModelForCausalLM.from_pretrained(
        TEST_MODEL_REPO,
        torch_dtype="auto",
    )

    # Get state dict from full model
    state_dict = full_model.state_dict()

    # Load specific layers using our utility
    layer_names = [
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
    ]

    loaded_tensors = load_model_layers(layer_names, TEST_MODEL_REPO)

    # Compare each tensor
    for layer_name in layer_names:
        assert layer_name in loaded_tensors, f"Layer {layer_name} not loaded"
        assert layer_name in state_dict, f"Layer {layer_name} not in state_dict"

        util_tensor = loaded_tensors[layer_name]
        model_tensor = state_dict[layer_name]

        # Check dtype matches
        assert util_tensor.dtype == model_tensor.dtype, (
            f"Dtype mismatch for {layer_name}: "
            f"{util_tensor.dtype} vs {model_tensor.dtype}"
        )

        # Check shape matches
        assert util_tensor.shape == model_tensor.shape, (
            f"Shape mismatch for {layer_name}: "
            f"{util_tensor.shape} vs {model_tensor.shape}"
        )

        # Check values are identical
        assert torch.equal(util_tensor, model_tensor), (
            f"Tensor values don't match for {layer_name}"
        )


@pytest.mark.smoke
@pytest.mark.parametrize(
    "index_filename",
    [
        "model.safetensors.index.json",
        "quant_model_weights.safetensors.index.json",
        "custom.safetensors.index.json",
    ],
)
def test_load_model_layers_and_list_keys_glob_index(tmp_path, index_filename):
    """Standard and custom *.safetensors.index.json resolve shards selectively."""
    embed = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    head = torch.ones(2, 3, dtype=torch.float32) * 2.5
    shard_0 = "quant_model_weights-00001-of-00002.safetensors"
    shard_1 = "quant_model_weights-00002-of-00002.safetensors"
    save_file({"model.embed_tokens.weight": embed}, str(tmp_path / shard_0))
    save_file({"lm_head.weight": head}, str(tmp_path / shard_1))
    (tmp_path / index_filename).write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": shard_0,
                    "lm_head.weight": shard_1,
                    "unused.weight": "unopened-shard.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    loaded = load_model_layers(["embed_tokens.weight", "lm_head.weight"], str(tmp_path))
    assert torch.equal(loaded["embed_tokens.weight"], embed)
    assert torch.equal(loaded["lm_head.weight"], head)
    assert set(list_checkpoint_keys(tmp_path)) == {
        "model.embed_tokens.weight",
        "lm_head.weight",
        "unused.weight",
    }


@pytest.mark.smoke
@pytest.mark.parametrize(
    "weights_filename",
    ["model.safetensors", "weights.safetensors"],
)
def test_load_model_layers_and_list_keys_single_safetensors_fallback(
    tmp_path, weights_filename
):
    """When no index exists, a single *.safetensors file is resolved via glob."""
    embed = torch.full((2, 2), 7.0)
    save_file(
        {"model.embed_tokens.weight": embed},
        str(tmp_path / weights_filename),
    )

    loaded = load_model_layers(["embed_tokens.weight"], str(tmp_path))
    assert torch.equal(loaded["embed_tokens.weight"], embed)
    assert list_checkpoint_keys(tmp_path) == ["model.embed_tokens.weight"]


@pytest.mark.smoke
def test_load_model_layers_and_list_keys_prefers_standard_over_vendor_index(tmp_path):
    """Prefer model.safetensors.index.json and log chosen index when both exist."""
    std_embed = torch.full((2, 2), 1.0)
    vendor_embed = torch.full((2, 2), 9.0)
    save_file(
        {"model.embed_tokens.weight": std_embed},
        str(tmp_path / "std.safetensors"),
    )
    save_file(
        {"model.embed_tokens.weight": vendor_embed},
        str(tmp_path / "vendor.safetensors"),
    )
    std_index = tmp_path / "model.safetensors.index.json"
    std_index.write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "std.safetensors",
                    "std.only.weight": "unused-std.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "vendor.safetensors",
                    "vendor.only.weight": "unused-vendor.safetensors",
                    "vendor.extra.weight": "unused-vendor.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    expected_log = f"Using safetensors index {std_index} (2 keys)"
    messages: list[str] = []
    sink_id = logger.add(messages.append, level="INFO", format="{message}")
    try:
        loaded = load_model_layers(["embed_tokens.weight"], str(tmp_path))
        assert torch.equal(loaded["embed_tokens.weight"], std_embed)
        assert any(expected_log in msg for msg in messages)
        assert not any(
            "quant_model_weights.safetensors.index.json" in msg for msg in messages
        )

        messages.clear()
        assert set(list_checkpoint_keys(tmp_path)) == {
            "model.embed_tokens.weight",
            "std.only.weight",
        }
        assert any(expected_log in msg for msg in messages)

        # Standard-first resolution does not fall back to the vendor index when
        # the requested key is absent from model.safetensors.index.json.
        messages.clear()
        with pytest.raises(
            ValueError,
            match="None of the requested tensor names were found in the index",
        ):
            load_model_layers(["vendor.only.weight"], str(tmp_path))
        assert any(expected_log in msg for msg in messages)
    finally:
        logger.remove(sink_id)


@pytest.mark.smoke
def test_load_model_layers_and_list_keys_logs_vendor_index_fallback(tmp_path):
    """Log the chosen vendor index path and key count when standard index is absent."""
    embed = torch.full((2, 2), 3.0)
    shard = "quant_model_weights-00001-of-00001.safetensors"
    save_file({"model.embed_tokens.weight": embed}, str(tmp_path / shard))
    vendor_index = tmp_path / "quant_model_weights.safetensors.index.json"
    vendor_index.write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": shard,
                    "lm_head.weight": shard,
                }
            }
        ),
        encoding="utf-8",
    )

    expected_log = f"Using safetensors index {vendor_index} (2 keys)"
    messages: list[str] = []
    sink_id = logger.add(messages.append, level="INFO", format="{message}")
    try:
        loaded = load_model_layers(["embed_tokens.weight"], str(tmp_path))
        assert torch.equal(loaded["embed_tokens.weight"], embed)
        assert any(expected_log in msg for msg in messages)

        messages.clear()
        assert set(list_checkpoint_keys(tmp_path)) == {
            "model.embed_tokens.weight",
            "lm_head.weight",
        }
        assert any(expected_log in msg for msg in messages)
    finally:
        logger.remove(sink_id)


@pytest.mark.smoke
def test_load_model_layers_and_list_keys_prefers_standard_single_file(tmp_path):
    """Prefer model.safetensors when no index exists and extra shards are present."""
    std_embed = torch.full((2, 2), 1.0)
    extra_embed = torch.full((2, 2), 9.0)
    save_file(
        {
            "model.embed_tokens.weight": std_embed,
            "std.only.weight": torch.zeros(1),
        },
        str(tmp_path / "model.safetensors"),
    )
    save_file(
        {
            "model.embed_tokens.weight": extra_embed,
            "extra.only.weight": torch.zeros(1),
        },
        str(tmp_path / "extra.safetensors"),
    )

    loaded = load_model_layers(["embed_tokens.weight"], str(tmp_path))
    assert torch.equal(loaded["embed_tokens.weight"], std_embed)
    assert set(list_checkpoint_keys(tmp_path)) == {
        "model.embed_tokens.weight",
        "std.only.weight",
    }


@pytest.mark.smoke
def test_load_model_layers_and_list_keys_prefers_standard_single_over_vendor_indexes(
    tmp_path,
):
    """Prefer model.safetensors over vendor *.safetensors.index.json manifests."""
    std_embed = torch.full((2, 2), 1.0)
    vendor_embed = torch.full((2, 2), 9.0)
    save_file(
        {
            "model.embed_tokens.weight": std_embed,
            "std.only.weight": torch.zeros(1),
        },
        str(tmp_path / "model.safetensors"),
    )
    save_file(
        {
            "model.embed_tokens.weight": vendor_embed,
            "vendor.only.weight": torch.zeros(1),
        },
        str(tmp_path / "quant.safetensors"),
    )
    vendor_index_body = json.dumps(
        {
            "weight_map": {
                "model.embed_tokens.weight": "quant.safetensors",
                "vendor.only.weight": "quant.safetensors",
            }
        }
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        vendor_index_body, encoding="utf-8"
    )

    loaded = load_model_layers(["embed_tokens.weight"], str(tmp_path))
    assert torch.equal(loaded["embed_tokens.weight"], std_embed)
    assert set(list_checkpoint_keys(tmp_path)) == {
        "model.embed_tokens.weight",
        "std.only.weight",
    }

    # Even with multiple vendor indexes, a valid standard model.safetensors still wins.
    (tmp_path / "vendor_b.safetensors.index.json").write_text(
        vendor_index_body, encoding="utf-8"
    )
    loaded = load_model_layers(["embed_tokens.weight"], str(tmp_path))
    assert torch.equal(loaded["embed_tokens.weight"], std_embed)
    assert set(list_checkpoint_keys(tmp_path)) == {
        "model.embed_tokens.weight",
        "std.only.weight",
    }


@pytest.mark.smoke
def test_load_model_layers_and_list_keys_multiple_nonstandard_indexes_raises(tmp_path):
    """Multiple non-standard *.safetensors.index.json files raise ValueError."""
    shard = "quant_model_weights-00001-of-00001.safetensors"
    save_file(
        {"model.embed_tokens.weight": torch.full((2, 2), 1.0)},
        str(tmp_path / shard),
    )
    index_body = json.dumps({"weight_map": {"model.embed_tokens.weight": shard}})
    (tmp_path / "vendor_a.safetensors.index.json").write_text(
        index_body, encoding="utf-8"
    )
    (tmp_path / "vendor_b.safetensors.index.json").write_text(
        index_body, encoding="utf-8"
    )

    with pytest.raises(ValueError, match="not supported"):
        load_model_layers(["embed_tokens.weight"], str(tmp_path))
    with pytest.raises(ValueError, match="not supported"):
        list_checkpoint_keys(tmp_path)


@pytest.mark.smoke
def test_load_model_layers_and_list_keys_multiple_unindexed_safetensors_raises(
    tmp_path,
):
    """Multiple sharded *.safetensors files without an index raise ValueError."""
    shard_1 = "quant_model_weights-00001-of-00002.safetensors"
    shard_2 = "quant_model_weights-00002-of-00002.safetensors"
    save_file(
        {"model.embed_tokens.weight": torch.full((2, 2), 1.0)},
        str(tmp_path / shard_1),
    )
    save_file(
        {"lm_head.weight": torch.full((2, 2), 2.0)},
        str(tmp_path / shard_2),
    )

    with pytest.raises(ValueError, match="not supported") as load_err:
        load_model_layers(["embed_tokens.weight"], str(tmp_path))
    assert "*.safetensors" in str(load_err.value)
    assert shard_1 in str(load_err.value)
    assert shard_2 in str(load_err.value)

    with pytest.raises(ValueError, match="not supported") as list_err:
        list_checkpoint_keys(tmp_path)
    assert "*.safetensors" in str(list_err.value)
    assert shard_1 in str(list_err.value)
    assert shard_2 in str(list_err.value)


@pytest.mark.smoke
def test_list_checkpoint_keys_missing_dir_and_empty_dir_raises(tmp_path):
    """Missing or empty checkpoint directories raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        list_checkpoint_keys(tmp_path / "does-not-exist")
    with pytest.raises(FileNotFoundError):
        list_checkpoint_keys(tmp_path)


@pytest.mark.smoke
def test_load_model_layers_hub_offline_cached(tmp_path, monkeypatch):
    """Cached Hub sharded and single-file repos load under HF_HUB_OFFLINE=1."""
    cache_dir = tmp_path / "hf_cache"
    rev = "a" * 40

    sharded_expected = torch.full((2, 2), 4.0)
    sharded_repo = cache_dir / "models--org--cached-sharded"
    (sharded_repo / "refs").mkdir(parents=True)
    (sharded_repo / "refs" / "main").write_text(rev, encoding="utf-8")
    sharded_snap = sharded_repo / "snapshots" / rev
    sharded_snap.mkdir(parents=True)
    save_file(
        {"model.embed_tokens.weight": sharded_expected},
        str(sharded_snap / "model-00001-of-00001.safetensors"),
    )
    (sharded_snap / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00001.safetensors"
                }
            }
        ),
        encoding="utf-8",
    )

    single_expected = torch.full((2, 2), 5.0)
    single_repo = cache_dir / "models--org--cached-single"
    (single_repo / "refs").mkdir(parents=True)
    (single_repo / "refs" / "main").write_text(rev, encoding="utf-8")
    single_snap = single_repo / "snapshots" / rev
    single_snap.mkdir(parents=True)
    save_file(
        {"model.embed_tokens.weight": single_expected},
        str(single_snap / "model.safetensors"),
    )

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(cache_dir))

    with patch(
        "speculators.utils.loading.hf_hub_download",
        wraps=real_hf_hub_download,
    ) as spy_download:
        sharded_loaded = load_model_layers(
            ["embed_tokens.weight"], "org/cached-sharded"
        )
        assert torch.equal(sharded_loaded["embed_tokens.weight"], sharded_expected)
        assert [c.kwargs["filename"] for c in spy_download.call_args_list] == [
            "model.safetensors.index.json",
            "model-00001-of-00001.safetensors",
        ]

        spy_download.reset_mock()
        single_loaded = load_model_layers(["embed_tokens.weight"], "org/cached-single")
        assert torch.equal(single_loaded["embed_tokens.weight"], single_expected)
        assert [c.kwargs["filename"] for c in spy_download.call_args_list] == [
            "model.safetensors.index.json",
            "model.safetensors",
        ]


@pytest.mark.smoke
def test_load_model_layers_hub_single_file_and_sharded_call_counts(tmp_path):
    """Hub single-file and sharded loads resolve each file at most once."""
    embed = torch.full((2, 2), 1.0)
    lm_head = torch.full((2, 2), 2.0)
    single_file = tmp_path / "model.safetensors"
    save_file(
        {"model.embed_tokens.weight": embed, "lm_head.weight": lm_head},
        str(single_file),
    )

    calls: list[str] = []

    def fake_single_download(*, repo_id: str, filename: str) -> str:
        assert repo_id == "org/remote-single"
        calls.append(filename)
        if filename == "model.safetensors.index.json":
            raise EntryNotFoundError("index missing")
        if filename == "model.safetensors":
            assert calls.count("model.safetensors") == 1
            return str(single_file)
        raise AssertionError(f"Unexpected filename: {filename}")

    with (
        patch(
            "huggingface_hub.HfApi.list_repo_files",
            return_value=["model.safetensors"],
        ),
        patch(
            "speculators.utils.loading.hf_hub_download",
            side_effect=fake_single_download,
        ),
    ):
        loaded = load_model_layers(
            ["embed_tokens.weight", "lm_head.weight"], "org/remote-single"
        )
    assert torch.equal(loaded["embed_tokens.weight"], embed)
    assert torch.equal(loaded["lm_head.weight"], lm_head)
    assert calls == ["model.safetensors.index.json", "model.safetensors"]

    # When both standard filenames and glob fallbacks are missing, preserve the
    # error from the single-file fallback lookup.
    missing_calls: list[str] = []

    def fake_missing_download(*, repo_id: str, filename: str) -> str:
        assert repo_id == "org/remote-missing"
        missing_calls.append(filename)
        raise EntryNotFoundError(f"missing: {filename}")

    with (
        patch(
            "huggingface_hub.HfApi.list_repo_files",
            return_value=[],
        ),
        patch(
            "speculators.utils.loading.hf_hub_download",
            side_effect=fake_missing_download,
        ),
        pytest.raises(EntryNotFoundError, match=r"missing: model\.safetensors"),
    ):
        load_model_layers(["embed_tokens.weight"], "org/remote-missing")
    assert missing_calls == [
        "model.safetensors.index.json",
        "model.safetensors",
        "model.safetensors.index.json",
        "model.safetensors",
    ]

    # Sharded Hub repo sharing one shard across multiple requested keys resolves
    # the index once and that shard once.
    shard_name = "model-00001-of-00001.safetensors"
    shard_file = tmp_path / shard_name
    save_file(
        {"model.embed_tokens.weight": embed, "lm_head.weight": lm_head},
        str(shard_file),
    )
    index_file = tmp_path / "model.safetensors.index.json"
    index_file.write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": shard_name,
                    "lm_head.weight": shard_name,
                }
            }
        ),
        encoding="utf-8",
    )
    sharded_calls: list[str] = []

    def fake_sharded_download(*, repo_id: str, filename: str) -> str:
        assert repo_id == "org/remote-sharded"
        sharded_calls.append(filename)
        if filename == "model.safetensors.index.json":
            return str(index_file)
        if filename == shard_name:
            return str(shard_file)
        raise AssertionError(f"Unexpected filename: {filename}")

    with patch(
        "speculators.utils.loading.hf_hub_download",
        side_effect=fake_sharded_download,
    ):
        loaded = load_model_layers(
            ["embed_tokens.weight", "lm_head.weight"], "org/remote-sharded"
        )
    assert torch.equal(loaded["embed_tokens.weight"], embed)
    assert torch.equal(loaded["lm_head.weight"], lm_head)
    assert sharded_calls == ["model.safetensors.index.json", shard_name]

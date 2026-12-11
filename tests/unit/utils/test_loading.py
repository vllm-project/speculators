"""
Unit tests for the loading module in the Speculators library.
"""

import pytest
import torch
from transformers import AutoModelForCausalLM

from speculators.utils.loading import (
    _resolve_file,
    _resolve_key,
    is_config_only_dir,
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

    None of the keys match a specific alias here, so resolution falls through to
    the generic ``norm.weight`` suffix scan and the tie-break is exercised
    directly rather than short-circuited by an alias hit (see
    ``test_resolve_key_llm_aliases`` for the alias path).
    """
    wm = {
        "model.text.decoder.norm.weight": "shard-a.safetensors",
        "model.text.norm.weight": "shard-b.safetensors",
    }
    # Both keys end in ".norm.weight" (reached via the model.norm.weight ->
    # norm.weight alias); the shorter, more-specific key must win.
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
def test_resolve_key_enforces_dot_segment_boundary():
    """Suffix matching requires a dot boundary so partial segment names never match."""
    wm = {
        "mtp.layers.0.self_attn.q_norm.weight": "s0.safetensors",
        "model.language_model.hyper_connection_mixer.hc_norm.weight": "s0.safetensors",
        "model.layers.0.input_layernorm.weight": "s0.safetensors",
        "model.custom_norm.weight": "s0.safetensors",
        "model.audio.final_norm.weight": "s0.safetensors",
        "model.custom_embed_tokens.weight": "s0.safetensors",
        "model.custom_lm_head.weight": "s0.safetensors",
    }
    assert _resolve_key("model.norm.weight", wm) is None
    assert _resolve_key("embed_tokens.weight", wm) is None
    assert _resolve_key("lm_head.weight", wm) is None


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("wm", "expected"),
    [
        # RecurrentGemma layout: model.final_norm.weight alongside per-layer norms.
        (
            {
                "model.layers.0.temporal_pre_norm.weight": "s0.safetensors",
                "model.layers.0.channel_pre_norm.weight": "s0.safetensors",
                "model.final_norm.weight": "s1.safetensors",
            },
            "model.final_norm.weight",
        ),
        # Unprefixed final_norm.weight exact alias match.
        (
            {"final_norm.weight": "s0.safetensors"},
            "final_norm.weight",
        ),
        # Auxiliary audio final_norm must not hijack top-level model.final_norm.
        (
            {
                "model.audio.final_norm.weight": "s0.safetensors",
                "model.final_norm.weight": "s1.safetensors",
            },
            "model.final_norm.weight",
        ),
    ],
    ids=["recurrent_gemma", "bare_final_norm", "prefers_text_over_audio_final_norm"],
)
def test_resolve_key_final_norm_alias(wm, expected):
    """RecurrentGemma/Inkling ``final_norm.weight`` resolves while excluding aux."""
    assert _resolve_key("model.norm.weight", wm) == expected


@pytest.mark.smoke
@pytest.mark.parametrize(
    "wm",
    [
        # Qwen4 multimodal layout: no text final norm, only vision/per-layer/MTP norms.
        {
            "model.language_model.embed_tokens.weight": "s0.safetensors",
            "lm_head.weight": "s1.safetensors",
            "model.visual.merger.norm.weight": "s2.safetensors",
            "model.language_model.layers.0.linear_attn.norm.weight": "s0.safetensors",
            "model.language_model.hyper_connection_mixer.hc_norm.weight": (
                "s1.safetensors"
            ),
            "mtp.layers.0.self_attn.q_norm.weight": "s2.safetensors",
        },
        # Text-only / auxiliary-tower variants without a language-model final norm.
        {
            "model.language_model.embed_tokens.weight": "s0.safetensors",
            "lm_head.weight": "s1.safetensors",
            "mtp.norm.weight": "s2.safetensors",
            "mtp_head.norm.weight": "s2.safetensors",
            "mtp_layers.0.norm.weight": "s2.safetensors",
            "model.vision_tower.norm.weight": "s2.safetensors",
            "model.audio_tower.norm.weight": "s2.safetensors",
            "backbone.layers.0.norm.weight": "s0.safetensors",
        },
    ],
    ids=["qwen4_multimodal", "mtp_vision_audio_per_layer"],
)
def test_resolve_key_final_norm_rejects_auxiliary_and_per_layer_norms(wm):
    """Non-text, per-layer, and MTP norms must not hijack a missing final norm."""
    assert _resolve_key("model.norm.weight", wm) is None
    assert (
        _resolve_key("embed_tokens.weight", wm)
        == "model.language_model.embed_tokens.weight"
    )
    assert _resolve_key("lm_head.weight", wm) == "lm_head.weight"


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("wm", "expected"),
    [
        # Qwen3.5 multimodal layout: shorter mtp/visual norms must not hijack text norm.
        (
            {
                "mtp.norm.weight": "s0.safetensors",
                "model.visual.merger.norm.weight": "s1.safetensors",
                "model.language_model.layers.0.linear_attn.norm.weight": (
                    "s1.safetensors"
                ),
                "model.language_model.norm.weight": "s2.safetensors",
            },
            "model.language_model.norm.weight",
        ),
        # Gemma3/Llama4 layout: language_model.model.norm.weight.
        (
            {
                "vision_tower.vision_model.norm.weight": "shard-0.safetensors",
                "language_model.model.norm.weight": "shard-1.safetensors",
            },
            "language_model.model.norm.weight",
        ),
    ],
    ids=["qwen3_5_multimodal", "language_model_model_norm"],
)
def test_resolve_key_final_norm_preserves_nested_text_prefixes(wm, expected):
    """Valid nested language-model final norms still resolve alongside aux norms."""
    assert _resolve_key("model.norm.weight", wm) == expected


# _resolve_file Tests


@pytest.mark.sanity
def test_resolve_file_hub_download():
    """Test resolving a file from HuggingFace Hub using real model."""
    result = _resolve_file(TEST_MODEL_REPO, "config.json")

    assert result.exists()
    assert result.name == "config.json"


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

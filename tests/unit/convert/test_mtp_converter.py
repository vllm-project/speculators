"""Unit tests for MTPConverter key remapping, MoE expert fusion, and config building."""

from unittest.mock import patch

import pytest
import torch

from speculators.convert.mtp.converter import (
    GLM_MTP_EXACT_REMAP,
    MTPConverter,
    find_glm_mtp_layer_index,
)
from tests.conftest import requires_transformers_version


class TestRemapKey:
    """Test _remap_key static method across all remap table entries."""

    @pytest.mark.parametrize(
        ("input_key", "expected"),
        [
            # Exact remaps
            ("mtp.fc.weight", "mtp_layers.0.input_proj.weight"),
            ("mtp.norm.weight", "mtp_layers.0.final_layernorm.weight"),
            # Prefix remaps
            (
                "mtp.pre_fc_norm_hidden.weight",
                "mtp_layers.0.hidden_layernorm.weight",
            ),
            (
                "mtp.pre_fc_norm_embedding.weight",
                "mtp_layers.0.token_layernorm.weight",
            ),
            (
                "mtp.layers.0.self_attn.q_proj.weight",
                "mtp_layers.0.self_attn.q_proj.weight",
            ),
            # Unknown key passthrough
            ("some.random.key", "some.random.key"),
        ],
        ids=[
            "exact_fc",
            "exact_norm",
            "prefix_hidden_layernorm",
            "prefix_token_layernorm",
            "prefix_mtp_layer",
            "unknown_passthrough",
        ],
    )
    def test_remap_key(self, input_key, expected):
        assert MTPConverter._remap_key(input_key) == expected

    @pytest.mark.parametrize(
        ("input_key", "expected"),
        [
            (
                "model.layers.78.eh_proj.weight",
                "mtp_layers.0.input_proj.weight",
            ),
            (
                "model.layers.78.enorm.weight",
                "mtp_layers.0.token_layernorm.weight",
            ),
            (
                "model.layers.78.hnorm.weight",
                "mtp_layers.0.hidden_layernorm.weight",
            ),
            (
                "model.layers.78.shared_head.norm.weight",
                "mtp_layers.0.final_layernorm.weight",
            ),
            (
                "model.layers.78.self_attn.q_a_proj.weight",
                "mtp_layers.0.self_attn.q_a_proj.weight",
            ),
            (
                "model.layers.78.mlp.experts.0.gate_proj.weight",
                "mtp_layers.0.mlp.experts.0.gate_proj.weight",
            ),
            (
                "mtp.fc.weight",
                "mtp_layers.0.input_proj.weight",
            ),
        ],
        ids=[
            "glm_eh_proj",
            "glm_enorm",
            "glm_hnorm",
            "glm_shared_head_norm",
            "glm_decoder_key",
            "glm_expert_key",
            "qwen_still_supported",
        ],
    )
    def test_remap_glm_key(self, input_key, expected):
        assert MTPConverter._remap_key(input_key, glm_layer_index=78) == expected


class TestFindGlmMtpLayer:
    """Test detection of the GLM-MoE-DSA MTP layer index from checkpoint keys."""

    def test_finds_complete_layer(self):
        keys = [
            "model.layers.0.self_attn.q_a_proj.weight",
            "model.layers.77.mlp.gate.weight",
            *(f"model.layers.78.{name}" for name in GLM_MTP_EXACT_REMAP),
            "model.layers.78.self_attn.q_a_proj.weight",
        ]
        assert find_glm_mtp_layer_index(keys) == 78

    def test_returns_none_for_qwen_or_partial_markers(self):
        assert find_glm_mtp_layer_index(["mtp.fc.weight"]) is None
        assert find_glm_mtp_layer_index(["model.layers.78.enorm.weight"]) is None

    def test_rejects_multiple_mtp_layers(self):
        keys = [
            f"model.layers.{layer}.{name}"
            for layer in (78, 79)
            for name in GLM_MTP_EXACT_REMAP
        ]
        with pytest.raises(ValueError, match="Multiple GLM MTP layers"):
            find_glm_mtp_layer_index(keys)


class TestVerifyMtpFormat:
    """Test detection of native MTP layouts in a checkpoint key list."""

    def test_detects_glm(self):
        keys = [f"model.layers.78.{name}" for name in GLM_MTP_EXACT_REMAP]
        assert MTPConverter()._verify_mtp_format(keys) == ("glm", 78)

    def test_detects_qwen(self):
        assert MTPConverter()._verify_mtp_format(["mtp.fc.weight"]) == (
            "mtp",
            None,
        )

    def test_rejects_unknown_layout(self):
        with pytest.raises(ValueError, match="No keys with prefix"):
            MTPConverter()._verify_mtp_format(["model.layers.0.mlp.gate.weight"])


class TestExtractWeightsRemap:
    """Test that extraction remaps GLM keys and skips the shared LM head."""

    def test_extract_remaps_glm_keys(self, tmp_path):
        safetensors = pytest.importorskip("safetensors.torch")
        keys = {
            "model.layers.78.eh_proj.weight": torch.randn(4, 8),
            "model.layers.78.self_attn.q_a_proj.weight": torch.randn(4, 4),
            "model.layers.78.shared_head.head.weight": torch.randn(8, 8),
        }
        safetensors.save_file(keys, str(tmp_path / "model.safetensors"))
        converter = MTPConverter()

        weights = converter._extract_weights(
            tmp_path,
            list(keys),
            ("glm", 78),
        )

        assert set(weights) == {
            "mtp_layers.0.input_proj.weight",
            "mtp_layers.0.self_attn.q_a_proj.weight",
        }

    def test_extract_keeps_qwen_keys(self, tmp_path):
        safetensors = pytest.importorskip("safetensors.torch")
        keys = {"mtp.fc.weight": torch.randn(4, 8)}
        safetensors.save_file(keys, str(tmp_path / "model.safetensors"))
        converter = MTPConverter()

        weights = converter._extract_weights(tmp_path, list(keys))

        assert set(weights) == {"mtp_layers.0.input_proj.weight"}


class TestFuseMoeExperts:
    """Test _fuse_moe_experts static method."""

    @pytest.fixture
    def two_expert_weights(self, seed):
        """Two experts with gate_proj, up_proj, down_proj (4x4 matrices)."""
        return {
            "layer.experts.0.gate_proj.weight": torch.randn(4, 4),
            "layer.experts.0.up_proj.weight": torch.randn(4, 4),
            "layer.experts.0.down_proj.weight": torch.randn(4, 4),
            "layer.experts.1.gate_proj.weight": torch.randn(4, 4),
            "layer.experts.1.up_proj.weight": torch.randn(4, 4),
            "layer.experts.1.down_proj.weight": torch.randn(4, 4),
        }

    def test_happy_path_shapes(self, two_expert_weights):
        result = MTPConverter._fuse_moe_experts(two_expert_weights)

        assert "layer.experts.gate_up_proj" in result
        assert "layer.experts.down_proj" in result
        assert result["layer.experts.gate_up_proj"].shape == (2, 8, 4)
        assert result["layer.experts.down_proj"].shape == (2, 4, 4)

    def test_happy_path_values(self, two_expert_weights):
        result = MTPConverter._fuse_moe_experts(two_expert_weights)

        gate_0 = two_expert_weights["layer.experts.0.gate_proj.weight"]
        up_0 = two_expert_weights["layer.experts.0.up_proj.weight"]
        expected_gate_up_0 = torch.cat([gate_0, up_0], dim=0)
        torch.testing.assert_close(
            result["layer.experts.gate_up_proj"][0], expected_gate_up_0
        )

        down_1 = two_expert_weights["layer.experts.1.down_proj.weight"]
        torch.testing.assert_close(result["layer.experts.down_proj"][1], down_1)

    def test_non_contiguous_indices(self, seed):
        weights = {
            "layer.experts.0.gate_proj.weight": torch.randn(4, 4),
            "layer.experts.0.up_proj.weight": torch.randn(4, 4),
            "layer.experts.0.down_proj.weight": torch.randn(4, 4),
            "layer.experts.2.gate_proj.weight": torch.randn(4, 4),
            "layer.experts.2.up_proj.weight": torch.randn(4, 4),
            "layer.experts.2.down_proj.weight": torch.randn(4, 4),
        }

        with pytest.raises(ValueError, match="Non-contiguous expert indices"):
            MTPConverter._fuse_moe_experts(weights)

    def test_missing_projection(self, seed):
        weights = {
            "layer.experts.0.gate_proj.weight": torch.randn(4, 4),
            "layer.experts.0.up_proj.weight": torch.randn(4, 4),
        }

        with pytest.raises(ValueError, match="missing down_proj weight"):
            MTPConverter._fuse_moe_experts(weights)

    def test_no_experts_passthrough(self):
        weights = {
            "some.weight": torch.randn(4, 4),
            "another.weight": torch.randn(4, 4),
        }
        original_keys = set(weights.keys())

        result = MTPConverter._fuse_moe_experts(weights)

        assert result is weights
        assert set(result.keys()) == original_keys


class TestBuildConfig:
    """Test _build_config dimension validation."""

    @patch("speculators.convert.mtp.converter.PretrainedConfig.get_config_dict")
    def test_hidden_size_mismatch_raises(self, mock_get_config):
        mock_get_config.return_value = (
            {"hidden_size": 4096, "architectures": ["Qwen3ForCausalLM"]},
            None,
        )
        source_config = {"hidden_size": 2048}
        converter = MTPConverter()

        with pytest.raises(ValueError, match="Architecture mismatch"):
            converter._build_config(
                source_config, "some/model", num_speculative_steps=3
            )

    @requires_transformers_version("5.2.0")
    @patch("speculators.convert.mtp.converter.PretrainedConfig.get_config_dict")
    def test_matching_hidden_size_succeeds(self, mock_get_config):
        mock_get_config.return_value = (
            {
                "hidden_size": 1024,
                "architectures": ["Qwen3_5ForCausalLM"],
                "model_type": "qwen3_5_text",
                "vocab_size": 248320,
                "intermediate_size": 3584,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "num_hidden_layers": 24,
            },
            None,
        )
        source_config = {
            "hidden_size": 1024,
            "model_type": "qwen3_5_text",
            "vocab_size": 248320,
            "intermediate_size": 3584,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "num_hidden_layers": 24,
        }
        converter = MTPConverter()

        config = converter._build_config(
            source_config, "Qwen/Qwen3.5-0.8B", num_speculative_steps=3
        )

        assert config.speculators_config.algorithm == "mtp"
        assert config.speculators_config.verifier.name_or_path == "Qwen/Qwen3.5-0.8B"
        assert config.speculators_config.default_proposal_method == "greedy"

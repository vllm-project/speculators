"""Unit tests for DFlash2Converter config building."""

from unittest.mock import patch

import pytest

from speculators.convert.dflash2.converter import DFlash2Converter
from speculators.models.dflash2 import DFlash2SpeculatorConfig


def _source_config(**dflash_overrides):
    dflash_config = {
        "block_size": 8,
        "mask_token_id": 154856,
        "target_layer_ids": [5, 14, 24, 33, 42],
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
    }
    dflash_config.update(dflash_overrides)
    return {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "dflash_config": dflash_config,
        "is_causal": False,
        "vocab_size": 154880,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
    }


_VERIFIER_CONFIG = (
    {
        "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {"hidden_size": 4096, "num_hidden_layers": 45},
    },
    None,
)


class TestBuildConfig:
    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_happy_path(self, mock_get_config):
        mock_get_config.return_value = _VERIFIER_CONFIG
        config = DFlash2Converter()._build_config(
            _source_config(), "zai-org/GLM-5.3-Flash", None
        )

        assert isinstance(config, DFlash2SpeculatorConfig)
        assert config.speculators_config.algorithm == "dflash2"
        assert config.block_size == 8
        assert config.speculators_config.proposal_methods[0].speculative_tokens == 7  # type: ignore[attr-defined]
        assert config.conv_kernel_size == 2
        assert config.conv_group_size == 16
        assert config.selector_rank == 256
        assert config.selector_top_k == 16
        assert config.aux_hidden_state_layer_ids == [6, 15, 25, 34, 43]
        assert config.transformer_layer_config.is_causal is False

    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_missing_dflash2_field_raises(self, mock_get_config):
        mock_get_config.return_value = _VERIFIER_CONFIG
        source = _source_config()
        del source["dflash_config"]["selector_top_k"]
        with pytest.raises(ValueError, match="selector_top_k"):
            DFlash2Converter()._build_config(source, "zai-org/GLM-5.3-Flash", None)

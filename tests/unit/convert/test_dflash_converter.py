"""Unit tests for DFlashConverter config building and weight remapping."""

import logging
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.convert.dflash.converter import DFlash2Converter, DFlashConverter
from speculators.models.dflash import DFlashDraftModel, DFlashSpeculatorConfig
from speculators.models.dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig

_HIDDEN = 16
_NUM_HEADS = 2
_NUM_KV_HEADS = 1
_HEAD_DIM = 8
_Q_DIM = _NUM_HEADS * _HEAD_DIM  # 16
_KV_DIM = _NUM_KV_HEADS * _HEAD_DIM  # 8


def _tiny_dflash_config(num_aux_layers=1):
    return DFlashSpeculatorConfig(
        transformer_layer_config=Qwen3Config(
            vocab_size=32,
            hidden_size=_HIDDEN,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=_NUM_HEADS,
            num_key_value_heads=_NUM_KV_HEADS,
            head_dim=_HEAD_DIM,
            max_position_embeddings=32,
        ),
        draft_vocab_size=32,
        block_size=4,
        aux_hidden_state_layer_ids=list(range(num_aux_layers)),
        mask_token_id=1,
        speculators_config=SpeculatorsConfig(
            algorithm="dflash",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path="dummy", architectures=[]),
        ),
    )


def _tiny_dflash2_config(num_aux_layers=1):
    return DFlash2SpeculatorConfig(
        transformer_layer_config=Qwen3Config(
            vocab_size=32,
            hidden_size=_HIDDEN,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=_NUM_HEADS,
            num_key_value_heads=_NUM_KV_HEADS,
            head_dim=_HEAD_DIM,
            max_position_embeddings=32,
        ),
        draft_vocab_size=32,
        block_size=4,
        aux_hidden_state_layer_ids=list(range(num_aux_layers)),
        mask_token_id=1,
        conv_kernel_size=2,
        conv_group_size=4,
        selector_rank=8,
        selector_top_k=4,
        speculators_config=SpeculatorsConfig(
            algorithm="dflash2",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path="dummy", architectures=[]),
        ),
    )


def _source_config(**overrides):
    config = {
        "model_type": "qwen3",
        "architectures": ["DFlashDraftModel"],
        "auto_map": {"AutoModel": "dflash.DFlashDraftModel"},
        "block_size": 16,
        "num_target_layers": 36,
        "dflash_config": {
            "mask_token_id": 151669,
            "target_layer_ids": [1, 9, 17, 25, 33],
        },
        "vocab_size": 151936,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
    }
    config.update(overrides)
    return config


class TestBuildConfig:
    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_happy_path(self, mock_get_config):
        mock_get_config.return_value = (
            {
                "hidden_size": 4096,
                "num_hidden_layers": 36,
                "architectures": ["Qwen3ForCausalLM"],
            },
            None,
        )
        config = DFlashConverter()._build_config(
            _source_config(), "Qwen/Qwen3-8B", None
        )

        assert config.speculators_config.algorithm == "dflash"
        assert config.speculators_config.verifier.name_or_path == "Qwen/Qwen3-8B"
        assert config.block_size == 16
        assert config.draft_vocab_size == 151936
        assert config.mask_token_id == 151669
        assert config.speculators_config.proposal_methods[0].speculative_tokens == 15  # type: ignore[attr-defined]
        # z-lab target_layer_ids are offset by +1 to speculators layer ids
        assert config.aux_hidden_state_layer_ids == [2, 10, 18, 26, 34]
        # non-transformer keys are stripped from transformer_layer_config
        assert config.transformer_layer_config.num_hidden_layers == 5
        assert not hasattr(config.transformer_layer_config, "dflash_config")

    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_excludes_last_verifier_layer(self, mock_get_config):
        mock_get_config.return_value = (
            {
                "hidden_size": 4096,
                "num_hidden_layers": 34,
                "architectures": ["Qwen3ForCausalLM"],
            },
            None,
        )
        # target_layer_ids [1, 9, 17, 25, 33] → +1 → [2, 10, 18, 26, 34]
        # but 34 == num_hidden_layers, so it should be excluded
        config = DFlashConverter()._build_config(
            _source_config(), "Qwen/Qwen3-8B", None
        )
        assert config.aux_hidden_state_layer_ids == [2, 10, 18, 26]

    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_explicit_aux_layer_ids_override(self, mock_get_config):
        mock_get_config.return_value = ({"hidden_size": 4096}, None)
        config = DFlashConverter()._build_config(
            _source_config(), "Qwen/Qwen3-8B", [3, 11, 19]
        )
        assert config.aux_hidden_state_layer_ids == [3, 11, 19]

    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_hidden_size_mismatch_raises(self, mock_get_config):
        mock_get_config.return_value = ({"hidden_size": 2048}, None)
        with pytest.raises(ValueError, match="Architecture mismatch"):
            DFlashConverter()._build_config(_source_config(), "some/model", None)

    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_missing_target_layer_ids_raises(self, mock_get_config):
        mock_get_config.return_value = (
            {"hidden_size": 4096, "num_hidden_layers": 36},
            None,
        )
        source = _source_config(dflash_config={"mask_token_id": 151669})
        with pytest.raises(ValueError, match="target_layer_ids"):
            DFlashConverter()._build_config(source, "Qwen/Qwen3-8B", None)


class TestRemapWeights:
    def _make_fused_weights(self):
        qkv = torch.randn(_Q_DIM + 2 * _KV_DIM, _HIDDEN)
        return {
            "layers.0.self_attn.qkv_proj.weight": qkv,
            "layers.0.self_attn.g_proj.weight": torch.randn(2, _HIDDEN),
            "layers.0.self_attn.o_proj.weight": torch.randn(_HIDDEN, _Q_DIM),
            "aux_hidden_norms.0.weight": torch.randn(_HIDDEN),
            "fc.weight": torch.randn(_HIDDEN, _HIDDEN * 2),
            "norm.weight": torch.randn(_HIDDEN),
        }

    def test_splits_fused_qkv(self):
        config = _tiny_dflash_config()
        model = DFlashDraftModel(config=config)
        weights = self._make_fused_weights()
        qkv = weights["layers.0.self_attn.qkv_proj.weight"]

        remapped = DFlashConverter()._remap_weights(weights, config, model)

        assert "layers.0.self_attn.qkv_proj.weight" not in remapped
        assert torch.equal(remapped["layers.0.self_attn.q_proj.weight"], qkv[:_Q_DIM])
        assert torch.equal(
            remapped["layers.0.self_attn.k_proj.weight"],
            qkv[_Q_DIM : _Q_DIM + _KV_DIM],
        )
        assert torch.equal(
            remapped["layers.0.self_attn.v_proj.weight"],
            qkv[_Q_DIM + _KV_DIM :],
        )

    def test_drops_g_proj_and_aux_hidden_norms(self):
        config = _tiny_dflash_config()
        model = DFlashDraftModel(config=config)
        remapped = DFlashConverter()._remap_weights(
            self._make_fused_weights(), config, model
        )
        assert not any("g_proj" in k for k in remapped)
        assert not any("aux_hidden_norms" in k for k in remapped)

    def test_slices_fc_weight(self):
        config = _tiny_dflash_config(num_aux_layers=1)
        model = DFlashDraftModel(config=config)
        weights = self._make_fused_weights()
        # fc from checkpoint is wider than model expects
        wide_fc = torch.randn(_HIDDEN, _HIDDEN * 3)
        weights["fc.weight"] = wide_fc

        remapped = DFlashConverter()._remap_weights(weights, config, model)
        assert remapped["fc.weight"].shape[1] == model.backbone.fc.in_features
        assert torch.equal(
            remapped["fc.weight"], wide_fc[:, : model.backbone.fc.in_features]
        )

    def test_passthrough_when_no_fused_qkv(self):
        config = _tiny_dflash_config()
        model = DFlashDraftModel(config=config)
        weights = {"norm.weight": torch.randn(_HIDDEN)}
        remapped = DFlashConverter()._remap_weights(weights, config, model)
        assert remapped is weights

    def test_preserves_other_keys(self):
        config = _tiny_dflash_config()
        model = DFlashDraftModel(config=config)
        weights = self._make_fused_weights()
        remapped = DFlashConverter()._remap_weights(weights, config, model)
        assert "layers.0.self_attn.o_proj.weight" in remapped
        assert "norm.weight" in remapped

    def test_mixed_fused_and_separate_qkv_raises(self):
        config = _tiny_dflash_config()
        model = DFlashDraftModel(config=config)
        weights = self._make_fused_weights()
        weights["layers.0.self_attn.q_proj.weight"] = torch.randn(_Q_DIM, _HIDDEN)
        with pytest.raises(ValueError, match="both fused qkv_proj and separate"):
            DFlashConverter()._remap_weights(weights, config, model)


class TestRopeParameters:
    _ROPE_SLIDING = {
        "rope_type": "default",
        "rope_theta": 10000.0,
    }

    def test_nested_rope_params_flattened_with_full_attn(self):
        config = _tiny_dflash_config()
        tl = config.transformer_layer_config
        tl.layer_types = ["full_attention"]
        tl.rope_parameters = {
            "sliding_attention": dict(self._ROPE_SLIDING),
            "full_attention": {"rope_type": "default", "rope_theta": 1000000.0},
        }
        model = DFlashDraftModel(config=config)
        assert model.backbone.rotary_emb is not None

    def test_nested_rope_params_no_warn_all_sliding(self, caplog):
        config = _tiny_dflash_config()
        tl = config.transformer_layer_config
        tl.layer_types = ["sliding_attention"]
        tl.sliding_window = 512
        tl.rope_parameters = {
            "sliding_attention": dict(self._ROPE_SLIDING),
        }
        with caplog.at_level(logging.WARNING, logger="speculators.models.dflash.core"):
            DFlashDraftModel(config=config)
        assert not any("full-attention layer" in r.message for r in caplog.records)


class TestSave:
    def test_missing_draft_weights_raise(self, tmp_path):
        # No source weights: every draft-body weight (fc, norm, hidden_norm,
        # layers.*) is missing and must be flagged, not silently kept as NaN.
        # Raises before load_verifier_weights, so no verifier download.
        with pytest.raises(ValueError, match="Draft weights missing"):
            DFlashConverter()._save(_tiny_dflash_config(), {}, tmp_path)


class TestValidate:
    @staticmethod
    def _mock_verifier_weights() -> dict[str, torch.Tensor]:
        return {
            "embed_tokens.weight": torch.ones(32, _HIDDEN),
            "lm_head.weight": torch.ones(32, _HIDDEN),
            "model.norm.weight": torch.ones(_HIDDEN),
        }

    def test_valid_checkpoint_passes(self, tmp_path):
        model = DFlashDraftModel(config=_tiny_dflash_config())
        model.save_pretrained(str(tmp_path))

        with patch(
            "speculators.utils.loading.load_model_layers",
            return_value=self._mock_verifier_weights(),
        ):
            DFlashConverter()._validate(tmp_path)

    def test_nan_backbone_fc_raises(self, tmp_path):
        model = DFlashDraftModel(config=_tiny_dflash_config())
        with torch.no_grad():
            model.backbone.fc.weight.fill_(float("nan"))
        model.save_pretrained(str(tmp_path))

        with (
            patch(
                "speculators.utils.loading.load_model_layers",
                return_value=self._mock_verifier_weights(),
            ),
            pytest.raises(
                ValueError,
                match=r"Converted checkpoint has NaN in backbone\.fc\.weight",
            ),
        ):
            DFlashConverter()._validate(tmp_path)


class TestMultimodalVerifier:
    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_reads_text_config(self, mock_get_config):
        mock_get_config.return_value = (
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "text_config": {"hidden_size": 4096, "num_hidden_layers": 34},
            },
            None,
        )
        config = DFlashConverter()._build_config(
            _source_config(), "Qwen/Qwen3.5-9B", None
        )
        # 34 == num_hidden_layers (from text_config), so it is excluded
        assert config.aux_hidden_state_layer_ids == [2, 10, 18, 26]
        assert config.speculators_config.verifier.architectures == [
            "Qwen3_5ForConditionalGeneration"
        ]

    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_null_text_config_falls_back_to_top_level(self, mock_get_config):
        mock_get_config.return_value = (
            {"hidden_size": 4096, "num_hidden_layers": 34, "text_config": None},
            None,
        )
        config = DFlashConverter()._build_config(
            _source_config(), "Qwen/Qwen3-8B", None
        )
        assert config.aux_hidden_state_layer_ids == [2, 10, 18, 26]

    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_text_config_hidden_size_mismatch_raises(self, mock_get_config):
        mock_get_config.return_value = (
            {"text_config": {"hidden_size": 2048, "num_hidden_layers": 36}},
            None,
        )
        with pytest.raises(ValueError, match="Architecture mismatch"):
            DFlashConverter()._build_config(_source_config(), "some/model", None)


class TestDFlash2Converter:
    @staticmethod
    def _dflash2_source_config(**overrides):
        config = _source_config(
            architectures=["DFlash2DraftModel"],
            block_size=None,
            dflash_config={
                "block_size": 8,
                "mask_token_id": 248077,
                "target_layer_ids": [1, 9, 17, 25, 33],
                "conv_kernel_size": 3,
                "conv_group_size": 8,
                "selector_rank": 128,
                "selector_top_k": 4,
            },
        )
        config.update(overrides)
        return config

    @staticmethod
    def _mock_verifier_weights() -> dict[str, torch.Tensor]:
        return {
            "embed_tokens.weight": torch.ones(32, _HIDDEN),
            "lm_head.weight": torch.ones(32, _HIDDEN),
            "model.norm.weight": torch.ones(_HIDDEN),
        }

    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_build_config_reads_dflash2_knobs(self, mock_get_config):
        mock_get_config.return_value = (
            {
                "hidden_size": 4096,
                "num_hidden_layers": 36,
                "architectures": ["Qwen3ForCausalLM"],
            },
            None,
        )
        config = DFlash2Converter()._build_config(
            self._dflash2_source_config(), "Qwen/Qwen3-8B", None
        )

        assert isinstance(config, DFlash2SpeculatorConfig)
        assert config.speculators_model_type == "dflash2"
        assert config.speculators_config.algorithm == "dflash2"
        assert config.block_size == 8
        assert config.mask_token_id == 248077
        assert config.conv_kernel_size == 3
        assert config.conv_group_size == 8
        assert config.selector_rank == 128
        assert config.selector_top_k == 4
        assert config.aux_hidden_state_layer_ids == [2, 10, 18, 26, 34]

    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_build_config_missing_knobs_use_defaults(self, mock_get_config):
        mock_get_config.return_value = (
            {"hidden_size": 4096, "num_hidden_layers": 36},
            None,
        )
        source = self._dflash2_source_config(
            dflash_config={"block_size": 8, "target_layer_ids": [1, 9]}
        )
        config = DFlash2Converter()._build_config(source, "Qwen/Qwen3-8B", None)

        assert isinstance(config, DFlash2SpeculatorConfig)
        assert config.conv_kernel_size == 2
        assert config.conv_group_size == 16
        assert config.selector_rank == 256
        assert config.selector_top_k == 16

    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_build_config_top_level_knobs_stripped_from_transformer_config(
        self, mock_get_config
    ):
        mock_get_config.return_value = (
            {"hidden_size": 4096, "num_hidden_layers": 36},
            None,
        )
        source = self._dflash2_source_config(
            dflash_config={"block_size": 8, "target_layer_ids": [1, 9]},
            conv_kernel_size=3,
            selector_rank=64,
        )
        config = DFlash2Converter()._build_config(source, "Qwen/Qwen3-8B", None)

        assert config.conv_kernel_size == 3
        assert config.selector_rank == 64
        assert not hasattr(config.transformer_layer_config, "conv_kernel_size")
        assert not hasattr(config.transformer_layer_config, "selector_rank")

    @patch("speculators.convert.dflash.converter.PretrainedConfig.get_config_dict")
    def test_build_config_rejects_bool_knob(self, mock_get_config):
        mock_get_config.return_value = (
            {"hidden_size": 4096, "num_hidden_layers": 36},
            None,
        )
        source = self._dflash2_source_config()
        source["dflash_config"]["conv_kernel_size"] = True
        with pytest.raises(ValueError, match="conv_kernel_size"):
            DFlash2Converter()._build_config(source, "Qwen/Qwen3-8B", None)

    def test_save_and_validate_roundtrip(self, tmp_path):
        config = _tiny_dflash2_config()
        source_model = DFlash2DraftModel(config=config)
        verifier_keys = {
            "embed_tokens.weight",
            "lm_head.weight",
            "verifier_lm_head.weight",
            "verifier_norm.weight",
        }
        flat_weights = {
            key.removeprefix("backbone."): tensor.to(torch.bfloat16).contiguous()
            for key, tensor in source_model.state_dict().items()
            if key not in verifier_keys
        }

        with patch(
            "speculators.utils.loading.load_model_layers",
            return_value=self._mock_verifier_weights(),
        ):
            saved = DFlash2Converter()._save(config, flat_weights, tmp_path)
            DFlash2Converter()._validate(saved)

    def test_validate_catches_nan_in_selector_weights(self, tmp_path):
        model = DFlash2DraftModel(config=_tiny_dflash2_config())
        with torch.no_grad():
            model.candidate_selector.hidden_projection.weight.fill_(float("nan"))
        model.save_pretrained(str(tmp_path))

        with (
            patch(
                "speculators.utils.loading.load_model_layers",
                return_value=self._mock_verifier_weights(),
            ),
            pytest.raises(
                ValueError,
                match=(
                    r"Converted checkpoint has NaN in "
                    r"candidate_selector\.hidden_projection\.weight"
                ),
            ),
        ):
            DFlash2Converter()._validate(tmp_path)

    def test_unexpected_keys_error_names_dflash2_model(self, tmp_path):
        config = _tiny_dflash2_config()
        with pytest.raises(ValueError, match="DFlash2DraftModel"):
            DFlash2Converter()._save(config, {"bogus.weight": torch.zeros(1)}, tmp_path)

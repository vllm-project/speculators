"""Unit tests for the external-checkpoint auto-conversion dispatch."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config

from speculators import SpeculatorModel, SpeculatorsConfig, VerifierConfig
from speculators.convert.entrypoints import (
    convert_model,
    maybe_convert_external_checkpoint,
)
from speculators.models.dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig


def _write_external_dflash2_checkpoint(
    ext_dir: Path, verifier_dir: Path
) -> dict[str, torch.Tensor]:
    """Create a tiny local external DFlash2 checkpoint and verifier config."""
    ext_dir.mkdir(parents=True, exist_ok=True)
    verifier_dir.mkdir(parents=True, exist_ok=True)
    (verifier_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": 16,
                "num_hidden_layers": 8,
                "vocab_size": 32,
                "architectures": ["Qwen3ForCausalLM"],
            }
        )
    )

    tl_config = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
    )
    ref_config = DFlash2SpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=32,
        block_size=4,
        aux_hidden_state_layer_ids=[2, 4],
        mask_token_id=1,
        conv_kernel_size=2,
        conv_group_size=4,
        selector_rank=8,
        selector_top_k=4,
        speculators_config=SpeculatorsConfig(
            algorithm="dflash2",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path=str(verifier_dir),
                architectures=["Qwen3ForCausalLM"],
            ),
        ),
    )
    ref_model = DFlash2DraftModel(ref_config)
    verifier_keys = {
        "embed_tokens.weight",
        "lm_head.weight",
        "verifier_lm_head.weight",
        "verifier_norm.weight",
    }
    ext_weights = {
        key.removeprefix("backbone."): tensor.to(torch.bfloat16).contiguous()
        for key, tensor in ref_model.state_dict().items()
        if key not in verifier_keys
    }
    save_file(ext_weights, ext_dir / "model.safetensors")
    (ext_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["DFlash2DraftModel"],
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "max_position_embeddings": 32,
                "rms_norm_eps": 1e-6,
                "block_size": 4,
                "dflash_config": {
                    "block_size": 4,
                    "target_layer_ids": [1, 3],
                    "mask_token_id": 1,
                    "conv_kernel_size": 2,
                    "conv_group_size": 4,
                    "selector_rank": 8,
                    "selector_top_k": 4,
                },
            }
        )
    )
    return ext_weights


class TestMaybeConvertExternalCheckpoint:
    @pytest.mark.parametrize("model_type", ["dflash", "dflash2"])
    @patch("speculators.convert.entrypoints.PretrainedConfig.get_config_dict")
    def test_speculators_checkpoint_passes_through(self, mock_cfg, model_type):
        mock_cfg.return_value = (
            {
                "speculators_model_type": model_type,
                "architectures": ["DFlash2DraftModel"],
            },
            None,
        )
        assert maybe_convert_external_checkpoint("some/speculators-model") == (
            "some/speculators-model"
        )

    @pytest.mark.parametrize(
        "config_dict",
        [
            {"dflash_config": {}, "model_type": "qwen3"},
            {"architectures": ["DFlashDraftModel"], "model_type": "qwen3"},
            {
                "architectures": ["DFlashDraftModel"],
                "dflash_config": {"conv_kernel_size": None, "selector_rank": None},
                "model_type": "qwen3",
            },
            {
                "architectures": ["DFlashDraftModel"],
                "dflash_config": {"conv_kernel_size": False, "selector_rank": False},
                "model_type": "qwen3",
            },
        ],
    )
    @patch("speculators.convert.entrypoints.convert_model")
    @patch("speculators.convert.entrypoints.PretrainedConfig.get_config_dict")
    def test_external_dflash_converts(self, mock_cfg, mock_convert, config_dict):
        mock_cfg.return_value = (config_dict, None)
        out = maybe_convert_external_checkpoint(
            "z-lab/Qwen3-8B-DFlash-b16",
            verifier="Qwen/Qwen3-8B",
            output_path="/tmp/out",
        )
        assert out == "/tmp/out"
        mock_convert.assert_called_once()
        assert mock_convert.call_args.kwargs["algorithm"] == "dflash"
        assert mock_convert.call_args.kwargs["verifier"] == "Qwen/Qwen3-8B"

    @pytest.mark.parametrize(
        "config_dict",
        [
            {
                "architectures": ["DFlash2DraftModel"],
                "dflash_config": {"block_size": 8},
                "model_type": "qwen3",
            },
            {
                "architectures": ["Dflash2DraftModel"],
                "model_type": "qwen3",
            },
            {
                "architectures": ["DFlashDraftModel", "DFlash2DraftModel"],
                "model_type": "qwen3",
            },
            {
                "dflash_config": {"selector_rank": 256},
                "model_type": "qwen3",
            },
            {
                "dflash_config": {"conv_group_size": 16},
                "model_type": "qwen3",
            },
            {
                "dflash_config": {"block_size": 8},
                "conv_kernel_size": 2,
                "model_type": "qwen3",
            },
        ],
    )
    @patch("speculators.convert.entrypoints.convert_model")
    @patch("speculators.convert.entrypoints.PretrainedConfig.get_config_dict")
    def test_external_dflash2_converts(self, mock_cfg, mock_convert, config_dict):
        mock_cfg.return_value = (config_dict, None)
        out = maybe_convert_external_checkpoint(
            "RadixArk/Qwen4-35B-A3B-Dflash2",
            verifier="Qwen/Qwen4-35B-A3B",
            output_path="/tmp/out2",
        )
        assert out == "/tmp/out2"
        mock_convert.assert_called_once()
        assert mock_convert.call_args.kwargs["algorithm"] == "dflash2"
        assert mock_convert.call_args.kwargs["verifier"] == "Qwen/Qwen4-35B-A3B"

    @pytest.mark.parametrize(
        ("config_dict", "expected_alg"),
        [
            ({"architectures": ["DFlashDraftModel"]}, "dflash"),
            ({"architectures": ["DFlash2DraftModel"]}, "dflash2"),
        ],
    )
    @patch("speculators.convert.entrypoints.PretrainedConfig.get_config_dict")
    def test_external_without_verifier_raises(
        self, mock_cfg, config_dict, expected_alg
    ):
        mock_cfg.return_value = (config_dict, None)
        with pytest.raises(ValueError, match=f"{expected_alg}.*requires a verifier"):
            maybe_convert_external_checkpoint("some/external-model")

    @pytest.mark.parametrize(
        "config_dict",
        [
            {"model_type": "qwen3"},
            {"model_type": "qwen3", "dflash_config": None},
            {
                "model_type": "qwen3_next",
                "architectures": ["Qwen3NextForCausalLM"],
                "conv_kernel_size": 4,
            },
            {"model_type": "qwen3", "architectures": "DFlash2DraftModel"},
        ],
    )
    @patch("speculators.convert.entrypoints.PretrainedConfig.get_config_dict")
    def test_unrecognized_format_raises(self, mock_cfg, config_dict):
        mock_cfg.return_value = (config_dict, None)
        with pytest.raises(NotImplementedError, match="unrecognized external"):
            maybe_convert_external_checkpoint("some/model", verifier="Qwen/Qwen3-8B")

    @patch("speculators.convert.entrypoints.convert_model")
    @patch("speculators.convert.entrypoints.PretrainedConfig.get_config_dict")
    def test_failed_conversion_cleans_up_auto_created_temp_dir(
        self, mock_cfg, mock_convert
    ):
        mock_cfg.return_value = ({"architectures": ["DFlash2DraftModel"]}, None)
        created: list[Path] = []

        def _fail(**kwargs):
            created.append(Path(kwargs["output_path"]))
            raise ValueError("conversion boom")

        mock_convert.side_effect = _fail
        with pytest.raises(ValueError, match="conversion boom"):
            maybe_convert_external_checkpoint("some/dflash2", verifier="Qwen/Qwen3-8B")

        assert len(created) == 1
        assert not created[0].exists()

    @patch("speculators.convert.entrypoints.DFlash2Converter")
    def test_convert_model_dispatches_dflash2(self, mock_converter_cls):
        convert_model(
            model="RadixArk/Qwen4-35B-A3B-Dflash2",
            verifier="Qwen/Qwen4-35B-A3B",
            algorithm="dflash2",
            output_path="/tmp/out2",
        )
        mock_converter_cls.return_value.convert.assert_called_once_with(
            "RadixArk/Qwen4-35B-A3B-Dflash2",
            "/tmp/out2",
            "Qwen/Qwen4-35B-A3B",
            validate=False,
        )

    @pytest.mark.parametrize("loader_cls", [SpeculatorModel, DFlash2DraftModel])
    def test_from_pretrained_auto_converts_external_dflash2_roundtrip(
        self, tmp_path, loader_cls
    ):
        ext_dir = tmp_path / "external-dflash2"
        verifier_dir = tmp_path / "verifier"
        ext_weights = _write_external_dflash2_checkpoint(ext_dir, verifier_dir)
        verifier_weights = {
            "embed_tokens.weight": torch.ones(32, 16),
            "lm_head.weight": torch.ones(32, 16),
            "model.norm.weight": torch.ones(16),
        }

        with patch(
            "speculators.utils.loading.load_model_layers",
            return_value=verifier_weights,
        ):
            loaded = loader_cls.from_pretrained(ext_dir, verifier=str(verifier_dir))

        assert isinstance(loaded, DFlash2DraftModel)
        assert isinstance(loaded.config, DFlash2SpeculatorConfig)
        assert loaded.config.speculators_config.algorithm == "dflash2"
        assert loaded.config.conv_kernel_size == 2
        assert loaded.config.conv_group_size == 4
        assert loaded.config.selector_rank == 8
        assert loaded.config.selector_top_k == 4
        assert loaded.config.aux_hidden_state_layer_ids == [2, 4]

        state_dict = loaded.state_dict()
        backbone_prefixes = ("layers.", "fc.", "hidden_norm.", "norm.")
        for ext_key, expected in ext_weights.items():
            model_key = (
                f"backbone.{ext_key}"
                if ext_key.startswith(backbone_prefixes)
                else ext_key
            )
            assert torch.equal(state_dict[model_key].to(torch.bfloat16), expected)
        assert not torch.isnan(state_dict["embed_tokens.weight"]).any()
        assert not torch.isnan(state_dict["lm_head.weight"]).any()

"""Unit tests for stitch-mtp key remapping and layout detection."""

import json

from speculators.cli.stitch import _remap_key, _verifier_glm_layer_index
from speculators.convert.mtp.converter import GLM_MTP_EXACT_REMAP


class TestStitchRemapKey:
    def test_glm_inverse_exact_keys(self):
        assert (
            _remap_key(
                "mtp_layers.0.input_proj.weight",
                glm_layer_index=78,
            )
            == "model.layers.78.eh_proj.weight"
        )
        assert (
            _remap_key(
                "mtp_layers.0.final_layernorm.weight",
                glm_layer_index=78,
            )
            == "model.layers.78.shared_head.norm.weight"
        )

    def test_glm_inverse_decoder_keys(self):
        assert (
            _remap_key(
                "mtp_layers.0.self_attn.q_a_proj.weight",
                glm_layer_index=78,
            )
            == "model.layers.78.self_attn.q_a_proj.weight"
        )
        assert (
            _remap_key(
                "mtp_layers.0.mlp.experts.0.gate_proj.weight",
                glm_layer_index=78,
            )
            == "model.layers.78.mlp.experts.0.gate_proj.weight"
        )

    def test_qwen_inverse_keys_unchanged(self):
        assert _remap_key("mtp_layers.0.input_proj.weight") == "mtp.fc.weight"
        assert (
            _remap_key("mtp_layers.0.self_attn.q_proj.weight")
            == "mtp.layers.0.self_attn.q_proj.weight"
        )


class TestVerifierGlmLayerIndex:
    def test_detects_from_sharded_index(self, tmp_path):
        weight_map = {
            f"model.layers.78.{name}": "model-00001-of-00001.safetensors"
            for name in GLM_MTP_EXACT_REMAP
        }
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map}),
            encoding="utf-8",
        )
        assert _verifier_glm_layer_index(tmp_path) == 78

    def test_returns_none_for_qwen_checkpoint(self, tmp_path):
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"mtp.fc.weight": "model.safetensors"}}),
            encoding="utf-8",
        )
        assert _verifier_glm_layer_index(tmp_path) is None

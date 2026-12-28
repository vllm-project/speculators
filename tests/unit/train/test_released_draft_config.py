"""Tests for released deploy-format draft config parsing."""

from __future__ import annotations

import json

import pytest

from speculators.train.released_draft import read_released_draft_config


def _base() -> dict:
    return {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "target_layer_ids": [1, 3],
    }


def _write(path, payload):
    (path / "config.json").write_text(json.dumps(payload))
    return path


def test_defaults_are_filled_without_mutating_source(tmp_path):
    payload = _base()
    _write(tmp_path, payload)

    desc = read_released_draft_config(tmp_path)

    assert desc["head_dim"] is None
    assert desc["hidden_act"] == "silu"
    assert desc["max_position_embeddings"] == 4096
    assert desc["rms_norm_eps"] == 1e-5
    assert desc["sliding_window"] == 2048
    assert desc["layer_types"] == []
    assert desc["rope_theta"] == 10000.0
    assert desc["is_causal"] is True
    assert desc["draft_vocab_size"] == 128
    assert desc["block_size"] == 8
    assert desc["markov_rank"] == 256
    assert desc["markov_head_type"] == "vanilla"
    assert desc["enable_confidence_head"] is True
    assert desc["confidence_head_with_markov"] is True
    assert desc["conv_kernel_size"] == 2
    assert desc["conv_group_size"] == 16
    assert desc["selector_rank"] == 256
    assert desc["selector_top_k"] == 16
    assert payload == _base()


def test_top_level_wins_over_both_sections(tmp_path):
    payload = _base()
    payload["block_size"] = 5
    payload["dflash_config"] = {"block_size": 7, "mask_token_id": 11}
    payload["dspark_config"] = {"block_size": 8, "markov_rank": 64}
    _write(tmp_path, payload)

    desc = read_released_draft_config(tmp_path)

    assert desc["block_size"] == 5
    assert desc["mask_token_id"] == 11
    assert desc["markov_rank"] == 64


def test_dflash_section_wins_over_dspark_section(tmp_path):
    payload = _base()
    payload["dflash_config"] = {"block_size": 7}
    payload["dspark_config"] = {"block_size": 8}
    _write(tmp_path, payload)

    assert read_released_draft_config(tmp_path)["block_size"] == 7


def test_dspark_section_is_used_when_dflash_is_absent(tmp_path):
    payload = _base()
    payload["dspark_config"] = {"block_size": 9}
    _write(tmp_path, payload)

    assert read_released_draft_config(tmp_path)["block_size"] == 9


def test_explicit_values_are_normalised(tmp_path):
    payload = _base()
    payload.update(
        {
            "head_dim": 16,
            "layer_types": ["sliding_attention", "full_attention"],
            "target_layer_ids": ["2", "4"],
            "mask_token_id": 7,
            "rope_parameters": {"rope_theta": 500000.0},
            "is_causal": False,
        }
    )
    _write(tmp_path, payload)

    desc = read_released_draft_config(tmp_path)

    assert desc["head_dim"] == 16
    assert desc["layer_types"] == ["sliding_attention", "full_attention"]
    assert desc["target_layer_ids"] == [2, 4]
    assert desc["mask_token_id"] == 7
    assert desc["rope_parameters"] == {"rope_theta": 500000.0}
    assert desc["is_causal"] is False


def test_rope_theta_falls_back_to_rope_parameters(tmp_path):
    payload = _base()
    payload["rope_parameters"] = {"rope_theta": 1000000.0}
    _write(tmp_path, payload)

    desc = read_released_draft_config(tmp_path)

    assert desc["rope_theta"] == 1000000.0
    assert desc["rope_parameters"] == {"rope_theta": 1000000.0}


def test_top_level_rope_theta_wins_over_rope_parameters(tmp_path):
    payload = _base()
    payload["rope_theta"] = 250000.0
    payload["rope_parameters"] = {"rope_theta": 1000000.0}
    _write(tmp_path, payload)

    assert read_released_draft_config(tmp_path)["rope_theta"] == 250000.0


def test_missing_config_json_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="has no config.json"):
        read_released_draft_config(tmp_path)


def test_non_object_config_is_rejected(tmp_path):
    (tmp_path / "config.json").write_text("[]")

    with pytest.raises(ValueError, match="does not contain a JSON object"):
        read_released_draft_config(tmp_path)


def test_non_object_sections_are_rejected(tmp_path):
    payload = _base()
    payload["dflash_config"] = [1]
    _write(tmp_path, payload)

    with pytest.raises(ValueError, match="must be JSON objects"):
        read_released_draft_config(tmp_path)


def test_missing_required_dimensions_are_named(tmp_path):
    payload = _base()
    del payload["hidden_size"]
    del payload["num_key_value_heads"]
    _write(tmp_path, payload)

    with pytest.raises(ValueError, match="missing required draft dimensions"):
        read_released_draft_config(tmp_path)


@pytest.mark.parametrize("target_layer_ids", [[], None, 3])
def test_target_layer_ids_must_be_a_non_empty_list(tmp_path, target_layer_ids):
    payload = _base()
    payload["target_layer_ids"] = target_layer_ids
    _write(tmp_path, payload)

    with pytest.raises(ValueError, match="target_layer_ids"):
        read_released_draft_config(tmp_path)


def test_explicit_null_draft_vocab_size_falls_back_to_vocab_size(tmp_path):
    payload = _base()
    payload["draft_vocab_size"] = None
    _write(tmp_path, payload)

    assert read_released_draft_config(tmp_path)["draft_vocab_size"] == 128


def test_explicit_null_optional_integer_fields_use_defaults(tmp_path):
    payload = _base()
    payload.update(
        {
            "block_size": None,
            "markov_rank": None,
            "conv_kernel_size": None,
            "conv_group_size": None,
            "selector_rank": None,
            "selector_top_k": None,
        }
    )
    _write(tmp_path, payload)

    desc = read_released_draft_config(tmp_path)

    assert desc["block_size"] == 8
    assert desc["markov_rank"] == 256
    assert desc["conv_kernel_size"] == 2
    assert desc["conv_group_size"] == 16
    assert desc["selector_rank"] == 256
    assert desc["selector_top_k"] == 16


def test_explicit_null_optional_fields_use_defaults(tmp_path):
    payload = _base()
    payload.update(
        {
            "hidden_act": None,
            "max_position_embeddings": None,
            "initializer_range": None,
            "rms_norm_eps": None,
            "sliding_window": None,
            "is_causal": None,
            "markov_head_type": None,
            "enable_confidence_head": None,
            "confidence_head_with_markov": None,
        }
    )
    _write(tmp_path, payload)

    desc = read_released_draft_config(tmp_path)

    assert desc["hidden_act"] == "silu"
    assert desc["max_position_embeddings"] == 4096
    assert desc["initializer_range"] == 0.02
    assert desc["rms_norm_eps"] == 1e-5
    assert desc["sliding_window"] == 2048
    assert desc["is_causal"] is True
    assert desc["markov_head_type"] == "vanilla"
    assert desc["enable_confidence_head"] is True
    assert desc["confidence_head_with_markov"] is True


def test_explicit_null_required_dimension_is_rejected(tmp_path):
    payload = _base()
    payload["hidden_size"] = None
    _write(tmp_path, payload)

    with pytest.raises(ValueError, match="missing required draft dimensions"):
        read_released_draft_config(tmp_path)

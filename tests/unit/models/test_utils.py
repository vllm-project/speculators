"""Unit tests for speculators.models.utils config-resolution helpers."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from transformers import PretrainedConfig, Qwen3Config

from speculators.models.utils import (
    flatten_rope_parameters,
    get_verifier_config,
    resolve_draft_intermediate_size,
)


def _fake_verifier(**fields) -> PretrainedConfig:
    """Lightweight stand-in verifier config (the resolver only reads attributes)."""
    return cast("PretrainedConfig", SimpleNamespace(**fields))


# ---------------------------------------------------------------------------
# resolve_draft_intermediate_size
# ---------------------------------------------------------------------------


@pytest.mark.smoke
def test_resolve_uses_dense_intermediate_size_directly():
    # A dense verifier's intermediate_size is mirrored verbatim, even when a
    # hidden_size is also present (dense takes precedence over the 3x fallback).
    verifier = _fake_verifier(intermediate_size=11008, hidden_size=4096)

    assert resolve_draft_intermediate_size(verifier) == 11008


@pytest.mark.smoke
def test_resolve_moe_falls_back_to_3x_hidden_size():
    # MoE verifier: no dense intermediate_size -> draft uses 3 * hidden_size.
    verifier = _fake_verifier(hidden_size=2048)

    with pytest.warns(UserWarning, match="3 x hidden_size"):
        assert resolve_draft_intermediate_size(verifier) == 6144


@pytest.mark.smoke
def test_resolve_ignores_moe_expert_fields():
    # Expert fields are irrelevant now: with no dense intermediate_size the draft
    # width is purely 3 * hidden_size regardless of the MoE routing config.
    verifier = _fake_verifier(
        hidden_size=1024,
        moe_intermediate_size=768,
        num_experts_per_tok=8,
        num_experts=128,
        shared_expert_intermediate_size=2048,
    )

    with pytest.warns(UserWarning, match="3 x hidden_size"):
        assert resolve_draft_intermediate_size(verifier) == 3072


@pytest.mark.smoke
def test_resolve_requires_intermediate_or_hidden_size():
    # Degenerate config with neither field -> explicit error pointing at --draft-config.
    verifier = _fake_verifier()

    with pytest.raises(ValueError, match="--draft-config"):
        resolve_draft_intermediate_size(verifier)


# ---------------------------------------------------------------------------
# flatten_rope_parameters
# ---------------------------------------------------------------------------


@pytest.mark.smoke
def test_flatten_rope_parameters_nested():
    config = _fake_verifier(
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "yarn", "rope_theta": 1000000.0},
        }
    )
    result = flatten_rope_parameters(config)
    assert result is not config
    assert result.rope_parameters == {"rope_type": "default", "rope_theta": 10000.0}


@pytest.mark.smoke
def test_flatten_rope_parameters_already_flat():
    config = _fake_verifier(
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0}
    )
    result = flatten_rope_parameters(config)
    assert result is config


@pytest.mark.smoke
def test_flatten_rope_parameters_none():
    config = _fake_verifier()
    result = flatten_rope_parameters(config)
    assert result is config


# ---------------------------------------------------------------------------
# get_verifier_config
# ---------------------------------------------------------------------------


def _write_config(directory: Path, payload: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(payload))
    return directory


@pytest.mark.smoke
def test_get_verifier_config_unrecognized_nested_text_config(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    model_dir = _write_config(
        tmp_path / "unrecognized_vlm",
        {
            "architectures": ["UnrecognizedVlmForConditionalGeneration"],
            "model_type": "unrecognized_vlm",
            "tie_word_embeddings": False,
            "text_config": {
                "model_type": "unrecognized_vlm_text",
                "hidden_size": 2048,
                "vocab_size": 248320,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
            },
        },
    )

    with caplog.at_level("WARNING", logger="speculators.models.utils"):
        config = get_verifier_config(str(model_dir), trust_remote_code=True)

    assert isinstance(config, PretrainedConfig)
    assert config.model_type == "unrecognized_vlm_text"
    assert config.hidden_size == 2048
    assert config.vocab_size == 248320
    assert config.num_hidden_layers == 40
    assert config.tie_word_embeddings is False
    assert config.to_dict()["model_type"] == "unrecognized_vlm_text"
    assert "unrecognized_vlm" in caplog.text


@pytest.mark.smoke
def test_get_verifier_config_unrecognized_flat_model_type(tmp_path: Path):
    model_dir = _write_config(
        tmp_path / "unrecognized_flat",
        {
            "model_type": "unrecognized_vlm_text",
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 40,
        },
    )

    config = get_verifier_config(str(model_dir))

    assert isinstance(config, PretrainedConfig)
    assert config.model_type == "unrecognized_vlm_text"
    assert config.hidden_size == 2048
    assert config.vocab_size == 248320
    assert config.num_hidden_layers == 40
    assert config.to_dict()["model_type"] == "unrecognized_vlm_text"


@pytest.mark.smoke
def test_get_verifier_config_ignores_empty_text_config(tmp_path: Path):
    model_dir = _write_config(
        tmp_path / "empty_text_config",
        {
            "model_type": "unrecognized_vlm_text",
            "text_config": {},
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 40,
        },
    )

    config = get_verifier_config(str(model_dir))

    assert isinstance(config, PretrainedConfig)
    assert config.hidden_size == 2048
    assert config.vocab_size == 248320
    assert config.num_hidden_layers == 40


@pytest.mark.smoke
def test_get_verifier_config_unrecognized_wrapper_with_known_text_config(
    tmp_path: Path,
):
    model_dir = _write_config(
        tmp_path / "unknown_vlm",
        {
            "model_type": "unrecognized_vlm_wrapper",
            "text_config": {
                "model_type": "qwen3",
                "hidden_size": 64,
                "vocab_size": 128,
                "num_hidden_layers": 2,
            },
        },
    )

    config = get_verifier_config(str(model_dir))

    assert isinstance(config, Qwen3Config)
    assert config.hidden_size == 64
    assert config.vocab_size == 128
    assert config.num_hidden_layers == 2


@pytest.mark.smoke
def test_get_verifier_config_known_model_uses_autoconfig(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    model_dir = tmp_path / "known_qwen3"
    Qwen3Config(hidden_size=64, vocab_size=128, num_hidden_layers=2).save_pretrained(
        model_dir
    )

    with caplog.at_level("WARNING", logger="speculators.models.utils"):
        config = get_verifier_config(str(model_dir))

    assert isinstance(config, Qwen3Config)
    assert config.hidden_size == 64
    assert "falling back to raw config.json" not in caplog.text


@pytest.mark.smoke
def test_get_verifier_config_propagates_known_model_validation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model_dir = _write_config(
        tmp_path / "known_bad",
        {"model_type": "qwen3", "hidden_size": 64},
    )

    def _boom(*_args, **_kwargs):
        raise ValueError("invalid qwen3 field")

    monkeypatch.setattr("speculators.models.utils.AutoConfig.from_pretrained", _boom)

    with pytest.raises(ValueError, match="invalid qwen3 field"):
        get_verifier_config(str(model_dir))


@pytest.mark.smoke
def test_get_verifier_config_does_not_bypass_trust_remote_code(tmp_path: Path):
    model_dir = _write_config(
        tmp_path / "custom_automap",
        {
            "model_type": "custom_unrecognized_arch",
            "auto_map": {"AutoConfig": "configuration_custom.CustomConfig"},
            "hidden_size": 64,
        },
    )

    with pytest.raises(ValueError, match="trust_remote_code"):
        get_verifier_config(str(model_dir), trust_remote_code=False)


@pytest.mark.smoke
def test_get_verifier_config_errors_on_missing_or_corrupt_config(tmp_path: Path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="model_type"):
        get_verifier_config(str(empty_dir))

    no_type_dir = _write_config(tmp_path / "no_type", {"hidden_size": 64})
    with pytest.raises(ValueError, match="model_type"):
        get_verifier_config(str(no_type_dir))

    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "config.json").write_text("{not valid json")
    with pytest.raises(OSError):
        get_verifier_config(str(corrupt_dir))

    with pytest.raises(OSError):
        get_verifier_config(str(tmp_path / "does_not_exist"))


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("extra_fields", "expected_rope"),
    [
        (
            {"rope_theta": 1000000.0},
            {"rope_type": "default", "rope_theta": 1000000.0},
        ),
        (
            {
                "rope_theta": 500000.0,
                "rope_scaling": {
                    "type": "llama3",
                    "factor": 8.0,
                    "high_freq_factor": 4.0,
                    "low_freq_factor": 1.0,
                    "original_max_position_embeddings": 8192,
                },
            },
            {
                "rope_type": "llama3",
                "factor": 8.0,
                "high_freq_factor": 4.0,
                "low_freq_factor": 1.0,
                "original_max_position_embeddings": 8192,
                "rope_theta": 500000.0,
            },
        ),
        (
            {"rope_scaling": {"rope_type": "linear", "factor": 2.0}},
            {"rope_type": "linear", "factor": 2.0, "rope_theta": 10000.0},
        ),
        (
            {
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.5,
                "rope_scaling": {"type": "mrope", "mrope_section": [8, 12, 12]},
            },
            {
                "rope_type": "default",
                "mrope_section": [8, 12, 12],
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.5,
            },
        ),
        (
            {"rope_parameters": None, "rope_theta": 1000000.0},
            {"rope_type": "default", "rope_theta": 1000000.0},
        ),
        (
            {
                "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
                "rope_scaling": None,
                "rope_theta": 10000.0,
            },
            {"rope_type": "default", "rope_theta": 500000.0},
        ),
        (
            {
                "rope_parameters": {
                    "sliding_attention": {
                        "rope_type": "default",
                        "rope_theta": 10000.0,
                    },
                    "full_attention": {
                        "rope_type": "default",
                        "rope_theta": 1000000.0,
                    },
                },
            },
            {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "default", "rope_theta": 1000000.0},
            },
        ),
    ],
    ids=[
        "legacy_rope_theta_only",
        "legacy_rope_scaling_type_and_theta",
        "legacy_rope_scaling_rope_type_only",
        "legacy_mrope_type_and_partial_rotary",
        "null_rope_parameters_with_rope_theta",
        "explicit_rope_parameters_with_null_rope_scaling",
        "nested_per_layer_rope_parameters",
    ],
)
def test_get_verifier_config_raw_rope_normalization(
    tmp_path: Path, extra_fields: dict, expected_rope: dict
):
    model_dir = _write_config(
        tmp_path / "raw_rope",
        {
            "model_type": "unrecognized_rope_arch",
            "hidden_size": 256,
            "max_position_embeddings": 131072,
            **extra_fields,
        },
    )

    config = get_verifier_config(str(model_dir))

    assert config.rope_parameters == expected_rope


@pytest.mark.smoke
def test_get_verifier_config_raw_null_rope_parameters_without_legacy_fields(
    tmp_path: Path,
):
    model_dir = _write_config(
        tmp_path / "null_rope",
        {
            "model_type": "unrecognized_rope_arch",
            "hidden_size": 256,
            "rope_parameters": None,
            "rope_scaling": None,
        },
    )

    config = get_verifier_config(str(model_dir))

    assert not hasattr(config, "rope_parameters")

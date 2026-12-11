import json
import os
from types import SimpleNamespace

import pytest
import transformers

from scripts.launch_vllm import (
    _BLOCK_INPUT_AUX_MODEL_TYPES,
    DEFAULT_RENDERER_NUM_WORKERS,
    _build_train_cmd,
    _preprocessing_workers,
    _set_render_thread_defaults,
    _with_render_defaults,
    render_throughput_defaults,
)
from speculators.data_generation.preprocessing import default_preprocessing_workers
from speculators.models.utils import NO_FINAL_NORM_MODEL_TYPES


def test_render_defaults_are_added():
    args = _with_render_defaults(["--port", "8000"])
    api_servers, renderer_workers = render_throughput_defaults()
    assert args[-6:] == [
        "--api-server-count",
        str(api_servers),
        "--renderer-num-workers",
        str(renderer_workers),
        "--port",
        "8000",
    ]


def test_explicit_flag_follows_default():
    args = _with_render_defaults(["--api-server-count", "1"])
    assert args[-2:] == ["--api-server-count", "1"]


def test_headless_does_not_get_api_server_defaults():
    args = _with_render_defaults(["--headless"])
    assert "--enable-scale-out" not in args
    assert "--api-server-count" not in args
    assert "--renderer-num-workers" not in args


def test_render_thread_defaults_are_bounded_and_overrideable(monkeypatch):
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        monkeypatch.delenv(name, raising=False)

    _set_render_thread_defaults()

    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert os.environ["MKL_NUM_THREADS"] == "1"
    assert os.environ["RAYON_NUM_THREADS"] == "2"

    monkeypatch.setenv("RAYON_NUM_THREADS", "8")
    _set_render_thread_defaults()
    assert os.environ["RAYON_NUM_THREADS"] == "8"


def test_sizing_respects_the_combined_budget():
    assert default_preprocessing_workers(384) == 72
    assert _preprocessing_workers(384) == 72
    assert render_throughput_defaults(384) == (18, DEFAULT_RENDERER_NUM_WORKERS)


def test_sizing_scales_down_on_small_hosts():
    assert default_preprocessing_workers(16) == 3
    assert _preprocessing_workers(16) == 3
    assert render_throughput_defaults(16) == (1, DEFAULT_RENDERER_NUM_WORKERS)


def test_sizing_uses_one_combined_budget():
    preprocessing_workers = default_preprocessing_workers(160)
    api_servers, _ = render_throughput_defaults(160)

    assert preprocessing_workers == 30
    assert api_servers == 7
    assert preprocessing_workers * 3 + api_servers * 4 <= int(160 * 0.75)


def test_block_input_aux_model_types_matches_no_final_norm_set():
    """launch_vllm's local Qwen4 set stays in sync with models/utils.py."""
    assert _BLOCK_INPUT_AUX_MODEL_TYPES == NO_FINAL_NORM_MODEL_TYPES


@pytest.mark.parametrize(
    ("fake_config", "expect_block_input"),
    [
        (SimpleNamespace(model_type="qwen4", num_hidden_layers=28), True),
        (SimpleNamespace(model_type="qwen4_exp", num_hidden_layers=28), True),
        (SimpleNamespace(model_type="qwen4_moe", num_hidden_layers=28), True),
        (
            SimpleNamespace(
                model_type="qwen4_moe",
                text_config=SimpleNamespace(
                    model_type="qwen4_moe_text", num_hidden_layers=40
                ),
            ),
            True,
        ),
        (
            SimpleNamespace(
                model_type="qwen4_exp",
                text_config={"model_type": "qwen4_exp_text", "num_hidden_layers": 40},
            ),
            True,
        ),
        (
            SimpleNamespace(
                model_type="qwen3_5_moe",
                text_config=SimpleNamespace(
                    model_type="qwen3_5_moe_text", num_hidden_layers=40
                ),
            ),
            False,
        ),
        (SimpleNamespace(model_type="llama", num_hidden_layers=32), False),
        (SimpleNamespace(num_hidden_layers=28), False),
    ],
    ids=[
        "qwen4_flat",
        "qwen4_exp_flat",
        "qwen4_moe_flat",
        "qwen4_moe_nested",
        "qwen4_exp_dict_text_config",
        "qwen3_5_moe_negative",
        "llama_negative",
        "missing_model_type_negative",
    ],
)
def test_build_train_cmd_sets_block_input_aux_for_qwen4(
    fake_config, expect_block_input, monkeypatch
):
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(lambda *_a, **_k: fake_config),
    )
    args = SimpleNamespace(
        model="fake/verifier",
        trust_remote_code=False,
        target_layer_ids=None,
        include_last_layer=True,
        hidden_states_backend="file",
        hidden_states_path="/tmp/hs",
    )
    cmd = _build_train_cmd(args, [])
    spec_idx = cmd.index("--speculative_config")
    spec_cfg = json.loads(cmd[spec_idx + 1])
    hf_config = spec_cfg["draft_model_config"]["hf_config"]

    assert "eagle_aux_hidden_state_layer_ids" in hf_config
    if expect_block_input:
        assert hf_config.get("aux_hidden_state") == "block_input"
    else:
        assert "aux_hidden_state" not in hf_config


@pytest.mark.parametrize(
    ("raw_config", "expected_layers", "expect_block_input"),
    [
        (
            {
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "num_hidden_layers": 40,
                },
            },
            [2, 20, 37, 40],
            True,
        ),
        (
            {
                "model_type": "qwen4_moe",
                "num_hidden_layers": 28,
            },
            [2, 14, 25, 28],
            True,
        ),
        (
            {
                "model_type": "qwen4_exp",
                "text_config": {
                    "model_type": "qwen4_exp_text",
                    "total_num_hidden_layers": 36,
                    "num_hidden_layers": 18,
                },
            },
            [2, 18, 33, 36],
            True,
        ),
        (
            {
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "num_hidden_layers": 40,
                },
            },
            [2, 20, 37, 40],
            False,
        ),
    ],
    ids=[
        "qwen4_moe_nested_text_config",
        "qwen4_moe_flat",
        "qwen4_exp_looped_depth",
        "qwen3_5_moe_negative",
    ],
)
def test_build_train_cmd_falls_back_to_raw_config_when_autoconfig_rejects_arch(
    tmp_path, raw_config, expected_layers, expect_block_input, monkeypatch
):
    """When AutoConfig rejects an unknown model_type (e.g. qwen4_moe on older
    transformers), _build_train_cmd reads raw config.json and still computes
    capture_depth and aux_hidden_state='block_input'."""
    model_dir = tmp_path / "verifier"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(raw_config))

    def _reject_arch(cls, model, *args, **kwargs):
        raise ValueError(
            f"The checkpoint you are trying to load has model type "
            f"`{raw_config['model_type']}` but Transformers does not recognize "
            f"this architecture."
        )

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(_reject_arch),
    )

    args = SimpleNamespace(
        model=str(model_dir),
        trust_remote_code=False,
        target_layer_ids=None,
        include_last_layer=True,
        hidden_states_backend="file",
        hidden_states_path="/tmp/hs",
    )
    cmd = _build_train_cmd(args, [])
    spec_idx = cmd.index("--speculative_config")
    spec_cfg = json.loads(cmd[spec_idx + 1])
    hf_config = spec_cfg["draft_model_config"]["hf_config"]

    assert hf_config["eagle_aux_hidden_state_layer_ids"] == expected_layers
    if expect_block_input:
        assert hf_config.get("aux_hidden_state") == "block_input"
    else:
        assert "aux_hidden_state" not in hf_config


def test_build_train_cmd_raw_fallback_reraises_when_depth_missing_or_bool(
    tmp_path, monkeypatch
):
    """Invalid raw configs without an integer depth propagate the AutoConfig error."""
    for bad_depth in (None, True, 0):
        model_dir = tmp_path / f"bad_{bad_depth}"
        model_dir.mkdir()
        raw: dict[str, object] = {"model_type": "qwen4_moe"}
        if bad_depth is not None:
            raw["num_hidden_layers"] = bad_depth
        (model_dir / "config.json").write_text(json.dumps(raw))

        def _reject_arch(cls, model, *args, **kwargs):
            raise ValueError("unrecognized architecture qwen4_moe")

        monkeypatch.setattr(
            transformers.AutoConfig,
            "from_pretrained",
            classmethod(_reject_arch),
        )
        args = SimpleNamespace(
            model=str(model_dir),
            trust_remote_code=False,
            target_layer_ids=None,
            include_last_layer=True,
            hidden_states_backend="file",
            hidden_states_path="/tmp/hs",
        )
        with pytest.raises(ValueError, match="unrecognized architecture"):
            _build_train_cmd(args, [])

import json
import os
import sys
from types import SimpleNamespace

import pytest
import transformers

from scripts.launch_vllm import (
    DEFAULT_RENDERER_NUM_WORKERS,
    _build_train_cmd,
    _preprocessing_workers,
    _set_render_thread_defaults,
    _with_render_defaults,
    parse_args,
    render_throughput_defaults,
)
from speculators import VerifierConfig
from speculators.data_generation.preprocessing import default_preprocessing_workers
from speculators.models.utils import QWEN4_MODEL_TYPES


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


@pytest.mark.parametrize("model_type", [*QWEN4_MODEL_TYPES, "qwen4_text_text", "llama"])
def test_extraction_matches_verifier_config(monkeypatch, tmp_path, model_type):
    config = {"model_type": model_type, "num_hidden_layers": 28}
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(sys, "argv", ["launch_vllm.py", "train", str(tmp_path)])
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(**config),
    )
    cmd = _build_train_cmd(*parse_args())
    spec = json.loads(cmd[cmd.index("--speculative_config") + 1])
    hf = spec["draft_model_config"]["hf_config"]
    verifier = VerifierConfig.from_pretrained(str(tmp_path))
    assert hf.get("aux_hidden_state") == verifier.aux_hidden_state


@pytest.mark.parametrize("aux_source", ["hc_mean", "hc_mix", "hc_raw"])
def test_launch_vllm_aux_hidden_state_override_for_qwen4(
    monkeypatch, tmp_path, aux_source
):
    config = {"model_type": "qwen4_moe_text", "num_hidden_layers": 28}
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "launch_vllm.py",
            "train",
            str(tmp_path),
            "--aux-hidden-state",
            aux_source,
            "--target-layer-ids",
            "28",
        ],
    )
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(**config),
    )
    cmd = _build_train_cmd(*parse_args())
    spec = json.loads(cmd[cmd.index("--speculative_config") + 1])
    hf = spec["draft_model_config"]["hf_config"]
    assert hf["aux_hidden_state"] == aux_source
    assert hf["eagle_aux_hidden_state_layer_ids"] == [28]


def test_launch_vllm_aux_hidden_state_rejects_non_qwen4(monkeypatch, tmp_path):
    config = {"model_type": "llama", "num_hidden_layers": 28}
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "launch_vllm.py",
            "train",
            str(tmp_path),
            "--aux-hidden-state",
            "hc_raw",
        ],
    )
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(**config),
    )
    with pytest.raises(ValueError, match="only supported for Qwen4"):
        _build_train_cmd(*parse_args())

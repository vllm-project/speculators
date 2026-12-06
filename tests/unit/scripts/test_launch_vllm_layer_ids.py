"""launch_vllm.py rejects invalid target layer ids before building the vLLM command."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import transformers

from speculators.models.utils import resolve_target_layer_ids

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import launch_vllm  # type: ignore[import-not-found]


@pytest.mark.parametrize(
    ("num_layers", "extra_args", "ok"),
    [
        (28, [], True),  # default [2, 14, 25, 28]
        (4, [], False),  # default [2, 2, 1, 4] repeats an id
        (28, ["--target-layer-ids", "1", "9", "17"], True),
        (28, ["--target-layer-ids", "2", "14", "28"], True),  # last layer is valid
        (28, ["--target-layer-ids", "2", "2", "1"], False),
        (28, ["--target-layer-ids", "-1", "2", "3"], False),
        (28, ["--target-layer-ids", "2", "14", "29"], False),  # beyond last layer
    ],
)
def test_launch_rejects_invalid_target_layer_ids(
    num_layers, extra_args, ok, monkeypatch
):
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(lambda *_a, **_k: SimpleNamespace(num_hidden_layers=num_layers)),
    )
    monkeypatch.setattr(
        sys, "argv", ["launch_vllm.py", "verifier", "--dry-run", *extra_args]
    )
    if ok:
        launch_vllm.main()
    else:
        with pytest.raises(ValueError, match="distinct and within"):
            launch_vllm.main()


def test_inkling_loop_uses_logical_capture_depth(tmp_path, monkeypatch, capsys):
    native = pytest.importorskip("transformers.models.inkling2_loop")
    native.Inkling2LoopConfig().save_pretrained(tmp_path)
    verifier = str(tmp_path)

    with pytest.warns(UserWarning, match="not explicitly set"):
        assert resolve_target_layer_ids(None, verifier) == [2, 24, 45]
    assert resolve_target_layer_ids([0, 48], verifier) == [0, 48]
    with pytest.raises(ValueError, match=r"within \[0, 48\]"):
        resolve_target_layer_ids([0, 49], verifier)

    monkeypatch.setattr(sys, "argv", ["launch_vllm.py", verifier, "--dry-run"])
    launch_vllm.main()
    command = capsys.readouterr().out
    assert '"eagle_aux_hidden_state_layer_ids": [2, 24, 45, 48]' in command


@pytest.mark.parametrize(
    "raw_config",
    [
        {
            "model_type": "unrecognized_vlm",
            "text_config": {
                "model_type": "unrecognized_vlm_text",
                "num_hidden_layers": 40,
            },
        },
        {
            "model_type": "unrecognized_vlm_text",
            "num_hidden_layers": 40,
        },
        {
            "model_type": "unrecognized_vlm_text",
            "text_config": {},
            "num_hidden_layers": 40,
        },
        {
            "model_type": "looped_custom",
            "num_hidden_layers": 16,
            "total_num_hidden_layers": 40,
        },
    ],
    ids=["nested_text_config", "flat_config", "empty_text_config", "looped_config"],
)
def test_launch_falls_back_to_raw_config_for_unrecognized_model_type(
    tmp_path: Path, raw_config: dict, monkeypatch
):
    model_dir = tmp_path / "unrecognized_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(raw_config))
    monkeypatch.setattr(sys, "argv", ["launch_vllm.py", str(model_dir), "--dry-run"])

    args, vllm_args = launch_vllm.parse_args()
    cmd = launch_vllm._build_train_cmd(args, vllm_args)

    spec_cfg = json.loads(cmd[cmd.index("--speculative_config") + 1])
    assert spec_cfg["draft_model_config"]["hf_config"][
        "eagle_aux_hidden_state_layer_ids"
    ] == [2, 20, 37, 40]


def test_launch_does_not_swallow_missing_or_automap_config_errors(
    tmp_path: Path, monkeypatch
):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setattr(sys, "argv", ["launch_vllm.py", str(empty_dir), "--dry-run"])
    args, vllm_args = launch_vllm.parse_args()
    with pytest.raises(ValueError, match="model_type"):
        launch_vllm._build_train_cmd(args, vllm_args)

    automap_dir = tmp_path / "automap"
    automap_dir.mkdir()
    (automap_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "custom_arch",
                "auto_map": {"AutoConfig": "configuration_custom.CustomConfig"},
                "num_hidden_layers": 12,
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["launch_vllm.py", str(automap_dir), "--dry-run"])
    args, vllm_args = launch_vllm.parse_args()
    with pytest.raises(ValueError, match="trust_remote_code"):
        launch_vllm._build_train_cmd(args, vllm_args)


def test_launch_handles_dict_text_config_on_autoconfig_path(monkeypatch):
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(
            lambda *_a, **_k: SimpleNamespace(text_config={"num_hidden_layers": 28})
        ),
    )
    assert launch_vllm._resolve_capture_depth("verifier") == 28

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(
            lambda *_a, **_k: SimpleNamespace(text_config={}, num_hidden_layers=32)
        ),
    )
    assert launch_vllm._resolve_capture_depth("verifier") == 32

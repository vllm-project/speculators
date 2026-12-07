"""launch_vllm.py rejects invalid target layer ids before building the vLLM command."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import transformers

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


@pytest.mark.parametrize("depth_field", ["num_layer_visits", "total_num_hidden_layers"])
@pytest.mark.parametrize("ids", [[0, 41, 42, 47], [0, 41, 42, 47, 48], [0, 49]])
def test_launch_uses_logical_layer_visits(ids, depth_field, monkeypatch):
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(
            lambda *_a, **_k: SimpleNamespace(
                text_config=SimpleNamespace(num_hidden_layers=24, **{depth_field: 48})
            )
        ),
    )
    args = SimpleNamespace(
        model="verifier",
        trust_remote_code=False,
        target_layer_ids=ids.copy(),
        include_last_layer=True,
        hidden_states_backend="file",
        hidden_states_path="/tmp/hidden_states",
    )
    if 49 in ids:
        with (
            pytest.warns(UserWarning, match="Using custom target layer ids"),
            pytest.raises(ValueError, match=r"within \[0, 48\]"),
        ):
            launch_vllm._build_train_cmd(args, [])
        return
    with pytest.warns(UserWarning, match="Using custom target layer ids"):
        command = launch_vllm._build_train_cmd(args, [])
    spec = json.loads(command[command.index("--speculative_config") + 1])
    assert spec["draft_model_config"]["hf_config"][
        "eagle_aux_hidden_state_layer_ids"
    ] == [0, 41, 42, 47, 48]

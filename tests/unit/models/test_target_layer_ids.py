"""Unit tests for target layer id resolution."""

from types import SimpleNamespace

import pytest

from speculators.models import utils as model_utils
from speculators.models.utils import resolve_target_layer_ids


def _verifier_with(num_layers, monkeypatch):
    monkeypatch.setattr(
        model_utils,
        "get_verifier_config",
        lambda *_a, **_k: SimpleNamespace(num_hidden_layers=num_layers),
    )


@pytest.mark.parametrize(
    ("num_layers", "expected"), [(3, [2, 1, 0]), (7, [2, 3, 4]), (28, [2, 14, 25])]
)
def test_default_ids_when_distinct(num_layers, expected, monkeypatch):
    _verifier_with(num_layers, monkeypatch)
    with pytest.warns(UserWarning, match="not explicitly set"):
        assert resolve_target_layer_ids(None, "verifier") == expected


@pytest.mark.parametrize("num_layers", [0, 1, 2, 4, 5, 6])
def test_default_ids_fail_when_negative_or_repeated(num_layers, monkeypatch):
    _verifier_with(num_layers, monkeypatch)
    with pytest.raises(ValueError, match="invalid for a verifier"):
        resolve_target_layer_ids(None, "verifier")


def test_explicit_ids_pass_through(monkeypatch):
    _verifier_with(28, monkeypatch)
    assert resolve_target_layer_ids([1, 9, 17], "verifier") == [1, 9, 17]


def test_explicit_last_layer_id_is_valid(monkeypatch):
    """Id ``num_hidden_layers`` is the final hidden state (--include-last-layer)."""
    _verifier_with(28, monkeypatch)
    assert resolve_target_layer_ids([2, 14, 28], "verifier") == [2, 14, 28]


def test_explicit_duplicate_ids_are_rejected(monkeypatch):
    _verifier_with(28, monkeypatch)
    with pytest.raises(ValueError, match="distinct"):
        resolve_target_layer_ids([2, 2, 1], "verifier")


@pytest.mark.parametrize("ids", [[-1, 2, 3], [2, 14, 29], []])
def test_explicit_out_of_bounds_ids_are_rejected(ids, monkeypatch):
    _verifier_with(28, monkeypatch)
    with pytest.raises(ValueError, match="distinct and within"):
        resolve_target_layer_ids(ids, "verifier")


@pytest.mark.parametrize("depth_field", ["num_layer_visits", "total_num_hidden_layers"])
def test_explicit_ids_use_logical_layer_visits(monkeypatch, depth_field):
    monkeypatch.setattr(
        model_utils,
        "get_verifier_config",
        lambda *_a, **_k: SimpleNamespace(num_hidden_layers=24, **{depth_field: 48}),
    )
    ids = [0, 41, 42, 47, 48]
    assert resolve_target_layer_ids(ids, "verifier") == ids
    with pytest.raises(ValueError, match=r"within \[0, 48\]"):
        resolve_target_layer_ids([0, 49], "verifier")


def test_native_inkling_loop_config_accepts_final_capture(tmp_path):
    native = pytest.importorskip(
        "transformers.models.inkling2_loop.configuration_inkling2_loop"
    )
    config = native.Inkling2LoopConfig(
        text_config=native.Inkling2LoopTextConfig(
            num_hidden_layers=24,
            loop_layer_index_start=6,
            loop_layer_index_end=18,
            loop_num_passes=3,
        )
    )
    config.save_pretrained(tmp_path)

    assert resolve_target_layer_ids([0, 48], str(tmp_path)) == [0, 48]
    with pytest.raises(ValueError, match=r"within \[0, 48\]"):
        resolve_target_layer_ids([0, 49], str(tmp_path))

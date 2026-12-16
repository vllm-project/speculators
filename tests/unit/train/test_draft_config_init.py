"""Tests for the draft-model initialization sources in ``speculators train``.

Covers the three mutually exclusive init paths and their guard rails:
- ``--draft-config``: decoder ``transformer_layer_config`` loaded from a file,
  reconciled against the verifier (hidden-size match, vocab-size alignment).
- ``--from-pretrained`` pointing at a config-only directory: fresh weights
  initialized from a full saved speculator config.
- ``--dry-run`` flag parsing.
- CLI validation: ``--from-pretrained`` takes precedence over and is mutually
  exclusive with ``--draft-config`` and the decoder-shaping flags; and
  ``--draft-config`` is mutually exclusive with the decoder-shaping flags.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from transformers import DeepseekV3Config
from transformers.integrations.heterogeneity.configuration_utils import (
    AmbiguousGlobalPerLayerAttributeError,
)
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from speculators import SpeculatorsConfig, VerifierConfig
from speculators.models.eagle3 import Eagle3DraftModel, Eagle3SpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.train.cli import (
    _build_from_config_only,
    build_draft_model,
    create_transformer_layer_config,
    load_draft_transformer_layer_config,
)
from speculators.train.config import TrainConfig
from speculators.train.config.resolution import DECODER_SHAPING_FLAGS
from speculators.utils.loading import is_config_only_dir

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TINY_LLAMA_KWARGS: dict[str, Any] = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 8,
    "max_position_embeddings": 32,
    "tie_word_embeddings": False,
}


def _parse(monkeypatch, extra: list[str]) -> argparse.Namespace:
    cfg = TrainConfig.resolve(["--verifier-name-or-path", "dummy", *extra])
    return argparse.Namespace(**cfg.flatten())


def _make_eagle3_config(verifier_name_or_path: str | None = "some-verifier"):
    tl_config = LlamaConfig(**TINY_LLAMA_KWARGS)
    tl_config._attn_implementation = "eager"
    return Eagle3SpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=64,
        norm_before_residual=False,
        embed_requires_grad=False,
        speculators_config=SpeculatorsConfig(
            algorithm="eagle3",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=1)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path=verifier_name_or_path,
                architectures=["LlamaForCausalLM"],
            ),
        ),
    )


def _save_config_only_dir(
    tmp_path: Path, verifier_name_or_path="some-verifier"
) -> Path:
    """Save a full speculator checkpoint then strip the weight files, leaving a
    config-only directory."""
    model = Eagle3DraftModel(_make_eagle3_config(verifier_name_or_path))
    model_dir = tmp_path / "config_only"
    model.save_pretrained(str(model_dir))
    weight_files = list(model_dir.glob("*.safetensors")) + list(model_dir.glob("*.bin"))
    for weights in weight_files:
        weights.unlink()
    return model_dir


def _make_verifier_namespace(**overrides) -> SimpleNamespace:
    """A minimal stand-in for a verifier PretrainedConfig as consumed by
    create_transformer_layer_config (no text_config / rope fields)."""
    base = {
        "vocab_size": 128,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "hidden_act": "silu",
        "max_position_embeddings": 128,
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-6,
        "head_dim": 8,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


# ---------------------------------------------------------------------------
# CLI validation: --draft-config exclusivity
# ---------------------------------------------------------------------------


def test_draft_config_alone_parses(monkeypatch):
    args = _parse(monkeypatch, ["--draft-config", "some/decoder/config"])
    assert args.draft_config == "some/decoder/config"
    assert args.from_pretrained == ""


def test_dry_run_flag_parses(monkeypatch):
    assert _parse(monkeypatch, []).dry_run is False
    assert _parse(monkeypatch, ["--dry-run"]).dry_run is True


def test_draft_config_with_from_pretrained_errors(monkeypatch):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, ["--draft-config", "c", "--from-pretrained", "p"])


@pytest.mark.parametrize(
    "extra",
    [
        ["--num-layers", "5"],
        ["--draft-arch", "qwen3"],
        ["--draft-hidden-act", "gelu"],
        ["--sliding-window", "1024"],
        ["--full-attention-indices", "0", "1"],
    ],
)
def test_draft_config_with_decoder_flag_errors(monkeypatch, extra):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, ["--draft-config", "c", *extra])


def test_draft_config_with_explicit_default_flag_errors(monkeypatch):
    """Explicitly passing a decoder-shaping flag conflicts with --draft-config even
    when its value equals the argparse default (--num-layers default is 1):
    detection is based on what was provided, not on the resulting value."""
    with pytest.raises(SystemExit):
        _parse(monkeypatch, ["--draft-config", "c", "--num-layers", "1"])


def test_decoder_shaping_flags_dests_exist(monkeypatch):
    """Every dest in DECODER_SHAPING_FLAGS is a real parsed attribute."""
    args = _parse(monkeypatch, [])
    for dest in DECODER_SHAPING_FLAGS:
        assert hasattr(args, dest), dest


# ---------------------------------------------------------------------------
# --full-attention-indices: CLI parsing and layer-type synthesis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cli_args", "expected"),
    [
        ([], []),
        (["--full-attention-indices", "0", "2"], [0, 2]),
    ],
)
def test_full_attention_indices_parsing(monkeypatch, cli_args, expected):
    """Defaults to empty (all layers sliding window) and parses explicit values."""
    assert _parse(monkeypatch, cli_args).full_attention_indices == expected


@pytest.mark.parametrize(
    (
        "num_layers",
        "full_attention_indices",
        "expected_layer_types",
        "expected_use_sliding_window",
    ),
    [
        (3, [], ["sliding_attention"] * 3, True),
        (
            3,
            [1],
            ["sliding_attention", "full_attention", "sliding_attention"],
            True,
        ),
        (2, [0, 1], ["full_attention", "full_attention"], False),
    ],
)
def test_create_layer_config_layer_types(
    num_layers,
    full_attention_indices,
    expected_layer_types,
    expected_use_sliding_window,
):
    """full_attention_indices selects per-layer attention; sliding window stays
    enabled unless every layer opts into full attention."""
    verifier = _make_verifier_namespace()
    with patch(
        "speculators.train.cli.AutoConfig.from_pretrained",
        return_value=verifier,
    ):
        config = create_transformer_layer_config(
            "target",
            num_layers=num_layers,
            draft_arch="llama",
            hidden_act=None,
            sliding_window=2048,
            full_attention_indices=full_attention_indices,
        )
    assert config.layer_types == expected_layer_types
    assert config.use_sliding_window is expected_use_sliding_window


@pytest.mark.parametrize("bad_indices", [[-1], [3], [0, 3]])
def test_create_layer_config_rejects_out_of_range_indices(bad_indices):
    """full_attention_indices outside [0, num_layers) is a hard error."""
    verifier = _make_verifier_namespace()
    with (
        patch(
            "speculators.train.cli.AutoConfig.from_pretrained",
            return_value=verifier,
        ),
        pytest.raises(ValueError, match="valid draft layer ids"),
    ):
        create_transformer_layer_config(
            "target",
            num_layers=3,
            draft_arch="llama",
            hidden_act=None,
            sliding_window=2048,
            full_attention_indices=bad_indices,
        )


def _layer_config_for(verifier):
    with patch(
        "speculators.train.cli.AutoConfig.from_pretrained",
        return_value=verifier,
    ):
        return create_transformer_layer_config(
            "target",
            num_layers=1,
            draft_arch="qwen3",
            hidden_act="silu",
            sliding_window=2048,
            full_attention_indices=[0],
        )


@pytest.mark.parametrize(
    "attr",
    ["layer_norm_epsilon", "norm_eps", "layer_norm_eps", "norm_epsilon"],
)
def test_create_layer_config_resolves_norm_eps_alias(attr):
    """Verifiers that name the norm epsilon something other than rms_norm_eps
    seed the draft rms_norm_eps from that attribute."""
    verifier = _make_verifier_namespace(**{attr: 3e-5})
    del verifier.rms_norm_eps
    assert _layer_config_for(verifier).rms_norm_eps == 3e-5


def test_create_layer_config_skips_none_norm_eps():
    """A ``None`` rms_norm_eps falls through to the next alias."""
    verifier = _make_verifier_namespace(rms_norm_eps=None, layer_norm_eps=3e-5)
    assert _layer_config_for(verifier).rms_norm_eps == 3e-5


def test_create_layer_config_missing_norm_eps_raises():
    verifier = _make_verifier_namespace()
    del verifier.rms_norm_eps
    with pytest.raises(AttributeError, match="--draft-config"):
        _layer_config_for(verifier)


def test_create_layer_config_nemotron_h_verifier():
    """NemotronH exposes layer_norm_epsilon and no rms_norm_eps."""
    verifier = NemotronHConfig(
        vocab_size=128,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_norm_epsilon=3e-5,
    )
    assert not hasattr(verifier, "rms_norm_eps")
    config = _layer_config_for(verifier)
    assert config.rms_norm_eps == 3e-5
    assert config.hidden_act == "silu"


# ---------------------------------------------------------------------------
# CLI validation: --from-pretrained precedence
# ---------------------------------------------------------------------------


def test_from_pretrained_alone_parses(monkeypatch):
    args = _parse(monkeypatch, ["--from-pretrained", "some/checkpoint"])
    assert args.from_pretrained == "some/checkpoint"
    assert args.draft_config == ""


@pytest.mark.parametrize(
    "extra",
    [
        ["--num-layers", "5"],
        ["--draft-arch", "qwen3"],
        ["--draft-hidden-act", "gelu"],
        ["--sliding-window", "1024"],
        ["--full-attention-indices", "0", "1"],
        ["--draft-config", "c"],
    ],
)
def test_from_pretrained_takes_precedence_over_model_flags(monkeypatch, extra):
    """--from-pretrained defines the whole draft and takes precedence over every
    other model-definition option, erroring if combined with any of them."""
    with pytest.raises(SystemExit):
        _parse(monkeypatch, ["--from-pretrained", "p", *extra])


def test_from_pretrained_with_explicit_default_flag_errors(monkeypatch):
    """--from-pretrained conflicts with an explicitly-passed decoder-shaping flag
    even when its value equals the argparse default (--num-layers default is 1)."""
    with pytest.raises(SystemExit):
        _parse(monkeypatch, ["--from-pretrained", "p", "--num-layers", "1"])


# ---------------------------------------------------------------------------
# CLI validation: MTP-from-scratch rejects inapplicable draft-definition flags
# ---------------------------------------------------------------------------


def test_mtp_from_scratch_alone_parses(monkeypatch):
    args = _parse(monkeypatch, ["--speculator-type", "mtp"])
    assert args.speculator_type == "mtp"
    assert args.draft_config == ""


@pytest.mark.parametrize(
    "extra",
    [
        ["--draft-config", "c"],
        ["--num-layers", "5"],
        ["--draft-arch", "qwen3"],
        ["--sliding-window", "1024"],
    ],
)
def test_mtp_from_scratch_rejects_inapplicable_flags(monkeypatch, extra):
    """MTP-from-scratch reuses the verifier decoder config, so --draft-config and
    decoder-shaping flags do not apply and must error instead of being ignored."""
    with pytest.raises(SystemExit):
        _parse(monkeypatch, ["--speculator-type", "mtp", *extra])


def test_mtp_with_from_pretrained_parses(monkeypatch):
    """MTP + --from-pretrained (a converted checkpoint) parses; the MTP-from-scratch
    rejection only applies when not loading from a checkpoint."""
    args = _parse(
        monkeypatch, ["--speculator-type", "mtp", "--from-pretrained", "ckpt"]
    )
    assert args.from_pretrained == "ckpt"


# ---------------------------------------------------------------------------
# load_draft_transformer_layer_config
# ---------------------------------------------------------------------------


def _patch_verifier(monkeypatch, hidden_size: int, vocab_size: int):
    monkeypatch.setattr(
        "speculators.train.cli.get_verifier_config",
        lambda _path, **_kwargs: SimpleNamespace(
            hidden_size=hidden_size, vocab_size=vocab_size
        ),
    )


def test_load_draft_config_from_dir(tmp_path, monkeypatch):
    Qwen3Config(hidden_size=64, num_hidden_layers=3, vocab_size=100).save_pretrained(
        tmp_path
    )
    _patch_verifier(monkeypatch, hidden_size=64, vocab_size=200)

    out = load_draft_transformer_layer_config(str(tmp_path), "dummy-verifier")

    assert isinstance(out, Qwen3Config)
    assert out.num_hidden_layers == 3
    # vocab_size is aligned to the verifier's target vocabulary
    assert out.vocab_size == 200


def test_load_draft_config_hidden_size_mismatch_raises(tmp_path, monkeypatch):
    Qwen3Config(hidden_size=64, num_hidden_layers=2, vocab_size=100).save_pretrained(
        tmp_path
    )
    _patch_verifier(monkeypatch, hidden_size=128, vocab_size=100)

    with pytest.raises(ValueError, match="hidden_size"):
        load_draft_transformer_layer_config(str(tmp_path), "dummy-verifier")


def test_load_draft_config_extracts_nested_from_full_config(tmp_path, monkeypatch):
    """A full speculator config (with nested transformer_layer_config) is accepted;
    only the decoder definition is used."""
    nested = Qwen3Config(hidden_size=64, num_hidden_layers=5, vocab_size=100).to_dict()
    full = {"speculators_model_type": "dflash", "transformer_layer_config": nested}
    (tmp_path / "config.json").write_text(json.dumps(full))
    _patch_verifier(monkeypatch, hidden_size=64, vocab_size=64)

    out = load_draft_transformer_layer_config(str(tmp_path), "dummy-verifier")

    assert isinstance(out, Qwen3Config)
    assert out.num_hidden_layers == 5


def test_load_draft_config_missing_model_type_raises(tmp_path, monkeypatch):
    """A --draft-config without a model_type fails loudly rather than silently
    defaulting to a particular decoder class."""
    cfg = {"hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 100}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    _patch_verifier(monkeypatch, hidden_size=64, vocab_size=100)

    with pytest.raises(ValueError, match="model_type"):
        load_draft_transformer_layer_config(str(tmp_path), "dummy-verifier")


TINY_DENSE_MLA_KWARGS: dict[str, Any] = {
    "vocab_size": 100,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "q_lora_rank": 16,
    "kv_lora_rank": 8,
    "qk_nope_head_dim": 8,
    "qk_rope_head_dim": 4,
    "v_head_dim": 8,
    "rope_interleave": True,
    "layer_types": ["full_attention", "full_attention"],
}


def test_load_draft_config_rejects_moe(tmp_path):
    DeepseekV3Config(first_k_dense_replace=0).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="MoE"):
        load_draft_transformer_layer_config(
            str(tmp_path), "dummy", speculator_type="dflash"
        )


def _save_dense_mla_draft_config(tmp_path):
    DeepseekV3Config(
        n_routed_experts=0,
        first_k_dense_replace=TINY_DENSE_MLA_KWARGS["num_hidden_layers"],
        **TINY_DENSE_MLA_KWARGS,
    ).save_pretrained(tmp_path)


@pytest.mark.parametrize("speculator_type", ["dflash", "dspark", None])
def test_load_draft_config_dense_mla_accepted_for_dflash_family(
    tmp_path, monkeypatch, speculator_type
):
    _save_dense_mla_draft_config(tmp_path)
    _patch_verifier(monkeypatch, hidden_size=64, vocab_size=100)

    out = load_draft_transformer_layer_config(
        str(tmp_path), "dummy-verifier", speculator_type=speculator_type
    )

    assert isinstance(out, DeepseekV3Config)
    assert out.head_dim == out.qk_rope_head_dim == 4


@pytest.mark.parametrize(
    "speculator_type", ["dflash2", "xpress", "eagle3", "peagle", "mtp"]
)
def test_load_draft_config_dense_mla_with_wrong_speculator_type_raises(
    tmp_path, monkeypatch, speculator_type
):
    """A dense_mla decoder with non-MLA speculators (e.g. dflash2) would
    train GQA layers yet save them under model_type deepseek_v3; the
    combination is rejected."""
    _save_dense_mla_draft_config(tmp_path)
    _patch_verifier(monkeypatch, hidden_size=64, vocab_size=100)

    with pytest.raises(ValueError, match="deepseek_v3"):
        load_draft_transformer_layer_config(
            str(tmp_path), "dummy-verifier", speculator_type=speculator_type
        )


# ---------------------------------------------------------------------------
# _build_from_config_only
# ---------------------------------------------------------------------------


def test_build_from_config_only(tmp_path):
    model_dir = _save_config_only_dir(tmp_path)
    assert is_config_only_dir(str(model_dir))

    with patch.object(Eagle3DraftModel, "load_verifier_weights"):
        built = _build_from_config_only(Eagle3DraftModel, str(model_dir), None, None)

    assert isinstance(built, Eagle3DraftModel)
    # decoder (trainable) weights are freshly/randomly initialized, not NaN
    assert not built.fc.weight.isnan().any()


def test_build_from_config_only_fills_missing_verifier_name(tmp_path):
    model_dir = _save_config_only_dir(tmp_path, verifier_name_or_path=None)

    with patch.object(Eagle3DraftModel, "load_verifier_weights"):
        built = _build_from_config_only(
            Eagle3DraftModel,
            str(model_dir),
            None,
            None,
            verifier_name_or_path="fallback-verifier",
        )

    assert built.config.speculators_config.verifier.name_or_path == "fallback-verifier"


@pytest.mark.parametrize("blanked", ["", None])
def test_build_from_config_only_fills_blank_verifier_name(tmp_path, blanked):
    # Manually blanking name_or_path in config.json yields "" (not null), so the
    # fallback must treat any empty value -- not just None -- as "use the CLI arg".
    model_dir = _save_config_only_dir(tmp_path, verifier_name_or_path=blanked)

    with patch.object(Eagle3DraftModel, "load_verifier_weights"):
        built = _build_from_config_only(
            Eagle3DraftModel,
            str(model_dir),
            None,
            None,
            verifier_name_or_path="fallback-verifier",
        )

    assert built.config.speculators_config.verifier.name_or_path == "fallback-verifier"


def test_build_from_config_only_preserves_existing_verifier_name(tmp_path):
    model_dir = _save_config_only_dir(tmp_path, verifier_name_or_path="real-verifier")

    with patch.object(Eagle3DraftModel, "load_verifier_weights"):
        built = _build_from_config_only(
            Eagle3DraftModel,
            str(model_dir),
            None,
            None,
            verifier_name_or_path="fallback-verifier",
        )

    assert built.config.speculators_config.verifier.name_or_path == "real-verifier"


def test_config_roundtrip_drops_attn_implementation(tmp_path):
    # Precondition of the --from-pretrained bug: HF configs never serialize
    # _attn_implementation, so the field does not survive a save/load round-trip
    # and must be re-applied from the CLI selection.
    config = _make_eagle3_config()
    config.transformer_layer_config._attn_implementation = "sdpa"
    save_dir = tmp_path / "roundtrip"
    config.save_pretrained(str(save_dir))

    reloaded = Eagle3SpeculatorConfig.from_pretrained(str(save_dir))

    assert reloaded.transformer_layer_config._attn_implementation != "sdpa"


def test_build_from_config_only_reapplies_draft_attn_impl(tmp_path):
    model_dir = _save_config_only_dir(tmp_path)

    with patch.object(Eagle3DraftModel, "load_verifier_weights"):
        built = _build_from_config_only(
            Eagle3DraftModel,
            str(model_dir),
            None,
            None,
            draft_attn_impl="sdpa",
        )

    assert built.config.transformer_layer_config._attn_implementation == "sdpa"


# ---------------------------------------------------------------------------
# build_draft_model: MTP-from-scratch routing
# ---------------------------------------------------------------------------


def test_build_draft_model_mtp_from_scratch_uses_verifier_decoder(monkeypatch):
    """MTP without --from-pretrained reuses the verifier's own decoder config and
    must not synthesize a decoder or resolve a draft mask token."""
    verifier_cfg = object()
    monkeypatch.setattr(
        "speculators.train.cli.get_verifier_config",
        lambda _p, **_kwargs: verifier_cfg,
    )

    def _must_not_call(*_a, **_k):
        raise AssertionError("not expected for MTP-from-scratch")

    monkeypatch.setattr(
        "speculators.train.cli.create_transformer_layer_config", _must_not_call
    )
    monkeypatch.setattr("speculators.train.cli.resolve_mask_token_id", _must_not_call)

    captured = {}

    class _FakeMTP:
        @classmethod
        def from_training_args(cls, *, verifier_config, t2d, d2t, **kwargs):
            captured["verifier_config"] = verifier_config
            captured["num_speculative_steps"] = kwargs.get("num_speculative_steps")
            return "MTP_MODEL"

    args = SimpleNamespace(
        speculator_type="mtp",
        from_pretrained="",
        draft_config="",
        verifier_name_or_path="some-verifier",
        mask_token_id=None,
        num_speculative_steps=3,
        draft_mrope_full_head_hack=True,
    )

    built = build_draft_model(args, _FakeMTP, None, None, None)  # type: ignore[arg-type]

    assert built == "MTP_MODEL"
    assert captured["verifier_config"] is verifier_cfg
    assert captured["num_speculative_steps"] == 3
    # mask token stays unset for MTP (resolve_mask_token_id was never called)
    assert args.mask_token_id is None


# ---------------------------------------------------------------------------
# build_draft_model: sliding-window default routing by speculator type
# ---------------------------------------------------------------------------


def _capture_full_attention_indices(
    monkeypatch, speculator_type: str, requested_indices: list[int]
):
    """Run build_draft_model for a synthesized draft (no --from-pretrained /
    --draft-config) and return the full_attention_indices it forwards to
    create_transformer_layer_config."""
    captured = {}

    def _fake_create(*, full_attention_indices, **_kwargs):
        captured["full_attention_indices"] = full_attention_indices
        return SimpleNamespace(vocab_size=128)

    monkeypatch.setattr(
        "speculators.train.cli.create_transformer_layer_config", _fake_create
    )
    monkeypatch.setattr(
        "speculators.train.cli.resolve_mask_token_id", lambda *_a, **_k: 0
    )

    class _FakeModel:
        @classmethod
        def from_training_args(cls, **_kwargs):
            return "MODEL"

    args = SimpleNamespace(
        speculator_type=speculator_type,
        from_pretrained="",
        draft_config="",
        verifier_name_or_path="some-verifier",
        num_layers=3,
        draft_arch="qwen3",
        draft_hidden_act=None,
        sliding_window=2048,
        full_attention_indices=requested_indices,
        mask_token_id=None,
        trust_remote_code=False,
        draft_mrope_full_head_hack=True,
        # production args come from TrainConfig.flatten(), which always
        # carries the dense_mla LoRA-rank overrides (None when unset).
        q_lora_rank=None,
        kv_lora_rank=None,
    )
    build_draft_model(args, _FakeModel, None, None, 128)  # type: ignore[arg-type]
    return captured["full_attention_indices"]


@pytest.mark.parametrize(
    ("speculator_type", "requested_indices", "expected_indices"),
    [
        ("dflash", [], []),
        ("dspark", [], []),
        ("dflash", [1], [1]),
        ("eagle3", [], []),
        ("eagle3", [0, 2], [0, 2]),
    ],
)
def test_build_draft_model_routing(
    monkeypatch, speculator_type, requested_indices, expected_indices
):
    """All speculator types (except mtp) default every layer to sliding window
    (empty opt-out list) and forward an explicit non-empty list unchanged."""
    assert (
        _capture_full_attention_indices(monkeypatch, speculator_type, requested_indices)
        == expected_indices
    )


# ---------------------------------------------------------------------------
# intermediate_size resolution (dense + MoE verifiers)
# ---------------------------------------------------------------------------


def _create_layer_config_for(verifier: SimpleNamespace):
    with patch(
        "speculators.train.cli.AutoConfig.from_pretrained",
        return_value=verifier,
    ):
        return create_transformer_layer_config(
            "target",
            num_layers=2,
            draft_arch="llama",
            hidden_act=None,
            sliding_window=2048,
            full_attention_indices=[],
        )


def test_create_layer_config_uses_dense_intermediate_size():
    verifier = _make_verifier_namespace(intermediate_size=48)

    config = _create_layer_config_for(verifier)

    assert config.intermediate_size == 48


def test_create_layer_config_infers_moe_intermediate_size():
    # MoE verifier (no dense intermediate_size): the draft MLP width falls back to
    # 3 * hidden_size. Detailed resolver behavior is covered in
    # tests/unit/models/test_utils.py.
    verifier = _make_verifier_namespace(
        moe_intermediate_size=768,  # present but irrelevant to the fallback
        num_experts_per_tok=8,
        num_experts=128,
    )

    with pytest.warns(UserWarning, match="3 x hidden_size"):
        config = _create_layer_config_for(verifier)

    assert config.intermediate_size == 3 * 32


# ---------------------------------------------------------------------------
# Heterogeneous per-layer verifier configs (e.g. Gemma 4)
# ---------------------------------------------------------------------------


_HETERO_PER_LAYER = frozenset({"head_dim", "num_key_value_heads"})


class _FakeHeterogeneousConfig:
    """Stand-in for a transformers heterogeneous config (e.g. Gemma4TextConfig).

    Reading a per-layer attribute (head_dim / num_key_value_heads) off the global
    config raises Transformers' AmbiguousGlobalPerLayerAttributeError. Per-layer
    values live in ``per_layer_config``; other attributes are global.
    """

    def __init__(self, per_layer_config: list[SimpleNamespace], **globals_):
        """Store global attrs plus a list of per-layer configs."""
        base = {
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "head_dim": 8,
            "num_key_value_heads": 2,
            "hidden_act": "silu",
            "max_position_embeddings": 128,
            "initializer_range": 0.02,
            "rms_norm_eps": 1e-6,
            "is_heterogeneous": True,
            "per_layer_attributes": set(_HETERO_PER_LAYER),
            "per_layer_config": per_layer_config,
            "allow_global_per_layer_attribute_access": False,
        }
        base.update(globals_)
        object.__setattr__(self, "_d", base)

    def __setattr__(self, name, value):
        if name == "allow_global_per_layer_attribute_access":
            self._d[name] = value
        else:
            object.__setattr__(self, name, value)

    def __getattribute__(self, name):
        """Raise for per-layer attrs unless global fallback was enabled."""
        d = object.__getattribute__(self, "__dict__").get("_d", {})
        if name in _HETERO_PER_LAYER and not d.get(
            "allow_global_per_layer_attribute_access", False
        ):
            raise AmbiguousGlobalPerLayerAttributeError(
                f"'{name}' is a per-layer attribute and may vary across layers."
            )
        if name in d:
            return d[name]
        return object.__getattribute__(self, name)


def _hetero_verifier(layers: list[tuple[int, int]], **globals_):
    """Build a fake heterogeneous verifier from (head_dim, num_kv_heads) layers."""
    layer_globals = {
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "hidden_act": "silu",
        "max_position_embeddings": 128,
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-6,
    }
    layer_globals.update(
        {key: globals_[key] for key in layer_globals if key in globals_}
    )
    per_layer = [
        SimpleNamespace(head_dim=hd, num_key_value_heads=nkv, **layer_globals)
        for hd, nkv in layers
    ]
    return _FakeHeterogeneousConfig(per_layer, **globals_)


def test_hetero_verifier_uses_global_values_with_warning():
    """Use global values as the automatic fallback for ambiguous attributes."""
    # The modal layer differs from the global values; automatic initialization
    # intentionally uses the global config rather than inspecting layer layouts.
    verifier = _hetero_verifier(
        [(8, 2), (8, 2), (8, 2), (16, 1)],
        head_dim=16,
        num_key_value_heads=1,
    )

    with pytest.warns(UserWarning, match="global verifier values") as caught:
        config = _create_layer_config_for(verifier)

    assert len(caught) == 1
    assert config.head_dim == 16
    assert config.num_key_value_heads == 1
    assert config.num_attention_heads == 4  # global, unambiguous
    assert config.hidden_size == 32  # global (homogeneous), the real constraint


def test_hetero_verifier_does_not_read_global_per_layer_attr():
    """Sanity-check the fixture raises before global fallback is enabled."""
    verifier = _hetero_verifier([(8, 2)])
    with pytest.raises(AmbiguousGlobalPerLayerAttributeError):
        _ = verifier.head_dim
    with pytest.raises(AmbiguousGlobalPerLayerAttributeError):
        _ = verifier.num_key_value_heads


def test_hetero_verifier_rejects_inconsistent_geometry():
    """If global fallback geometry is inconsistent, fail loudly."""
    verifier = _hetero_verifier(
        [(8, 3), (8, 3)],
        num_key_value_heads=3,
    )
    with pytest.raises(ValueError, match="Inconsistent draft attention geometry"):
        _create_layer_config_for(verifier)


# ---------------------------------------------------------------------------


def _make_mla_verifier_namespace(**overrides) -> SimpleNamespace:
    """A minimal MLA-style verifier (DeepSeek-V3 / GLM-5 layout): the
    config carries kv_lora_rank, and num_key_value_heads is a nominal value equal
    to num_attention_heads."""
    base = {
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "intermediate_size": 48,
        "kv_lora_rank": 16,
    }
    base.update(overrides)
    return _make_verifier_namespace(**base)


def _create_layer_config_with_kv_heads(
    verifier: SimpleNamespace, draft_num_key_value_heads: int | None
):
    with patch(
        "speculators.train.cli.AutoConfig.from_pretrained", return_value=verifier
    ):
        return create_transformer_layer_config(
            "target",
            num_layers=2,
            draft_arch="llama",
            hidden_act=None,
            sliding_window=2048,
            full_attention_indices=[],
            draft_num_key_value_heads=draft_num_key_value_heads,
        )


@pytest.mark.parametrize(
    ("cli_args", "expected"),
    [
        ([], None),
        (["--draft-num-key-value-heads", "8"], 8),
    ],
)
def test_draft_num_key_value_heads_parsing(monkeypatch, cli_args, expected):
    """Defaults to None (inherit from the verifier) and parses explicit values."""
    assert _parse(monkeypatch, cli_args).draft_num_key_value_heads == expected


def test_mla_verifier_default_warns_and_keeps_verifier_kv_heads():
    """Without an override, an MLA verifier still yields the verifier's nominal
    num_key_value_heads (default behavior unchanged) but emits a warning."""
    verifier = _make_mla_verifier_namespace()

    with pytest.warns(UserWarning, match="Multi-head Latent Attention") as caught:
        config = _create_layer_config_with_kv_heads(verifier, None)

    assert len(caught) == 1
    assert "--draft-num-key-value-heads" in str(caught[0].message)
    assert config.num_attention_heads == 4
    assert config.num_key_value_heads == 4
    assert config.head_dim == 8


def test_mla_verifier_with_override_uses_gqa_without_warning():
    """An explicit --draft-num-key-value-heads builds a grouped-query draft and
    silences the MLA warning; num_attention_heads and head_dim are unchanged."""
    verifier = _make_mla_verifier_namespace()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = _create_layer_config_with_kv_heads(verifier, 2)

    assert config.num_key_value_heads == 2
    assert config.num_attention_heads == 4
    assert config.head_dim == 8


@pytest.mark.parametrize(
    ("heads", "expected_suggestion"),
    [(64, 8), (32, 4), (28, 2), (8, 1), (4, 1)],
)
def test_mla_warning_suggests_concrete_gqa_value(heads, expected_suggestion):
    """The MLA warning recommends a concrete divisor (~8x smaller KV cache)
    rather than only reporting the nominal geometry."""
    verifier = _make_mla_verifier_namespace(
        num_attention_heads=heads,
        num_key_value_heads=heads,
        hidden_size=heads * 8,
    )

    with pytest.warns(UserWarning, match="Multi-head Latent Attention") as caught:
        _create_layer_config_with_kv_heads(verifier, None)

    assert (
        f"--draft-num-key-value-heads {expected_suggestion}"
        in str(caught[0].message)
    )


def test_override_keeps_verifier_head_dim_when_divergent():
    """The KV-head override must not recompute head_dim / the QK geometry even
    when the verifier's head_dim differs from hidden_size // num_attention_heads."""
    verifier = _make_mla_verifier_namespace(
        num_attention_heads=4,
        num_key_value_heads=4,
        hidden_size=32,
        head_dim=16,  # divergent: 32 // 4 == 8 != 16
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = _create_layer_config_with_kv_heads(verifier, 2)

    assert config.num_key_value_heads == 2
    assert config.num_attention_heads == 4
    assert config.head_dim == 16


def test_non_mla_verifier_does_not_warn():
    """Verifiers without kv_lora_rank keep the existing silent behavior."""
    verifier = _make_verifier_namespace(intermediate_size=48)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = _create_layer_config_with_kv_heads(verifier, None)

    assert config.num_key_value_heads == 2


def test_override_applies_to_non_mla_verifier():
    verifier = _make_verifier_namespace(intermediate_size=48)

    config = _create_layer_config_with_kv_heads(verifier, 1)

    assert config.num_key_value_heads == 1
    assert config.num_attention_heads == 4


@pytest.mark.parametrize("bad_kv_heads", [0, -2, 3])
def test_invalid_draft_num_key_value_heads_raises(bad_kv_heads):
    """The override must be a positive divisor of num_attention_heads."""
    verifier = _make_mla_verifier_namespace()

    with pytest.raises(ValueError, match="--draft-num-key-value-heads"):
        _create_layer_config_with_kv_heads(verifier, bad_kv_heads)


@pytest.mark.parametrize("requested", [None, 8])
def test_build_draft_model_forwards_draft_num_key_value_heads(monkeypatch, requested):
    """build_draft_model passes --draft-num-key-value-heads through to
    create_transformer_layer_config on the synthesized-draft path."""
    captured = {}

    def _fake_create(*, draft_num_key_value_heads, **_kwargs):
        captured["draft_num_key_value_heads"] = draft_num_key_value_heads
        return SimpleNamespace(vocab_size=128)

    monkeypatch.setattr(
        "speculators.train.cli.create_transformer_layer_config", _fake_create
    )
    monkeypatch.setattr(
        "speculators.train.cli.resolve_mask_token_id", lambda *_a, **_k: 0
    )

    class _FakeModel:
        @classmethod
        def from_training_args(cls, **_kwargs):
            return "MODEL"

    args = SimpleNamespace(
        speculator_type="dspark",
        from_pretrained="",
        draft_config="",
        verifier_name_or_path="some-verifier",
        num_layers=3,
        draft_arch="qwen3",
        draft_hidden_act=None,
        draft_num_key_value_heads=requested,
        sliding_window=2048,
        full_attention_indices=[],
        mask_token_id=None,
        trust_remote_code=False,
        draft_mrope_full_head_hack=True,
        # production args come from TrainConfig.flatten(), which always
        # carries the dense_mla LoRA-rank overrides (None when unset).
        q_lora_rank=None,
        kv_lora_rank=None,
    )
    build_draft_model(args, _FakeModel, None, None, 128)  # type: ignore[arg-type]

    assert captured["draft_num_key_value_heads"] == requested

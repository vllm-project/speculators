"""Tests for rebinding the verifier when loading native draft checkpoints."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, Qwen3Config
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from speculators import SpeculatorModel, SpeculatorsConfig, VerifierConfig
from speculators.models.dflash import DFlashDraftModel, DFlashSpeculatorConfig
from speculators.models.dspark import DSparkDraftModel, DSparkSpeculatorConfig
from speculators.models.eagle3 import Eagle3DraftModel, Eagle3SpeculatorConfig
from speculators.models.utils import _verifier_model_type
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.train.cli import build_draft_model

if TYPE_CHECKING:
    from pathlib import Path

VOCAB = 64
HIDDEN = 32


@pytest.fixture(autouse=True)
def _clear_verifier_model_type_cache():
    _verifier_model_type.cache_clear()
    yield
    _verifier_model_type.cache_clear()


def _write_verifier(
    path: Path,
    *,
    fill: float,
    vocab_size: int = VOCAB,
    hidden_size: int = HIDDEN,
    num_hidden_layers: int = 4,
    model_type: str = "qwen3",
    architectures: list[str] | None = None,
) -> dict[str, torch.Tensor]:
    path.mkdir(parents=True, exist_ok=True)
    if model_type == "qwen3":
        cfg: dict[str, Any] = Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 2,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=hidden_size // 4,
        ).to_dict()
        cfg["architectures"] = architectures or ["Qwen3ForCausalLM"]
    else:
        cfg = {
            "model_type": model_type,
            "architectures": architectures or ["CustomCausalLM"],
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_hidden_layers": num_hidden_layers,
        }
    (path / "config.json").write_text(json.dumps(cfg))
    weights = {
        "model.embed_tokens.weight": torch.full((vocab_size, hidden_size), fill),
        "lm_head.weight": torch.full((vocab_size, hidden_size), fill + 1.0),
        "model.norm.weight": torch.full((hidden_size,), fill + 2.0),
    }
    save_file(weights, path / "model.safetensors")
    return weights


def _save_dflash_family_checkpoint(
    model_cls: type[DFlashDraftModel],
    save_dir: Path,
    verifier_name_or_path: str | None,
    *,
    fc_fill: float = 7.5,
) -> None:
    algorithm = "dspark" if model_cls is DSparkDraftModel else "dflash"
    config_cls = (
        DSparkSpeculatorConfig
        if model_cls is DSparkDraftModel
        else DFlashSpeculatorConfig
    )
    tl_config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=HIDDEN * 2,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=HIDDEN // 4,
        _attn_implementation="eager",  # type: ignore[call-arg]
    )
    config = config_cls(
        transformer_layer_config=tl_config,
        draft_vocab_size=VOCAB,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        speculators_config=SpeculatorsConfig(
            algorithm=algorithm,
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(
                name_or_path=verifier_name_or_path,
                architectures=["Qwen3ForCausalLM"],
            ),
        ),
    )
    model = model_cls(config)
    with torch.no_grad():
        model.backbone.fc.weight.fill_(fc_fill)
        if isinstance(model, DSparkDraftModel) and model.markov_head is not None:
            model.markov_head.markov_w1.weight.fill_(fc_fill + 1.0)
    model.save_pretrained(save_dir)


def _save_eagle3_checkpoint(
    save_dir: Path,
    verifier_name_or_path: str | None,
    *,
    fc_fill: float = 6.5,
    lm_head_fill: float = 5.5,
) -> None:
    config = Eagle3SpeculatorConfig(
        transformer_layer_config=LlamaConfig(
            vocab_size=VOCAB,
            hidden_size=HIDDEN,
            intermediate_size=HIDDEN * 2,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=HIDDEN // 4,
            _attn_implementation="eager",  # type: ignore[call-arg]
        ),
        draft_vocab_size=VOCAB,
        norm_before_residual=False,
        eagle_aux_hidden_state_layer_ids=[0, 1, 2],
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
    model = Eagle3DraftModel(config)
    with torch.no_grad():
        model.fc.weight.fill_(fc_fill)
        model.embed_tokens.weight.fill_(1.0)
        model.lm_head.weight.fill_(lm_head_fill)
    model.save_pretrained(save_dir)


@pytest.mark.parametrize(
    "model_cls",
    [DSparkDraftModel, DFlashDraftModel],
    ids=["dspark", "dflash"],
)
def test_rebind_verifier_loads_new_weights_and_preserves_draft(
    model_cls: type[DFlashDraftModel],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    verifier_a = tmp_path / "verifier_a"
    verifier_b = tmp_path / "verifier_b"
    _write_verifier(verifier_a, fill=0.25, architectures=["Qwen3ForCausalLM"])
    weights_b = _write_verifier(
        verifier_b, fill=0.75, architectures=["Qwen3QuantForCausalLM"]
    )
    draft_dir = tmp_path / "draft"
    _save_dflash_family_checkpoint(model_cls, draft_dir, str(verifier_a), fc_fill=7.5)

    with caplog.at_level("WARNING", logger="speculators.model"):
        loaded = cast(
            "DFlashDraftModel",
            SpeculatorModel.from_pretrained(draft_dir, verifier=verifier_b),
        )

    assert isinstance(loaded, model_cls)
    assert loaded.config.speculators_config.verifier.name_or_path == str(verifier_b)
    assert loaded.config.speculators_config.verifier.architectures == [
        "Qwen3QuantForCausalLM"
    ]
    assert torch.equal(
        loaded.embed_tokens.weight, weights_b["model.embed_tokens.weight"]
    )
    assert torch.equal(loaded.lm_head.weight, weights_b["lm_head.weight"])
    assert torch.equal(loaded.verifier_lm_head.weight, weights_b["lm_head.weight"])
    assert torch.equal(loaded.verifier_norm.weight, weights_b["model.norm.weight"])
    assert torch.allclose(
        loaded.backbone.fc.weight,
        torch.full_like(loaded.backbone.fc.weight, 7.5),
    )
    if isinstance(loaded, DSparkDraftModel) and loaded.markov_head is not None:
        assert torch.allclose(
            loaded.markov_head.markov_w1.weight,
            torch.full_like(loaded.markov_head.markov_w1.weight, 8.5),
        )
    assert str(verifier_a) in caplog.text
    assert str(verifier_b) in caplog.text


def test_rebind_verifier_eagle3_ignores_unreachable_saved_verifier(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    verifier_b = tmp_path / "verifier_b"
    weights_b = _write_verifier(
        verifier_b, fill=0.5, architectures=["Qwen3ForCausalLM"]
    )
    draft_dir = tmp_path / "eagle3_draft"
    _save_eagle3_checkpoint(
        draft_dir, "missing-org/unavailable-verifier", fc_fill=6.5, lm_head_fill=5.5
    )

    with caplog.at_level("WARNING", logger="speculators.model"):
        loaded = cast(
            "Eagle3DraftModel",
            Eagle3DraftModel.from_pretrained(draft_dir, verifier=str(verifier_b)),
        )

    assert loaded.config.speculators_config.verifier.name_or_path == str(verifier_b)
    assert loaded.config.speculators_config.verifier.architectures == [
        "Qwen3ForCausalLM"
    ]
    assert torch.equal(loaded.verifier_lm_head.weight, weights_b["lm_head.weight"])
    assert torch.equal(loaded.verifier_norm.weight, weights_b["model.norm.weight"])
    assert torch.allclose(loaded.fc.weight, torch.full_like(loaded.fc.weight, 6.5))
    assert torch.allclose(
        loaded.lm_head.weight, torch.full_like(loaded.lm_head.weight, 5.5)
    )
    assert "missing-org/unavailable-verifier" in caplog.text
    assert str(verifier_b) in caplog.text


@pytest.mark.parametrize("verifier_arg", [None, ""])
def test_omitting_verifier_preserves_saved_verifier(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    verifier_arg: str | None,
):
    verifier_a = tmp_path / "verifier_a"
    weights_a = _write_verifier(verifier_a, fill=0.25)
    draft_dir = tmp_path / "draft"
    _save_dflash_family_checkpoint(DSparkDraftModel, draft_dir, str(verifier_a))

    with caplog.at_level("WARNING", logger="speculators.model"):
        loaded = cast(
            "DSparkDraftModel",
            SpeculatorModel.from_pretrained(draft_dir, verifier=verifier_arg),
        )

    assert loaded.config.speculators_config.verifier.name_or_path == str(verifier_a)
    assert torch.equal(loaded.verifier_lm_head.weight, weights_a["lm_head.weight"])
    assert caplog.text == ""


def test_same_verifier_does_not_warn(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    verifier_a = tmp_path / "verifier_a"
    _write_verifier(verifier_a, fill=0.25)
    draft_dir = tmp_path / "draft"
    _save_dflash_family_checkpoint(DSparkDraftModel, draft_dir, str(verifier_a))

    with caplog.at_level("WARNING", logger="speculators.model"):
        loaded = SpeculatorModel.from_pretrained(draft_dir, verifier=str(verifier_a))

    assert loaded.config.speculators_config.verifier.name_or_path == str(verifier_a)
    assert caplog.text == ""


@pytest.mark.parametrize(
    ("vocab_size", "hidden_size", "match"),
    [
        (VOCAB, HIDDEN * 2, "does not match draft hidden size"),
        (VOCAB * 2, HIDDEN, "does not match expected verifier vocab size"),
    ],
    ids=["hidden_size_mismatch", "vocab_size_mismatch"],
)
def test_rebind_incompatible_verifier_raises_value_error(
    tmp_path: Path, vocab_size: int, hidden_size: int, match: str
):
    verifier_a = tmp_path / "verifier_a"
    verifier_bad = tmp_path / "verifier_bad"
    _write_verifier(verifier_a, fill=0.25)
    _write_verifier(
        verifier_bad, fill=0.75, vocab_size=vocab_size, hidden_size=hidden_size
    )
    draft_dir = tmp_path / "draft"
    _save_dflash_family_checkpoint(DSparkDraftModel, draft_dir, str(verifier_a))

    with pytest.raises(ValueError, match=match):
        SpeculatorModel.from_pretrained(draft_dir, verifier=str(verifier_bad))


def test_rebind_updates_verifier_norm_convention_before_init(tmp_path: Path):
    verifier_plain = tmp_path / "verifier_plain"
    verifier_gemma = tmp_path / "verifier_gemma"
    _write_verifier(verifier_plain, fill=0.25, model_type="qwen3")
    weights_gemma = _write_verifier(verifier_gemma, fill=0.75, model_type="qwen3_5")
    draft_dir = tmp_path / "draft"
    _save_dflash_family_checkpoint(DFlashDraftModel, draft_dir, str(verifier_plain))

    loaded_plain = cast("DFlashDraftModel", SpeculatorModel.from_pretrained(draft_dir))
    assert isinstance(loaded_plain.verifier_norm, Qwen3RMSNorm)

    loaded_gemma = cast(
        "DFlashDraftModel",
        SpeculatorModel.from_pretrained(draft_dir, verifier=str(verifier_gemma)),
    )
    assert isinstance(loaded_gemma.verifier_norm, Gemma3RMSNorm)
    assert torch.equal(
        loaded_gemma.verifier_norm.weight, weights_gemma["model.norm.weight"]
    )


def test_rebind_preserves_caller_config_and_attn_impl(tmp_path: Path):
    verifier_a = tmp_path / "verifier_a"
    verifier_b = tmp_path / "verifier_b"
    _write_verifier(verifier_a, fill=0.25)
    _write_verifier(verifier_b, fill=0.75)
    draft_dir = tmp_path / "draft"
    _save_dflash_family_checkpoint(DSparkDraftModel, draft_dir, str(verifier_a))

    caller_config = DSparkSpeculatorConfig.from_pretrained(draft_dir)
    caller_config.transformer_layer_config._attn_implementation = "sdpa"

    loaded = DSparkDraftModel.from_pretrained(
        draft_dir, config=caller_config, verifier=str(verifier_b)
    )

    assert caller_config.speculators_config.verifier.name_or_path == str(verifier_a)
    assert loaded.config.speculators_config.verifier.name_or_path == str(verifier_b)
    assert loaded.config.transformer_layer_config._attn_implementation == "sdpa"


def test_rebind_persists_across_save_and_reload(tmp_path: Path):
    verifier_a = tmp_path / "verifier_a"
    verifier_b = tmp_path / "verifier_b"
    _write_verifier(verifier_a, fill=0.25, architectures=["Qwen3ForCausalLM"])
    weights_b = _write_verifier(
        verifier_b, fill=0.75, architectures=["Qwen3QuantForCausalLM"]
    )
    draft_dir = tmp_path / "draft_v1"
    resaved_dir = tmp_path / "draft_v2"
    _save_dflash_family_checkpoint(DSparkDraftModel, draft_dir, str(verifier_a))

    rebound = SpeculatorModel.from_pretrained(draft_dir, verifier=str(verifier_b))
    rebound.save_pretrained(resaved_dir)

    reloaded = cast("DSparkDraftModel", SpeculatorModel.from_pretrained(resaved_dir))
    assert reloaded.config.speculators_config.verifier.name_or_path == str(verifier_b)
    assert reloaded.config.speculators_config.verifier.architectures == [
        "Qwen3QuantForCausalLM"
    ]
    assert torch.equal(reloaded.verifier_lm_head.weight, weights_b["lm_head.weight"])
    assert torch.equal(reloaded.verifier_norm.weight, weights_b["model.norm.weight"])


@pytest.mark.parametrize(
    "config_only", [False, True], ids=["checkpoint", "config_only"]
)
def test_build_draft_model_rebinds_cli_verifier(
    tmp_path: Path, config_only: bool, caplog: pytest.LogCaptureFixture
):
    verifier_a = tmp_path / "verifier_a"
    verifier_b = tmp_path / "verifier_b"
    _write_verifier(verifier_a, fill=0.25)
    weights_b = _write_verifier(verifier_b, fill=0.75)
    draft_dir = tmp_path / "draft"
    _save_dflash_family_checkpoint(
        DSparkDraftModel, draft_dir, str(verifier_a), fc_fill=9.0
    )
    if config_only:
        for weight_file in draft_dir.glob("*.safetensors"):
            weight_file.unlink()

    args = SimpleNamespace(
        from_pretrained=str(draft_dir),
        verifier_name_or_path=str(verifier_b),
        draft_attn_impl="eager",
        speculator_type="dspark",
    )

    with caplog.at_level("WARNING", logger="speculators.model"):
        built = cast(
            "DSparkDraftModel",
            build_draft_model(args, DSparkDraftModel, None, None, VOCAB),  # type: ignore[arg-type]
        )

    assert built.config.speculators_config.verifier.name_or_path == str(verifier_b)
    assert built.config.transformer_layer_config._attn_implementation == "eager"
    assert torch.equal(built.verifier_lm_head.weight, weights_b["lm_head.weight"])
    assert torch.equal(built.verifier_norm.weight, weights_b["model.norm.weight"])
    assert str(verifier_a) in caplog.text
    assert str(verifier_b) in caplog.text
    if not config_only:
        assert torch.allclose(
            built.backbone.fc.weight,
            torch.full_like(built.backbone.fc.weight, 9.0),
        )

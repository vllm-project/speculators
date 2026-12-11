"""Verifier final-norm class resolution.

Some verifier families store the final RMSNorm weight in the Gemma
convention — the applied gain is ``1 + w`` — while a plain ``Qwen3RMSNorm``
applies gain ``w``. This family includes Gemma itself, the Qwen3.5/Qwen3.8
models, Qwen3-Next, Step3.5 and MiniMax-M3, whose final norms vLLM builds from
``GemmaRMSNorm``.
The frozen ``verifier_norm`` must therefore be constructed from the class
matching the verifier's convention, or the reconstructed verifier targets
are silently mis-scaled.
"""

from __future__ import annotations

import json
import warnings
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import LlamaConfig
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3RMSNorm

from speculators import SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.models.dflash.core import DFlashDraftModel, DFlashSpeculatorConfig
from speculators.models.dflash2.config import DFlash2SpeculatorConfig
from speculators.models.dflash2.core import DFlash2DraftModel
from speculators.models.eagle3 import Eagle3DraftModel, Eagle3SpeculatorConfig
from speculators.models.mtp.config import MTPSpeculatorConfig
from speculators.models.mtp.core import MTPDraftModel
from speculators.models.utils import (
    _verifier_model_type,
    has_no_final_norm,
    resolve_verifier_norm_class,
    uses_gemma_style_final_norm,
)
from speculators.proposals import GreedyTokenProposalConfig

from .test_checkpoint_key_ownership import (
    _fake_verifier,
    _make_fake_loader,
    _make_model,
)


@pytest.fixture(autouse=True)
def _isolate_verifier_model_type_cache():
    """Keep _verifier_model_type's @cache from leaking results across tests."""
    _verifier_model_type.cache_clear()
    yield
    _verifier_model_type.cache_clear()


def _point_at_fake_verifier(
    model, tmp_path, model_type: str, text_model_type: str = ""
):
    """Point the model's verifier at a fake checkpoint dir with this model_type."""
    verifier_dir = tmp_path / model_type / text_model_type
    verifier_dir.mkdir(parents=True)
    raw: dict = {"model_type": model_type}
    if text_model_type:  # multimodal wrapper carrying the family in text_config
        raw["text_config"] = {"model_type": text_model_type}
    (verifier_dir / "config.json").write_text(json.dumps(raw))
    model.config.speculators_config.verifier.name_or_path = str(verifier_dir)


@pytest.mark.parametrize(
    ("model_type", "text_model_type", "expected"),
    [
        ("qwen3_5", "", True),
        ("qwen3_5", "qwen3_5_text", True),
        ("qwen3_5_moe", "", True),
        ("qwen3_5_moe", "qwen3_5_moe_text", True),
        ("qwen3_next", "", True),
        ("step3p7", "step3p5", True),
        ("gemma3_text", "", True),
        ("gemma2", "", True),
        ("minimax_m3_vl", "", True),
        ("minimax_m3_vl", "minimax_m3_vl_text", True),
        ("gemma3n", "", False),  # dropped the (1 + w) convention
        ("gemma4", "gemma4_text", False),  # dropped the (1 + w) convention
        ("qwen3", "", False),
        ("llama", "", False),
    ],
    ids=[
        "qwen3_5",
        "qwen3_5_text_nested",
        "qwen3_5_moe",
        "qwen3_5_moe_text_nested",
        "qwen3_next",
        "step3p5_text_nested",
        "gemma3_text",
        "gemma2",
        "minimax_m3_vl",
        "minimax_m3_vl_text_nested",
        "gemma3n_negative",
        "gemma4_negative",
        "qwen3_negative",
        "llama_negative",
    ],
)
def test_detection_by_verifier_model_type(
    tmp_path, model_type: str, text_model_type: str, expected: bool
):
    model = _make_model(DFlashDraftModel, draft_vocab_size=64)
    _point_at_fake_verifier(model, tmp_path, model_type, text_model_type)
    assert uses_gemma_style_final_norm(model.config) is expected
    assert (resolve_verifier_norm_class(model.config) is Gemma3RMSNorm) is expected


def test_minimax_outer_model_type(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """The outer ``minimax_m3_vl`` type is matched when no text_config is split off."""
    monkeypatch.setattr(
        "speculators.models.utils.get_verifier_config",
        lambda *args, **kwargs: SimpleNamespace(model_type="minimax_m3_vl"),
    )
    model = _make_model(DFlashDraftModel, draft_vocab_size=64)
    model.config.speculators_config.verifier.name_or_path = str(
        tmp_path / "minimax_outer"
    )
    assert uses_gemma_style_final_norm(model.config)
    assert resolve_verifier_norm_class(model.config) is Gemma3RMSNorm


def test_unresolvable_verifier_defaults_to_plain(monkeypatch: pytest.MonkeyPatch):
    """A verifier whose config.json cannot be read keeps the plain convention."""

    calls: list[str] = []

    def _raise(name_or_path, /, *args, **kwargs):
        calls.append(name_or_path)
        raise OSError("cannot resolve")

    monkeypatch.setattr(
        "speculators.models.utils.PretrainedConfig.get_config_dict",
        _raise,
    )
    model = _make_model(DFlashDraftModel, draft_vocab_size=64)
    assert uses_gemma_style_final_norm(model.config) is False
    assert isinstance(model.verifier_norm, Qwen3RMSNorm)
    assert calls, "the patched config.json read was never reached"


def test_missing_model_type_is_unresolved(tmp_path, caplog: pytest.LogCaptureFixture):
    """A config.json without model_type is unresolved and warns, not a silent ''."""
    verifier_dir = tmp_path / "missing_type"
    verifier_dir.mkdir()
    (verifier_dir / "config.json").write_text(json.dumps({"hidden_size": 16}))

    with caplog.at_level("WARNING", logger="speculators.models.utils"):
        assert _verifier_model_type(str(verifier_dir)) is None
    assert "declares no model_type" in caplog.text


def test_plain_construction_unchanged():
    """A plain-convention verifier (the default dummy) keeps Qwen3RMSNorm."""
    model = _make_model(DFlashDraftModel, draft_vocab_size=64)
    assert isinstance(model.verifier_norm, Qwen3RMSNorm)


@pytest.mark.parametrize(
    "model_type",
    ["qwen3_5", "qwen3_5_moe", "qwen3_next", "gemma3_text"],
    ids=["qwen3_5", "qwen3_5_moe", "qwen3_next", "gemma3"],
)
def test_gemma_style_construction_swaps_class(
    tmp_path, monkeypatch: pytest.MonkeyPatch, model_type: str
):
    """Gemma-convention verifiers construct verifier_norm as Gemma3RMSNorm
    and load the raw checkpoint weight unchanged (the +1 lives in forward)."""
    model = _make_model(DFlashDraftModel, draft_vocab_size=64)
    _point_at_fake_verifier(model, tmp_path, model_type)
    rebuilt = DFlashDraftModel(cast("DFlashSpeculatorConfig", model.config))
    assert isinstance(rebuilt.verifier_norm, Gemma3RMSNorm)

    # The weight must load verbatim: the convention is applied in forward,
    # not baked into the parameter.
    fake = _fake_verifier()
    fake["model.norm.weight"] = torch.randn(16)
    rebuilt.save_pretrained(tmp_path / "draft")
    monkeypatch.setattr(
        "speculators.utils.loading.load_model_layers",
        _make_fake_loader(fake),
    )
    loaded = cast(
        "DFlashDraftModel",
        DFlashDraftModel.from_pretrained(tmp_path / "draft", local_files_only=True),
    )
    assert isinstance(loaded.verifier_norm, Gemma3RMSNorm)
    assert torch.equal(loaded.verifier_norm.weight, fake["model.norm.weight"])


def test_gemma3_rmsnorm_matches_folded_qwen3_rmsnorm():
    """Reference equivalence: Gemma3RMSNorm(w) == Qwen3RMSNorm(w + 1).

    The two fix mechanisms for the convention mismatch (class swap vs
    folding +1 into the loaded weight) must produce the same function.
    """
    torch.manual_seed(0)
    w = torch.randn(16)
    x = torch.randn(8, 16)
    gemma = Gemma3RMSNorm(16, eps=1e-6)
    gemma.weight.data = w.clone()
    qwen_folded = Qwen3RMSNorm(16, eps=1e-6)
    qwen_folded.weight.data = w + 1.0
    torch.testing.assert_close(gemma(x), qwen_folded(x), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("model_type", "expected_cls"),
    [
        ("qwen3_5", Gemma3RMSNorm),
        ("gemma3_text", Gemma3RMSNorm),
        ("llama", Qwen3RMSNorm),
    ],
    ids=["qwen3_5", "gemma3", "llama"],
)
def test_eagle3_resolves_verifier_norm_class(
    tmp_path,
    model_type: str,
    expected_cls: type,
):
    """Eagle3 picks the same verifier norm class as DFlash for the same verifier."""
    verifier_dir = tmp_path / model_type
    verifier_dir.mkdir()
    (verifier_dir / "config.json").write_text(json.dumps({"model_type": model_type}))
    config = Eagle3SpeculatorConfig(
        transformer_layer_config=LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        ),
        draft_vocab_size=64,
        speculators_config=SpeculatorsConfig(
            algorithm="eagle3",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=str(verifier_dir), architectures=[]),
        ),
    )
    model = Eagle3DraftModel(config)
    assert type(model.verifier_norm) is expected_cls


@pytest.mark.parametrize(
    ("module", "norm_class"),
    [
        ("transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5RMSNorm"),
        ("transformers.models.qwen3_next.modeling_qwen3_next", "Qwen3NextRMSNorm"),
        ("transformers.models.step3p7.modeling_step3p7", "Step3p7RMSNorm"),
    ],
    ids=["qwen3_5", "qwen3_next", "step3p5"],
)
def test_gemma3_rmsnorm_matches_verifier_final_norm(module: str, norm_class: str):
    """Gemma3RMSNorm reproduces the listed verifiers' own final-norm class."""
    verifier_norm_cls = getattr(pytest.importorskip(module), norm_class)
    torch.manual_seed(0)
    w = torch.randn(16)
    x = torch.randn(8, 16)
    gemma = Gemma3RMSNorm(16, eps=1e-6)
    gemma.weight.data = w.clone()
    verifier_norm = verifier_norm_cls(16, eps=1e-6)
    verifier_norm.weight.data = w.clone()
    torch.testing.assert_close(gemma(x), verifier_norm(x), rtol=1e-5, atol=1e-5)


def test_custom_code_verifier_resolves_without_trust_remote_code(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """A verifier declaring an auto_map still resolves its final-norm convention."""
    verifier_dir = tmp_path / "custom_code_verifier"
    verifier_dir.mkdir()
    (verifier_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma3",
                "auto_map": {"AutoConfig": "configuration_custom.CustomConfig"},
            }
        )
    )

    def _refuse(*args, **kwargs):
        raise ValueError(
            "contains custom code which must be executed to correctly load the model"
        )

    # Reaching for AutoConfig would make this verifier unresolvable again.
    monkeypatch.setattr("speculators.models.utils.AutoConfig.from_pretrained", _refuse)

    assert _verifier_model_type(str(verifier_dir)) == "gemma3"


@pytest.mark.parametrize(
    ("model_type", "text_model_type", "expected"),
    [
        ("qwen4", "", True),
        ("qwen4", "qwen4_text", True),
        ("qwen4_exp", "", True),
        ("qwen4_exp", "qwen4_exp_text", True),
        ("qwen4_moe", "", True),
        ("qwen4_moe", "qwen4_moe_text", True),
        ("qwen3_5_moe", "qwen3_5_moe_text", False),
        ("qwen3", "", False),
        ("llama", "", False),
    ],
    ids=[
        "qwen4",
        "qwen4_text_nested",
        "qwen4_exp",
        "qwen4_exp_text_nested",
        "qwen4_moe",
        "qwen4_moe_text_nested",
        "qwen3_5_moe_negative",
        "qwen3_negative",
        "llama_negative",
    ],
)
def test_no_final_norm_detection_by_verifier_model_type(
    tmp_path, model_type: str, text_model_type: str, expected: bool
):
    """Qwen4 verifiers have no final norm and resolve verifier_norm to nn.Identity."""
    model = _make_model(DFlashDraftModel, draft_vocab_size=64)
    _point_at_fake_verifier(model, tmp_path, model_type, text_model_type)
    assert has_no_final_norm(model.config) is expected
    assert (resolve_verifier_norm_class(model.config) is nn.Identity) is expected
    if expected:
        assert uses_gemma_style_final_norm(model.config) is False


def test_no_final_norm_construction_across_draft_models(tmp_path):
    """DFlash, DFlash2, Eagle3, and MTP all initialize nn.Identity cleanly."""
    verifier_dir = tmp_path / "qwen4_moe"
    verifier_dir.mkdir()
    (verifier_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "text_config": {"model_type": "qwen4_moe_text"},
            }
        )
    )
    tl_cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    tl_cfg._attn_implementation = "eager"

    def _spec_cfg(algorithm: str) -> SpeculatorsConfig:
        return SpeculatorsConfig(
            algorithm=algorithm,
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=str(verifier_dir), architectures=[]),
        )

    dflash = DFlashDraftModel(
        DFlashSpeculatorConfig(
            transformer_layer_config=tl_cfg,
            draft_vocab_size=64,
            block_size=4,
            aux_hidden_state_layer_ids=[0, 1],
            mask_token_id=0,
            speculators_config=_spec_cfg("dflash"),
        )
    )
    dflash2 = DFlash2DraftModel(
        DFlash2SpeculatorConfig(
            transformer_layer_config=tl_cfg,
            draft_vocab_size=64,
            block_size=4,
            aux_hidden_state_layer_ids=[0, 1],
            mask_token_id=0,
            speculators_config=_spec_cfg("dflash2"),
        )
    )
    eagle3 = Eagle3DraftModel(
        Eagle3SpeculatorConfig(
            transformer_layer_config=LlamaConfig(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
            ),
            draft_vocab_size=64,
            speculators_config=_spec_cfg("eagle3"),
        )
    )
    mtp = MTPDraftModel(
        MTPSpeculatorConfig(
            transformer_layer_config=tl_cfg,
            speculators_config=_spec_cfg("mtp"),
        )
    )

    for model in (dflash, dflash2, eagle3, mtp):
        assert type(model.verifier_norm) is nn.Identity


@pytest.mark.parametrize("include_vision_norm", [True, False], ids=["mm", "text_only"])
def test_qwen4_no_final_norm_load_forward_and_roundtrip(
    tmp_path, include_vision_norm: bool
):
    """Synthetic Qwen4 verifier loads cleanly, skips final norm, and round-trips."""
    torch.manual_seed(0)
    vocab_size, hidden_size = 64, 16
    verifier_dir = tmp_path / "qwen4_verifier"
    verifier_dir.mkdir()
    (verifier_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": hidden_size,
                    "vocab_size": vocab_size,
                },
            }
        )
    )

    embed_w = torch.randn(vocab_size, hidden_size)
    lm_head_w = torch.randn(vocab_size, hidden_size)
    checkpoint_tensors = {
        "model.language_model.embed_tokens.weight": embed_w,
        "lm_head.weight": lm_head_w,
        "model.language_model.layers.0.linear_attn.norm.weight": torch.randn(8),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": torch.randn(
            4 * hidden_size
        ),
        "mtp.layers.0.self_attn.q_norm.weight": torch.randn(32),
    }
    if include_vision_norm:
        checkpoint_tensors["model.visual.merger.norm.weight"] = torch.randn(36)
    save_file(checkpoint_tensors, str(verifier_dir / "model.safetensors"))

    tl_cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    tl_cfg._attn_implementation = "eager"
    cfg = DFlash2SpeculatorConfig(
        transformer_layer_config=tl_cfg,
        draft_vocab_size=vocab_size,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        sample_from_anchor=True,
        selector_rank=8,
        selector_top_k=4,
        speculators_config=SpeculatorsConfig(
            algorithm="dflash2",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=str(verifier_dir), architectures=[]),
        ),
    )

    model = DFlash2DraftModel(cfg)
    assert type(model.verifier_norm) is nn.Identity

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.load_verifier_weights()
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert torch.equal(model.embed_tokens.weight, embed_w)
    assert torch.equal(model.lm_head.weight, lm_head_w)
    assert torch.equal(model.verifier_lm_head.weight, lm_head_w)

    # Target construction must pass verifier_last_hidden_states straight to
    # verifier_lm_head without RMSNorm rescaling.
    seq_len = 8
    verifier_last = torch.randn(1, seq_len, hidden_size) * 3.0
    block_positions = torch.arange(4, dtype=torch.long)
    targets = model._build_targets(verifier_last, block_positions)
    expected_targets = torch.nn.functional.linear(
        verifier_last[:, block_positions], lm_head_w
    )
    torch.testing.assert_close(targets, expected_targets)

    # End-to-end forward pass succeeds on CPU.
    _, loss, _ = model(
        hidden_states=torch.randn(1, seq_len, 2 * hidden_size),
        input_ids=torch.randint(0, vocab_size, (1, seq_len)),
        loss_mask=torch.ones(1, seq_len, dtype=torch.long),
        verifier_last_hidden_states=verifier_last,
        document_ids=torch.zeros(1, seq_len, dtype=torch.long),
        loss_config=resolve_loss_config("kl_div", "eager"),
    )
    assert torch.isfinite(loss)

    # save_pretrained -> from_pretrained round-trip preserves nn.Identity,
    # persists aux_hidden_state='block_input' for vLLM eval parity, and
    # reloads verifier weights without warning.
    draft_dir = tmp_path / "draft"
    model.save_pretrained(draft_dir)
    saved_cfg = json.loads((draft_dir / "config.json").read_text())
    assert saved_cfg["aux_hidden_state"] == "block_input"
    assert saved_cfg["transformer_layer_config"]["aux_hidden_state"] == "block_input"
    with warnings.catch_warnings(record=True) as reload_warnings:
        warnings.simplefilter("always")
        reloaded = cast(
            "DFlash2DraftModel",
            DFlash2DraftModel.from_pretrained(draft_dir, local_files_only=True),
        )
    assert not [w for w in reload_warnings if issubclass(w.category, UserWarning)]
    assert type(reloaded.verifier_norm) is nn.Identity
    assert reloaded.config.aux_hidden_state == "block_input"
    assert not hasattr(reloaded.config.transformer_layer_config, "aux_hidden_state")
    assert torch.equal(reloaded.embed_tokens.weight, embed_w)
    assert torch.equal(reloaded.verifier_lm_head.weight, lm_head_w)


class _Qwen4GatedResidualMixer(nn.Module):
    """Mirror HF Qwen4MoeTextGatedResidual(use_combine=False) for target tests."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int = 4,
        hc_lowrank: int = 8,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.eps = eps
        hc_hidden_size = hc_count * hidden_size
        self.hc_norm_weight = nn.Parameter(torch.randn(hc_hidden_size))
        self.input_mix_weight_down = nn.Linear(hc_hidden_size, hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(hc_lowrank, hc_hidden_size, bias=False)

    def forward(self, hyper_input: torch.Tensor) -> torch.Tensor:
        streams = hyper_input.unflatten(-1, (self.hc_count, self.hidden_size)).float()
        inv_rms = torch.rsqrt(streams.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        norm_weight = self.hc_norm_weight.unflatten(
            -1, (self.hc_count, self.hidden_size)
        ).float()
        normed_streams = (streams * inv_rms) * (1.0 + norm_weight)
        normed = normed_streams.flatten(-2).to(hyper_input.dtype)
        lowrank = torch.nn.functional.silu(
            self.input_mix_weight_down(normed) / self.hc_count
        )
        gate = torch.sigmoid(self.input_mix_weight_up(lowrank)).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        return (gate * normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(
            dim=-2
        )


def test_qwen4_targets_match_hyper_connection_mixer_not_hc_mean(tmp_path):
    """With a non-trivial hyper_connection_mixer, Identity matches block_input
    (post-mixer sample_hidden_states) and diverges from hc_mean (pre-mixer mean)."""
    torch.manual_seed(7)
    vocab_size, hidden_size, hc_count, seq_len = 64, 16, 4, 8
    verifier_dir = tmp_path / "qwen4_mixer_verifier"
    verifier_dir.mkdir()
    (verifier_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": hidden_size,
                    "vocab_size": vocab_size,
                    "hc_count": hc_count,
                },
            }
        )
    )
    embed_w = torch.randn(vocab_size, hidden_size)
    lm_head_w = torch.randn(vocab_size, hidden_size)
    mixer = _Qwen4GatedResidualMixer(hidden_size=hidden_size, hc_count=hc_count)
    mixer_prefix = "model.language_model.hyper_connection_mixer"
    save_file(
        {
            "model.language_model.embed_tokens.weight": embed_w,
            "lm_head.weight": lm_head_w,
            f"{mixer_prefix}.hc_norm.weight": mixer.hc_norm_weight.detach(),
            f"{mixer_prefix}.input_mix_weight_down.weight": (
                mixer.input_mix_weight_down.weight.detach()
            ),
            f"{mixer_prefix}.input_mix_weight_up.weight": (
                mixer.input_mix_weight_up.weight.detach()
            ),
        },
        str(verifier_dir / "model.safetensors"),
    )

    tl_cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    tl_cfg._attn_implementation = "eager"
    cfg = DFlash2SpeculatorConfig(
        transformer_layer_config=tl_cfg,
        draft_vocab_size=vocab_size,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        sample_from_anchor=True,
        selector_rank=8,
        selector_top_k=4,
        speculators_config=SpeculatorsConfig(
            algorithm="dflash2",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=str(verifier_dir), architectures=[]),
        ),
    )
    model = DFlash2DraftModel(cfg)
    model.load_verifier_weights()
    assert type(model.verifier_norm) is nn.Identity

    # Construct an asymmetric 4-stream pre-mixer state [1, seq_len, hc_count * H].
    multi_stream = torch.randn(1, seq_len, hc_count * hidden_size)
    multi_stream[..., :hidden_size] *= 4.0
    multi_stream[..., hidden_size : 2 * hidden_size] -= 2.5

    with torch.no_grad():
        # Ground-truth Qwen4 verifier: hyper_connection_mixer -> lm_head.
        post_mixer = mixer(multi_stream)
        verifier_logits = torch.nn.functional.linear(post_mixer, lm_head_w)
        # Pre-mixer hc_mean tap (vLLM's default without aux_hidden_state="block_input").
        hc_mean = multi_stream.unflatten(-1, (hc_count, hidden_size)).mean(dim=-2)

    block_positions = torch.arange(4, dtype=torch.long)

    # Post-mixer tap (block_input) with nn.Identity matches ground-truth logits.
    targets_post_mixer = model._build_targets(post_mixer, block_positions)
    torch.testing.assert_close(targets_post_mixer, verifier_logits[:, block_positions])

    # Pre-mixer hc_mean tap diverges, proving block_input extraction is required.
    targets_hc_mean = model._build_targets(hc_mean, block_positions)
    assert not torch.allclose(
        targets_hc_mean, verifier_logits[:, block_positions], atol=1e-2, rtol=1e-2
    )

    # Applying an extra trailing RMSNorm on post-mixer states also corrupts logits.
    plain_norm = Qwen3RMSNorm(hidden_size)
    with torch.no_grad():
        misnormed_logits = torch.nn.functional.linear(
            plain_norm(post_mixer[:, block_positions]), lm_head_w
        )
    assert not torch.allclose(
        misnormed_logits, verifier_logits[:, block_positions], atol=1e-2, rtol=1e-2
    )


def test_recurrent_gemma_final_norm_loads_into_gemma_rmsnorm(tmp_path):
    """RecurrentGemma stores its final norm at model.final_norm.weight and must
    load verbatim into Gemma3RMSNorm without warning."""
    torch.manual_seed(0)
    vocab_size, hidden_size = 64, 16
    verifier_dir = tmp_path / "recurrent_gemma_verifier"
    verifier_dir.mkdir()
    (verifier_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "recurrent_gemma",
                "hidden_size": hidden_size,
                "vocab_size": vocab_size,
            }
        )
    )
    embed_w = torch.randn(vocab_size, hidden_size)
    lm_head_w = torch.randn(vocab_size, hidden_size)
    final_norm_w = torch.randn(hidden_size)
    save_file(
        {
            "model.embed_tokens.weight": embed_w,
            "lm_head.weight": lm_head_w,
            "model.layers.0.temporal_pre_norm.weight": torch.randn(hidden_size),
            "model.layers.0.channel_pre_norm.weight": torch.randn(hidden_size),
            "model.final_norm.weight": final_norm_w,
        },
        str(verifier_dir / "model.safetensors"),
    )

    model = _make_model(DFlashDraftModel, draft_vocab_size=vocab_size)
    model.config.speculators_config.verifier.name_or_path = str(verifier_dir)
    rebuilt = DFlashDraftModel(cast("DFlashSpeculatorConfig", model.config))
    assert type(rebuilt.verifier_norm) is Gemma3RMSNorm

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rebuilt.load_verifier_weights()
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert torch.equal(rebuilt.verifier_norm.weight, final_norm_w)


def test_aux_hidden_state_persisted_for_qwen4_and_omitted_for_other_verifiers(
    tmp_path,
):
    """Qwen4 Eagle3/DFlash drafts persist aux_hidden_state='block_input' in
    both top-level config.json and transformer_layer_config (for vLLM's
    SpeculatorsConfig loader), while non-Qwen4 drafts omit it completely."""
    qwen4_dir = tmp_path / "qwen4_verifier"
    qwen4_dir.mkdir()
    (qwen4_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "text_config": {"model_type": "qwen4_moe_text"},
            }
        )
    )
    llama_dir = tmp_path / "llama_verifier"
    llama_dir.mkdir()
    (llama_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))

    def _make_eagle3(verifier_path: str, **extra) -> Eagle3DraftModel:
        tl = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
        tl._attn_implementation = "eager"
        return Eagle3DraftModel(
            Eagle3SpeculatorConfig(
                transformer_layer_config=tl,
                draft_vocab_size=64,
                speculators_config=SpeculatorsConfig(
                    algorithm="eagle3",
                    proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
                    default_proposal_method="greedy",
                    verifier=VerifierConfig(
                        name_or_path=verifier_path, architectures=[]
                    ),
                ),
                **extra,
            )
        )

    # Qwen4 Eagle3 auto-sets and persists block_input.
    qwen4_eagle3 = _make_eagle3(str(qwen4_dir))
    assert qwen4_eagle3.config.aux_hidden_state == "block_input"
    q4_out = tmp_path / "eagle3_qwen4"
    qwen4_eagle3.config.save_pretrained(q4_out)
    q4_json = json.loads((q4_out / "config.json").read_text())
    assert q4_json["aux_hidden_state"] == "block_input"
    assert q4_json["transformer_layer_config"]["aux_hidden_state"] == "block_input"

    # Explicit user override is preserved (not clobbered).
    qwen4_override = _make_eagle3(str(qwen4_dir), aux_hidden_state="hc_mean")
    assert qwen4_override.config.aux_hidden_state == "hc_mean"

    # Non-Qwen4 Eagle3 omits aux_hidden_state completely from saved config.json.
    llama_eagle3 = _make_eagle3(str(llama_dir))
    assert llama_eagle3.config.aux_hidden_state is None
    assert "aux_hidden_state" not in llama_eagle3.config.to_dict()
    llama_out = tmp_path / "eagle3_llama"
    llama_eagle3.config.save_pretrained(llama_out)
    llama_json = json.loads((llama_out / "config.json").read_text())
    assert "aux_hidden_state" not in llama_json
    assert "aux_hidden_state" not in llama_json["transformer_layer_config"]

    # Reusing a Qwen4 decoder config on a non-Qwen4 draft must never leak
    # aux_hidden_state into the saved config.json.
    leaked_tl = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    leaked_tl.aux_hidden_state = "block_input"
    llama_reused = Eagle3SpeculatorConfig(
        transformer_layer_config=leaked_tl,
        draft_vocab_size=64,
        speculators_config=SpeculatorsConfig(
            algorithm="eagle3",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=str(llama_dir), architectures=[]),
        ),
    )
    reused_out = tmp_path / "eagle3_llama_reused"
    llama_reused.save_pretrained(reused_out)
    reused_json = json.loads((reused_out / "config.json").read_text())
    assert "aux_hidden_state" not in reused_json
    assert "aux_hidden_state" not in reused_json["transformer_layer_config"]

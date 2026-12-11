"""Context encoders: the MoFA math, the plug-in contract and checkpoint names."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.models.context_encoders import (
    ContextEncoder,
    MoFAContextEncoder,
    context_encoder_class,
)
from speculators.models.dflash import DFlashSpeculatorConfig
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dflash2.config import DFlash2SpeculatorConfig
from speculators.models.dflash2.core import DFlash2DraftModel
from speculators.models.dspark.config import DSparkSpeculatorConfig
from speculators.models.dspark.core import DSparkDraftModel
from speculators.models.xpress.config import XPressSpeculatorConfig
from speculators.models.xpress.core import XPressDraftModel
from speculators.proposals.greedy import GreedyTokenProposalConfig

if TYPE_CHECKING:
    from pathlib import Path

HIDDEN = 16
VERIFIER_LAYERS = 4
TARGET_LAYERS = [1, 3, 4]  # 4 == VERIFIER_LAYERS: the final hidden state
RECIPES: dict[str, tuple[type[DFlashDraftModel], type, dict[str, Any]]] = {
    "dflash": (DFlashDraftModel, DFlashSpeculatorConfig, {}),
    "dflash2": (DFlash2DraftModel, DFlash2SpeculatorConfig, {}),
    "dspark": (DSparkDraftModel, DSparkSpeculatorConfig, {"markov_rank": 4}),
    "xpress": (XPressDraftModel, XPressSpeculatorConfig, {"xpress_rank": 4}),
}


def _tl_config() -> Qwen3Config:
    config = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        rms_norm_eps=1e-6,
    )
    config._attn_implementation = "eager"
    return config


def _make_model(
    context_encoder: str, recipe: str = "dflash", verifier: str | None = None
) -> DFlashDraftModel:
    model_cls, config_cls, extra = RECIPES[recipe]
    config = config_cls(
        transformer_layer_config=_tl_config(),
        draft_vocab_size=32,
        block_size=4,
        aux_hidden_state_layer_ids=TARGET_LAYERS,
        mask_token_id=0,
        context_encoder=context_encoder,
        speculators_config=SpeculatorsConfig(
            algorithm=recipe,
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=verifier, architectures=[]),
        ),
        **extra,
    )
    model = model_cls(config).float()
    # verifier-owned weights are left uninitialized until loaded from the verifier
    with torch.no_grad():
        for weight in (
            model.embed_tokens.weight,
            model.lm_head.weight,
            model.verifier_lm_head.weight,
        ):
            weight.normal_(std=0.02)
        model.verifier_norm.weight.fill_(1.0)
    config.transformer_layer_config._attn_implementation = "eager"
    return model


def _batch(seq_len: int = 12) -> dict[str, Any]:
    torch.manual_seed(0)
    return {
        "hidden_states": torch.randn(1, seq_len, len(TARGET_LAYERS) * HIDDEN),
        "input_ids": torch.randint(1, 32, (1, seq_len)),
        "loss_mask": torch.ones(1, seq_len),
        "verifier_last_hidden_states": torch.randn(1, seq_len, HIDDEN),
        "document_ids": torch.zeros(1, seq_len, dtype=torch.long),
        "position_ids": torch.arange(seq_len).view(1, -1),
        "max_anchors": 3,
        "loss_config": resolve_loss_config("kl_div", "eager"),
    }


def _gains(model: DFlashDraftModel) -> torch.Tensor:
    encoder = cast("MoFAContextEncoder", model.backbone.context_encoder)
    return encoder.input_norm_weight[:, 0]


def test_mofa_is_a_softmax_mixture_of_normalized_layers():
    encoder = MoFAContextEncoder(_tl_config(), len(TARGET_LAYERS))
    with torch.no_grad():
        encoder.layer_logits.copy_(torch.tensor([0.5, -1.0, 2.0]))
        encoder.input_norm_weight.uniform_(0.5, 1.5)
    layers = [torch.randn(2, 5, HIDDEN) for _ in TARGET_LAYERS]

    weights = encoder.layer_logits.softmax(-1)
    expected = sum(
        w * gain * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        for w, gain, x in zip(weights, encoder.input_norm_weight, layers, strict=True)
    )
    torch.testing.assert_close(encoder(torch.cat(layers, -1)), expected)


@pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
def test_mofa_reads_the_norms_of_the_language_model_not_mtp(
    prefix: str, tmp_path: Path
):
    """Layer ``i``'s input goes through its ``input_layernorm``; the final hidden
    state through the final norm, even when an MTP module stores a layer at that
    index or keys that share the requested suffix."""

    def gain(value: float) -> torch.Tensor:
        return torch.full((HIDDEN,), value)

    save_file(
        {
            f"{prefix}layers.1.input_layernorm.weight": gain(1.0),
            f"{prefix}layers.3.input_layernorm.weight": gain(3.0),
            f"{prefix}layers.4.input_layernorm.weight": gain(-4.0),  # MTP as layer N
            f"{prefix}norm.weight": gain(9.0),
            "mtp.layers.1.input_layernorm.weight": gain(-1.0),
            "mtp.norm.weight": gain(-9.0),
        },
        tmp_path / "model.safetensors",
    )
    model = _make_model("mofa", verifier=str(tmp_path))
    core = "speculators.models.dflash.core"
    with (
        patch(
            f"{core}.get_verifier_config",
            return_value=SimpleNamespace(num_hidden_layers=VERIFIER_LAYERS),
        ),
        patch(f"{core}.uses_gemma_style_final_norm", return_value=False),
    ):
        model._load_context_encoder_verifier_weights()
    torch.testing.assert_close(_gains(model), torch.tensor([1.0, 3.0, 9.0]))


def test_mofa_stores_gemma_style_gains_as_one_plus_w():
    model = _make_model("mofa", verifier="verifier")
    core = "speculators.models.dflash.core"
    with (
        patch(
            f"{core}.get_verifier_config",
            return_value=SimpleNamespace(num_hidden_layers=VERIFIER_LAYERS),
        ),
        patch(
            f"{core}.load_model_layers",
            lambda names, _path: {name: torch.full((HIDDEN,), 0.5) for name in names},
        ),
        patch(f"{core}.uses_gemma_style_final_norm", return_value=True),
    ):
        model._load_context_encoder_verifier_weights()
    torch.testing.assert_close(_gains(model), torch.full((3,), 1.5))


@pytest.mark.parametrize(
    ("context_encoder", "expected"),
    [
        ("dense", {"fc.weight", "hidden_norm.weight"}),
        ("mofa", {"fc.layer_logits", "fc.input_norm_weight"}),
    ],
)
def test_encoder_weights_keep_flat_checkpoint_names(
    context_encoder: str, expected: set[str], tmp_path: Path
):
    model = _make_model(context_encoder)
    with torch.no_grad():
        for tensor in model.backbone.context_encoder.state_dict().values():
            tensor.normal_()
    model.save_pretrained(tmp_path)
    saved = set(load_file(tmp_path / "model.safetensors"))
    assert {k for k in saved if k.startswith(("fc.", "hidden_norm."))} == expected

    loaded = DFlashDraftModel.from_pretrained(tmp_path)
    for name, tensor in model.backbone.context_encoder.state_dict().items():
        torch.testing.assert_close(
            loaded.backbone.context_encoder.state_dict()[name], tensor
        )


@pytest.mark.parametrize("recipe", list(RECIPES))
def test_mofa_drafts_train(recipe: str):
    model = _make_model("mofa", recipe)
    _, loss, _ = model(**_batch())
    loss.backward()
    encoder = cast("MoFAContextEncoder", model.backbone.context_encoder)
    assert encoder.layer_logits.grad is not None
    assert encoder.layer_logits.grad.abs().sum() > 0


def test_a_registered_encoder_plugs_into_the_backbone():
    class FirstLayer(ContextEncoder):
        def __init__(self, config, num_target_layers):
            super().__init__()
            self.hidden_size = config.hidden_size

        def forward(self, target_hidden):
            return target_hidden[..., : self.hidden_size]

    ContextEncoder.register("first_layer_test")(FirstLayer)
    try:
        model = _make_model("first_layer_test")
        assert isinstance(model.backbone.context_encoder, FirstLayer)
        model(**_batch())
    finally:
        del cast("dict", ContextEncoder.registry)["first_layer_test"]


def test_unknown_encoder_names_the_available_ones():
    with pytest.raises(ValueError, match="'dense', 'mofa'"):
        context_encoder_class("nope")

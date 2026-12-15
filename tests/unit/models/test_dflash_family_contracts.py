"""Numerical contracts recorded before the DFlash backbone extraction.

To regenerate, run this file twice with the corresponding speculators revision
on PYTHONPATH. Use --record with REFERENCE_REVISION, then --record-dflash2
with DFLASH2_REFERENCE_REVISION for the strict selector baseline. Never record
from the implementation under test to accommodate a refactor.
"""

import hashlib
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.losses import resolve_loss_config
from speculators.models.components import BackboneOutput
from speculators.models.dflash import DFlashDraftModel, DFlashSpeculatorConfig
from speculators.models.dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig
from speculators.models.dspark import DSparkDraftModel, DSparkSpeculatorConfig
from speculators.models.xpress import XPressDraftModel, XPressSpeculatorConfig
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.train.optimizers import split_named_params_for_muon

REFERENCE_REVISION = "988ed16b1f91315942049da3093d88dba70c45d9"
DFLASH2_REFERENCE_REVISION = "8a9419830726544bba2415a32fc4461d6f720efb"
REFERENCE_PATH = Path(__file__).parent / "data" / "dflash_family_reference.json"
TOTAL_SEQ_LEN = 24
GRADIENT_ACCUMULATION_STEPS = 2
REFERENCE_TOKEN_COUNTS = {False: 8, True: 11}
RECIPES = {
    "dflash": (DFlashDraftModel, DFlashSpeculatorConfig, {}),
    "dflash2": (
        DFlash2DraftModel,
        DFlash2SpeculatorConfig,
        {"conv_group_size": 4, "selector_rank": 4, "selector_top_k": 4},
    ),
    "dspark": (DSparkDraftModel, DSparkSpeculatorConfig, {"markov_rank": 4}),
    "xpress": (XPressDraftModel, XPressSpeculatorConfig, {"xpress_rank": 4}),
}


def legacy_name(name, recipe):
    """Compare physical tensors independently of their new owning module."""
    if name.startswith("correction."):
        prefix = {
            "dspark": "markov_head",
            "dflash2": "candidate_selector",
            "xpress": "refiner_head",
        }[recipe]
        return prefix + name.removeprefix("correction")
    return name.removeprefix("backbone.")


def make_contract_model(recipe, sample_from_anchor):
    model_class, config_class, extra = RECIPES[recipe]
    config = config_class(
        transformer_layer_config=Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=32,
        ),
        draft_vocab_size=32,
        block_size=4,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=0,
        sample_from_anchor=sample_from_anchor,
        speculators_config=SpeculatorsConfig(
            algorithm=recipe,
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=3)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=None, architectures=[]),
        ),
        **extra,
    )
    # transformers 5.x silently drops `_attn_implementation` as a constructor
    # kwarg, so the backbone would default to simple_flex_attention.
    # FlexAttention rejects backward on CPU, and this contract records
    # gradients from a CPU forward; pin eager attention explicitly after
    # construction so the grad-enabled forward runs on CPU.
    config.transformer_layer_config._attn_implementation = "eager"
    model = model_class(config).float()
    # Depend on tensor identity, not construction order or RNG consumption.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            offset = int(
                hashlib.sha256(legacy_name(name, recipe).encode()).hexdigest()[:4], 16
            )
            values = torch.sin(torch.arange(parameter.numel()).float() + offset)
            values = values.reshape(parameter.shape)
            parameter.copy_(1 + 0.02 * values if "norm" in name else 0.1 * values)
    return model


@pytest.mark.parametrize("recipe", ["dflash", "dflash2"])
def test_backbone_aux_outputs(recipe):
    model = make_contract_model(recipe, sample_from_anchor=False)
    input_ids = torch.arange(24).view(1, -1)
    inputs, _ = model.prepare_backbone_inputs(
        torch.randn(1, 24, 32),
        input_ids,
        torch.ones_like(input_ids, dtype=torch.float),
        torch.zeros_like(input_ids),
        max_anchors=3,
    )
    plain = model.backbone(*inputs)
    with_context = model.backbone(*inputs, aux_outputs=("projected_context",))

    assert isinstance(plain, BackboneOutput)
    assert isinstance(with_context, BackboneOutput)
    assert plain.aux == {}
    assert plain.hidden.shape == inputs.token_embeddings.shape
    torch.testing.assert_close(with_context.hidden, plain.hidden)
    assert with_context.aux.keys() == {"projected_context"}
    torch.testing.assert_close(
        with_context.aux["projected_context"],
        model.backbone.hidden_norm(model.backbone.fc(inputs.target_hidden)),
    )


def summarize(tensor):
    values = tensor.detach().float().flatten()
    return {"probe": values[:8].tolist(), "norm": values.norm().item()}


def contract_report(
    recipe, sample_from_anchor, model=None, *, record_legacy=False, **recipe_kwargs
):
    if model is None:
        model = make_contract_model(recipe, sample_from_anchor)
    captured = {}

    def capture_projection(module, args, output):
        captured["hidden"] = summarize(args[0])
        captured["base_logits"] = summarize(output)

    handle = model.lm_head.register_forward_hook(capture_projection)
    module = importlib.import_module(type(model).__module__)
    original_metrics = module.compute_metrics

    def capture_metrics(*args, **kwargs):
        logits = kwargs.get("unary_logits") if not args else args[0]
        captured["objective_logits"] = summarize(logits)
        if "correction" in kwargs:
            captured["candidate_logits"] = summarize(
                kwargs["correction"].candidate_logits
            )
        elif "candidate_logits" in kwargs:
            captured["candidate_logits"] = summarize(kwargs["candidate_logits"])
        return original_metrics(*args, **kwargs)

    # Two packed documents and nontrivial position IDs exercise rotary alignment.
    batch = {
        "hidden_states": torch.cos(torch.arange(TOTAL_SEQ_LEN * 32).float()).view(
            1, TOTAL_SEQ_LEN, 32
        ),
        "input_ids": (torch.arange(TOTAL_SEQ_LEN).view(1, -1) * 7) % 32,
        "loss_mask": torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1] * 3]).float(),
        "verifier_last_hidden_states": torch.sin(
            torch.arange(TOTAL_SEQ_LEN * 16).float()
        ).view(1, TOTAL_SEQ_LEN, 16),
        "document_ids": torch.tensor([[0] * 12 + [1] * 12]),
        "position_ids": torch.tensor([list(range(12)) * 2]),
    }
    # Reset immediately before sampling so constructor RNG never affects anchors.
    torch.manual_seed(42)
    with patch.object(module, "compute_metrics", capture_metrics):
        _, loss, metrics = model(
            **batch,
            **recipe_kwargs,
            max_anchors=3,
            loss_config=resolve_loss_config("kl_div", "eager"),
        )
    handle.remove()
    if not record_legacy:
        loss = loss / (TOTAL_SEQ_LEN * GRADIENT_ACCUMULATION_STEPS)
    loss.backward()
    muon, adamw = split_named_params_for_muon(model)
    return {
        "keys": sorted(legacy_name(name, recipe) for name in model.state_dict()),
        "trainable": sorted(
            legacy_name(name, recipe)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ),
        "omitted": sorted(model._keys_to_ignore_on_save),
        "muon": sorted(legacy_name(name, recipe) for name, _ in muon),
        "adamw": sorted(legacy_name(name, recipe) for name, _ in adamw),
        "outputs": captured,
        "loss": loss.item(),
        "metrics": {
            key: value.item()
            for key, value in metrics.items()
            if key in {"eal_sum", "eal_total", "full_acc_sum", "full_acc_total"}
        },
        "gradients": {
            legacy_name(name, recipe): summarize(parameter.grad)
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        },
    }


def assert_report_close(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_report_close(actual[key], expected[key])
    elif isinstance(expected, list) and expected and isinstance(expected[0], str):
        assert actual == expected
    else:
        torch.testing.assert_close(
            torch.tensor(actual), torch.tensor(expected), rtol=2e-4, atol=2e-6
        )


@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("sample_from_anchor", [False, True])
def test_legacy_recipe_numerical_contract(recipe, sample_from_anchor):
    reference = json.loads(REFERENCE_PATH.read_text())
    assert reference["revision"] == REFERENCE_REVISION
    actual = contract_report(recipe, sample_from_anchor)
    expected = reference["recipes"][f"{recipe}:{sample_from_anchor}"]
    if recipe == "dflash2":
        assert reference["dflash2_revision"] == DFLASH2_REFERENCE_REVISION
    else:
        # Convert the historical per-token mean and gradients to the trainer scale
        # using the supervised counts from the reference revision.
        scale = (REFERENCE_TOKEN_COUNTS[sample_from_anchor] + 1e-5) / (
            TOTAL_SEQ_LEN * GRADIENT_ACCUMULATION_STEPS
        )
        expected["loss"] *= scale
        for gradient in expected["gradients"].values():
            gradient["norm"] *= scale
            gradient["probe"] = [value * scale for value in gradient["probe"]]
    if recipe == "xpress":
        # The pre-refactor fixture predates verifier-based XPress greedy metrics.
        for key in ("full_acc_sum", "full_acc_total", "eal_sum", "eal_total"):
            actual["metrics"].pop(key)
    assert_report_close(actual, expected)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--record-dflash2", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if args.record_dflash2:
        reference = json.loads(REFERENCE_PATH.read_text())
        reference["dflash2_revision"] = DFLASH2_REFERENCE_REVISION
        reference["dflash2_torch"] = torch.__version__
        for sample in (False, True):
            reference["recipes"][f"dflash2:{sample}"] = contract_report(
                "dflash2", sample, selector_miss_policy="strict"
            )
    else:
        reference = {
            "revision": REFERENCE_REVISION,
            "torch": torch.__version__,
            "recipes": {
                f"{recipe}:{sample}": contract_report(
                    recipe, sample, record_legacy=True
                )
                for recipe in RECIPES
                if recipe != "dflash2"
                for sample in (False, True)
            },
        }
    REFERENCE_PATH.write_text(json.dumps(reference, indent=2) + "\n")

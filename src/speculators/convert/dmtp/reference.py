"""Initialize a dense T1-residual DMTP draft or export its trained weights."""

import argparse
import json
import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3Config

from speculators.config import SpeculatorsConfig, VerifierConfig
from speculators.convert.utils import (
    ensure_checkpoint_is_local,
    load_checkpoint_config,
    load_checkpoint_weights,
)
from speculators.models.dmtp2 import DMTP2DraftModel, DMTP2SpeculatorConfig
from speculators.models.mtp.model_definitions import resolve_model_type
from speculators.models.utils import get_verifier_config
from speculators.proposals.greedy import GreedyTokenProposalConfig
from speculators.utils.loading import is_config_only_dir

logger = logging.getLogger(__name__)
_VERIFIER_KEYS = {
    "embed_tokens.weight",
    "lm_head.weight",
    "verifier_lm_head.weight",
    "verifier_norm.weight",
}
_DFLASH2_FIELDS = (
    "conv_kernel_size",
    "conv_group_size",
    "selector_rank",
    "selector_top_k",
)


def _draft_fields(reference: dict) -> dict:
    dc = reference["dflash_config"]
    block = reference["block_size"]
    layer_ids = dc["target_layer_ids"]
    # The final verifier state is appended separately by the extraction server.
    if (
        not layer_ids
        or layer_ids != sorted(set(layer_ids))
        or not (0 <= layer_ids[0] <= layer_ids[-1] < reference["num_target_layers"] - 1)
    ):
        raise ValueError(
            "Auxiliary layers must be distinct, increasing and before the final layer"
        )
    if not 0 <= dc["mask_token_id"] < reference["vocab_size"]:
        raise ValueError("mask_token_id must index the verifier embedding")
    if (
        reference["architectures"] != ["DFlash2T1ResidualDraftModel"]
        or reference["model_type"] != "qwen3"
        or dc["block_size"] != block
        or dc["input_layout"] != ["A", "T1"] + ["MASK"] * (block - 2)
        or not dc["mtp_hidden_only"]
        or not dc["mtp_t1_residual"]
        or dc.get("mtp_t1_residual_type") is not None
        or not reference["hidden_norm_zero_centered_gamma"]
        or dc["mtp_prefix_eps"] != reference["rms_norm_eps"]
        or dc.get("legacy_double_mlp_norm")
        or dc["draft_layer_context_windows"]
        != [dc["swa_window_size"]] * reference["num_hidden_layers"]
        or not dc["conv_base_kernel_identity_folded"]
    ):
        raise ValueError(
            "Expected the dense Qwen3 dual-anchor RMS/SiLU residual checkpoint layout"
        )
    decoder = Qwen3Config.from_dict(
        {
            k: v
            for k, v in reference.items()
            if k
            not in (
                "architectures",
                "dflash_config",
                "transformers_version",
                "torch_dtype",
                "dtype",
            )
        }
    )
    return dict(
        transformer_layer_config=decoder,
        draft_vocab_size=reference["vocab_size"],
        block_size=block,
        mask_token_id=dc["mask_token_id"],
        aux_hidden_state_layer_ids=[i + 1 for i in layer_ids],
        mtp_prefix_rank=dc["mtp_prefix_rank"],
        draft_context_window=dc["swa_window_size"],
        **{key: dc[key] for key in _DFLASH2_FIELDS},
    )


def adapt_reference(
    template: Path,
    verifier: str,
    output: Path,
    *,
    mask_token_id: int | None,
    target_layer_ids: list[int] | None,
) -> None:
    """Derive a dense residual draft config for a different native-MTP verifier."""
    ref = load_checkpoint_config(template)
    _draft_fields(ref)  # Reject incompatible conditioner/attention layouts first.
    target = get_verifier_config(verifier)
    resolve_model_type(target.model_type)
    depth = target.num_hidden_layers
    if depth <= 1:
        raise ValueError(
            "DMTP needs an auxiliary layer before the final verifier layer"
        )
    dc = ref["dflash_config"]
    if target_layer_ids is None:
        # Preserve relative depths within the span of eligible auxiliary layers.
        old_span = max(1, ref["num_target_layers"] - 2)
        target_layer_ids = sorted(
            {round(i * (depth - 2) / old_span) for i in dc["target_layer_ids"]}
        )
    if mask_token_id is None:
        from speculators.train.utils import resolve_mask_token_id  # noqa: PLC0415

        mask_token_id = resolve_mask_token_id(verifier, target.vocab_size)
    dc.update(
        mask_token_id=mask_token_id,
        native_hidden_layer=depth - 1,
        target_layer_ids=target_layer_ids,
    )
    if "context_fc_input_size" in dc:
        dc["context_fc_input_size"] = len(target_layer_ids) * target.hidden_size
    ref.update(
        hidden_size=target.hidden_size,
        vocab_size=target.vocab_size,
        num_target_layers=depth,
        num_attention_heads=target.num_attention_heads,
        num_key_value_heads=target.num_key_value_heads,
    )
    # Tokenizer-specific IDs in other templates also belong to the new verifier.
    for key in ("pad_token_id", "bos_token_id", "eos_token_id"):
        if key in ref:
            ref[key] = getattr(target, key, None)
    _draft_fields(ref)
    (output / "config.json").write_text(
        json.dumps(ref, indent=2) + "\n", encoding="utf-8"
    )


def _source_kind(source: dict, dc: dict) -> str:
    kind = source.get("speculators_model_type")
    if kind is None and dc and not dc.get("mtp_prefix"):
        kind = (
            "dflash2"
            if "selector_rank" in dc
            or any("DFlash2" in a for a in source.get("architectures", []))
            else "dflash"
        )
    if kind not in {"dflash", "dflash2"}:
        raise ValueError("Warm start requires a DFlash or DFlash2 source")
    return kind


def _narrow_mlp(key: str, tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Keep the same leading gated-MLP neurons in all three projections."""
    if key.endswith((".mlp.gate_proj.weight", ".mlp.up_proj.weight")):
        return tensor[: target.shape[0], :]
    if key.endswith(".mlp.down_proj.weight"):
        return tensor[:, : target.shape[1]]
    return tensor


def _attention_matches(source: dict, decoder: dict, target: Qwen3Config) -> bool:
    if (
        decoder["hidden_size"] != target.hidden_size
        or decoder["vocab_size"] != target.vocab_size
        or source.get("draft_vocab_size", target.vocab_size) != target.vocab_size
    ):
        raise ValueError(
            "Source must use the same verifier hidden size and full vocabulary"
        )
    source_head_dim = (
        decoder.get("head_dim")
        or decoder["hidden_size"] // decoder["num_attention_heads"]
    )
    return (
        source_head_dim,
        decoder["num_attention_heads"],
        decoder["num_key_value_heads"],
    ) == (target.head_dim, target.num_attention_heads, target.num_key_value_heads)


def transfer_source(model, source: dict, weights: dict, *, allow_partial: bool) -> None:
    """Keep the reference geometry, accounting for every source and target key."""
    native = "speculators_model_type" in source
    dc = source if native else source.get("dflash_config", {})
    kind = _source_kind(source, dc)
    decoder = source["transformer_layer_config"] if native else source
    target = model.config.transformer_layer_config
    same_heads = _attention_matches(source, decoder, target)
    layer_ids = (
        dc["aux_hidden_state_layer_ids"]
        if native
        else [i + 1 for i in dc["target_layer_ids"]]
    )
    same_conv = (dc.get("conv_kernel_size", 2), dc.get("conv_group_size", 16)) == (
        model.config.conv_kernel_size,
        model.config.conv_group_size,
    )
    if (
        kind == "dflash2"
        and dc.get("conv_base_kernel_identity_folded", True) is not True
    ):
        raise ValueError("Source has an unsupported unfolded convolution kernel")
    expected = {
        key.removeprefix("backbone."): param for key, param in model.named_parameters()
    }
    transferred = {}
    skipped = []
    narrowed = []
    source_centered = not native and (
        decoder.get("hidden_norm_zero_centered_gamma")
        or dc.get("hidden_norm_zero_centered_gamma")
    )
    for key, source_tensor in weights.items():
        if key in _VERIFIER_KEYS or key in {"t2d", "d2t"}:
            continue
        if not key.startswith(("layers.", "candidate_selector.")) and key not in {
            "fc.weight",
            "hidden_norm.weight",
            "norm.weight",
        }:
            raise ValueError(f"Unexpected DFlash source tensor {key}")
        tensor = source_tensor
        if (
            allow_partial
            and key in expected
            and source_tensor.shape != expected[key].shape
        ):
            tensor = _narrow_mlp(key, source_tensor, expected[key])
            if tensor.shape == expected[key].shape:
                narrowed.append(key)
        if (
            key not in expected
            or tensor.shape != expected[key].shape
            or (key == "fc.weight" and layer_ids != model.target_layer_ids)
            or (".self_attn." in key and not same_heads)
            or ("_conv." in key and not same_conv)
        ):
            skipped.append(key)
            continue
        transferred[key] = tensor
        if key == "hidden_norm.weight" and not source_centered:
            # The reference stores gamma - 1 for the context projection norm.
            transferred[key] = tensor.float() - 1
    fresh = {
        key
        for key in expected
        if key not in transferred
        and key not in _VERIFIER_KEYS
        and not key.startswith(("mtp_layers.", "fusion."))
    }
    missing = {
        key
        for key in fresh
        if not (
            kind == "dflash"
            and ("_conv." in key or key.startswith("candidate_selector."))
        )
    }
    if not transferred or ((skipped or missing) and not allow_partial):
        raise ValueError(
            f"Incompatible draft geometry or weights. Skipped {sorted(skipped)}, "
            f"missing {sorted(missing)}. "
            "For intentional partial initialization pass --allow-partial."
        )
    model.load_state_dict(
        model.remap_checkpoint_keys_for_load(transferred), strict=False
    )
    logger.info(
        "Transferred %d tensors (%d parameters). Narrowed MLP tensors %s. "
        "Skipped %s. Fresh draft tensors %s (plus T1 adapter).",
        len(transferred),
        sum(t.numel() for t in transferred.values()),
        sorted(narrowed),
        sorted(skipped),
        sorted(fresh),
    )


def initialize(
    reference: Path,
    verifier: str,
    output: Path,
    source: str | None,
    allow_partial: bool,
    seed: int,
) -> None:
    ref = load_checkpoint_config(reference)
    fields = _draft_fields(ref)
    mtp = get_verifier_config(verifier)
    if (mtp.hidden_size, mtp.vocab_size, mtp.num_hidden_layers) != (
        ref["hidden_size"],
        ref["vocab_size"],
        ref["num_target_layers"],
    ):
        raise ValueError("Verifier geometry does not match the reference")
    config = DMTP2SpeculatorConfig(
        **fields,
        mtp_transformer_config=mtp,
        speculators_config=SpeculatorsConfig(
            algorithm="dmtp2",
            default_proposal_method="greedy",
            proposal_methods=[
                GreedyTokenProposalConfig(speculative_tokens=fields["block_size"] - 1)
            ],
            verifier=VerifierConfig.from_pretrained(verifier),
        ),
    )
    torch.manual_seed(seed)
    model = DMTP2DraftModel(config)
    if source:
        path = ensure_checkpoint_is_local(source)
        transfer_source(
            model,
            load_checkpoint_config(path),
            load_checkpoint_weights(path),
            allow_partial=allow_partial,
        )
    model._load_frozen_mtp_weights(model, verifier)  # noqa: SLF001
    # Full-vocab shared embedding/heads/norm are omitted by save_pretrained
    # and reconstructed by the trainer when it loads this checkpoint.
    model.to(torch.bfloat16).save_pretrained(output)


def _expected_export_shapes(reference: Path, cfg: DMTP2SpeculatorConfig) -> dict:
    if is_config_only_dir(reference):
        # This config was freshly read by export. Only the trainable draft
        # shapes matter here, so no remote verifier lookup is needed.
        cfg.speculators_config.verifier.name_or_path = None
        with torch.device("meta"):
            draft = DMTP2DraftModel(cfg)
        return {
            key.removeprefix("backbone.").replace(
                "fusion.", "mtp_prefix_conditioner.", 1
            ): list(param.shape)
            for key, param in draft.named_parameters()
            if param.requires_grad
        }
    index = reference / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(weight_map.values()))
    else:
        weight_map = None
        shards = ["model.safetensors"]
    expected = {}
    for shard in shards:
        with safe_open(reference / shard, framework="pt") as header:
            for key in header.keys():  # noqa: SIM118
                if weight_map is not None and weight_map.get(key) != shard:
                    raise ValueError(f"Reference index does not match {key} in {shard}")
                expected[key] = header.get_slice(key).get_shape()
    if weight_map is not None and expected.keys() != weight_map.keys():
        raise ValueError("Reference index lists missing tensors")
    return expected


def export(reference: Path, checkpoint: Path, output: Path) -> None:
    ref = load_checkpoint_config(reference)
    fields = _draft_fields(ref)
    cfg = DMTP2SpeculatorConfig.from_pretrained(checkpoint)
    expected_decoder = fields.pop("transformer_layer_config")
    for key in (
        "hidden_size",
        "num_hidden_layers",
        "intermediate_size",
        "vocab_size",
        "max_position_embeddings",
        "attention_bias",
        "attention_dropout",
        "head_dim",
        "num_attention_heads",
        "num_key_value_heads",
        "layer_types",
        "rope_parameters",
        "rope_theta",
        "partial_rotary_factor",
        "rms_norm_eps",
        "hidden_act",
        "hidden_norm_zero_centered_gamma",
        "sliding_window",
    ):
        if getattr(cfg.transformer_layer_config, key, None) != getattr(
            expected_decoder, key, None
        ):
            raise ValueError(f"Checkpoint decoder differs from reference at {key}")
    if (
        cfg.train_mtp
        or cfg.sample_from_anchor
        or cfg.mtp_transformer_config.num_hidden_layers != ref["num_target_layers"]
        or any(getattr(cfg, key) != value for key, value in fields.items())
    ):
        raise ValueError(
            "Expected a frozen-MTP training checkpoint matching the reference draft"
        )
    weights = {
        key.replace("fusion.", "mtp_prefix_conditioner.", 1)
        if key.startswith("fusion.")
        else key: tensor
        for key, tensor in load_checkpoint_weights(checkpoint).items()
        if key not in _VERIFIER_KEYS and not key.startswith("mtp_layers.")
    }
    expected = _expected_export_shapes(reference, cfg)
    if weights.keys() != expected.keys():
        raise ValueError(
            f"Draft tensor key mismatch: {sorted(weights.keys() ^ expected.keys())}"
        )
    for key, tensor in weights.items():
        if list(tensor.shape) != expected[key]:
            raise ValueError(f"Wrong export shape for {key}: {tuple(tensor.shape)}")
        weights[key] = tensor.to(torch.bfloat16).contiguous()
    save_file(weights, output / "model.safetensors", metadata={"format": "pt"})
    shutil.copyfile(reference / "config.json", output / "config.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    adapt = commands.add_parser(
        "adapt", help="Create a target-specific config from a DMTP template"
    )
    adapt.add_argument("--verifier", required=True)
    adapt.add_argument("--mask-token-id", type=int)
    adapt.add_argument(
        "--target-layer-ids",
        nargs="+",
        type=int,
        help="Zero-based completed verifier layer IDs",
    )
    init = commands.add_parser("init")
    init.add_argument("--verifier", required=True)
    init.add_argument(
        "--source", help="DFlash or DFlash2 path or Hub ID for weight initialization"
    )
    init.add_argument(
        "--allow-partial",
        action="store_true",
        help="Keep compatible tensors when source geometry differs",
    )
    init.add_argument("--seed", type=int, default=42)
    emit = commands.add_parser("export")
    emit.add_argument("--checkpoint", type=Path, required=True)
    for command in (adapt, init, emit):
        command.add_argument(
            "--reference",
            type=Path,
            required=True,
            help="Local dense RMS/SiLU DMTP draft or config-only directory",
        )
        command.add_argument(
            "--output", type=Path, required=True, help="New output directory"
        )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / "checkpoint"
        staging.mkdir()
        if args.command == "adapt":
            adapt_reference(
                args.reference,
                args.verifier,
                staging,
                mask_token_id=args.mask_token_id,
                target_layer_ids=args.target_layer_ids,
            )
        elif args.command == "init":
            initialize(
                args.reference,
                args.verifier,
                staging,
                args.source,
                args.allow_partial,
                args.seed,
            )
        else:
            export(args.reference, args.checkpoint, staging)
        staging.rename(args.output)


if __name__ == "__main__":
    main()

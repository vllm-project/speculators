"""Data-model seam tests for the train config schema.

These exercise the schema at its two pure seams -- ``flatten()`` and
``from_flat()`` -- not CLI parsing or YAML. Backward compatibility against the
real parser is proven separately by the example-recipe tests, not a golden
``vars(args)`` snapshot here.
"""

import pytest
from pydantic import ValidationError

from speculators.train.config import TrainConfig
from speculators.train.config.schema import (
    CONFIG_DESTS,
    DFlash2Args,
    DFlashArgs,
    DraftArgs,
    LossArgs,
    OptimizerArgs,
)


def test_constructs_from_defaults():
    # The whole point of the schema seam: a config exists with no inputs.
    TrainConfig()


@pytest.mark.parametrize("window", [0, -1])
def test_sliding_window_must_be_positive(window):
    with pytest.raises(ValueError, match="sliding_window"):
        DraftArgs(sliding_window=window)


@pytest.mark.parametrize(
    ("flag", "expected"),
    [("--causal-attention", True), ("--no-causal-attention", False)],
)
def test_dflash_causality_flag_round_trips(flag, expected):
    config = TrainConfig.resolve(
        ["--verifier-name-or-path", "target", "--speculator-type", "dflash", flag]
    )
    assert config.flatten()["causal_attention"] is expected
    assert (
        TrainConfig.from_flat(config.flatten()).flatten()["causal_attention"]
        is expected
    )


def test_flatten_covers_exactly_the_schema_fields():
    # flatten() emits every schema dest and nothing else; consumers bind the flat
    # dict by name (**kwargs / args.<field>), so the key set is the contract.
    flat = TrainConfig().flatten()
    assert set(flat) == CONFIG_DESTS
    # Order is deterministic (declaration order) so the run.yaml dump stays stable.
    assert list(flat) == list(TrainConfig(speculator_type="dflash").flatten())


def test_flatten_resolves_eagle3_derived_defaults():
    # Mirrors the tail of the pre-refactor parse_args for the default (eagle3) run.
    flat = TrainConfig().flatten()
    assert flat["draft_arch"] == "llama"
    assert flat["norm_before_fc"] is True
    assert flat["norm_output"] is True
    assert flat["lr"] == pytest.approx(1e-3)
    assert flat["muon_lr"] == pytest.approx(flat["lr"])


def test_flatten_resolves_non_eagle3_derived_defaults():
    flat = TrainConfig(speculator_type="dflash").flatten()
    assert flat["draft_arch"] == "qwen3"
    assert flat["norm_before_fc"] is False
    assert flat["norm_output"] is False


def test_flatten_resolves_dflash_derived_defaults():
    # Best-practices recipe from https://github.com/vllm-project/speculators/issues/979:
    # dflash gets 5 draft layers, D-PACE weighting, and CE loss out of the box.
    flat = TrainConfig(speculator_type="dflash").flatten()
    assert flat["num_layers"] == 5
    assert flat["per_position_loss_weight"] == "dpace"
    assert flat["loss_fn"] == "ce"
    assert flat["sliding_window_non_causal"] is False


def test_flatten_resolves_dflash2_derived_defaults():
    flat = TrainConfig(speculator_type="dflash2").flatten()
    assert flat["num_layers"] == 5
    assert flat["per_position_loss_weight"] == "fixed-exp-decay"
    assert flat["loss_fn"] == "kl_div"
    assert flat["conv_kernel_size"] == 2
    assert flat["conv_group_size"] == 16
    assert flat["selector_rank"] == 256
    assert flat["selector_top_k"] == 16
    assert flat["selector_loss_alpha"] == pytest.approx(1.0)
    assert flat["selector_miss_policy"] == "strict"
    assert flat["sliding_window_non_causal"] is True


def test_flatten_leaves_non_dflash_derived_defaults_unchanged():
    # DSpark shares only the DFlash layer default; the remaining derived defaults
    # keep their pre-existing behavior.
    for speculator_type in ("eagle3", "dspark", "mtp"):
        flat = TrainConfig(speculator_type=speculator_type).flatten()
        assert flat["num_layers"] == (5 if speculator_type == "dspark" else 1)
        assert flat["per_position_loss_weight"] == "fixed-exp-decay"
        assert flat["loss_fn"] == "kl_div"
        assert flat["sliding_window_non_causal"] is False


def test_dflash_derived_defaults_do_not_override_explicit_values():
    cfg = TrainConfig(
        speculator_type="dflash",
        draft=DraftArgs(num_layers=3),
        loss=LossArgs(loss_fn="kl_div"),
        dflash=DFlashArgs(per_position_loss_weight="fixed-exp-decay", block_size=8),
    )
    assert cfg.draft.num_layers == 3
    assert cfg.loss.loss_fn == "kl_div"
    assert cfg.dflash.per_position_loss_weight == "fixed-exp-decay"
    assert cfg.dflash.block_size == 8


def test_dflash2_explicit_values_override_defaults():
    cfg = TrainConfig(
        speculator_type="dflash2",
        draft=DraftArgs(num_layers=3, sliding_window_non_causal=False),
        loss=LossArgs(loss_fn="ce"),
        dflash=DFlashArgs(block_size=4),
        dflash2=DFlash2Args(
            conv_kernel_size=3,
            conv_group_size=8,
            selector_rank=128,
            selector_top_k=32,
            selector_loss_alpha=0.25,
            selector_miss_policy="strict",
        ),
    )
    flat = cfg.flatten()
    assert flat["num_layers"] == 3
    assert flat["loss_fn"] == "ce"
    assert flat["block_size"] == 4
    assert flat["sliding_window_non_causal"] is False
    assert flat["conv_kernel_size"] == 3
    assert flat["conv_group_size"] == 8
    assert flat["selector_rank"] == 128
    assert flat["selector_top_k"] == 32
    assert flat["selector_loss_alpha"] == pytest.approx(0.25)
    assert flat["selector_miss_policy"] == "strict"


def test_from_flat_inverts_flatten():
    cfg = TrainConfig(
        speculator_type="dspark",
        draft=DraftArgs(num_layers=4, full_attention_indices=[2, 18, 33]),
        optimizer=OptimizerArgs(lr=3e-4),
    )
    assert TrainConfig.from_flat(cfg.flatten()) == cfg


def test_from_flat_default_round_trip():
    cfg = TrainConfig()
    assert TrainConfig.from_flat(cfg.flatten()) == cfg


def test_from_flat_ignores_non_config_keys():
    flat = TrainConfig().flatten()
    flat["config"] = "run.yaml"
    flat["dump_config"] = True
    recovered = TrainConfig.from_flat(flat)
    assert recovered == TrainConfig()


def test_from_flat_accepts_partial_working_dict():
    recovered = TrainConfig.from_flat({"lr": 5e-4, "num_layers": 6})
    assert recovered.optimizer.lr == pytest.approx(5e-4)
    assert recovered.draft.num_layers == 6
    # Untouched fields fall back to their schema defaults.
    assert recovered.trainer.epochs == 20


def test_dense_mla_draft_arch_accepted_for_dflash_and_dspark():
    dflash = TrainConfig(
        speculator_type="dflash",
        draft=DraftArgs(draft_arch="dense_mla"),
    )
    dspark = TrainConfig(
        speculator_type="dspark",
        draft=DraftArgs(draft_arch="dense_mla"),
    )
    assert dflash.draft.draft_arch == "dense_mla"
    assert dspark.draft.draft_arch == "dense_mla"


def test_dense_mla_draft_arch_rejected_for_eagle3():
    with pytest.raises(ValidationError, match="only supported"):
        TrainConfig(draft=DraftArgs(draft_arch="dense_mla"))


def test_q_lora_rank_requires_dense_mla_draft_arch():
    with pytest.raises(ValidationError, match="require --draft-arch dense_mla"):
        TrainConfig(
            speculator_type="dflash",
            draft=DraftArgs(q_lora_rank=32),
        )


def test_q_lora_rank_accepted_with_dense_mla_draft_arch():
    cfg = TrainConfig(
        speculator_type="dspark",
        draft=DraftArgs(draft_arch="dense_mla", q_lora_rank=32, kv_lora_rank=16),
    )
    assert cfg.draft.q_lora_rank == 32
    assert cfg.draft.kv_lora_rank == 16


def test_q_lora_rank_rejects_negative():
    with pytest.raises(ValidationError):
        TrainConfig(
            speculator_type="dspark",
            draft=DraftArgs(draft_arch="dense_mla", q_lora_rank=-1),
        )


def test_kv_lora_rank_rejects_non_positive():
    with pytest.raises(ValidationError):
        TrainConfig(
            speculator_type="dspark",
            draft=DraftArgs(draft_arch="dense_mla", kv_lora_rank=0),
        )


@pytest.mark.parametrize("epochs", [0, -3])
def test_epochs_must_be_positive(epochs):
    with pytest.raises(ValidationError, match="epochs"):
        TrainConfig.from_sources(
            cli={"verifier_name_or_path": "m", "epochs": epochs}, argv=["t"]
        )


@pytest.mark.parametrize("log_freq", [0, -1])
def test_log_freq_must_be_positive(log_freq):
    with pytest.raises(ValidationError, match="log_freq"):
        TrainConfig.from_sources(
            cli={"verifier_name_or_path": "m", "log_freq": log_freq}, argv=["t"]
        )


@pytest.mark.parametrize("ratio", [-0.1, 1.5])
def test_scheduler_warmup_ratio_must_be_in_unit_interval(ratio):
    with pytest.raises(ValidationError, match="scheduler_warmup_ratio"):
        TrainConfig.from_sources(
            cli={
                "verifier_name_or_path": "m",
                "scheduler_warmup_ratio": ratio,
            },
            argv=["t"],
        )

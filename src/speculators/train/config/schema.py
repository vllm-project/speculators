"""The trainer's tunable fields: the single source of truth for every flag.

Each tunable is one typed ``pydantic`` field; adding one is a one-field edit.
:class:`TrainConfig` is the sole public type (``resolution`` builds the CLI).
"""

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from speculators.data_generation.vllm_client import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT,
)
from speculators.losses import resolve_loss_config

# A bool that must render as an argparse ``--x/--no-x`` (``BooleanOptionalAction``)
# even though it defaults to False. Bools defaulting to True or None get that form
# automatically; a plain False-default bool renders as ``store_true`` unless tagged
# here. The explicit ``dict[str, JsonValue]`` annotation is load-bearing: a bare
# literal infers ``dict[str, str]``, which pydantic's ``json_schema_extra`` rejects.
_CLI_BOOL_OPTIONAL: dict[str, JsonValue] = {"cli_bool": "optional"}

# A field the CLI must require (argparse ``required=True``). The schema gives it a
# placeholder default so a config is still constructible from defaults; the
# resolution layer turns the marker back into a required flag / missing-value error.
_CLI_REQUIRED: dict[str, JsonValue] = {"cli_required": True}

# A str field whose valid values are a dynamic registry (argparse ``choices=``)
# resolved at CLI-generation time. The marker names the registry indirectly -- a
# string key the resolution layer maps to the live registry -- so the schema keeps no
# runtime dependency on the backends and stays purely declarative.
_CLI_CHOICES: dict[str, JsonValue] = {"cli_choices": "hidden_states_backends"}


class _Group(BaseModel):
    """Base for a config group: mutable (post-resolution) and lenient on extras."""

    model_config = ConfigDict(extra="ignore", validate_assignment=False)


class VerifierArgs(_Group):
    verifier_name_or_path: str = Field(
        default="",
        description="Path or HF id of the verifier/target model.",
        json_schema_extra=_CLI_REQUIRED,
    )
    trust_remote_code: bool = Field(
        default=False,
        description="Allow executing code from HF Hub when loading the verifier's "
        "configuration or tokenizer.",
    )


class DraftArgs(_Group):
    """The draft model definition: init source, decoder shape, shared
    normalization hyperparameters, and vocabulary mapping."""

    from_pretrained: str = Field(
        default="",
        description="Path or HF id of a pretrained draft. May also point to a local "
        "directory containing only a config.json, in which case a fresh draft is "
        "initialized from that full speculator config. Takes precedence over and is "
        "mutually exclusive with --draft-config and the decoder-shaping flags "
        "(--num-layers, --draft-arch, --draft-hidden-act, --sliding-window, "
        "--full-attention-indices).",
    )
    draft_config: str = Field(
        default="",
        description="HF id, directory, or JSON path of a decoder config (LlamaConfig "
        "for eagle3/peagle, Qwen3Config for DFlash-family models) to use as the draft "
        "transformer_layer_config; the rest of the speculator is built from the other "
        "CLI args. Mutually exclusive with --from-pretrained and the decoder-shaping "
        "flags (--num-layers, --draft-arch, --draft-hidden-act, --sliding-window, "
        "--full-attention-indices).",
    )
    num_layers: int | None = Field(
        default=None,
        description="Number of draft decoder layers to synthesize. "
        "(default: 5 for dflash/dspark/dflash2, 1 otherwise).",
    )
    draft_arch: Literal["llama", "qwen3", "dense_mla"] | None = Field(
        default=None,
        description="Architecture for draft decoder layers "
        "(default: 'llama' for eagle3, 'qwen3' otherwise). "
        "'dense_mla' selects Dense MLA layers for DFlash/DSpark (GLM-5.x).",
    )
    draft_hidden_act: str = Field(
        default="silu",
        description="Activation function for draft decoder layers. Defaults to 'silu'. "
        "Qwen3 layers of DFlash-family models expect 'silu' for vLLM deployment. "
        "Leave as None to fall back to the verifier's activation function.",
    )
    draft_mrope_full_head_hack: bool = Field(
        default=True,
        description="For MRoPE configs with partial_rotary_factor < 1, rescale "
        "mrope_section and set partial_rotary_factor=1.0 so HF training and vLLM "
        "inference use equivalent full-head rotary semantics.",
    )
    target_layer_ids: list[int] | None = Field(
        default=None,
        description="(Optional) space-separated list of integer layer ids for the "
        "auxiliary hidden states. Defaults to [2, n//2, n-3]. If custom values were "
        "used to launch vllm, pass the same ids here.",
    )
    token_freq_path: str | None = Field(
        default=None,
        description="Path to token frequency distribution file (.pt). Used with "
        "--draft-vocab-size to build vocab mappings at training time. Falls back to "
        "'<data-path>/token_freq.pt'. If neither exists nor --draft-vocab-size is set, "
        "vocab mapping is skipped and the full verifier vocab is used.",
    )
    draft_vocab_size: int | None = Field(
        default=None,
        description="Vocabulary size for the draft model. Must be provided together "
        "with a token frequency file to generate vocab mappings; otherwise a no-op.",
    )
    d2t_path: str | None = Field(
        default=None, description="Draft-to-target vocab mapping file (.npy)."
    )
    t2d_path: str | None = Field(
        default=None, description="Target-to-draft vocab mapping file (.npy)."
    )
    mask_token_id: int | None = Field(
        default=None,
        description="Token id used to mask positions during training. Resolved from "
        "the verifier tokenizer when unset.",
    )
    norm_before_residual: bool = Field(
        default=True,
        description="Toggle normalization before residual connections (default: True).",
    )
    embed_requires_grad: bool = Field(
        default=False,
        description="Whether to train embedding layer weights (default: False).",
        json_schema_extra=_CLI_BOOL_OPTIONAL,
    )
    norm_before_fc: bool | None = Field(
        default=None,
        description="Apply a single RMSNorm to the concatenated auxiliary hidden "
        "states before the FC projection (gpt-oss style). See --fc-norm for the "
        "per-layer alternative from the Eagle 3.1 paper. "
        "(default: True for eagle3, False otherwise).",
    )
    fc_norm: bool = Field(
        default=False,
        description="Apply per-layer RMSNorm to each auxiliary hidden state before "
        "concatenation and FC projection (Eagle 3.1 paper approach).",
    )
    norm_output: bool | None = Field(
        default=None,
        description="Feed post-norm hidden states back across TTT steps to stabilize "
        "magnitude drift across speculation depths "
        "(default: True for eagle3, False otherwise).",
    )
    sliding_window: int = Field(
        default=2048,
        gt=0,
        description="Sliding window size for sliding window attention layers "
        "(default: 2048). All draft layers use sliding window by default (except mtp).",
    )
    full_attention_indices: list[int] = Field(
        default_factory=list,
        description="(Optional) space-separated draft layer indices that should use "
        "full attention instead of sliding window. All draft layers use sliding window "
        "by default (except mtp). (e.g. '--full-attention-indices 0 2' makes layers 0 "
        "and 2 use full attention; the rest use sliding window).",
    )
    sliding_window_non_causal: bool | None = Field(
        default=None,
        description="Use non-causal (bidirectional) masking within draft blocks for "
        "sliding window attention layers. Full attention layers are always "
        "bidirectional. Defaults to True for DFlash2 and False otherwise.",
    )
    draft_attn_impl: Literal["simple_flex_attention", "sdpa", "eager"] = Field(
        default="simple_flex_attention",
        description="Attention implementation for draft layers. Use 'sdpa' or 'eager' "
        "for hardware that doesn't support flex attention.",
    )
    q_lora_rank: int | None = Field(
        default=None,
        ge=0,
        description="Override dense_mla draft Q LoRA rank (default: copy verifier "
        "q_lora_rank). Set 0 to use a full q_proj instead of q_a/q_b. "
        "Negative values are rejected.",
    )
    kv_lora_rank: int | None = Field(
        default=None,
        ge=1,
        description="Override dense_mla draft KV LoRA rank (default: copy verifier "
        "kv_lora_rank).",
    )


class DataArgs(_Group):
    data_path: str = Field(
        default="./output",
        description="Root data directory with the preprocessed dataset, size-keyed "
        "vocab mappings (d2t-<size>.npy, t2d-<size>.npy), token frequencies "
        "(token_freq.pt), and hidden states.",
    )
    hidden_states_backend: str = Field(
        default="file",
        description="Hidden states transfer backend. Each backend may add its own CLI "
        "arguments. Default: 'file'.",
        json_schema_extra=_CLI_CHOICES,
    )
    total_seq_len: int = Field(
        default=8192, gt=0, description="Packed training sequence length in tokens."
    )
    train_data_ratio: float = Field(
        default=0.9,
        description="Fraction of the dataset used for training; the remainder is held "
        "out for validation.",
    )
    hidden_states_dtype: str = Field(
        default="bfloat16",
        description="Data type for dataloader hidden states and autocast compute. "
        "Model master weights are always kept in fp32. Options: float32, bfloat16 "
        "(recommended). float16 is not supported (requires gradient scaling).",
    )
    num_workers: int = Field(default=12, description="Number of dataloader workers.")
    prefetch_factor: int = Field(default=4, description="Dataloader prefetch factor.")
    max_transfer_workers: int = Field(
        default=1,
        gt=0,
        description="Maximum concurrent hidden-state transfers per dataloader worker.",
    )
    simulated_memory: bool = Field(
        default=False,
        description="DNeo: train rejection memory on-policy. Speculative rounds are "
        "simulated along each rollout with the current drafter (greedy drafts "
        "accepted while they match the rollout); the target's features at the "
        "rejected drafts come from the extraction server (--vllm-endpoint), one "
        "request per branch over its prefix-cached prefix. Needs --on-missing "
        "generate; run the server with --block-size 16 and a connector that "
        "honors dump_from (launch_vllm.py's file backend by default), else whole "
        "sequences are saved per branch.",
    )
    memory_branches: int = Field(
        default=1024,
        gt=0,
        description="DNeo --simulated-memory: rejected branches per document given "
        "memory (a random subset when there are more). Serving gives memory to "
        "every round after a rejection: keep it above the rounds per document.",
    )
    memory_concurrency: int = Field(
        default=256,
        gt=0,
        description="DNeo --simulated-memory: branch extraction requests in flight "
        "at once (the engine batches concurrent requests into one iteration).",
    )
    memory_masked: bool = Field(
        default=False,
        description="DNeo --simulated-memory: one masked extraction request per "
        "document holding all its branches, instead of one per branch. Needs a "
        "server whose model supports branch prefill: with hs_connectors "
        "installed and HS_CONNECTORS_BRANCH_PREFILL=1, Qwen3 targets served with "
        "--hf-overrides "
        '\'{"architectures": ["Qwen3ForBranchPrefill"]}\' --attention-backend '
        "FLEX_ATTENTION.",
    )
    memory_anchors: Literal["walk", "sampled"] = Field(
        default="walk",
        description="DNeo --simulated-memory: 'walk' drafts at every anchor and walks "
        "each document's rounds; 'sampled' drafts only at --memory-branches random "
        "anchors per document, one round each.",
    )
    memory_lookahead: bool = Field(
        default=False,
        description="DNeo --simulated-memory: extract each batch's branch features "
        "in the background while the previous batch trains (one step off-policy).",
    )
    max_memory_rows: int = Field(
        default=8192,
        gt=0,
        description="DNeo --simulated-memory: memory rows per packed batch (padded).",
    )
    max_anchors: int = Field(
        default=512,
        description="Maximum anchor positions for DFlash-family and P-EAGLE training "
        "(default: 512).",
    )

    @field_validator("hidden_states_dtype")
    @classmethod
    def _dtype_is_torch_attr(cls, v: str) -> str:
        # Local import keeps this schema module purely declarative and torch-free
        # at import time; torch is only needed to validate the dtype string.
        import torch  # noqa: PLC0415

        # hasattr alone is too weak: torch.nn / torch.cuda / torch.Tensor all
        # exist but are not dtypes and would only fail later as an opaque
        # autocast error. Require the resolved attribute to be a torch.dtype.
        resolved = getattr(torch, v, None)
        if not isinstance(resolved, torch.dtype):
            raise ValueError(
                "hidden_states_dtype must name a torch dtype, e.g. `bfloat16`."
            )
        if resolved is torch.float16:
            raise ValueError(
                "hidden_states_dtype float16 is not supported (requires gradient "
                "scaling); use bfloat16."
            )
        return v


class GenerationArgs(_Group):
    """On-demand hidden-state generation against a vLLM endpoint."""

    vllm_endpoint: str = Field(
        default="http://localhost:8000/v1",
        description="vLLM endpoint used to generate hidden states on demand when "
        "--on-missing=generate. The vLLM instance "
        "must cache hidden states to a location reachable from the training instance.",
    )
    on_missing: Literal["generate", "skip", "warn", "raise"] = Field(
        default="generate",
        description="Hidden-state source and offline cache-miss policy. 'generate' "
        "selects vLLM generation; 'skip', 'warn', and 'raise' select the offline "
        "source and control what happens when a cached sample is missing.",
    )
    on_generate: Literal["delete"] = Field(
        default="delete",
        description="Deprecated, no effect. Generated hidden states are always "
        "discarded once loaded. Retained for backwards compatibility with existing "
        "command lines and will be removed in a future release.",
    )
    request_timeout: float = Field(
        default=DEFAULT_REQUEST_TIMEOUT,
        description="Timeout in seconds for each individual vLLM request. Only applies "
        "if --on-missing=generate.",
    )
    max_retries: int = Field(
        default=DEFAULT_MAX_RETRIES,
        description="Maximum retry attempts per vLLM request on failure. Only applies "
        "if --on-missing=generate.",
    )
    generation_validation_retries: int = Field(
        default=2,
        ge=0,
        description="Number of additional complete generate/load/validate attempts "
        "after a corrupt, missing, non-finite, or otherwise invalid hidden-state "
        "payload. HTTP retries within each generation remain controlled by "
        "--max-retries.",
    )
    max_consecutive_generation_failures: int = Field(
        default=20,
        gt=0,
        description="Trip the data-generation circuit breaker after this many "
        "consecutive samples exhaust all complete generate/load/validate attempts "
        "in one persistent DataLoader worker. A valid sample resets the counter.",
    )


class LossArgs(_Group):
    loss_implementation: Literal["fused", "eager", "fused_linear"] = Field(
        default="fused",
        description="Loss implementation to use; eager is for compatibility and "
        "numerical validation and may OOM with DFlash-family models. "
        "fused_linear (DFlash only) computes the loss from hidden states in row "
        "chunks without materializing the draft logits.",
    )
    fused_linear_grad_mode: Literal["auto", "deferred", "recompute"] = Field(
        default="auto",
        description="fused_linear gradient mode: deferred (no GEMM in backward) or "
        "recompute; auto picks deferred for up to two differentiated loss terms.",
    )
    loss_fn: str | None = Field(
        default=None,
        description="Loss function specification. A name (kl_div, rkl, jsd, ce, tv, "
        'nla, lk_hybrid) or a JSON dict for a weighted combination, e.g. \'{"ce": 0.1, '
        '"tv": 0.9}\'. (default: "ce" for dflash, \'{"ce": 0.1, "tv": 0.9}\' for '
        'xpress, "kl_div" otherwise).',
    )
    ttt_steps: int = Field(
        default=3,
        description="Number of test-time-training (TTT) steps the draft is unrolled "
        "over during training.",
    )
    ttt_step_loss_decay: float = Field(
        default=1.0,
        description="Multiplicative loss weight decay applied per TTT step "
        "(1.0 = weight every step equally).",
    )

    @field_validator("loss_fn")
    @classmethod
    def _loss_parseable(cls, v: str | None) -> str | None:
        if v is None:
            # Unset -> resolved later in TrainConfig._resolve_derived_defaults,
            # once speculator_type is known.
            return v
        resolve_loss_config(v)
        return v


class OptimizerArgs(_Group):
    optimizer: Literal["adamw", "muon"] = Field(
        default="muon",
        description="Optimizer to use. 'muon' applies Muon to 2D weight matrices and "
        "AdamW to the remaining params (norms, biases, embeddings, lm_head).",
    )
    optimizer_implementation: Literal["fused", "eager"] = Field(
        default="fused",
        description="AdamW implementation to use; 'fused' runs the update in a single "
        "kernel, 'eager' falls back to PyTorch's default (foreach) path for "
        "accelerators or dtypes where the fused kernel is unsupported.",
    )
    lr: float = Field(default=1e-3, description="Learning rate (AdamW / base group).")
    weight_decay: float = Field(
        default=0.01,
        description="Weight decay for the AdamW optimizer (and the AdamW group in muon "
        "mode).",
    )
    muon_lr: float | None = Field(
        default=None,
        description="LR for the Muon (2D weights) group. Only used with --optimizer "
        "muon. Defaults to --lr (and --lr defaults to 1e-3).",
    )
    muon_momentum: float = Field(
        default=0.95, description="Momentum for the Muon group."
    )
    muon_weight_decay: float = Field(
        default=0.1, description="Weight decay for the Muon group."
    )
    muon_ns_steps: int = Field(
        default=5, description="Newton-Schulz iteration steps for Muon."
    )
    muon_adjust_lr_fn: Literal["original", "match_rms_adamw"] = Field(
        default="match_rms_adamw",
        description="Muon LR adjustment. 'match_rms_adamw' matches AdamW's update RMS.",
    )
    muon_fsdp_whole_matrix: bool = Field(
        default=False,
        description="With FSDP sharding, gather each Muon matrix on one GPU, run "
        "Newton-Schulz on it there and scatter the result back, instead of running "
        "Newton-Schulz on the shards: the update Muon computes on whole matrices, as "
        "with DDP. No effect unless fsdp_shard is set.",
    )


class SchedulerArgs(_Group):
    scheduler_type: Literal["linear", "cosine", "none"] = Field(
        default="linear", description="LR scheduler type."
    )
    scheduler_warmup_steps: int | None = Field(
        default=None, description="Warmup steps (default: scheduler-dependent)."
    )
    scheduler_warmup_ratio: float | None = Field(
        default=None,
        description="Warmup as a fraction of total scheduler steps, in [0, 1]. Ignored "
        "(with a warning) when --scheduler-warmup-steps is also set.",
    )
    scheduler_total_steps: int | None = Field(
        default=None,
        description="Total scheduler steps, measured in optimizer updates (default: "
        "inferred). When gradient accumulation is enabled, an explicit value is not "
        "automatically divided by gradient_accumulation_steps.",
    )
    scheduler_num_cosine_cycles: float = Field(
        default=0.5, description="Number of cosine cycles for the cosine scheduler."
    )


class TrainerArgs(_Group):
    epochs: int = Field(default=20, description="Number of training epochs.")
    checkpoint_freq: float = Field(
        default=1.0,
        description="Save a checkpoint every N epochs. Values < 1 enable sub-epoch "
        "checkpointing (e.g. 0.5 = every half epoch).",
    )
    save_best: bool = Field(
        default=False,
        description="Also point a checkpoint at the lowest validation loss.",
    )
    no_resume_from_checkpoint: bool = Field(
        default=False, description="Do not resume training from an existing checkpoint."
    )
    log_freq: int = Field(
        default=1, description="Log training metrics every N steps (default: 1)."
    )
    save_path: str = Field(
        default="./output/checkpoints",
        description="Directory to write checkpoints and the resolved run.yaml.",
    )
    fsdp_shard: bool = Field(
        default=False,
        description="Shard model parameters across GPUs with FSDP. By default "
        "parameters are fully replicated (DDP-like). Enable when the model does not "
        "fit in a single GPU's memory.",
    )
    fsdp_replicate_frozen: bool = Field(
        default=False,
        description="When FSDP sharding is enabled, exclude frozen "
        "(requires_grad=False) parameters from sharding so they are replicated "
        "on every rank instead of all-gathered on every step. Uses more per-rank "
        "memory to reduce communication. No effect unless fsdp_shard is set.",
    )
    gradient_checkpointing: bool = Field(
        default=False,
        description="Enable gradient checkpointing on decoder layers to save "
        "activation memory at the cost of ~30-50 percent slower backward. "
        "Recommended for 32K+ sequence lengths or large max_anchors.",
    )
    max_steps: int | None = Field(
        default=None,
        ge=1,
        description="Stop training after this many optimizer steps (counted across "
        "epochs). Useful for quick smoke runs. Default: run all epochs to completion.",
    )
    gradient_accumulation_steps: int = Field(
        default=1,
        ge=1,
        description="Accumulate gradients over N microbatches before each optimizer "
        "step (effective batch = per-step batch * N). The trailing partial window is "
        "dropped each epoch. global_step, the LR scheduler, logging cadence, and "
        "sub-epoch checkpoint cadence advance once per optimizer update.",
    )

    @field_validator("checkpoint_freq")
    @classmethod
    def _validate_checkpoint_freq(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("--checkpoint-freq must be > 0")
        if v > 1 and not float(v).is_integer():
            raise ValueError(
                f"--checkpoint-freq={v} is not an integer. Values > 1 are treated as "
                "epoch counts and must be whole numbers."
            )
        return v


class LoggingArgs(_Group):
    logger: str = Field(
        default="",
        description="One of 'trackio', 'wandb', 'tensorboard', 'mlflow' or a comma "
        "separated list.",
    )
    log_dir: str = Field(default="./logs", description="Directory for training logs.")
    run_name: str | None = Field(
        default=None,
        description="Name for this run (used by metric loggers). Auto-generated when "
        "unset.",
    )


class DFlashArgs(_Group):
    """Shared DFlash-family backbone knobs."""

    causal_attention: bool | None = Field(
        default=None,
        description="Set causality for all DFlash-family draft layers when building "
        "a fresh model. Saved as transformer_layer_config.is_causal for inference. "
        "When unset, full-attention layers stay bidirectional and sliding-window "
        "layers follow sliding_window_non_causal.",
    )
    block_size: int | None = Field(
        default=None,
        description="Block size for DFlash-family models (default: 8).",
    )
    sample_from_anchor: bool | None = Field(
        default=None,
        description="Sample from the anchor position (all positions predict). "
        "Default: False for dflash/dflash2, True for dspark.",
    )
    dflash_decay_gamma: float = Field(
        default=4.0, description="Decay gamma for DFlash-family loss weighting."
    )
    per_position_loss_weight: Literal["fixed-exp-decay", "dpace"] | None = Field(
        default=None,
        description="Per-position loss weight option for D-PACE support "
        "(default: dpace for dflash, fixed-exp-decay otherwise).",
    )
    dpace_alpha: float = Field(
        default=0.5,
        description="Smoothing constant for the D-PACE loss (default: 0.5). Must be in "
        "(0, 1] when --per-position-loss-weight=dpace.",
    )


class DFlash2Args(_Group):
    """DFlash2-exclusive local-convolution and candidate-selector knobs."""

    conv_kernel_size: int = Field(
        default=2, description="DFlash2: local convolution kernel size."
    )
    conv_group_size: int = Field(
        default=16, description="DFlash2: channel group size for local convolution."
    )
    selector_rank: int = Field(
        default=256,
        description="DFlash2: low-rank dimension of the candidate selector.",
    )
    selector_top_k: int = Field(
        default=16, description="DFlash2: number of candidates retained per position."
    )
    selector_loss_alpha: float = Field(
        default=1.0,
        ge=0.0,
        description="DFlash2: weight of the candidate-selector K-way CE term.",
    )
    selector_miss_policy: Literal["replace", "strict"] = Field(
        default="strict",
        description=(
            "DFlash2 selector target-miss policy. 'replace' inserts the gold token "
            "into the training candidates; 'strict' leaves top-K unchanged and "
            "excludes that position from selector CE. Unary loss remains active."
        ),
    )


class DSparkArgs(_Group):
    """DSpark-exclusive heads (sequential Markov head + confidence head)."""

    markov_rank: int = Field(
        default=256,
        description="DSpark: low-rank dim of the Markov logit-bias head "
        "(0 disables it).",
    )
    markov_head_type: Literal["vanilla", "gated", "rnn"] = Field(
        default="vanilla", description="DSpark: sequential head variant."
    )
    enable_confidence_head: bool = Field(
        default=True,
        description="DSpark: attach the per-position acceptance confidence head.",
    )
    confidence_head_with_markov: bool = Field(
        default=True,
        description="DSpark: feed the Markov previous-token embedding into the "
        "confidence head alongside the backbone hidden state.",
    )
    confidence_head_alpha: float = Field(
        default=1.0, description="DSpark: weight of the confidence-head BCE term."
    )


class XPressArgs(_Group):
    """XPress-exclusive knobs (causal-refiner head + Jacobi consistency)."""

    xpress_rank: int = Field(
        default=256,
        description="XPress: low-rank dim r of the causal-refiner head.",
    )
    xpress_mlp_ratio: int = Field(
        default=2,
        description="XPress: refiner MLP expansion ratio (hidden = r * ratio). "
        "The released checkpoints use 2 (r=256 -> hidden 512).",
    )
    num_jacobi_passes: int = Field(
        default=6,
        description="XPress: inference-time parallel refine passes K (stored in "
        "the exported config; not used during training).",
    )
    consistency_weight: float = Field(
        default=0.3,
        description="XPress: weight of the free-running Jacobi consistency term "
        "(0 disables it).",
    )
    consistency_passes: int = Field(
        default=3,
        description="XPress: number of free-running rounds the consistency term "
        "unrolls (round j conditions on round j-1's argmax, stop-grad between "
        "rounds; losses averaged).",
    )
    base_anchor_weight: float = Field(
        default=0.6,
        description="XPress: weight of the drafter-anchor loss on the backbone's "
        "own logits (keeps the co-trained Jacobi seed from decaying).",
    )
    base_anchor_full_weight: bool = Field(
        default=False,
        description="XPress: apply the drafter-anchor with UNDECAYED per-position "
        "weights (mask only), anchoring deep slots at full strength; the head's "
        "learning loss keeps its decay. Default False preserves the historical "
        "recipe, which is validated for z-lab b16 warm starts. Enable for "
        "deepseek-native (shift) warm starts: with the decayed anchor their "
        "standalone-drafter accept@6 eroded 0.52 -> 0.20 within 40k steps "
        "(slot-6 anchor weight is only exp(-6/4)=0.22) while teacher-forced "
        "greedy metrics kept rising.",
    )


class DNeoArgs(_Group):
    """DNeo-exclusive knobs (arXiv:2611.21925)."""

    prefix_only_attention: bool = Field(
        default=True,
        description="DNeo: draft positions attend to the context features and "
        "their block's anchor slot only, not to each other.",
    )
    causal_head_rank: int = Field(
        default=256,
        description="DNeo: rank of the fused causal head (0 disables it).",
    )
    dneo_conv_kernel_size: int = Field(
        default=2, description="DNeo: local convolution kernel size."
    )
    dneo_conv_group_size: int = Field(
        default=16, description="DNeo: channel group size for local convolution."
    )
    num_target_layers: int = Field(
        default=7,
        description="DNeo: number of target layers the DNeo protocol selects when "
        "--target-layer-ids is unset (the first layer's input plus the rest from "
        "the second half of the target).",
    )


class PEagleArgs(_Group):
    num_depths: int = Field(
        default=8,
        description="Number of parallel prediction depths for P-EAGLE (default: 8).",
    )
    down_sample_ratio: float = Field(
        default=0.7, description="Geometric decay ratio for COD sampling in P-EAGLE."
    )
    down_sample_ratio_min: float = Field(
        default=0.2, description="Minimum retention ratio for COD sampling in P-EAGLE."
    )


class MTPArgs(_Group):
    num_speculative_steps: int = Field(
        default=3, description="Number of MTP prediction steps (default: 3)."
    )
    step_weight_beta: float = Field(
        default=0.6,
        description="Exponential decay factor for MTP step weights; higher weights "
        "earlier prediction steps more. Only used with MTP.",
    )


# Group attribute name -> group model. Order defines both the flatten() key order
# (after the root scalars) and a dumped run.yaml's group layout.
_GROUPS: dict[str, type[_Group]] = {
    "verifier": VerifierArgs,
    "draft": DraftArgs,
    "data": DataArgs,
    "generation": GenerationArgs,
    "loss": LossArgs,
    "optimizer": OptimizerArgs,
    "scheduler": SchedulerArgs,
    "trainer": TrainerArgs,
    "logging": LoggingArgs,
    "dflash": DFlashArgs,
    "dflash2": DFlash2Args,
    "dspark": DSparkArgs,
    "xpress": XPressArgs,
    "dneo": DNeoArgs,
    "peagle": PEagleArgs,
    "mtp": MTPArgs,
}


# Unset ``--loss-fn`` resolves per algorithm. XPress's entry is the validated recipe
# and matches the model's own fallback loss; everything absent falls back to the
# generic default below.
_DEFAULT_LOSS_FN: dict[str, str] = {
    "dflash": "ce",
    "xpress": '{"ce": 0.1, "tv": 0.9}',
}

# Default block size of torch flex attention block masks. Kept here rather than
# imported, so this module does not import torch.
FLEX_ATTENTION_BLOCK_SIZE = 128


class TrainConfig(BaseSettings):
    """Top-level trainer configuration -- the package's one public type.

    Composed from the typed groups (:data:`_GROUPS`) plus the root-level scalars
    declared here. Constructible from defaults with no arguments: the verifier
    path is not required at the schema level (a config may supply it later via
    YAML), and the resolution layer restores the required-flag contract.

    Subclasses ``BaseSettings`` to reuse pydantic-settings' source ordering as
    the precedence engine: the resolution layer passes the ``flag`` and ``yaml``
    layers as a private ``_layers`` kwarg and lets pydantic deep-merge them over
    the field defaults, giving ``flag > yaml > default`` without a hand-rolled
    merge (see :meth:`settings_customise_sources`). Plain keyword construction
    (:meth:`from_flat`) still works and bypasses that machinery.
    """

    model_config = SettingsConfigDict(
        extra="ignore",
        validate_assignment=False,
        nested_model_default_partial_update=True,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,  # noqa: ARG003
        dotenv_settings: PydanticBaseSettingsSource,  # noqa: ARG003
        file_secret_settings: PydanticBaseSettingsSource,  # noqa: ARG003
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Turn the precedence rule ``flag > yaml > default`` into source ordering.

        pydantic-settings calls this hook by keyword, so all five parameters are
        part of the contract even though env/dotenv/secret sources are excluded:
        the trainer is configured only via CLI + YAML. The resolution layer
        passes the two explicit layers as a private ``_layers`` kwarg (popped here
        so it never becomes model data); each becomes its own
        :class:`InitSettingsSource` in precedence order, above the field defaults.
        A plain keyword construction carries no ``_layers`` and behaves like a
        normal ``BaseModel``.
        """
        init_kwargs = dict(cast("InitSettingsSource", init_settings).init_kwargs)
        layers = init_kwargs.pop("_layers", None)
        if layers is None:
            return (init_settings,)
        return tuple(
            InitSettingsSource(settings_cls, init_kwargs=layers.get(name, {}))
            for name in ("flag", "yaml")
        )

    # Resolution bookkeeping: the per-dest winning layer
    # (``flag | yaml | default``) and the argv the run was resolved from. In
    # memory only -- consumed by the draft-init conflict check and the
    # reproducibility manifest, never persisted and not part of the config shape.
    # Exposed read-only via the ``provenance`` / ``argv`` properties below.
    _provenance: dict[str, str] = PrivateAttr(default_factory=dict)
    _argv: list[str] = PrivateAttr(default_factory=list)
    _backend_args: dict[str, Any] = PrivateAttr(default_factory=dict)

    @property
    def provenance(self) -> Mapping[str, str]:
        """The per-field winning layer (``'flag'`` | ``'yaml'`` | ``'default'``)."""
        return MappingProxyType(self._provenance)

    @property
    def argv(self) -> Sequence[str]:
        """The argv the run was resolved from."""
        return tuple(self._argv)

    @property
    def backend_args(self) -> Mapping[str, Any]:
        """Backend-contributed args (not pydantic fields), read-only."""
        return MappingProxyType(self._backend_args)

    speculator_type: str = Field(
        default="eagle3",
        description="Type of speculator model to train "
        "(eagle3, dflash, dflash2, dspark, xpress, dneo, peagle, mtp).",
    )
    dry_run: bool = Field(
        default=False,
        description="Build the speculator, initialize weights, save a checkpoint to "
        "--save-path, then exit before training. Useful to validate the config and "
        "weights (e.g. in vLLM) before a full run. Can be combined with --draft-config "
        "or --from-pretrained.",
    )
    seed: int = Field(default=42, description="Random seed for reproducibility.")
    deterministic_cuda: bool = Field(
        default=False,
        description="Set cuda to deterministic mode. This may impact performance.",
    )

    verifier: VerifierArgs = Field(default_factory=VerifierArgs)
    draft: DraftArgs = Field(default_factory=DraftArgs)
    data: DataArgs = Field(default_factory=DataArgs)
    generation: GenerationArgs = Field(default_factory=GenerationArgs)
    loss: LossArgs = Field(default_factory=LossArgs)
    optimizer: OptimizerArgs = Field(default_factory=OptimizerArgs)
    scheduler: SchedulerArgs = Field(default_factory=SchedulerArgs)
    trainer: TrainerArgs = Field(default_factory=TrainerArgs)
    logging: LoggingArgs = Field(default_factory=LoggingArgs)
    dflash: DFlashArgs = Field(default_factory=DFlashArgs)
    dflash2: DFlash2Args = Field(default_factory=DFlash2Args)
    dspark: DSparkArgs = Field(default_factory=DSparkArgs)
    xpress: XPressArgs = Field(default_factory=XPressArgs)
    dneo: DNeoArgs = Field(default_factory=DNeoArgs)
    peagle: PEagleArgs = Field(default_factory=PEagleArgs)
    mtp: MTPArgs = Field(default_factory=MTPArgs)

    @model_validator(mode="after")
    def _resolve_derived_defaults(self) -> "TrainConfig":
        """Fill defaults that derive from other fields, mirroring the tail of the
        pre-refactor ``parse_args``: unset ``draft_arch`` -> ``llama`` for eagle3 else
        ``qwen3``; unset ``norm_before_fc`` / ``norm_output`` -> ``True`` for eagle3
        else ``False``; unset ``muon_lr`` -> ``lr``; unset ``num_layers`` -> ``5``
        for dflash/dspark/dflash2/xpress else ``1``; unset
        ``per_position_loss_weight`` -> ``dpace`` for dflash else
        ``fixed-exp-decay``; unset ``loss_fn`` -> ``ce`` for dflash,
        ``{"ce": 0.1, "tv": 0.9}`` for xpress, else ``kl_div``; unset
        ``block_size`` -> ``8`` for every algorithm.

        The dflash-conditional defaults for draft depth, per-position weighting,
        and loss function follow the recipe from
        https://github.com/vllm-project/speculators/issues/979: this combination
        (5 layers, D-PACE, cross-entropy) consistently outperformed the prior
        defaults (1 layer, fixed-exp-decay, kl_div) across every DFlash
        configuration tested, and is now the out-of-the-box behavior for
        ``--speculator-type dflash`` rather than something users need to separately
        discover and opt into. Block size defaults to 8 for every algorithm.
        DFlash2 shares the ``dflash`` group and uses five layers, fixed exponential
        position weights, and KL loss for direct comparison with DSpark.
        ``--muon-lr`` / ``--lr`` are
        deliberately left as-is: the right learning rate depends on effective
        batch size (anchor count, sequence length, GPU count), which varies by
        setup, so we did not want to bake in a single "recommended" value.

        Idempotent: a concrete value (as produced by :meth:`flatten`) is left
        untouched, so :meth:`from_flat` round-trips.
        """
        is_eagle3 = self.speculator_type == "eagle3"
        is_dflash = self.speculator_type == "dflash"
        is_dflash_family = self.speculator_type in {
            "dflash",
            "dspark",
            "dflash2",
            "xpress",
            "dneo",
        }
        if self.draft.draft_arch is None:
            self.draft.draft_arch = "llama" if is_eagle3 else "qwen3"
        if self.draft.norm_before_fc is None:
            self.draft.norm_before_fc = is_eagle3
        if self.draft.norm_output is None:
            self.draft.norm_output = is_eagle3
        if self.draft.sliding_window_non_causal is None:
            self.draft.sliding_window_non_causal = self.speculator_type == "dflash2"
        if self.optimizer.muon_lr is None:
            self.optimizer.muon_lr = self.optimizer.lr
        if self.draft.num_layers is None:
            self.draft.num_layers = 5 if is_dflash_family else 1
        if self.dflash.per_position_loss_weight is None:
            self.dflash.per_position_loss_weight = (
                "dpace" if is_dflash else "fixed-exp-decay"
            )
        if self.loss.loss_fn is None:
            self.loss.loss_fn = _DEFAULT_LOSS_FN.get(self.speculator_type, "kl_div")
        if self.dflash.block_size is None:
            self.dflash.block_size = 8
        return self

    @model_validator(mode="after")
    def _validate_dense_mla_draft(self) -> "TrainConfig":
        """Dense MLA is supported by DFlash and DSpark."""
        if self.draft.draft_arch == "dense_mla" and self.speculator_type not in (
            "dflash",
            "dspark",
        ):
            raise ValueError(
                "--draft-arch dense_mla is only supported for --speculator-type dflash "
                "or dspark."
            )
        lora_set = (
            self.draft.q_lora_rank is not None or self.draft.kv_lora_rank is not None
        )
        if (
            lora_set
            and self.draft.draft_arch != "dense_mla"
            and not self.draft.draft_config
        ):
            raise ValueError(
                "--q-lora-rank / --kv-lora-rank require --draft-arch dense_mla "
                "(or a dense deepseek_v3 --draft-config)."
            )
        return self

    @model_validator(mode="after")
    def _validate_dpace(self) -> "TrainConfig":
        """D-PACE per-position loss weighting requires CE loss and a smoothing constant
        in ``(0, 1]``. Only enforced when actually selected, so it never fires on a
        default (``fixed-exp-decay``) run."""
        if self.dflash.per_position_loss_weight == "dpace":
            if self.loss.loss_fn != "ce":
                raise ValueError(
                    "--per-position-loss-weight=dpace requires --loss-fn=ce"
                )
            if not 0.0 < self.dflash.dpace_alpha <= 1.0:
                raise ValueError(
                    f"--dpace-alpha must be in (0, 1], got {self.dflash.dpace_alpha}"
                )
        return self

    @model_validator(mode="after")
    def _validate_eagle3_flex_seq_len(self) -> "TrainConfig":
        """Eagle3 with flex attention extends its block mask by whole blocks at each
        TTT step, which matches the KV cache only when ``total_seq_len`` is a multiple
        of the flex attention block size. Batches are padded to ``total_seq_len``, so
        checking it here covers every batch."""
        if (
            self.speculator_type == "eagle3"
            and self.draft.draft_attn_impl == "simple_flex_attention"
            and self.data.total_seq_len % FLEX_ATTENTION_BLOCK_SIZE != 0
        ):
            raise ValueError(
                "--total-seq-len must be a multiple of "
                f"{FLEX_ATTENTION_BLOCK_SIZE} for eagle3 with "
                f"--draft-attn-impl=simple_flex_attention, got "
                f"{self.data.total_seq_len}"
            )
        return self

    def flatten(self) -> dict[str, Any]:
        """The flat ``vars(args)``-shaped dict the ``SpeculatorModel`` classes
        consume via ``**kwargs``.

        Keys are emitted in schema-declaration order (root scalars, then each
        group's fields); consumers bind by name, so only the key set and values
        matter, but the order is deterministic so the ``run.yaml`` dump is stable.
        """
        values = {name: getattr(self, name) for name in _ROOT_FIELDS}
        for gname in _GROUPS:
            group = getattr(self, gname)
            for fname in type(group).model_fields:
                values[fname] = getattr(group, fname)
        values.update(self._backend_args)
        return values

    @classmethod
    def from_flat(cls, flat: dict[str, Any]) -> "TrainConfig":
        """Inverse of :meth:`flatten`: recover the typed config from a flat
        working-dict. Non-config keys are dropped; the value validators are
        idempotent on already-resolved values."""
        from speculators.train.config.resolution import (  # noqa: PLC0415
            _BACKEND_DESTS,  # circular
        )

        known = {dest: value for dest, value in flat.items() if dest in CONFIG_DESTS}
        backend = {
            dest: value for dest, value in flat.items() if dest in _BACKEND_DESTS
        }
        cfg = cls(**nest_flat(known))
        cfg._backend_args = backend
        return cfg

    @classmethod
    def from_sources(
        cls,
        *,
        cli: dict[str, Any],
        config_path: str | None = None,
        argv: list[str],
        backend_cli: dict[str, Any] | None = None,
    ) -> "TrainConfig":
        """The pure, argv-free core: layer the sources into a validated config and
        record each value's origin. Raises on bad input; never exits.

        ``cli`` is the flat ``{dest: value}`` map of flags the user passed;
        ``config_path`` names an optional stage-shaped YAML file layered beneath
        the flags; ``argv`` is the command recorded for the reproducibility
        manifest; ``backend_cli`` carries backend-contributed args that bypass
        the pydantic schema. This is the primary test seam -- it can be exercised
        without ``sys.argv``.
        """
        from speculators.train.config import resolution  # noqa: PLC0415

        return resolution.build_from_sources(
            cls, cli=cli, config_path=config_path, argv=argv, backend_cli=backend_cli
        )

    @classmethod
    def resolve(cls, argv: list[str] | None = None) -> "TrainConfig":
        """The impure CLI boundary: parse argv, layer, validate.

        Turns any configuration error into a clean ``SystemExit(2)``. This is what
        the ``speculators train`` command calls.
        """
        from speculators.train.config import resolution  # noqa: PLC0415

        return resolution.resolve(cls, argv)

    def dump_yaml(self) -> str:
        """Serialize this config to the stage-shaped, round-trippable YAML.

        The ``train:``-wrapped form, clean of provenance annotations, so it
        re-loads identically via ``--config`` (see ``artifacts`` for the writer).
        """
        from speculators.train.config import artifacts  # noqa: PLC0415

        return artifacts.dump_yaml(self)

    def save(self, save_dir: str) -> None:
        """Write the reproducibility artifacts (``run.yaml`` + ``train_command.txt``)
        next to the checkpoints. Called at rank 0."""
        from speculators.train.config import artifacts  # noqa: PLC0415

        artifacts.save(self, save_dir)


# Root-level scalar fields (not inside any group), in declaration order.
_ROOT_FIELDS: tuple[str, ...] = tuple(
    name for name in TrainConfig.model_fields if name not in _GROUPS
)


def _build_dest_to_group() -> dict[str, str | None]:
    """Map each flat dest to its owning group (``None`` for a root scalar)."""
    mapping: dict[str, str | None] = dict.fromkeys(_ROOT_FIELDS)
    for gname, gmodel in _GROUPS.items():
        for fname in gmodel.model_fields:
            if fname in mapping:
                raise RuntimeError(f"duplicate config field '{fname}' across groups")
            mapping[fname] = gname
    return mapping


# Flat dest -> owning group attribute (or None for a root scalar).
_DEST_TO_GROUP: dict[str, str | None] = _build_dest_to_group()

# Every flat dest owned by the config.
CONFIG_DESTS: frozenset[str] = frozenset(_DEST_TO_GROUP)


def nest_flat(flat: dict[str, Any]) -> dict[str, Any]:
    """Turn a flat ``{dest: value}`` dict into the nested group structure that
    :class:`TrainConfig` is constructed from."""
    nested: dict[str, Any] = {}
    for dest, value in flat.items():
        group = _DEST_TO_GROUP.get(dest)
        if group is None:
            nested[dest] = value
        else:
            nested.setdefault(group, {})[dest] = value
    return nested

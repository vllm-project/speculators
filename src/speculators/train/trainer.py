import contextlib
import json
import logging
import time
import warnings
from collections.abc import Callable
from itertools import islice
from pathlib import Path
from typing import Any, Literal, NamedTuple

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    set_model_state_dict,
)
from torch.distributed.fsdp import FSDPModule
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from tqdm import TqdmExperimentalWarning
from tqdm.rich import tqdm
from transformers import (
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from speculators.model import SpeculatorModel
from speculators.train.checkpointer import (
    BaseCheckpointer,
    DistributedCheckpointer,
    SingleGPUCheckpointer,
)
from speculators.train.distributed import (
    apply_fully_sharded,
    get_local_rank,
    get_rank,
    is_distributed,
)
from speculators.train.graceful_shutdown import with_graceful_shutdown
from speculators.train.optimizers import build_optimizers
from speculators.train.recovery import BatchRecoveryCoordinator
from speculators.train.utils import normalize_counted_metrics

root_logger = logging.getLogger("speculators")
metric_logger = logging.getLogger("speculators.metrics")


def _all_reduce_metrics(metrics: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Sum packed FP32 values and INT64 counts across ranks.

    Metric producers must emit the same keys and dtype families on every rank.
    """
    float_keys: list[str] = []
    int_keys: list[str] = []
    for key in sorted(metrics):
        keys = float_keys if metrics[key].is_floating_point() else int_keys
        keys.append(key)

    reduced: dict[str, torch.Tensor] = {}
    for keys, dtype in ((float_keys, torch.float32), (int_keys, torch.int64)):
        if keys:
            packed = torch.stack([metrics[k].reshape(()) for k in keys]).to(dtype)
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            reduced.update(zip(keys, packed, strict=True))
    return reduced


def _accumulate_metrics(
    accumulated: dict[str, torch.Tensor], metrics: dict[str, torch.Tensor]
) -> None:
    """Add detached metric sums and counts without retaining computation graphs."""
    for key, value in metrics.items():
        detached = value.detach()
        previous = accumulated.get(key)
        accumulated[key] = detached if previous is None else previous + detached


class _StepTimer:
    # Profile a complete optimizer update, including every accumulation microbatch.
    # Synchronization makes phase timings explicit but adds profiling overhead.
    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._marks: dict[str, float] = {}
        self._memory: dict[str, float] = {}
        self._microbatch_ms: dict[str, float] = {}
        self._num_tokens = 0

    def reset(self, enabled: bool) -> None:
        self.enabled = enabled
        self._marks.clear()
        self._memory.clear()
        self._microbatch_ms.clear()
        self._num_tokens = 0

    def mark(self, name: str) -> None:
        if self.enabled:
            torch.accelerator.synchronize()
            self._marks[name] = time.perf_counter()
            if torch.accelerator.is_available():
                acc = torch.accelerator.current_accelerator()
                # torch.accelerator.memory_allocated() may raise on backends
                # whose allocator is not a c10::CachingDeviceAllocator (e.g.
                # Ascend NPU, where torch_npu registers its own
                # NPUCachingAllocator). Fall back to the backend-native API
                # via torch.<device_type>.  This assumes the backend
                # package (e.g. torch_npu) has already been imported by the
                # environment so that torch.<device_type> is populated.
                try:
                    mem_bytes = torch.accelerator.memory_allocated()
                except RuntimeError:
                    if acc is None:
                        root_logger.debug(
                            "accelerator is None, skipping memory tracking"
                        )
                        return
                    backend = getattr(torch, acc.type, None)
                    if backend is None or not hasattr(backend, "memory_allocated"):
                        root_logger.debug(
                            "no backend-native memory_allocated for %s, skipping",
                            acc.type,
                        )
                        return
                    root_logger.debug(
                        "using backend-native memory_allocated for %s", acc.type
                    )
                    mem_bytes = backend.memory_allocated()
                self._memory[name] = mem_bytes / (1024**2)

    def mark_value(self, name: str, value: float) -> None:
        if self.enabled:
            self._marks[name] = value

    def now(self) -> float | None:
        if not self.enabled:
            return None
        torch.accelerator.synchronize()
        return time.perf_counter()

    def add_microbatch(self, document_ids: torch.Tensor | None = None) -> None:
        """Sum the phases of the most recently completed microbatch."""
        if not self.enabled:
            return
        m = self._marks
        if document_ids is not None:
            self._num_tokens += int((document_ids != -1).sum().item())
        phases = {
            "queue_ms": m["queue"] - m["fetch_start"],
            "h2d_ms": m["fetch"] - m["pre_h2d"],
            "fetch_ms": m["fetch"] - m["fetch_start"],
            "fwd_ms": m["fwd"] - m["fetch"],
            "bwd_ms": (m["backward"] if "backward" in m else m["pre_clip"]) - m["fwd"],
        }
        for key, seconds in phases.items():
            self._microbatch_ms[key] = (
                self._microbatch_ms.get(key, 0.0) + seconds * 1000
            )

    def profile(self, num_tokens: int | None = None) -> dict | None:
        """Return per-rank timings and sampled allocated memory."""
        if not self.enabled:
            return None
        m = self._marks
        # Retain support for a single set of marks for standalone timer callers.
        if not self._microbatch_ms:
            self.mark_value("fetch_start", m["start"])
            self.add_microbatch()
        if num_tokens is None:
            num_tokens = self._num_tokens
        step_ms = (m["opt"] - m["start"]) * 1000
        result: dict = {
            **self._microbatch_ms,
            "clip_ms": (m["bwd"] - m["pre_clip"]) * 1000,
            "opt_ms": (m["opt"] - m["bwd"]) * 1000,
            "step_ms": step_ms,
            "tokens_per_s": num_tokens / (step_ms / 1000) if step_ms > 0 else 0.0,
            "fetch_frac": self._microbatch_ms["fetch_ms"] / step_ms
            if step_ms > 0
            else 0.0,
        }
        if self._memory:
            result["memory_mb"] = dict(self._memory)
        return result


warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)
MIN_STEP_PCT = 0.25

# Bound circuit-breaker detection latency without synchronizing every batch.
_RECOVERY_SYNC_INTERVAL = 50

# Bound rank skew before the validation metrics reduction.
_VAL_SYNC_INTERVAL = 50

# Training state is fp32 whatever the frozen weights are stored in. The default
# is `model.dtype`, which just takes the first floating parameter it finds, so
# precasting a frozen head could silently make the whole load bf16.
_CHECKPOINT_FLOAT_DTYPE = torch.float32


def _should_sync_recovery(
    step: int,
    total_steps: int,
    *,
    will_stop: bool = False,
) -> bool:
    return (
        will_stop
        or step == total_steps
        or (_RECOVERY_SYNC_INTERVAL > 0 and step % _RECOVERY_SYNC_INTERVAL == 0)
    )


class TrainerConfig(NamedTuple):
    lr: float
    num_epochs: int
    save_path: str
    resume_from_checkpoint: bool = False
    train_call_kwargs: dict | None = None
    val_call_kwargs: dict | None = None
    optimizer: Literal["adamw", "muon"] = "adamw"
    optimizer_implementation: Literal["fused", "eager"] = "fused"
    weight_decay: float = 0.01
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_weight_decay: float = 0.1
    muon_ns_steps: int = 5
    muon_adjust_lr_fn: str = "match_rms_adamw"
    muon_fsdp_whole_matrix: bool = False
    scheduler_type: Literal["linear", "cosine", "none"] = "linear"
    scheduler_warmup_steps: int | None = None
    scheduler_warmup_ratio: float | None = None
    scheduler_total_steps: int | None = None
    scheduler_num_cosine_cycles: float = 0.5
    checkpoint_freq: float = 1
    save_best: bool = False
    hidden_states_dtype: torch.dtype = torch.bfloat16
    log_freq: int = 1
    fsdp_shard: bool = False
    fsdp_replicate_frozen: bool = False
    gradient_checkpointing: bool = False
    max_steps: int | None = None
    gradient_accumulation_steps: int = 1
    total_seq_len: int = 8192


def _optimizer_steps_per_epoch(num_batches: int, accum: int) -> int:
    """Number of optimizer steps taken in one epoch under gradient accumulation.

    Each optimizer step consumes ``accum`` microbatches; the trailing partial
    window (``num_batches % accum`` microbatches) is dropped. Single source of
    truth for the drop-remainder policy.
    """
    return num_batches // accum


def _resolve_scheduler_steps(
    config: TrainerConfig,
    train_loader_len: int,
) -> tuple[int, int]:
    """Resolve ``(warmup_steps, total_steps)`` for the LR scheduler.

    Explicit ``scheduler_warmup_steps`` wins; otherwise ``scheduler_warmup_ratio``
    (a fraction of total steps, validated to ``[0, 1]``) is used; otherwise the
    default of 1% of the resolved total steps. ``scheduler_total_steps`` defaults
    to ``max_steps`` when set, else ``num_epochs`` times the number of complete
    accumulation windows per epoch.
    """
    steps_per_epoch = _optimizer_steps_per_epoch(
        train_loader_len, config.gradient_accumulation_steps
    )
    default_total_steps = config.num_epochs * steps_per_epoch
    # max_steps bounds the training loop, so the LR schedule must decay over the
    # same horizon; otherwise the LR endpoint is never reached.
    if config.max_steps is not None:
        default_total_steps = config.max_steps
    if config.scheduler_total_steps is not None:
        scheduler_total_steps = config.scheduler_total_steps
        if config.gradient_accumulation_steps > 1:
            warnings.warn(
                "--scheduler-total-steps is measured in optimizer steps and is not "
                "divided by --gradient-accumulation-steps; pass the intended number "
                "of optimizer updates.",
                stacklevel=2,
            )
    else:
        scheduler_total_steps = default_total_steps

    if config.scheduler_warmup_steps is not None:
        scheduler_warmup_steps = config.scheduler_warmup_steps
        if config.scheduler_warmup_ratio is not None:
            warnings.warn(
                "Both scheduler_warmup_steps and scheduler_warmup_ratio are set; "
                "using scheduler_warmup_steps.",
                stacklevel=2,
            )
    elif config.scheduler_warmup_ratio is not None:
        if not 0 <= config.scheduler_warmup_ratio <= 1:
            raise ValueError("scheduler_warmup_ratio must be between 0 and 1.")
        scheduler_warmup_steps = int(
            scheduler_total_steps * config.scheduler_warmup_ratio
        )
    else:
        scheduler_warmup_steps = scheduler_total_steps // 100

    return scheduler_warmup_steps, scheduler_total_steps


class Trainer:
    def __init__(
        self,
        model: SpeculatorModel,
        config: TrainerConfig,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ):
        self.model = model
        self.config = config
        self.local_rank = get_local_rank()
        self.rank = get_rank()
        self.train_loader = train_loader
        self.val_loader = val_loader

        if config.total_seq_len < 1:
            raise ValueError(f"total_seq_len must be >= 1, got {config.total_seq_len}.")
        accum = config.gradient_accumulation_steps
        if accum < 1:
            raise ValueError(f"gradient_accumulation_steps must be >= 1, got {accum}.")
        if _optimizer_steps_per_epoch(len(train_loader), accum) == 0:
            raise ValueError(
                f"gradient_accumulation_steps={accum} exceeds the number of "
                f"batches per epoch ({len(train_loader)}); no optimizer step would "
                "ever run. Lower gradient_accumulation_steps or add more data."
            )
        self.is_distributed = is_distributed()
        self.resume_from_checkpoint = config.resume_from_checkpoint
        acc = torch.accelerator.current_accelerator()
        self.device_type = acc.type if acc is not None else "cuda"
        checkpointer_class: type[BaseCheckpointer] = (
            DistributedCheckpointer
            if self.is_distributed and config.fsdp_shard
            else SingleGPUCheckpointer
        )
        self.checkpointer: BaseCheckpointer = checkpointer_class(self.config.save_path)

        self.setup_trainer()
        self.setup_model()
        self.setup_optimizer()

    def _training_state_path(self, epoch: int) -> Path:
        return self.checkpointer.path / str(epoch) / "training_state.json"

    def _save_training_state(self, epoch: int, local_step: int) -> None:
        if not self.is_distributed or dist.get_rank() == 0:
            state = {
                "epoch": epoch,
                "local_step": local_step,
                "global_step": self.global_step,
                "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
            }
            p = self._training_state_path(epoch)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(state))

    def _load_training_state(self) -> dict:
        epoch = self.checkpointer.previous_epoch
        p = self._training_state_path(epoch)
        if p.exists():
            try:
                return json.loads(p.read_text())
            except json.JSONDecodeError as e:
                root_logger.warning(f"Failed to decode training state {p}: {e}")
            except (FileNotFoundError, PermissionError, OSError) as e:
                root_logger.warning(f"Failed to read training state {p}: {e}")
        return {}

    def setup_trainer(self):
        if self.checkpointer.previous_epoch != -1:
            root_logger.info(f"Found checkpoint at {self.checkpointer.prev_path}.")
            self.current_epoch = self.checkpointer.previous_epoch + 1
            if self.resume_from_checkpoint:
                # Check if this was a mid-epoch checkpoint — if so, resume
                # from within that epoch rather than jumping to the next one.
                state = self._load_training_state()
                # Accumulation windows are aligned to the saved microbatch index, so
                # resuming with a different accum would misalign them; reject it.
                saved_accum = state.get("gradient_accumulation_steps", 1)
                if state and saved_accum != self.config.gradient_accumulation_steps:
                    raise ValueError(
                        "Cannot resume: checkpoint was trained with "
                        f"gradient_accumulation_steps={saved_accum}, but this run "
                        f"uses {self.config.gradient_accumulation_steps}. "
                        "They must match to resume."
                    )
                is_mid_epoch = (
                    state
                    and state.get("epoch") == self.checkpointer.previous_epoch
                    and state.get("local_step", 0) > 0  # 0 means end-of-epoch
                )
                if is_mid_epoch:
                    # Resume within the same epoch from the exact step.
                    self.current_epoch = state["epoch"]
                    self._resume_local_step = state["local_step"]
                    self._resume_global_step = state.get("global_step", 0)
                    root_logger.info(
                        f"Resuming mid-epoch from epoch={self.current_epoch} "
                        f"local_step={self._resume_local_step} "
                        f"global_step={self._resume_global_step}."
                    )
                else:
                    # End-of-epoch or no state — advance to next epoch.
                    self._resume_local_step = 0
                    resume_global = state.get("global_step", 0) if state else 0
                    self._resume_global_step = resume_global
                    root_logger.info(
                        f"Resuming training on epoch {self.current_epoch}."
                    )
            else:
                root_logger.warning(
                    "`resume_from_checkpoint` is False, starting "
                    "training from scratch. This will overwrite the "
                    f"existing checkpoints in {self.checkpointer.path}."
                )
                self.current_epoch = 0
                self._resume_local_step = 0
                self._resume_global_step = 0
        else:
            root_logger.info(
                "No previous training checkpoint found in "
                f"'{self.checkpointer.path}'. Starting fresh training run."
            )
            self.current_epoch = 0
            self._resume_local_step = 0
            self._resume_global_step = 0
        self.global_step = self._resume_global_step
        self.best_val_loss = float("inf")

        if self.resume_from_checkpoint and self.checkpointer.previous_epoch != -1:
            saved = self.checkpointer.load_best_val_loss()
            if saved is not None:
                self.best_val_loss = saved
                root_logger.info(
                    f"Restored best_val_loss={self.best_val_loss:.6f} from checkpoint"
                )

    def _precast_frozen_linear_weights(self):
        """Store frozen linear weights in the autocast dtype.

        Trainable weights keep their fp32 master copy.
        """
        if self.is_distributed and self.config.fsdp_shard:
            # FSDP2 all-gathers in the autocast dtype, and one parameter
            # group must share a single original dtype.
            return

        dtype = self.config.hidden_states_dtype
        converted = 0
        for module in self.model.modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            for name in ("weight", "bias"):
                param = getattr(module, name, None)
                if (
                    param is None
                    or param.requires_grad
                    or not param.is_floating_point()
                    or param.dtype == dtype
                ):
                    continue
                param.data = param.data.to(dtype)
                converted += param.numel()
        if converted:
            root_logger.info(f"Cast {converted:,} frozen linear parameters to {dtype}")

    def setup_model(self):
        # Verify model is compatible with training infrastructure
        SpeculatorModel.verify_training_compatible(self.model)

        # Must run before wrapping or checkpoint load; both read the dtype
        # the parameters already have.
        self._precast_frozen_linear_weights()

        # Enable gradient checkpointing BEFORE FSDP/DDP wrapping to save
        # activation memory at the cost of recomputation during backward.
        # Each decoder layer's forward is checkpointed: only the layer input
        # is saved for backward; intermediate activations (MLP, attention)
        # are recomputed. Saves ~10 GB for 5-layer DSpark with 32K seq.
        if self.config.gradient_checkpointing:
            if not self.model.supports_gradient_checkpointing:
                raise ValueError(
                    f"{type(self.model).__name__} does not support "
                    "gradient checkpointing"
                )
            self.model.gradient_checkpointing_enable()
            root_logger.info("Gradient checkpointing enabled")

        load_checkpoint = (
            self.resume_from_checkpoint and self.checkpointer.previous_epoch != -1
        )

        if not self.is_distributed:
            self.model.to(self.local_rank)  # type: ignore[arg-type]
            if load_checkpoint:
                self.checkpointer.load_model_state_dict(
                    self.model, float_dtype=_CHECKPOINT_FLOAT_DTYPE
                )
            return

        if self.config.fsdp_shard:
            self._setup_model_fsdp(load_checkpoint)
        else:
            self._setup_model_ddp(load_checkpoint)

    def _setup_model_fsdp(self, load_checkpoint: bool):
        """Wrap the model with FSDP, then restore or broadcast its weights."""
        # Capture full state dict on rank 0 before FSDP sharding
        full_state_dict = {}
        if not load_checkpoint and dist.get_rank() == 0:
            full_state_dict = self.model.state_dict()

        apply_fully_sharded(
            self.model,
            param_dtype=self.config.hidden_states_dtype,
            replicate_frozen=self.config.fsdp_replicate_frozen,
        )

        if load_checkpoint:
            self.checkpointer.load_model_state_dict(
                self.model, float_dtype=_CHECKPOINT_FLOAT_DTYPE
            )
        else:
            # Broadcast full state dict from rank 0 to all ranks
            set_model_state_dict(
                self.model,
                full_state_dict,
                options=StateDictOptions(
                    full_state_dict=True,
                    broadcast_from_rank0=True,
                    strict=False,
                ),
            )
            del full_state_dict
            dist.barrier()

    def _setup_model_ddp(self, load_checkpoint: bool):
        self.model.to(self.local_rank)  # type: ignore[arg-type]

        if load_checkpoint:
            if dist.get_rank() == 0:
                self.checkpointer.load_model_state_dict(
                    self.model, float_dtype=_CHECKPOINT_FLOAT_DTYPE
                )
        else:
            # Fresh init: broadcast rank 0's random initialization to all ranks
            for param in self.model.parameters():
                dist.broadcast(param.data, src=0)
            dist.barrier()

        # DDP constructor broadcasts rank 0's params to all ranks
        self.model = DistributedDataParallel(self.model)  # type: ignore[assignment]

    def setup_optimizer(self):
        # Setup optimizer(s). The "muon" option returns two optimizers (Muon for the
        # 2D weight matrices, AdamW for everything else); "adamw" returns a single one.
        self.optimizers = build_optimizers(self.model, self.config)
        last_epoch = -1
        if self.resume_from_checkpoint and self.checkpointer.previous_epoch != -1:
            self.checkpointer.load_optimizer_state_dict(
                self.model, self.optimizers, float_dtype=_CHECKPOINT_FLOAT_DTYPE
            )
            last_epoch = self.checkpointer.previous_epoch

        # Setup scheduler(s) — one per optimizer so each optimizer's base LR (e.g.
        # Muon's higher LR vs AdamW's) is warmed up / decayed independently.
        if self.config.scheduler_type == "none":
            self.schedulers: list[torch.optim.lr_scheduler.LRScheduler] = []
            return

        scheduler_warmup_steps, scheduler_total_steps = _resolve_scheduler_steps(
            self.config, len(self.train_loader)
        )

        def make_scheduler(opt: torch.optim.Optimizer):
            if self.config.scheduler_type == "linear":
                return get_linear_schedule_with_warmup(
                    opt,
                    num_warmup_steps=scheduler_warmup_steps,
                    num_training_steps=scheduler_total_steps,
                    last_epoch=last_epoch,
                )
            return get_cosine_schedule_with_warmup(
                opt,
                num_warmup_steps=scheduler_warmup_steps,
                num_training_steps=scheduler_total_steps,
                num_cycles=self.config.scheduler_num_cosine_cycles,
                last_epoch=last_epoch,
            )

        self.schedulers = [make_scheduler(opt) for opt in self.optimizers]

        if self.resume_from_checkpoint and self.checkpointer.previous_epoch != -1:
            self.checkpointer.load_scheduler_state_dict(self.schedulers)

    def _maybe_no_sync(self, is_boundary: bool):
        """Skip gradient synchronization on non-boundary accumulation micro-steps.

        DDP uses its ``no_sync`` context. FSDP2 toggles gradient synchronization on
        the root ``FSDPModule`` (recursing into child FSDP modules) and returns a
        no-op context. Disabling FSDP2 synchronization retains unsharded gradients
        until the boundary and can therefore increase peak memory. A raw single-GPU
        module always returns a no-op context.
        """
        if isinstance(self.model, FSDPModule):
            self.model.set_requires_gradient_sync(is_boundary)
            return contextlib.nullcontext()
        if isinstance(self.model, DistributedDataParallel) and not is_boundary:
            return self.model.no_sync()
        return contextlib.nullcontext()

    def _maybe_save_step_checkpoint(
        self,
        epoch: int,
        local_step: int,
        opt_steps_per_epoch: int,
        step_interval: int | None,
    ) -> None:
        """Save a mid-epoch checkpoint at the configured optimizer-step cadence.

        Cadence is measured in optimizer steps so it aligns with accumulation-window
        boundaries; saves too close to the end of the epoch are skipped. ``local_step``
        (a microbatch index on a window boundary) is what gets persisted, so resume
        lands on a fresh window start.
        """
        if step_interval is None or self.config.save_best:
            return
        opt_step = local_step // self.config.gradient_accumulation_steps
        if (
            opt_step % step_interval == 0
            and opt_steps_per_epoch - opt_step >= step_interval * MIN_STEP_PCT
            # Avoid saving back to back at the end of each epoch
        ):
            self.maybe_save_checkpoint(epoch, local_step=local_step)

    def _optimizers_zero_grad(self):
        for opt in self.optimizers:
            opt.zero_grad()

    @staticmethod
    def _collect_fsdp_param_groups(state: object) -> list[object]:
        """Collect FSDP2 param groups across v2.9 singular and v2.14 plural states."""
        groups = getattr(state, "_fsdp_param_groups", None)
        if groups is not None:
            return list(groups)
        single_group = getattr(state, "_fsdp_param_group", None)
        return [single_group] if single_group is not None else []

    @staticmethod
    def _clear_fsdp_param_grads(fsdp_param: Any) -> None:
        """Clear accumulated FSDP2 unsharded grads across PyTorch 2.9-2.15."""
        grad_desc = getattr(type(fsdp_param), "unsharded_accumulated_grad", None)
        if isinstance(grad_desc, property):
            if grad_desc.fset is not None:
                fsdp_param.unsharded_accumulated_grad = None
        else:
            inst_dict = getattr(fsdp_param, "__dict__", ())
            if grad_desc is not None or "unsharded_accumulated_grad" in inst_dict:
                fsdp_param.unsharded_accumulated_grad = None
        unsharded_param = getattr(fsdp_param, "_unsharded_param", None)
        if unsharded_param is not None:
            unsharded_param.grad = None

    def _discard_window_gradients(self) -> None:
        """Clear optimizer and FSDP2 no_sync gradients for a rejected window."""
        self._optimizers_zero_grad()
        if not isinstance(self.model, FSDPModule):
            return
        reset_iter_state = getattr(self.model, "reset_iter_state", None)
        if callable(reset_iter_state):
            reset_iter_state()
        seen_groups: set[int] = set()
        for module in self.model.modules():
            if not isinstance(module, FSDPModule):
                continue
            state = module._get_fsdp_state()  # noqa: SLF001
            for group in self._collect_fsdp_param_groups(state):
                if id(group) in seen_groups:
                    continue
                seen_groups.add(id(group))
                for fsdp_param in getattr(group, "fsdp_params", ()):
                    self._clear_fsdp_param_grads(fsdp_param)

    def _optimizers_step(self):
        for opt in self.optimizers:
            opt.step()

    def _schedulers_step(self):
        for scheduler in self.schedulers:
            scheduler.step()

    def _any_rank_nonfinite(self, loss: torch.Tensor) -> bool:
        """Return whether loss is non-finite on this or any rank."""
        is_bad = not bool(torch.isfinite(loss).all().item())
        if self.is_distributed:
            flag = torch.tensor(
                1 if is_bad else 0, dtype=torch.int64, device=loss.device
            )
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            return bool(flag.item() > 0)
        return is_bad

    def _log_step_metrics(
        self,
        timer: _StepTimer,
        accumulated: dict[str, torch.Tensor],
        accum: int,
        grad_norm: torch.Tensor | None,
        current_lrs: dict[str, float],
        epoch: int,
    ) -> dict[str, torch.Tensor]:
        if not timer.enabled:
            return accumulated
        profile = timer.profile()
        if self.is_distributed:
            accumulated = _all_reduce_metrics(accumulated)
        metrics = {k: v.item() for k, v in accumulated.items()}
        world_size = dist.get_world_size() if self.is_distributed else 1
        metrics = normalize_counted_metrics(metrics, world_size, num_batches=accum)
        if grad_norm is not None:
            norm_tensor = (
                grad_norm.full_tensor()
                if hasattr(grad_norm, "full_tensor")
                else grad_norm
            )
            metrics["grad_norm"] = float(norm_tensor.detach().item())
        lr_info = (
            current_lrs if len(current_lrs) > 1 else next(iter(current_lrs.values()))
        )
        metric_logger.info(
            {
                "train": metrics,
                "profile": profile,
                "epoch": epoch,
                "lr": lr_info,
                "global_step": self.global_step,
            },
            extra={"step": self.global_step},
        )
        return accumulated

    def _finish_optimizer_boundary(
        self,
        epoch: int,
        local_step: int,
        opt_steps_per_epoch: int,
        step_interval: int | None,
        step_callback: Callable[[], None] | None,
    ) -> bool:
        """Advance step counter, run callback, enforce max_steps, and checkpoint."""
        self.global_step += 1
        if step_callback is not None:
            step_callback()
        if (
            self.config.max_steps is not None
            and self.global_step >= self.config.max_steps
        ):
            return True
        self._maybe_save_step_checkpoint(
            epoch,
            local_step,
            opt_steps_per_epoch,
            step_interval,
        )
        return False

    def _prepare_resume_skip(self, epoch: int) -> tuple[int, int]:
        """Return completed microbatches and how many the loader must discard."""
        skip_steps = 0
        if epoch == getattr(self, "current_epoch", epoch):
            skip_steps = getattr(self, "_resume_local_step", 0)
            # Only skip once — clear after use.
            self._resume_local_step = 0

        # Fast-skip: slice the sampler's pre-generated batch list so we never
        # call __getitem__ (and thus never call vLLM) for skipped batches.
        sampler = self.train_loader.batch_sampler
        can_skip_batches = hasattr(sampler, "_generate_batches") and hasattr(
            sampler, "_cached_generated_batches"
        )
        batches_to_discard = skip_steps
        if skip_steps > 0 and can_skip_batches:
            batches_to_discard = 0
            all_batches = sampler._generate_batches(epoch)  # type: ignore[union-attr]  # noqa: SLF001
            remaining = all_batches[skip_steps:]
            # Temporarily override the sampler cache with the sliced list.
            sampler._cached_generated_batches = (  # type: ignore[union-attr]  # noqa: SLF001
                epoch,
                remaining,
            )
            root_logger.info(
                f"Fast-skipping {skip_steps} batches via sampler slice "
                f"(no vLLM calls for skipped batches). "
                f"epoch={epoch}, global_step={self.global_step}."
            )
        elif skip_steps > 0:
            root_logger.warning(
                "Sampler lacks fast-skip API; resume will replay "
                f"{skip_steps} batches from the start of the epoch."
            )
        return skip_steps, batches_to_discard

    def train_epoch(
        self,
        epoch: int,
        *,
        step_callback: Callable[[], None] | None = None,
    ):
        self.model.train()
        if hasattr(self.train_loader.batch_sampler, "set_epoch"):
            self.train_loader.batch_sampler.set_epoch(epoch)  # type: ignore[union-attr]

        # Capture full-epoch step count before any resume fast-skip mutation.
        num_steps = len(self.train_loader)

        # Determine how many batches to skip for mid-epoch resume.
        skip_steps, batches_to_discard = self._prepare_resume_skip(epoch)

        train_loader = self.train_loader
        accum = self.config.gradient_accumulation_steps
        loss_denominator = self.config.total_seq_len * accum
        opt_steps_per_epoch = _optimizer_steps_per_epoch(num_steps, accum)
        # Sub-epoch checkpoint cadence is measured in optimizer steps so it aligns
        # with accumulation-window boundaries (microbatch counts would rarely match).
        step_interval = (
            max(1, round(opt_steps_per_epoch * self.config.checkpoint_freq))
            if self.config.checkpoint_freq < 1
            else None
        )
        # Last microbatch index that completes a full accumulation window; any
        # trailing microbatches that can't fill a window are dropped.
        last_boundary = opt_steps_per_epoch * accum
        timer = _StepTimer()
        recovery = BatchRecoveryCoordinator("training")
        remaining_steps = max(0, last_boundary - skip_steps)
        progress = tqdm(
            total=remaining_steps, desc=f"Epoch {epoch}", disable=self.rank != 0
        )
        accumulated: dict[str, torch.Tensor] = {}
        window_nonfinite = False
        batches = iter(
            islice(
                train_loader, batches_to_discard, batches_to_discard + remaining_steps
            )
        )
        for local_step_rel in range(1, remaining_steps + 1):
            # local_step is 1-based index into the *full* epoch (not the slice).
            local_step = local_step_rel + skip_steps
            is_window_start = (local_step - 1) % accum == 0
            is_boundary = local_step % accum == 0
            if is_window_start:
                timer.reset(self.global_step % self.config.log_freq == 0)
                timer.mark("start")
                accumulated.clear()
                window_nonfinite = False
                self._optimizers_zero_grad()
            timer.mark("fetch_start")
            batch = next(batches)
            will_stop = (
                is_boundary
                and self.config.max_steps is not None
                and self.global_step + 1 >= self.config.max_steps
            )
            timer.mark("queue")
            recovery.consume(
                batch,
                synchronize=_should_sync_recovery(
                    local_step_rel,
                    remaining_steps,
                    will_stop=will_stop,
                ),
            )
            if not window_nonfinite:
                timer.mark("pre_h2d")
                gpu_batch = {
                    k: v.to(self.local_rank, non_blocking=True)
                    if isinstance(v, torch.Tensor)
                    else v
                    for k, v in batch.items()
                }
                timer.mark("fetch")
                # DDP requires both forward and backward inside no_sync.
                with self._maybe_no_sync(is_boundary):
                    with torch.autocast(
                        self.device_type, dtype=self.config.hidden_states_dtype
                    ):
                        _draft_tokens, loss, metrics = self.model(
                            **gpu_batch, **(self.config.train_call_kwargs or {})
                        )
                    timer.mark("fwd")
                    nonfinite_step = self._any_rank_nonfinite(loss)
                    if nonfinite_step:
                        window_nonfinite = True
                        loss_desc = (
                            f"{loss.detach().item():.6g}"
                            if loss.numel() == 1
                            else f"shape={tuple(loss.shape)}"
                        )
                        root_logger.warning(
                            "Skipping step %d (epoch %d): non-finite loss (%s)",
                            self.global_step,
                            epoch,
                            loss_desc,
                        )
                        del _draft_tokens, loss, metrics
                        self._discard_window_gradients()
                    else:
                        # Scale loss down for numerical stability
                        # Note: FSDP/DDP will take mean of grads during backward
                        (loss / loss_denominator).backward()

            if window_nonfinite:
                progress.update(1)
                if is_boundary and self._finish_optimizer_boundary(
                    epoch,
                    local_step,
                    opt_steps_per_epoch,
                    step_interval,
                    step_callback,
                ):
                    break
                continue

            timer.mark("backward")
            # pre_clip remains separate so token counting and metric aggregation
            # are excluded from the clipping measurement.
            timer.add_microbatch(gpu_batch["document_ids"])
            metrics["error_records_sum"] = torch.full(
                (), batch["error_records"], dtype=torch.int64, device=loss.device
            )
            metrics["error_records_total"] = torch.full(
                (),
                int(self.rank == 0),
                dtype=torch.int64,
                device=loss.device,
            )
            _accumulate_metrics(accumulated, metrics)
            progress.update(1)

            if not is_boundary:
                continue

            timer.mark("pre_clip")
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 1.0, error_if_nonfinite=True
            )
            timer.mark("bwd")
            self._optimizers_step()
            current_lrs = {
                type(opt).__name__: opt.param_groups[0]["lr"] for opt in self.optimizers
            }
            self._schedulers_step()
            timer.mark("opt")

            accumulated = self._log_step_metrics(
                timer, accumulated, accum, grad_norm, current_lrs, epoch
            )
            if self._finish_optimizer_boundary(
                epoch,
                local_step,
                opt_steps_per_epoch,
                step_interval,
                step_callback,
            ):
                break

        progress.close()

    def _maybe_val_sync(self, batch_index: int) -> None:
        if not self.is_distributed or _VAL_SYNC_INTERVAL <= 0:
            return
        if batch_index > 0 and batch_index % _VAL_SYNC_INTERVAL == 0:
            dist.barrier()

    @torch.no_grad()
    def val_epoch(self, epoch: int) -> dict[str, float] | None:
        if self.val_loader is None:
            return None
        self.model.eval()
        # Leave the validation sampler on its initial epoch. Re-packing the val
        # split every epoch changes the per-batch averaging, so loss_epoch would
        # move for an unchanged model and checkpoint_best would compare epochs on
        # different batches.
        val_loader = self.val_loader
        if self.rank == 0:
            val_loader = tqdm(val_loader, desc=f"Epoch {epoch}")  # type: ignore[assignment]

        accumulated: dict[str, torch.Tensor] = {}
        num_batches = len(val_loader)
        recovery = BatchRecoveryCoordinator("validation")
        for i, batch in enumerate(val_loader):
            self._maybe_val_sync(i)
            recovery.consume(
                batch,
                synchronize=_should_sync_recovery(i, num_batches - 1),
            )
            gpu_batch = {
                k: v.to(self.local_rank, non_blocking=True)
                if isinstance(v, torch.Tensor)
                else v
                for k, v in batch.items()
            }

            with torch.autocast(
                self.device_type, dtype=self.config.hidden_states_dtype
            ):
                _draft_tokens, _loss, metrics = self.model(
                    **gpu_batch, **(self.config.val_call_kwargs or {})
                )

            _accumulate_metrics(accumulated, metrics)

        val_metrics: dict[str, float] = {}
        if accumulated:
            if self.is_distributed:
                accumulated = _all_reduce_metrics(accumulated)
            val_metrics = {k: v.item() for k, v in accumulated.items()}

        world_size = dist.get_world_size() if self.is_distributed else 1
        val_metrics = normalize_counted_metrics(
            val_metrics, world_size, num_batches=num_batches
        )
        val_metrics = {f"{k}_epoch": v for k, v in val_metrics.items()}

        metric_logger.info(
            {"val": val_metrics, "epoch": epoch}, extra={"step": self.global_step}
        )

        return val_metrics

    def maybe_save_checkpoint(
        self, epoch: int | str, local_step: int = 0, *, force: bool = False
    ) -> bool:
        if (
            not force
            and epoch != "interrupted"
            and (
                self.config.save_best
                or (
                    self.config.checkpoint_freq >= 1
                    and isinstance(epoch, int)
                    and epoch != 0
                    and (epoch + 1) % self.config.checkpoint_freq != 0
                )
            )
        ):
            return False

        root_logger.info(f"Saving checkpoint to {self.checkpointer.path / str(epoch)}")
        self.checkpointer.save_checkpoint(self.model, self.optimizers, epoch)
        if self.schedulers:
            self.checkpointer.save_scheduler_state_dict(self.schedulers, epoch)
        if isinstance(epoch, int):
            self._save_training_state(epoch, local_step)
            # Create a human-readable symlink for checkpoint readability.
            # e.g. epoch0_step16626 -> 0/ (mid) or epoch0_end -> 0/ (end)
            if not self.is_distributed or dist.get_rank() == 0:
                ckpt_dir = self.checkpointer.path
                suffix = f"step{local_step}" if local_step > 0 else "end"
                link_name = ckpt_dir / f"epoch{epoch}_{suffix}"
                target = Path(str(epoch))  # relative symlink
                # Remove any previous link for this epoch
                for old in ckpt_dir.glob(f"epoch{epoch}_*"):
                    if old.is_symlink():
                        old.unlink()
                link_name.symlink_to(target)
        root_logger.info(f"Checkpoint saved to {self.checkpointer.path / str(epoch)}")
        return True

    def maybe_update_best(
        self,
        epoch: int,
        val_metrics: dict | None,
        *,
        checkpoint_saved: bool | None = None,
    ):
        if val_metrics is None or "loss_epoch" not in val_metrics:
            return
        if val_metrics["loss_epoch"] >= self.best_val_loss:
            return

        if self.config.save_best:
            self.checkpointer.save_checkpoint(self.model, self.optimizers, epoch)
            if self.schedulers:
                self.checkpointer.save_scheduler_state_dict(self.schedulers, epoch)
            # maybe_save_checkpoint returns early when save_best is set, so the
            # end-of-epoch cursor has to be written here or resume restarts at 0.
            self._save_training_state(epoch, local_step=0)
        elif checkpoint_saved is not None:
            if not checkpoint_saved:
                return
        elif self.config.checkpoint_freq >= 1 and not (
            epoch == 0 or (epoch + 1) % int(self.config.checkpoint_freq) == 0
        ):
            return

        self.best_val_loss = val_metrics["loss_epoch"]
        self.checkpointer.save_val_metrics(epoch, val_metrics)
        self.checkpointer.update_best_symlink(epoch)
        root_logger.info(
            f"Updated checkpoint_best -> {epoch} (loss_epoch={self.best_val_loss:.6f})"
        )
        if self.config.save_best:
            self.checkpointer.cleanup_keep_only_best(best_epoch=epoch)

    @with_graceful_shutdown()
    def run_training(self):
        n_epochs = self.config.num_epochs
        for epoch in range(self.current_epoch, n_epochs):
            root_logger.info(f"Training epoch {epoch + 1}/{n_epochs} started")
            self.train_epoch(epoch)
            root_logger.info(f"Training epoch {epoch + 1}/{n_epochs} completed")

            if self.is_distributed:
                dist.barrier()

            force_final = epoch == n_epochs - 1 and not self.config.save_best
            epoch_saved = self.maybe_save_checkpoint(epoch, force=force_final)

            if self.is_distributed:
                dist.barrier()

            val_metrics = None

            if self.val_loader is None:
                root_logger.warning("No val loader, skipping validation epoch")
            else:
                root_logger.info(f"Validation epoch {epoch + 1}/{n_epochs} started")
                val_metrics = self.val_epoch(epoch)
                root_logger.info(f"Validation epoch {epoch + 1}/{n_epochs} completed")

            if self.is_distributed:
                dist.barrier()

            if force_final and epoch_saved and val_metrics is not None:
                self.checkpointer.save_val_metrics(epoch, val_metrics)
            self.maybe_update_best(epoch, val_metrics, checkpoint_saved=epoch_saved)

            if self.is_distributed:
                dist.barrier()

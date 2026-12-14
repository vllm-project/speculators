import functools
import json
import logging
import os
import shutil
from abc import abstractmethod
from pathlib import Path

import torch
import torch.distributed as dist
import torch.utils._pytree as pytree
from safetensors import safe_open
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.nn.parallel import DistributedDataParallel
from transformers.modeling_utils import PreTrainedModel

from speculators.train.distributed import get_rank, is_distributed
from speculators.utils.util import get_current_device

logger = logging.getLogger("speculators")

# Optimizers/schedulers may be a single object (legacy) or a list (e.g. Muon + AdamW).
OptimizerOrList = torch.optim.Optimizer | list[torch.optim.Optimizer]
SchedulerOrList = (
    torch.optim.lr_scheduler.LRScheduler | list[torch.optim.lr_scheduler.LRScheduler]
)


def _as_list(value):
    """Normalize a single object or a list/tuple of objects into a list."""
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _rank0_only(fn):
    """Execute *fn* only on rank 0, then barrier (no-op when not distributed)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        result = None
        if get_rank() == 0:
            result = fn(*args, **kwargs)
        if is_distributed():
            dist.barrier()
        return result

    return wrapper


class BaseCheckpointer:
    """Helper class to save and load checkpoints.

    Checkpoint file structure:
    ../path/
        0/ # epoch number
            model.safetensors
            optimizer_state_dict.pt
            scheduler_state_dict.pt (optional)
        1/
            model.safetensors
            optimizer_state_dict.pt
            scheduler_state_dict.pt (optional)
        ...
    """

    # Checkpoints are written into a hidden staging directory and only promoted
    # to their final epoch directory once every file is on disk. An interrupted
    # save therefore leaves the previous complete checkpoint untouched.
    STAGING_PREFIX = ".staging-"
    PREVIOUS_PREFIX = ".previous-"

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._recover_incomplete_save()
        self.previous_epoch = self._get_previous_epoch()

        if self.previous_epoch != -1:
            self.prev_path: Path | None = self.path / str(self.previous_epoch)
        else:
            self.prev_path = None

    @staticmethod
    def _fsync_file(path: Path) -> None:
        with path.open("rb") as handle:
            os.fsync(handle.fileno())

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        try:
            dir_fd = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(dir_fd)
        except OSError:
            # Some network filesystems reject fsync on directories; the data
            # files are still synced individually.
            pass
        finally:
            os.close(dir_fd)

    def _fsync_checkpoint_tree(self, root: Path) -> None:
        for child in root.rglob("*"):
            if child.is_file() and not child.is_symlink():
                self._fsync_file(child)
        self._fsync_directory(root)

    def staging_path(self, epoch: int | str) -> Path:
        return self.path / f"{self.STAGING_PREFIX}{epoch}"

    def previous_path(self, epoch: int | str) -> Path:
        return self.path / f"{self.PREVIOUS_PREFIX}{epoch}"

    def _recover_incomplete_save(self) -> None:
        """Restore the last complete checkpoint after a crash during promotion.

        A promote renames the live epoch directory to ``.previous-<epoch>`` and
        then the staging directory into place. If the process dies between the
        two renames, the live directory is missing and the previous one holds
        the last good checkpoint, so restore it. Leftover staging directories
        are incomplete and are removed.
        """
        # Every rank must reach the barrier: save_path can be node-local, so
        # only rank 0 may see the recovery directories. Check the rank before
        # the path, or the other ranks return while rank 0 waits.
        if is_distributed() and get_rank() != 0:
            dist.barrier()
            return
        recovered: list[str] = []
        if self.path.exists():
            for child in list(self.path.iterdir()):
                if not child.is_dir() or child.is_symlink():
                    continue
                if child.name.startswith(self.STAGING_PREFIX):
                    shutil.rmtree(child, ignore_errors=True)
                elif child.name.startswith(self.PREVIOUS_PREFIX):
                    epoch = child.name[len(self.PREVIOUS_PREFIX) :]
                    final = self.path / epoch
                    if final.exists():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.replace(final)
                        recovered.append(epoch)
        if recovered:
            self._fsync_directory(self.path)
            logger.warning(
                "Recovered checkpoint(s) %s from an interrupted save.", recovered
            )
        if is_distributed():
            dist.barrier()

    def begin_checkpoint(self, epoch: int | str) -> Path:
        """Return an empty staging directory for *epoch* (rank 0 creates it)."""
        staging = self.staging_path(epoch)
        if not is_distributed() or get_rank() == 0:
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True)
        if is_distributed():
            dist.barrier()
        return staging

    @_rank0_only
    def promote_checkpoint(self, epoch: int | str, staging: Path) -> None:
        """Durably publish a fully written staging directory as *epoch*."""
        final = self.path / str(epoch)
        previous = self.previous_path(epoch)
        self._fsync_checkpoint_tree(staging)
        shutil.rmtree(previous, ignore_errors=True)
        if final.exists():
            final.replace(previous)
        staging.replace(final)
        self._fsync_directory(self.path)
        shutil.rmtree(previous, ignore_errors=True)

    def discard_checkpoint(self, staging: Path) -> None:
        """Drop a staging directory after a failed save (rank 0 only)."""
        if not is_distributed() or get_rank() == 0:
            shutil.rmtree(staging, ignore_errors=True)

    @abstractmethod
    def load_model_state_dict(
        self, model: PreTrainedModel, float_dtype: torch.dtype | None = None
    ):
        raise NotImplementedError

    @abstractmethod
    def load_optimizer_state_dict(
        self,
        model: PreTrainedModel,
        optimizer: OptimizerOrList,
        float_dtype: torch.dtype | None = None,
    ):
        raise NotImplementedError

    def load_scheduler_state_dict(self, scheduler: SchedulerOrList):
        scheduler_path = self.scheduler_path(self.previous_epoch)
        if not scheduler_path.exists():
            return
        loaded = torch.load(scheduler_path, weights_only=True)
        schedulers = _as_list(scheduler)
        loaded_list = loaded if isinstance(loaded, list) else [loaded]
        for sched, state_dict in zip(schedulers, loaded_list, strict=True):
            sched.load_state_dict(state_dict)
            for param_group, lr in zip(
                sched.optimizer.param_groups, sched.get_last_lr(), strict=True
            ):
                param_group["lr"] = lr

    @_rank0_only
    def save_scheduler_state_dict(
        self,
        scheduler: SchedulerOrList,
        epoch: int | str,
        dest: Path | None = None,
    ):
        schedulers = _as_list(scheduler)
        state_dicts = [sched.state_dict() for sched in schedulers]
        # Preserve the legacy single-scheduler format when there is only one.
        payload = state_dicts[0] if len(state_dicts) == 1 else state_dicts
        target = Path(dest) if dest is not None else self.path / str(epoch)
        target.mkdir(parents=True, exist_ok=True)
        torch.save(payload, target / "scheduler_state_dict.pt")

    @abstractmethod
    def save_checkpoint(
        self,
        model: PreTrainedModel,
        optimizer: OptimizerOrList,
        epoch: int | str,
        float_dtype: torch.dtype = torch.bfloat16,
        dest: Path | None = None,
    ):
        raise NotImplementedError

    def _get_previous_epoch(self) -> int:
        if not self.path.exists():
            return -1
        last_checkpoint_num = -1
        for d in self.path.iterdir():
            if d.is_symlink():
                continue  # skip descriptive symlinks like epoch0_step16626
            if d.is_dir():
                if d.name.startswith((self.STAGING_PREFIX, self.PREVIOUS_PREFIX)):
                    continue
                if d.name == "interrupted":
                    logger.warning(
                        f"Found interrupted checkpoint at {d}. "
                        "To resume from it, rename it to an epoch number "
                        "(e.g., 'mv interrupted 5' to resume as epoch 5)."
                    )
                    continue
                try:
                    last_checkpoint_num = max(last_checkpoint_num, int(d.name))
                except ValueError:
                    continue
        return last_checkpoint_num

    def model_path(self, epoch: int | str):
        model_fname = "model.safetensors"
        return self.path / str(epoch) / model_fname

    def optimizer_path(self, epoch: int | str):
        optimizer_fname = "optimizer_state_dict.pt"
        return self.path / str(epoch) / optimizer_fname

    def scheduler_path(self, epoch: int | str):
        scheduler_fname = "scheduler_state_dict.pt"
        return self.path / str(epoch) / scheduler_fname

    def best_path(self) -> Path:
        return self.path / "checkpoint_best"

    def val_metrics_path(self, epoch: int) -> Path:
        return self.path / str(epoch) / "val_metrics.json"

    TRAIN_COMMAND_FILENAME = "train_command.txt"

    def _copy_train_command(self, epoch: int | str, dest: Path | None = None) -> None:
        src = self.path / self.TRAIN_COMMAND_FILENAME
        if src.exists():
            target = Path(dest) if dest is not None else self.path / str(epoch)
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target / self.TRAIN_COMMAND_FILENAME)

    @_rank0_only
    def save_val_metrics(
        self,
        epoch: int,
        val_metrics: dict[str, float],
        dest: Path | None = None,
    ):
        directory = Path(dest) if dest is not None else self.path / str(epoch)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "val_metrics.json"
        temporary = path.with_name(f".{path.name}.tmp")
        with temporary.open("w") as handle:
            handle.write(json.dumps(val_metrics))
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        self._fsync_directory(directory)

    def load_best_val_loss(self) -> float | None:
        best_epoch = self.read_best_epoch()
        if best_epoch is None:
            return None
        p = self.val_metrics_path(best_epoch)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text())
            return float(data["loss_epoch"])
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            return None

    def read_best_epoch(self) -> int | None:
        """Return the epoch that `checkpoint_best` points to."""
        best_path = self.best_path()
        if not best_path.exists() or not best_path.is_symlink():
            return None
        try:
            target = best_path.readlink()
        except OSError:
            return None
        try:
            return int(Path(target).name)
        except ValueError:
            return None

    def load_model_state_dict_for_epoch(
        self, model: PreTrainedModel, epoch: int, float_dtype: torch.dtype | None = None
    ):
        """Temporarily load weights for a specific epoch."""
        old_epoch = self.previous_epoch
        try:
            self.previous_epoch = epoch
            self.load_model_state_dict(model, float_dtype=float_dtype)
        finally:
            self.previous_epoch = old_epoch

    @_rank0_only
    def update_best_symlink(self, epoch: int):
        best_path = self.best_path()
        target = Path(str(epoch))  # relative symlink inside checkpoint root

        if best_path.is_symlink() or best_path.exists():
            if best_path.is_dir() and not best_path.is_symlink():
                shutil.rmtree(best_path)
            else:
                best_path.unlink()

        best_path.symlink_to(target, target_is_directory=True)

    @_rank0_only
    def cleanup_keep_only_best(self, best_epoch: int) -> None:
        """
        Delete all epoch dir. except best_epoch, and keep best_checkpoint symlink.
        """
        keep_dir = self.path / str(best_epoch)
        best_link = self.best_path()

        # Safety checks
        if not keep_dir.exists() or not keep_dir.is_dir():
            raise FileNotFoundError(f"Best epoch dir does not exist: {keep_dir}")

        # Root provenance: run.yaml, train_command.txt, speculators.patch.
        keep_names = {
            self.TRAIN_COMMAND_FILENAME,
            "run.yaml",
            "speculators.patch",
        }

        for child in self.path.iterdir():
            # Keep the symlink itself
            if child == best_link:
                continue

            # Keep the best epoch directory
            if child == keep_dir:
                continue

            if child.name in keep_names:
                continue

            # Delete numbered epoch directories and any other stray dirs/files
            try:
                if child.is_symlink() or child.is_file():
                    child.unlink()
                elif child.is_dir():
                    shutil.rmtree(child)
            except (FileNotFoundError, PermissionError, OSError) as exc:
                raise RuntimeError(f"Failed to delete {child}") from exc


def convert_float_dtype(sd: pytree.PyTree, dtype: torch.dtype) -> pytree.PyTree:
    def convert_fn(x):
        if isinstance(x, torch.Tensor) and x.is_floating_point():
            return x.to(dtype)
        return x

    return pytree.tree_map(convert_fn, sd)


def load_safetensors_state_dict(path: Path, device: str) -> dict[str, torch.Tensor]:
    full_state_dict = {}
    with safe_open(path, framework="pt", device=device) as f:
        for key in f.keys():  # noqa: SIM118
            full_state_dict[key] = f.get_tensor(key)
    return full_state_dict


def patch_config_dtype(config_path: Path, float_dtype: torch.dtype) -> None:
    """Patch config.json to match the actual on-disk tensor dtype.

    When models are kept in FP32 but saved as BF16, save_pretrained writes
    the in-memory dtype to config.json. This patches it to match the saved dtype.
    """
    if not config_path.exists():
        return

    config = json.loads(config_path.read_text())
    # Convert torch.bfloat16 -> "bfloat16"
    dtype_str = str(float_dtype).split(".")[-1]
    # Support both dtype (transformers 5.x) and torch_dtype (older versions)
    if "dtype" in config:
        config["dtype"] = dtype_str
    if "torch_dtype" in config:
        config["torch_dtype"] = dtype_str
    config_path.write_text(json.dumps(config, indent=2) + "\n")


class SingleGPUCheckpointer(BaseCheckpointer):
    def load_model_state_dict(
        self, model: PreTrainedModel, float_dtype: torch.dtype | None = None
    ):
        device = get_current_device()
        full_state_dict = load_safetensors_state_dict(
            self.model_path(self.previous_epoch),
            device,
        )
        full_state_dict = convert_float_dtype(
            full_state_dict, float_dtype or model.dtype
        )
        remap_keys = getattr(model, "remap_checkpoint_keys_for_load", None)
        if callable(remap_keys):
            full_state_dict = remap_keys(full_state_dict)
        # Note: `strict=False` because we don't load the verifier weights
        model.load_state_dict(full_state_dict, strict=False)

    def load_optimizer_state_dict(
        self,
        model: PreTrainedModel,
        optimizer: OptimizerOrList,
        float_dtype: torch.dtype | None = None,
    ):
        device = get_current_device()
        loaded = torch.load(
            self.optimizer_path(self.previous_epoch),
            weights_only=True,
            map_location=device,
        )
        optimizers = _as_list(optimizer)
        loaded_list = loaded if isinstance(loaded, list) else [loaded]
        raw_model = (
            model.module if isinstance(model, DistributedDataParallel) else model
        )
        dtype = float_dtype or raw_model.dtype
        for opt, state_dict in zip(optimizers, loaded_list, strict=True):
            opt.load_state_dict(convert_float_dtype(state_dict, dtype))

    @_rank0_only
    def save_checkpoint(
        self,
        model: PreTrainedModel,
        optimizer: OptimizerOrList,
        epoch: int | str,
        float_dtype: torch.dtype = torch.bfloat16,
        dest: Path | None = None,
    ):
        target = Path(dest) if dest is not None else self.path / str(epoch)
        target.mkdir(parents=True, exist_ok=True)
        raw_model: PreTrainedModel = (
            model.module if isinstance(model, DistributedDataParallel) else model
        )  # type: ignore[assignment]
        model_state_dict = convert_float_dtype(raw_model.state_dict(), float_dtype)
        raw_model.save_pretrained(target, state_dict=model_state_dict)
        patch_config_dtype(target / "config.json", float_dtype)

        optimizers = _as_list(optimizer)
        state_dicts = [
            convert_float_dtype(opt.state_dict(), float_dtype) for opt in optimizers
        ]
        # Preserve the legacy single-optimizer format when there is only one.
        payload = state_dicts[0] if len(state_dicts) == 1 else state_dicts
        torch.save(payload, target / "optimizer_state_dict.pt")
        self._copy_train_command(epoch, dest=target)


class DistributedCheckpointer(BaseCheckpointer):
    def load_model_state_dict(
        self, model: PreTrainedModel, float_dtype: torch.dtype | None = None
    ):
        full_state_dict = load_safetensors_state_dict(
            self.model_path(self.previous_epoch), "cpu"
        )
        full_state_dict = convert_float_dtype(
            full_state_dict, float_dtype or model.dtype
        )

        remap_keys = getattr(model, "remap_checkpoint_keys_for_load", None)
        if callable(remap_keys):
            full_state_dict = remap_keys(full_state_dict)

        # Note: `strict=False` because we don't load the verifier weights
        set_model_state_dict(
            model,
            full_state_dict,  # type: ignore[arg-type]
            options=StateDictOptions(
                full_state_dict=True, broadcast_from_rank0=True, strict=False
            ),
        )
        dist.barrier()

    def load_optimizer_state_dict(
        self,
        model,
        optimizer: OptimizerOrList,
        float_dtype: torch.dtype | None = None,
    ):
        optimizers = _as_list(optimizer)
        full_state_dict = torch.load(
            self.optimizer_path(self.previous_epoch),
            mmap=True,
            weights_only=True,
            map_location="cpu",
        )
        full_state_dict = convert_float_dtype(
            full_state_dict, float_dtype or model.dtype
        )

        set_optimizer_state_dict(
            model,
            optimizers,
            full_state_dict,
            options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
        )

        # Cast step counters back to float32
        for opt in optimizers:
            for state in opt.state.values():
                if "step" in state and isinstance(state["step"], torch.Tensor):
                    state["step"] = state["step"].float()

        dist.barrier()

    def save_checkpoint(
        self,
        model: PreTrainedModel,
        optimizer: OptimizerOrList,
        epoch: int | str,
        float_dtype: torch.dtype = torch.bfloat16,
        dest: Path | None = None,
    ):
        target = Path(dest) if dest is not None else self.path / str(epoch)
        model_state_dict = get_model_state_dict(
            model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
        )
        model_state_dict = convert_float_dtype(model_state_dict, float_dtype)

        optimizer_state_dict = get_optimizer_state_dict(
            model,
            _as_list(optimizer),
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        optimizer_state_dict = convert_float_dtype(optimizer_state_dict, float_dtype)

        if get_rank() == 0:
            # Only rank 0 saves the checkpoint
            target.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(target, state_dict=model_state_dict)
            patch_config_dtype(target / "config.json", float_dtype)
            torch.save(optimizer_state_dict, target / "optimizer_state_dict.pt")
            self._copy_train_command(epoch, dest=target)

        dist.barrier()

"""Train the native GLM MTP weights against a local hidden-state teacher."""

import argparse
import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import requests
import torch
import torch.distributed.checkpoint as distributed_checkpoint
from datasets import load_from_disk
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import distributed
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from transformers import AutoConfig

import speculators.models.mtp.glm5_native as implementation
from speculators.models.mtp import glm5_prefix_attention
from speculators.models.mtp.glm5_context_parallel import context_shard_sizes
from speculators.models.mtp.glm5_expert_parallel import normalize_expert_gradients_
from speculators.models.mtp.glm5_native import Glm5NativeMTP
from speculators.models.mtp.glm5_precision import (
    clip_dtensor_grad_norm_,
    gather_for_export,
    validate_optimizer_precision,
)
from speculators.train.logger import setup_metric_logger, setup_root_logger
from speculators.train.utils import normalize_counted_metrics, save_train_command

from .distributed import init_sequence_parallel_groups
from .glm5_epoch_cursor import EpochCursor

HIDDEN_STATES_NDIM = 3
root_logger = logging.getLogger("speculators")
metric_logger = logging.getLogger("speculators.metrics")


def read_generated_features(transfer, params, timeout):
    deadline = time.monotonic() + timeout
    while True:
        try:
            return transfer.get_generated(params)
        except TimeoutError:
            if time.monotonic() >= deadline:
                raise
            root_logger.warning(
                "Waiting for teacher feature writer: rank=%s handle=%s",
                os.environ.get("RANK", "0"),
                params.get("hidden_states_path") or params.get("handle"),
                extra={"override_rank0_filter": True},
            )


def counted_training_metrics(loss, metrics, active):
    active_value = loss.detach().new_tensor(float(active))
    counted = {
        "loss_sum": loss.detach() * active_value,
        "loss_total": active_value,
    }
    for index, values in enumerate(metrics.detach(), 1):
        mean_loss, accuracy, count = values.unbind()
        count = count * active_value
        counted[f"mtp{index}/ce_sum"] = mean_loss * count
        counted[f"mtp{index}/ce_total"] = count
        counted[f"mtp{index}/accuracy_sum"] = accuracy * count
        counted[f"mtp{index}/accuracy_total"] = count
    return counted


def summarize_training_metrics(loss, metrics, active, tokens, seconds, peak_gib, norm):
    counted = counted_training_metrics(loss, metrics, active)
    keys = list(counted)
    totals = torch.stack([counted[key].float() for key in keys])
    totals = torch.cat([totals, totals.new_tensor([tokens if active else 0])])
    maxima = totals.new_tensor([seconds, peak_gib, norm])
    if distributed.is_initialized():
        distributed.all_reduce(totals, op=distributed.ReduceOp.SUM)
        distributed.all_reduce(maxima, op=distributed.ReduceOp.MAX)
    reduced = dict(zip(keys, totals[:-1].cpu().tolist(), strict=True))
    active_ranks = int(reduced["loss_total"])
    valid_tokens = {
        f"mtp{index}/valid_tokens": int(reduced[f"mtp{index}/ce_total"])
        for index in range(1, metrics.shape[0] + 1)
    }
    train = normalize_counted_metrics(reduced)
    train.update(valid_tokens)
    elapsed, peak, gradient_norm = maxima.cpu().tolist()
    global_tokens = int(totals[-1].item())
    train["grad_norm"] = gradient_norm
    return {
        "train": train,
        "profile": {
            "tokens": global_tokens,
            "active_ranks": active_ranks,
            "step_seconds": elapsed,
            "tokens_per_second": global_tokens / max(elapsed, 1e-9),
            "peak_allocated_gib": peak,
        },
    }


def pack_plan(dataset, sequence_length, min_length):
    packs = []
    current = []
    remaining = sequence_length
    for row, raw_length in enumerate(dataset["seq_len"]):
        length = int(raw_length)
        offset = 0
        while length - offset >= min_length:
            count = min(length - offset, remaining)
            tail = length - offset - count
            if 0 < tail < min_length:
                count -= min_length - tail
            if count < min_length:
                packs.append(current)
                current, remaining = [], sequence_length
                continue
            current.append((row, offset, count))
            remaining -= count
            offset += count
            if remaining == 0:
                packs.append(current)
                current, remaining = [], sequence_length
    if current:
        packs.append(current)
    return packs


def whole_document_pack_plan(dataset, sequence_length, min_length):
    """Group consecutive records without cutting a document across packs."""
    packs = []
    current = []
    remaining = sequence_length
    for row, value in enumerate(dataset["seq_len"]):
        length = int(value)
        if not min_length <= length <= sequence_length:
            raise ValueError(f"Document {row} has unsupported length {length}")
        if length > remaining:
            packs.append(current)
            current = []
            remaining = sequence_length
        current.append((row, 0, length))
        remaining -= length
    if current:
        packs.append(current)
    return packs


def slice_cp_hidden(hidden, lengths, mtp_steps, cp, cp_rank):
    shards = []
    offset = 0
    for length in lengths:
        sizes = context_shard_sizes(length - mtp_steps - 1, cp)
        start = offset + sum(sizes[:cp_rank])
        shards.append(hidden[:, start : start + sizes[cp_rank]])
        offset += length
    return torch.cat(shards, dim=1)


def load_shared_cp_pack(prefetcher, pack, group, rank, device, args):
    """Fetch once per local CP group and stage a single pack in tmpfs."""
    leader = distributed.get_global_rank(group, 0)
    info = [None]
    path = None
    if rank == leader:
        try:
            batch = prefetcher.get(pack)
            with tempfile.NamedTemporaryFile(
                dir=args.cp_share_dir,
                prefix="pack-",
                suffix=".safetensors",
                delete=False,
            ) as handle:
                path = Path(handle.name)
            save_file(
                {k: v.contiguous() for k, v in batch.items() if k != "lengths"}, path
            )
            info[0] = (str(path), batch["lengths"], None)
            del batch
        except Exception as exc:  # noqa: BLE001 - notify CP peers before raising
            if path is not None:
                path.unlink(missing_ok=True)
            info[0] = (None, None, f"{type(exc).__name__}: {exc}")
    distributed.broadcast_object_list(info, src=leader, group=group, device=device)
    filename, lengths, error = info[0]
    if error is not None:
        raise RuntimeError(f"CP group leader could not fetch pack {pack}: {error}")
    local_error = None
    batch = None
    try:
        with safe_open(filename, framework="pt", device="cpu") as source:
            batch = {
                "input_ids": source.get_tensor("input_ids").clone(),
                "loss_mask": source.get_tensor("loss_mask").clone(),
                "hidden_states": slice_cp_hidden(
                    source.get_tensor("hidden_states"),
                    lengths,
                    args.mtp_steps,
                    args.context_parallel_size,
                    distributed.get_rank(group),
                ),
                "lengths": lengths,
                "hidden_is_local": True,
            }
    except Exception as exc:  # noqa: BLE001 - notify CP peers before raising
        local_error = exc
    ready = torch.tensor(int(local_error is None), dtype=torch.int32, device=device)
    distributed.all_reduce(ready, op=distributed.ReduceOp.MIN, group=group)
    # Synchronize the HCCL result on the host before unlinking the shared file.
    all_ready = ready.item()
    if rank == leader:
        path.unlink(missing_ok=True)
    if not all_ready:
        raise RuntimeError(
            f"CP group could not read staged pack {pack}"
        ) from local_error
    return batch


def epoch_checkpoint_due(step, steps_per_epoch, saves_per_epoch):
    """Save at the first completed step reaching each epoch fraction."""
    within_epoch = (step - 1) % steps_per_epoch + 1
    return (
        within_epoch * saves_per_epoch // steps_per_epoch
        > (within_epoch - 1) * saves_per_epoch // steps_per_epoch
    )


def epoch_assignment(step, rank, world, num_packs):
    """Assign each pack once; inactive tail ranks run a zero-weight forward."""
    steps_per_epoch = (num_packs + world - 1) // world
    first = (step % steps_per_epoch) * world
    active = min(world, num_packs - first)
    index = first + rank
    return (index, world / active) if rank < active else (None, 0.0)


def _fetch_document_once(args, record, row):  # noqa: C901
    tokens = [int(x) for x in record["input_ids"]]
    digest = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
    path = Path(args.cache) / f"document-{row}-{digest[:16]}.safetensors"
    cache_mode = getattr(args, "cache_mode", "none")
    retained = getattr(args, "retain_feature_rows", None)
    if retained is not None and retained[0] <= row < retained[1]:
        cache_mode = "read-write"
    if args.feature_dir is not None:
        data = load_file(args.feature_dir / f"document-{row}.safetensors")
    elif cache_mode != "none" and path.exists():
        data = load_file(path)
    else:
        authorization = os.environ.get("MTP_TEACHER_API_KEY")
        headers = {"Authorization": f"Bearer {authorization}"} if authorization else {}
        response = requests.post(
            args.teacher.rstrip("/") + "/v1/completions",
            json={
                "model": args.teacher_model,
                "prompt": tokens,
                "max_tokens": 1,
                "temperature": 0,
                "return_token_ids": True,
            },
            headers=headers,
            timeout=(10, getattr(args, "teacher_request_timeout", 600.0)),
        )
        response.raise_for_status()
        payload = response.json()
        returned = payload["choices"][0].get(
            "prompt_token_ids", payload.get("prompt_token_ids")
        )
        if returned != tokens:
            raise ValueError(f"Teacher token mismatch for dataset row {row}")
        params = payload["kv_transfer_params"]
        transfer_root = getattr(args, "teacher_transfer_dir", None)
        if transfer_root is not None:
            handle = params.get("hidden_states_path") or params.get("handle")
            if not handle or not Path(handle).resolve().is_relative_to(
                transfer_root.resolve()
            ):
                raise ValueError(
                    "Teacher returned a file outside its shared transfer directory"
                )
        from hs_connectors.transfer import FileTransfer  # noqa: PLC0415

        data = read_generated_features(
            FileTransfer(Path(args.cache)),
            params,
            getattr(args, "feature_wait_timeout", 120.0),
        )
        if data is None:
            raise FileNotFoundError(f"Teacher cache was not written for row {row}")
        if (
            data["hidden_states"].ndim != HIDDEN_STATES_NDIM
            or data["hidden_states"].shape[1] != 1
        ):
            raise ValueError(
                f"Expected one final teacher layer: {data['hidden_states'].shape}"
            )
        if cache_mode == "read-write":
            temporary = path.with_suffix(f".{os.getpid()}.tmp")
            save_file(data, temporary)
            temporary.replace(path)
        elif cache_mode not in {"none", "read-only"}:
            raise ValueError(
                f"Unknown cache mode {cache_mode!r}; use none, read-only, or read-write"
            )
        # The teacher writes a transfer file for this request. Once it has
        # passed the token/finite checks below, remove it in online mode so the
        # feature directory remains bounded by the in-flight request.
        if transfer_root is not None and cache_mode in {"none", "read-write"}:
            handle = payload.get("kv_transfer_params", {}).get("hidden_states_path")
            if handle is None:
                handle = payload.get("kv_transfer_params", {}).get("handle")
            if handle:
                Path(handle).unlink(missing_ok=True)
    if data["hidden_states"].ndim != HIDDEN_STATES_NDIM or data["hidden_states"].shape[
        :2
    ] != (len(tokens), 1):
        raise ValueError(f"Invalid hidden-state shape for dataset row {row}")
    if not torch.equal(data["token_ids"].long(), torch.tensor(tokens)):
        raise ValueError(f"Cached tokens mismatch for row {row}")
    if not torch.isfinite(data["hidden_states"]).all():
        raise ValueError(f"Teacher returned nonfinite hidden states for row {row}")
    return data


def fetch_document(args, record, row):
    retries = max(0, int(getattr(args, "teacher_retries", 1)))
    for attempt in range(retries + 1):
        try:
            return _fetch_document_once(args, record, row)
        except (
            TimeoutError,
            FileNotFoundError,
            requests.ConnectionError,
            requests.Timeout,
            requests.HTTPError,
        ) as exc:
            if isinstance(exc, requests.HTTPError) and (
                exc.response is None or exc.response.status_code not in (502, 503, 504)
            ):
                raise
            if attempt >= retries:
                raise
            time.sleep(min(0.5 * 2**attempt, 2.0))
            root_logger.warning(
                "Teacher feature retry row=%s attempt=%s/%s error=%s",
                row,
                attempt + 1,
                retries + 1,
                exc,
                extra={"override_rank0_filter": True},
            )

    raise RuntimeError("Teacher retries exited without a result")


def load_pack(args, dataset, plan):
    tokens, hidden, masks, lengths = [], [], [], []
    for row, offset, count in plan:
        record = dataset[row]
        document = fetch_document(args, record, row)
        section = slice(offset, offset + count)
        tokens.append(document["token_ids"][section].long())
        hidden.append(document["hidden_states"][section, -1].to(torch.bfloat16))
        masks.append(torch.tensor(record["loss_mask"][section], dtype=torch.bool))
        lengths.append(count)
    return {
        "input_ids": torch.cat(tokens).unsqueeze(0),
        "hidden_states": torch.cat(hidden).unsqueeze(0),
        "loss_mask": torch.cat(masks).unsqueeze(0),
        "lengths": lengths,
    }


class PackPrefetcher:
    """Bounded CPU teacher-request prefetch for the next packed batches.

    Workers never touch NPU tensors or distributed state. Each future returns
    the same CPU-only dictionary as ``load_pack``; the training loop consumes
    futures in deterministic pack order and surfaces worker exceptions there.
    """

    def __init__(self, args, dataset, plans):
        self.args = args
        self.dataset = dataset
        self.plans = plans
        self.max_workers = int(getattr(args, "num_workers", 0))
        self.queue_limit = max(
            1, self.max_workers * int(getattr(args, "prefetch_factor", 2))
        )
        self._futures: dict[int, Future] = {}
        self._executor = (
            ThreadPoolExecutor(
                max_workers=self.max_workers,
                thread_name_prefix="teacher-prefetch",
            )
            if self.max_workers > 0
            else None
        )

    @property
    def enabled(self):
        return self._executor is not None

    def submit(self, pack_index):
        if not self.enabled or pack_index in self._futures:
            return
        if len(self._futures) >= self.queue_limit:
            return
        self._futures[pack_index] = self._executor.submit(
            load_pack, self.args, self.dataset, self.plans[pack_index]
        )

    def get(self, pack_index):
        if not self.enabled:
            return load_pack(self.args, self.dataset, self.plans[pack_index])
        self.submit(pack_index)
        future = self._futures.pop(pack_index)
        return future.result()

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)


def save_checkpoint(model, optimizer, path, step, args):
    model_state, optimizer_state = get_state_dict(model, optimizer)
    distributed_checkpoint.save(
        {"model": model_state, "optimizer": optimizer_state}, checkpoint_id=str(path)
    )
    if distributed.get_rank() == 0:
        (path / "trainer.json").write_text(
            json.dumps(
                {
                    "step": step,
                    "args": vars(args),
                    "data_cursor": getattr(args, "data_cursor", None),
                },
                default=str,
                indent=2,
            )
        )
    distributed.barrier()


def archive_checkpoint(output, step):
    source = output / f"checkpoint-{step}"
    archive_root = output.parent / "checkpoint-archive"
    archive_root.mkdir(exist_ok=True)
    destination = archive_root / source.name
    temporary = archive_root / (source.name + ".partial")
    if destination.exists() or temporary.exists():
        raise FileExistsError(f"Checkpoint archive already exists: {destination}")
    shutil.copytree(source, temporary, copy_function=os.link)
    temporary.rename(destination)
    for filename in ("epoch_plan.json", "run_config.json"):
        shutil.copy2(output / filename, archive_root / filename)
    root_logger.info("Archived checkpoint at step %s to %s", step, destination)


def prune_epoch_checkpoints(output, step, steps_per_epoch, cursor=None):
    """Keep the newly committed checkpoint and prior epochs' checkpoints."""
    latest = output / f"checkpoint-{step}"
    if latest.is_symlink() or not all(
        (latest / name).is_file() for name in (".metadata", "trainer.json")
    ):
        root_logger.warning(
            "Skipping checkpoint cleanup: incomplete checkpoint %s", latest
        )
        return
    epoch = (
        cursor.epoch_index_for_update(step) if cursor else (step - 1) // steps_per_epoch
    )
    for path in output.glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if path.is_symlink() or not path.is_dir() or not suffix.isdecimal():
            continue
        candidate_step = int(suffix)
        candidate_epoch = (
            cursor.epoch_index_for_update(candidate_step)
            if cursor and candidate_step > cursor.anchor_step
            else (candidate_step - 1) // steps_per_epoch
        )
        if not 1 <= candidate_step < step or candidate_epoch != epoch:
            continue
        try:
            metadata = path / ".metadata"
            state = path / "trainer.json"
            if not metadata.is_file() or not state.is_file():
                continue
            if json.loads(state.read_text()).get("step") != candidate_step:
                continue
            shutil.rmtree(path)
            root_logger.info("Removed superseded checkpoint %s", path)
        except (OSError, ValueError) as exc:
            root_logger.warning("Could not clean up checkpoint %s: %s", path, exc)


def restore_checkpoint(model, optimizer, path, *, expert_parallel_size=1):
    trainer = json.loads((path / "trainer.json").read_text())
    saved_ep = trainer.get("args", {}).get("expert_parallel_size", 1)
    if saved_ep != expert_parallel_size:
        raise ValueError(
            f"Checkpoint EP={saved_ep} differs from run EP={expert_parallel_size}"
        )
    model_state, optimizer_state = get_state_dict(model, optimizer)
    state = {"model": model_state, "optimizer": optimizer_state}
    distributed_checkpoint.load(state, checkpoint_id=str(path))
    set_state_dict(
        model,
        optimizer,
        model_state_dict=state["model"],
        optim_state_dict=state["optimizer"],
    )
    return trainer["step"]


def export_native(model, output):  # noqa: C901
    rank = distributed.get_rank()
    owners = model.mlp.expert_parallel_size
    manifest = output / "quant_model_weights.safetensors.index.json"
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    distributed.barrier()
    if manifest.exists():
        raise FileExistsError(f"Native export already exists: {manifest}")

    prefix = f"model.language_model.layers.{model.config.num_hidden_layers}."
    # The first EP group owns exactly one replica of every expert. All ranks
    # still participate in their respective FSDP gathers.
    writer = rank < owners
    shard_prefix = "mtp" if owners == 1 else f"mtp-owner-{rank:04d}"
    device = torch.device("npu", torch.npu.current_device())
    weight_map = {}
    shard = {}
    shard_bytes = 0
    shard_id = 0
    total_size = 0
    for name, tensor in model.state_dict().items():
        full = gather_for_export(tensor, device)
        if writer and (rank == 0 or name.startswith("mlp.groups.")):
            cpu = full.detach().cpu()
            cpu = (
                cpu.float()
                if name.endswith("e_score_correction_bias")
                else cpu.to(torch.bfloat16)
            )
            cpu = cpu.contiguous()
            key = prefix + model.native_name(name)
            shard[key] = cpu
            tensor_bytes = cpu.numel() * cpu.element_size()
            shard_bytes += tensor_bytes
            total_size += tensor_bytes
            weight_map[key] = f"{shard_prefix}-{shard_id:05d}.safetensors"
            if shard_bytes >= 1024**3:
                save_file(shard, output / f"{shard_prefix}-{shard_id:05d}.safetensors")
                shard, shard_bytes = {}, 0
                shard_id += 1
        del full
    if shard:
        save_file(shard, output / f"{shard_prefix}-{shard_id:05d}.safetensors")
    if owners > 1 and writer:
        (output / f".owner-{rank:04d}.json").write_text(
            json.dumps({"total_size": total_size, "weight_map": weight_map})
        )
    distributed.barrier()
    if rank == 0:
        if owners > 1:
            weight_map = {}
            total_size = 0
            for owner in range(owners):
                owner_path = output / f".owner-{owner:04d}.json"
                item = json.loads(owner_path.read_text())
                keys = item["weight_map"]
                if weight_map.keys() & keys.keys():
                    raise RuntimeError(
                        f"Overlapping native export keys from owner {owner}"
                    )
                if not any(key.startswith(prefix + "mlp.experts.") for key in keys):
                    raise RuntimeError(
                        f"Native export has no experts from owner {owner}"
                    )
                weight_map.update(keys)
                total_size += item["total_size"]
            exported_experts = {
                int(key.removeprefix(prefix + "mlp.experts.").split(".", 1)[0])
                for key in weight_map
                if key.startswith(prefix + "mlp.experts.")
            }
            if exported_experts != set(range(model.config.n_routed_experts)):
                raise RuntimeError("Native export is missing one or more expert IDs")
        model.config.save_pretrained(output)
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {"metadata": {"total_size": total_size}, "weight_map": weight_map},
                indent=2,
            )
        )
        temporary.replace(manifest)
        if owners > 1:
            for owner in range(owners):
                (output / f".owner-{owner:04d}.json").unlink()
    distributed.barrier()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--teacher-transfer-dir", type=Path)
    parser.add_argument("--preserve-documents", action="store_true")
    parser.add_argument("--cp-share-dir", type=Path)
    parser.add_argument("--teacher", default="http://127.0.0.1:18000")
    parser.add_argument("--teacher-model", default="glm")
    parser.add_argument("--cache", default=".glm5-mtp-cache")
    parser.add_argument(
        "--feature-dir", type=Path, help="Offline document-<row>.safetensors files"
    )
    parser.add_argument(
        "--retain-feature-rows",
        type=int,
        nargs=2,
        help="Retain teacher features for this half-open dataset row range.",
    )
    parser.add_argument(
        "--cache-mode",
        choices=["none", "read-only", "read-write"],
        default="none",
        help=(
            "Cache policy. 'none' skips the local feature cache. "
            "'read-write' persists per-document "
            "features for reuse."
        ),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--logger", choices=["", "tensorboard"], default="")
    parser.add_argument("--log-freq", type=int, default=1)
    parser.add_argument("--rank-debug-log", action="store_true")
    parser.add_argument(
        "--teacher-request-timeout",
        type=float,
        default=600.0,
        help="Teacher HTTP response timeout, in seconds.",
    )
    parser.add_argument("--feature-wait-timeout", type=float, default=120.0)
    parser.add_argument(
        "--teacher-retries",
        type=int,
        default=1,
        help="Retries after a teacher feature transfer timeout or missing file.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="CPU teacher prefetch workers; 0 keeps synchronous loading.",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help="Maximum queued packs per CPU prefetch worker.",
    )
    parser.add_argument("--save-first-step", action="store_true")
    parser.add_argument(
        "--save-at-stop",
        action="store_true",
        help="Save the final update of a bounded diagnostic run.",
    )
    parser.add_argument(
        "--archive-checkpoint-steps",
        type=int,
        nargs="*",
        default=[],
        help="Keep hard-linked checkpoint copies for explicit restore tests.",
    )
    parser.add_argument("--sequence-length", type=int, default=32768)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument(
        "--replay-pack-index",
        type=int,
        nargs="+",
        help="Bounded diagnostic run only: use this pack on every DP group.",
    )
    parser.add_argument("--precision-snapshot", action="store_true")
    parser.add_argument(
        "--precision-snapshot-until-step",
        type=int,
        help="Restrict parameter/optimizer snapshots to the initial restore checks.",
    )
    parser.add_argument("--attention-memory-trace", action="store_true")
    parser.add_argument(
        "--stop-after-step",
        type=int,
        help="Stop at this global update, preserving the epoch plan.",
    )
    parser.add_argument(
        "--attention-stats-steps",
        type=int,
        nargs="*",
        default=[],
        help="One-based MTP5 steps whose attention statistics are retained.",
    )
    parser.add_argument(
        "--epochs", type=int, help="Complete dataset passes; overrides max-steps"
    )
    parser.add_argument("--cp-offload-activations", action="store_true")
    parser.add_argument("--cp-activation-offload-gib", type=float, default=0.0)
    parser.add_argument("--cp-activation-min-mib", type=float, default=64.0)
    parser.add_argument("--cp-recompute-mtp-step", action="store_true")
    parser.add_argument(
        "--context-parallel-size", type=int, choices=(1, 2, 4, 8), default=1
    )
    parser.add_argument("--mtp-steps", type=int, default=3)
    parser.add_argument("--loss-chunk-size", type=int, default=32)
    parser.add_argument("--attention-chunk-size", type=int, default=32)
    parser.add_argument(
        "--attention-backward-head-chunk",
        type=int,
        default=0,
        help="Heads per fused attention backward call; 0 uses all local heads.",
    )
    parser.add_argument("--indexer-chunk-size", type=int, default=32)
    parser.add_argument("--expert-group-size", type=int, default=4)
    parser.add_argument(
        "--expert-parallel-size",
        type=int,
        default=1,
        help="Number of expert owners per replica. EP > 1 requires CP = 1.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument(
        "--keep-latest-checkpoint-per-epoch",
        action="store_true",
        help="Prune older checkpoints from the same epoch after a successful save.",
    )
    parser.add_argument(
        "--saves-per-epoch",
        type=int,
        default=0,
        help="Checkpoint fractions per epoch; overrides --save-every.",
    )
    parser.add_argument(
        "--export-every",
        type=int,
        default=0,
        help="Export native MTP weights every N steps; 0 disables periodic export.",
    )
    parser.add_argument("--export-interval-seconds", type=float, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--prepare-packs", type=int, default=0)
    parser.add_argument("--no-recompute", action="store_true")
    parser.add_argument(
        "--bf16-params",
        action="store_true",
        help="Deprecated unsafe mode; rejected to prevent BF16-only AdamW updates.",
    )
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument(
        "--repeat-first-pack",
        action="store_true",
        help="Repeat one fixed pack per rank for numerical learning validation only.",
    )
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument(
        "--resume-data-world-size",
        type=int,
        default=None,
        help="Required only for legacy checkpoints without a persisted pack cursor",
    )
    return parser.parse_args()


def prepare_data(args):  # noqa: C901
    if args.expert_parallel_size < 1:
        raise ValueError("Expert parallel size must be positive")
    if args.context_parallel_size > 1 and args.expert_parallel_size > 1:
        raise ValueError("Combined context and expert parallelism is not supported")
    if args.bf16_params:
        raise ValueError("BF16-only AdamW loses small updates. Use FP32 parameters.")
    if args.repeat_first_pack and args.epochs is not None:
        raise ValueError("Fixed-pack validation cannot be used for an epoch run")
    if not 0 < args.teacher_request_timeout < float("inf"):
        raise ValueError("teacher-request-timeout must be positive and finite")
    if args.log_freq < 1 or args.feature_wait_timeout <= 0 or args.teacher_retries < 0:
        raise ValueError(
            "Use positive log-freq and feature-wait-timeout and non-negative retries"
        )
    if args.num_workers < 0 or args.prefetch_factor < 1:
        raise ValueError(
            "num-workers must be non-negative and prefetch-factor positive"
        )
    if args.epochs is not None and args.epochs < 1:
        raise ValueError("epochs must be positive")
    if args.stop_after_step is not None and args.stop_after_step < 1:
        raise ValueError("stop-after-step must be positive")
    if any(step not in range(1, 6) for step in args.attention_stats_steps):
        raise ValueError("attention-stats-steps must contain one-based MTP5 steps")
    if args.attention_backward_head_chunk < 0:
        raise ValueError("attention-backward-head-chunk must be nonnegative")
    if args.saves_per_epoch < 0:
        raise ValueError("saves-per-epoch must be non-negative")
    if args.save_every < 1:
        raise ValueError("save-every must be positive")
    if args.export_every < 0:
        raise ValueError("export-every must be non-negative")
    if args.export_interval_seconds < 0:
        raise ValueError("export-interval-seconds must be non-negative")
    if args.sequence_length < args.mtp_steps + 2 or args.max_steps < 1:
        raise ValueError("Invalid sequence length or max steps")
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    dataset = load_from_disk(args.data)
    minimum = args.mtp_steps + 1 + args.context_parallel_size
    plan_factory = whole_document_pack_plan if args.preserve_documents else pack_plan
    plans = plan_factory(dataset, args.sequence_length, minimum)
    if not plans:
        raise ValueError("No sufficiently long training documents")
    if args.prepare_packs:
        for index, plan in enumerate(plans[: args.prepare_packs]):
            batch = load_pack(args, dataset, plan)
            root_logger.info(
                json.dumps(
                    {
                        "prepared_pack": index,
                        "tokens": batch["input_ids"].numel(),
                        "lengths": batch["lengths"],
                    }
                ),
            )
    return dataset, plans


def bounded_activation_storage(budget_gib, min_mib, stats):
    budget = int(budget_gib * 1024**3)
    minimum = int(min_mib * 1024**2)

    def pack(tensor):
        size = tensor.numel() * tensor.element_size()
        if (
            tensor.device.type == "npu"
            and type(tensor) is torch.Tensor
            and not tensor.is_leaf
            and minimum <= size <= budget - stats["bytes"]
        ):
            stats["bytes"] += size
            stats["tensors"] += 1
            return tensor.device, tensor.detach().to("cpu", copy=True)
        return None, tensor.detach()

    def unpack(saved):
        device, tensor = saved
        return tensor if device is None else tensor.to(device)

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def update_parameters(model, optimizer, batch, args, rank, step, loss_scale=1.0):  # noqa: C901
    snapshot_enabled = args.precision_snapshot and (
        args.precision_snapshot_until_step is None
        or step + 1 <= args.precision_snapshot_until_step
    )
    optimizer.zero_grad(set_to_none=True)
    torch.npu.reset_peak_memory_stats()
    before = model.eh_proj.weight.to_local().detach().clone()
    norm_before = model.enorm.weight.to_local().detach().clone()
    phase_start = time.monotonic()
    phases = {}

    def record_phase(name):
        nonlocal phase_start
        if args.context_parallel_size == 1:
            return
        torch.npu.synchronize()
        now = time.monotonic()
        phases[name] = {
            "seconds": now - phase_start,
            "cumulative_peak_gib": torch.npu.max_memory_allocated() / 1024**3,
            "allocated_gib": torch.npu.memory_allocated() / 1024**3,
            "reserved_gib": torch.npu.memory_reserved() / 1024**3,
            "device_free_gib": torch.npu.mem_get_info()[0] / 1024**3,
        }
        phase_start = now

    offload_stats = {"bytes": 0, "tensors": 0}
    activation_storage = (
        torch.autograd.graph.save_on_cpu(pin_memory=False)
        if args.cp_offload_activations
        else nullcontext()
    )
    if args.cp_activation_offload_gib > 0:
        activation_storage = bounded_activation_storage(
            args.cp_activation_offload_gib,
            args.cp_activation_min_mib,
            offload_stats,
        )
    with activation_storage:
        loss, metrics = model(
            **batch,
            num_steps=args.mtp_steps,
            global_token_loss=args.expert_parallel_size > 1,
            recompute_mtp_step=args.cp_recompute_mtp_step,
        )
    record_phase("forward")
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite loss on rank {rank}, step {step}")
    (loss * loss_scale).backward()
    normalize_expert_gradients_(
        model.mlp.groups.parameters(), args.expert_parallel_size
    )
    record_phase("backward")
    norm = clip_dtensor_grad_norm_(model.parameters(), 1.0, loss.device)
    if not torch.isfinite(norm):
        raise FloatingPointError(f"Nonfinite gradients on rank {rank}, step {step}")
    if snapshot_enabled:
        selected = ("eh_proj.weight", "enorm.weight", "self_attn.q_b_proj.weight")
        snapshot = {}
        for name, parameter in model.named_parameters():
            if name not in selected:
                continue
            local = (
                parameter.to_local() if hasattr(parameter, "to_local") else parameter
            )
            grad = parameter.grad
            grad = grad.to_local() if hasattr(grad, "to_local") else grad
            snapshot[name + ".before"] = local.detach().cpu().contiguous().clone()
            if grad is not None:
                snapshot[name + ".grad"] = grad.detach().cpu().contiguous().clone()
            for state_name in ("exp_avg", "exp_avg_sq", "step"):
                value = optimizer.state.get(parameter, {}).get(state_name)
                if value is not None:
                    value = value.to_local() if hasattr(value, "to_local") else value
                    snapshot[name + ".optimizer_" + state_name + ".before"] = (
                        value.detach().cpu().contiguous().clone()
                    )
    optimizer.step()
    if snapshot_enabled:
        for name, parameter in model.named_parameters():
            if name not in selected:
                continue
            local = (
                parameter.to_local() if hasattr(parameter, "to_local") else parameter
            )
            snapshot[name + ".after"] = local.detach().cpu().contiguous().clone()
        save_file(
            snapshot,
            str(args.log_dir / f"precision-step{step + 1}-rank{rank}.safetensors"),
        )
    validate_optimizer_precision(optimizer)
    record_phase("optimizer")
    model.cp_phases = phases
    model.cp_offload_stats = offload_stats
    torch.npu.synchronize()
    torch.npu.empty_cache()
    changed = not torch.equal(before, model.eh_proj.weight.to_local())
    norm_delta = model.enorm.weight.to_local().detach() - norm_before
    model.precision_update = (
        int(torch.count_nonzero(norm_delta)),
        norm_delta.numel(),
        norm_delta.abs().sum().item(),
    )
    model.eh_proj_shard_elements = before.numel()
    if model.eh_proj_shard_elements and not changed:
        raise RuntimeError("Nonempty input projection shard did not update")
    return loss, metrics, norm, changed


def run_training(args):  # noqa: C901
    dataset, plans = prepare_data(args)
    if args.prepare_packs:
        return
    if args.replay_pack_index is not None and (
        args.stop_after_step is None
        or any(not 0 <= index < len(plans) for index in args.replay_pack_index)
    ):
        raise ValueError(
            "Diagnostic replay needs an explicit stop and a valid pack index"
        )
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    import torch_npu  # noqa: F401, PLC0415  # register NPU and HCCL

    torch.npu.set_device(local_rank)
    distributed.init_process_group("hccl", timeout=timedelta(minutes=30))
    rank = distributed.get_rank()
    world = distributed.get_world_size()
    cp = args.context_parallel_size
    if args.cp_activation_offload_gib < 0 or args.cp_activation_min_mib <= 0:
        raise ValueError("Invalid bounded activation offload settings")
    if args.cp_activation_offload_gib and args.cp_offload_activations:
        raise ValueError("Select a single activation offload mode")
    if args.cp_recompute_mtp_step:
        raise ValueError(
            "MTP-step checkpoint replay is incompatible with the FSDP2 training path"
        )
    if args.cp_share_dir is not None:
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
        if (
            cp == 1
            or local_world % cp
            or world % local_world
            or rank % local_world != local_rank
        ):
            raise ValueError(
                "CP feature sharing requires each contiguous CP group within one node"
            )
        args.cp_share_dir.mkdir(parents=True, exist_ok=True)
    if world % cp:
        raise ValueError("Context parallelism requires a world size divisible by CP")
    if world % args.expert_parallel_size:
        raise ValueError("Expert parallel size must divide the training world size")
    if cp > 1 and any(
        count < args.mtp_steps + 1 + cp for plan in plans for _, _, count in plan
    ):
        raise ValueError("Packed documents are too short for context parallelism")
    context_group, data_rank, data_world = init_sequence_parallel_groups(cp)
    steps_per_epoch = (len(plans) + data_world - 1) // data_world
    cursor = None
    if args.epochs is not None:
        anchor_step = consumed = 0
        if args.resume:
            saved = json.loads((args.resume / "trainer.json").read_text())
            anchor_step = saved["step"]
            saved_cursor = saved.get("data_cursor")
            if saved_cursor is not None:
                if (
                    saved_cursor["global_step"] != anchor_step
                    or saved_cursor["packs_per_epoch"] != len(plans)
                    or saved_cursor["epochs"] != args.epochs
                ):
                    raise ValueError(
                        "Checkpoint data cursor does not match the dataset/epoch plan"
                    )
                consumed = saved_cursor["packs_consumed"]
            else:
                if not args.resume_data_world_size or args.resume_data_world_size <= 0:
                    raise ValueError(
                        "Legacy checkpoint requires --resume-data-world-size"
                    )
                old_steps = (
                    len(plans) + args.resume_data_world_size - 1
                ) // args.resume_data_world_size
                old_epoch, old_within = divmod(anchor_step, old_steps)
                consumed = old_epoch * len(plans) + min(
                    old_within * args.resume_data_world_size, len(plans)
                )
        cursor = EpochCursor(len(plans), args.epochs, data_world, anchor_step, consumed)
        args.max_steps = cursor.target_step
    device = torch.device("npu", local_rank)
    torch.manual_seed(args.seed)
    output = Path(args.output)
    log_dir = args.log_dir if args.log_dir is not None else output
    log_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        save_train_command(str(output))
        shutil.copy2(__file__, output / "train_glm5_mtp.py")
        shutil.copy2(implementation.__file__, output / "glm5_native.py")
        shutil.copy2(
            Path(implementation.__file__).with_name("glm5_precision.py"),
            output / "glm5_precision.py",
        )
        (output / "run_config.json").write_text(
            json.dumps(vars(args), default=str, indent=2)
        )
        plan_summary = {
            "dataset_rows": len(dataset),
            "dataset_tokens": sum(int(x) for x in dataset["seq_len"]),
            "packed_tokens": sum(int(count) for plan in plans for _, _, count in plan),
            "packs_per_epoch": len(plans),
            "steps_per_epoch": steps_per_epoch,
            "world_size": world,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "data_cursor_plan": cursor.summary() if cursor else None,
        }
        (output / "epoch_plan.json").write_text(json.dumps(plan_summary, indent=2))
        root_logger.info({"epoch_plan": plan_summary})
    config = AutoConfig.from_pretrained(
        args.model, local_files_only=True
    ).get_text_config()
    if config.num_attention_heads % cp:
        raise ValueError("The number of attention heads must be divisible by CP")
    ep = args.expert_parallel_size
    if ep > 1:
        mesh = init_device_mesh(
            "npu", (world // ep, ep), mesh_dim_names=("replica", "expert")
        )
        data_mesh = mesh["replica"]
        expert_group = mesh["expert"].get_group()
        expert_rank = distributed.get_rank(expert_group)
        shared_mesh = DeviceMesh("npu", list(range(world)), mesh_dim_names=("world",))
    else:
        data_mesh = init_device_mesh("npu", (world,))
        expert_group, shared_mesh, expert_rank = None, None, 0
    with torch.device("meta"):
        model = Glm5NativeMTP(
            config,
            recompute=not args.no_recompute,
            loss_chunk_size=args.loss_chunk_size,
            expert_group_size=args.expert_group_size,
            attention_chunk_size=args.attention_chunk_size,
            indexer_chunk_size=args.indexer_chunk_size,
            expert_parallel_size=ep,
            expert_parallel_rank=expert_rank,
        )
    model.self_attn.context_group = context_group
    model.attention_stats_steps = tuple(args.attention_stats_steps)

    glm5_prefix_attention.BACKWARD_HEAD_CHUNK = args.attention_backward_head_chunk
    glm5_prefix_attention.TRACE_DIRECTORY = (
        args.log_dir if args.attention_memory_trace else None
    )
    model.to(torch.bfloat16)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.to(torch.float32)
    model.to_empty(device="cpu")
    loaded = model.load_native(args.model)
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    root_logger.info({"loaded_tensors": loaded, "trainable_parameters": trainable})
    model.configure_fsdp(
        data_mesh,
        cpu_offload=args.cpu_offload,
        expert_process_group=expert_group,
        shared_mesh=shared_mesh,
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        foreach=False,
    )
    start_step = (
        restore_checkpoint(model, optimizer, args.resume, expert_parallel_size=ep)
        if args.resume
        else 0
    )
    validate_optimizer_precision(optimizer)
    if cursor and start_step != cursor.anchor_step:
        raise ValueError("Restored optimizer step differs from the data cursor anchor")
    distributed.barrier()
    root_logger.info({"start_step": start_step, "target_steps": args.max_steps})
    model.train()
    stop_step = min(args.max_steps, args.stop_after_step or args.max_steps)
    if stop_step <= start_step:
        raise ValueError("stop-after-step must exceed the restored global step")
    prefetcher = PackPrefetcher(args, dataset, plans)
    last_export_time = time.monotonic()
    fetch_on_rank = args.cp_share_dir is None or rank % cp == 0
    try:
        for step in range(start_step, stop_step):
            begin = time.monotonic()
            if args.epochs is not None:
                pack_index, loss_scale = cursor.assignment(step, data_rank)
            else:
                pack_index, loss_scale = (
                    (step * data_world + data_rank) % len(plans),
                    1.0,
                )
            if args.replay_pack_index is not None:
                pack_index, loss_scale = (
                    args.replay_pack_index[
                        (step - start_step) % len(args.replay_pack_index)
                    ],
                    1.0,
                )
            if args.repeat_first_pack:
                pack_index = data_rank % len(plans)
            current_pack = pack_index if pack_index is not None else 0
            if fetch_on_rank:
                prefetcher.submit(current_pack)
            if args.cp_share_dir is None:
                batch = prefetcher.get(current_pack)
            else:
                batch = load_shared_cp_pack(
                    prefetcher, current_pack, context_group, rank, device, args
                )
            if fetch_on_rank and prefetcher.enabled:
                for distance in range(1, prefetcher.queue_limit + 1):
                    future_step = step + distance
                    if future_step >= stop_step:
                        break
                    if args.epochs is not None:
                        future_pack, _ = cursor.assignment(future_step, data_rank)
                    else:
                        future_pack = (future_step * data_world + data_rank) % len(
                            plans
                        )
                    if args.replay_pack_index is not None:
                        future_pack = args.replay_pack_index[
                            (future_step - start_step) % len(args.replay_pack_index)
                        ]
                    prefetcher.submit(future_pack if future_pack is not None else 0)
            if pack_index is None:
                batch["loss_mask"].zero_()
            if ep > 1:
                # The model normalizes by the global number of valid labels.
                loss_scale = 1.0
            if cp > 1:
                batch = dict(batch)
                if not batch.get("hidden_is_local"):
                    batch["hidden_states"] = slice_cp_hidden(
                        batch["hidden_states"],
                        batch["lengths"],
                        args.mtp_steps,
                        cp,
                        rank % cp,
                    )
                    batch["hidden_is_local"] = True
                loss_scale = 1.0
            batch = {
                name: tensor.to(device) if isinstance(tensor, torch.Tensor) else tensor
                for name, tensor in batch.items()
            }
            loss, metrics, norm, changed = update_parameters(
                model, optimizer, batch, args, rank, step, loss_scale
            )
            record = {
                "step": step + 1,
                "rank": rank,
                "pack": pack_index,
                "epoch": cursor.epoch_index_for_update(step + 1) + 1
                if cursor
                else step // steps_per_epoch + 1,
                "data_packs_consumed": cursor.state(step + 1)["packs_consumed"]
                if cursor
                else None,
                "loss_scale": loss_scale,
                "active": pack_index is not None,
                "tokens": batch["input_ids"].numel(),
                "documents": batch["lengths"],
                "loss": loss.item(),
                "metrics": metrics.detach().cpu().tolist(),
                "grad_norm": norm.full_tensor().item()
                if hasattr(norm, "full_tensor")
                else norm.item(),
                "peak_allocated_gib": torch.npu.max_memory_allocated() / 1024**3,
                "seconds": time.monotonic() - begin,
                "weight_changed": changed,
                "eh_proj_shard_elements": model.eh_proj_shard_elements,
                "cp_phases": model.cp_phases,
                "cp_offload": model.cp_offload_stats,
            }
            if args.rank_debug_log:
                with (log_dir / f"metrics-rank{rank}.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
            if (
                (step + 1) % args.log_freq == 0
                or step == start_step
                or step + 1 == args.max_steps
            ):
                summary = summarize_training_metrics(
                    loss,
                    metrics,
                    pack_index is not None,
                    record["tokens"] if rank % cp == 0 else 0,
                    record["seconds"],
                    record["peak_allocated_gib"],
                    record["grad_norm"],
                )
                if cp > 1 or ep > 1:
                    beta = 0.6
                    weights = [beta**i for i in range(args.mtp_steps)]
                    summary["train"]["loss"] = sum(
                        weight * summary["train"][f"mtp{i}/ce"]
                        for i, weight in enumerate(weights, 1)
                    ) / sum(weights)
                    summary["profile"]["active_ranks"] //= cp
                    summary["profile"]["context_parallel_size"] = cp
                    summary["profile"]["expert_parallel_size"] = ep
                summary.update(
                    global_step=step + 1,
                    epoch=record["epoch"],
                    lr=optimizer.param_groups[0]["lr"],
                )
                precision_update = torch.tensor(
                    model.precision_update, dtype=torch.float32, device=device
                )
                distributed.all_reduce(precision_update, op=distributed.ReduceOp.SUM)
                changed_count, element_count, absolute_sum = (
                    precision_update.cpu().tolist()
                )
                summary["train"]["enorm_update_fraction"] = changed_count / max(
                    element_count, 1
                )
                summary["train"]["enorm_update_abs_mean"] = absolute_sum / max(
                    element_count, 1
                )
                metric_logger.info(summary, extra={"step": step + 1})
                if rank == 0:
                    with (log_dir / "metrics.jsonl").open("a") as stream:
                        stream.write(json.dumps(summary) + "\n")
            should_save = (
                (
                    (
                        cursor.checkpoint_due(step + 1, args.saves_per_epoch)
                        if cursor
                        else epoch_checkpoint_due(
                            step + 1, steps_per_epoch, args.saves_per_epoch
                        )
                    )
                    if args.saves_per_epoch
                    else (step + 1) % args.save_every == 0
                )
                or step + 1 == args.max_steps
                or (args.save_first_step and step == start_step)
                or (args.save_at_stop and step + 1 == stop_step)
            )
            if should_save:
                args.data_cursor = cursor.state(step + 1) if cursor else None
                root_logger.info("Saving checkpoint at step %s", step + 1)
                save_checkpoint(
                    model, optimizer, output / f"checkpoint-{step + 1}", step + 1, args
                )
                root_logger.info("Saved checkpoint at step %s", step + 1)
                if step + 1 in args.archive_checkpoint_steps:
                    if rank == 0:
                        archive_checkpoint(output, step + 1)
                    distributed.barrier()
                if args.keep_latest_checkpoint_per_epoch and rank == 0:
                    prune_epoch_checkpoints(output, step + 1, steps_per_epoch, cursor)
            export_due = torch.zeros((), dtype=torch.int32, device=device)
            if rank == 0 and not args.no_export:
                step_due = args.export_every > 0 and (step + 1) % args.export_every == 0
                time_due = (
                    args.export_interval_seconds > 0
                    and time.monotonic() - last_export_time
                    >= args.export_interval_seconds
                )
                export_due.fill_(int(step_due or time_due))
            distributed.broadcast(export_due, src=0)
            if export_due.item():
                last_export_time = time.monotonic()
                export_path = output / f"native_mtp-step-{step + 1}"
                root_logger.info(
                    "Exporting periodic native MTP weights at step %s", step + 1
                )
                export_native(model, export_path)
                root_logger.info(
                    "Exported periodic native MTP weights at step %s", step + 1
                )
        if not args.no_export:
            export_native(model, output / "native_mtp")
        if rank == 0:
            (output / "SUCCESS").write_text(
                f"Completed global step {stop_step} of {args.max_steps}\n"
            )
            root_logger.info("Training and export completed: %s", output)
    finally:
        prefetcher.close()


def main():
    args = parse_args()
    log_dir = args.log_dir if args.log_dir is not None else Path(args.output)
    log_dir.mkdir(parents=True, exist_ok=True)
    setup_root_logger()
    setup_metric_logger(args.logger, run_name=".", output_dir=str(log_dir))
    try:
        if args.logger == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter  # noqa: PLC0415

            del SummaryWriter
        run_training(args)
    finally:
        logging.shutdown()
        if distributed.is_initialized():
            distributed.destroy_process_group()


if __name__ == "__main__":
    main()

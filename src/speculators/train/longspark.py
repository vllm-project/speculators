"""Single-device online LongSpark training with a colocated HF verifier."""

import json
import logging
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from speculators.models.longspark import LongSparkDraftModel, LongSparkTrainingModel
from speculators.models.longspark.capture import capture_target_features
from speculators.models.longspark.sampling import has_trainable_block
from speculators.train.config import TrainConfig
from speculators.train.optimizers import build_optimizers

logger = logging.getLogger("speculators")


def _examples(path: Path, limit: int, block_size: int, device: torch.device):
    """Stream one unpadded document at a time. Never attend across documents."""
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            tokens = record["input_ids"]
            mask = record["loss_mask"]
            if len(tokens) != len(mask):
                raise ValueError("loss_mask must align with input_ids")
            if has_trainable_block(mask[:limit], block_size):
                yield (
                    torch.tensor([tokens[:limit]], device=device, dtype=torch.long),
                    torch.tensor([mask[:limit]], device=device, dtype=torch.bool),
                )


def train_longspark(cfg: TrainConfig):
    """Train on tokenized JSONL with FP32 master weights and optional BF16 AMP."""
    trainer = cfg.trainer
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or trainer.fsdp_shard:
        raise ValueError("LongSpark in-process capture requires a single process")
    if cfg.draft.draft_config or cfg.draft.from_pretrained:
        raise ValueError("Online LongSpark initializes a fresh draft from the verifier")
    device = torch.accelerator.current_accelerator() or torch.device("cpu")
    dtype = getattr(torch, cfg.data.hidden_states_dtype)
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("use float32 or bfloat16 for LongSpark")
    target = (
        AutoModelForCausalLM.from_pretrained(
            cfg.verifier.verifier_name_or_path, dtype=dtype, attn_implementation="sdpa"
        )
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    options = cfg.flatten()
    draft = LongSparkDraftModel.from_training_args(target.config, **options).to(device)
    if len(draft.target_layer_ids) != cfg.draft.num_layers:
        raise ValueError("num_layers must match target_layer_ids")
    call, _ = draft.get_trainer_kwargs(**options)
    model = LongSparkTrainingModel(
        draft, target.model.embed_tokens, target.lm_head, target.model.norm, **call
    )
    cfg.save(trainer.save_path)
    if not cfg.dry_run:
        _train(cfg, model, target, device, dtype)
    draft.save_pretrained(trainer.save_path)


def _train(cfg, model, target, device, dtype):
    draft = model.draft_model
    optimizers = build_optimizers(draft, cfg.optimizer)
    step = 0
    accumulation = cfg.trainer.gradient_accumulation_steps
    for _epoch in range(cfg.trainer.epochs):
        draft.zero_grad(set_to_none=True)
        examples = _examples(
            Path(cfg.data.data_path), cfg.data.total_seq_len, draft.block_size, device
        )
        for index, (ids, mask) in enumerate(examples, 1):
            features = capture_target_features(target, ids, draft.target_layer_ids)
            with torch.autocast(
                device.type, dtype=dtype, enabled=dtype == torch.bfloat16
            ):
                numerator, denominator, _ = model(ids, mask, **features)
                loss = numerator / denominator
            (loss / accumulation).backward()
            if index % accumulation:
                continue
            torch.nn.utils.clip_grad_norm_(
                draft.parameters(), cfg.optimizer.max_grad_norm, error_if_nonfinite=True
            )
            for optimizer in optimizers:
                optimizer.step()
            draft.zero_grad(set_to_none=True)
            step += 1
            if step % cfg.trainer.log_freq == 0:
                logger.info("LongSpark step %d loss %.6f", step, loss.item())
            if step == cfg.trainer.max_steps:
                return
    if step == 0:
        raise ValueError("no complete update from supervised LongSpark blocks")

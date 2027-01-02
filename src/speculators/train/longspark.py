"""LongSpark training with a frozen Hugging Face verifier per worker."""

import json
import os
from functools import cached_property
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModelForCausalLM

from speculators.models.longspark import LongSparkDraftModel, LongSparkTrainingModel
from speculators.models.longspark.capture import capture_target_features
from speculators.models.longspark.sampling import has_trainable_block
from speculators.train.config import TrainConfig
from speculators.train.distributed import get_dp_rank, get_dp_size


def _examples(path: Path, limit: int, block_size: int):
    """Stream one unpadded document at a time. Never attend across documents."""
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            tokens = record["input_ids"]
            mask = record["loss_mask"]
            if len(tokens) != len(mask):
                raise ValueError("loss_mask must align with input_ids")
            if has_trainable_block(mask[:limit], block_size):
                yield tokens[:limit], mask[:limit]


class _Documents(IterableDataset):
    """One unpadded document per batch. Count valid rows without running Qwen."""

    def __init__(self, cfg, draft, target):
        self.path = Path(cfg.data.data_path)
        self.limit = cfg.data.total_seq_len
        self.block_size = draft.block_size
        self.layers = draft.target_layer_ids
        self.target = target
        self.rank = get_dp_rank()
        self.replicas = get_dp_size()

    @cached_property
    def _size(self) -> int:
        return sum(1 for _ in _examples(self.path, self.limit, self.block_size))

    def __len__(self) -> int:
        return self._size // self.replicas

    def __iter__(self):
        device = self.target.device
        # Shard after filtering. Drop an incomplete group so all ranks step together.
        examples = _examples(self.path, self.limit, self.block_size)
        for tokens, mask in islice(
            examples, self.rank, len(self) * self.replicas, self.replicas
        ):
            ids = torch.tensor([tokens], device=device, dtype=torch.long)
            yield {
                "input_ids": ids,
                "loss_mask": torch.tensor([mask], device=device, dtype=torch.bool),
                "document_ids": torch.zeros_like(ids),
                "error_records": 0,
                **capture_target_features(self.target, ids, self.layers),
            }


def build_longspark(cfg: TrainConfig):
    """Create the registered draft, feature batches and frozen training objective."""
    trainer = cfg.trainer
    if trainer.fsdp_shard:
        raise ValueError("LongSpark does not support --fsdp-shard")
    if int(os.environ.get("WORLD_SIZE", "1")) != get_dp_size():
        raise ValueError("Launch LongSpark with torchrun to initialize all workers")
    if trainer.save_best:
        raise ValueError("LongSpark has no validation split for --save-best")
    if cfg.draft.draft_config or cfg.draft.from_pretrained:
        raise ValueError("Online LongSpark initializes a fresh draft from the verifier")
    device = torch.accelerator.current_accelerator(
        check_available=True
    ) or torch.device("cpu")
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
    objective = LongSparkTrainingModel(
        draft, target.model.embed_tokens, target.lm_head, target.model.norm, **call
    )
    # Keep model initialization identical but sample anchors independently.
    if get_dp_size() > 1:
        torch.manual_seed(cfg.seed + get_dp_rank())
    # Iterator creation must not advance the anchor sampling RNG.
    loader = DataLoader(
        _Documents(cfg, draft, target), batch_size=None, generator=torch.Generator()
    )
    return (
        draft,
        loader,
        {"objective": objective, "total_seq_len": cfg.data.total_seq_len},
    )

#!/usr/bin/env python3
"""Offline acceptance length of DFlash/DSpark speculators on target responses.

Scores a speculator on responses written by the target alone, without running
speculative decoding (Zhao and Cai, arXiv 2610.10411, Section 3.4). For each
response token, min(1, q / p) is the probability that it came from an accepted
draft; from these, the script computes the expected number of draft rounds and
the acceptance length, counted as in vLLM.
The target runs only in vLLM (--tensor-parallel-size GPUs): it writes the
responses, then one prefill per response saves its hidden states, as
scripts/launch_vllm.py does for training data. The speculator runs on one GPU.

First use: the target writes one response per prompt, then they are scored.
Prompt files are JSONL with a "prompt" string or a "messages" list per row.
--responses receives one JSONL file per prompt file. --target-hidden-states
receives, per response, the target's hidden states at the layers the speculator
reads and at the last layer, from which p is computed with the target's final
norm and LM head (about 31 KB per token for Qwen3-4B and a speculator that reads
5 layers).

    python scripts/evaluate/evaluate_mal.py \
        --model Qwen/Qwen3-4B \
        --speculator RedHatAI/Qwen3-4B-speculator.dspark \
        --prompts PATH-TO-PROMPTS/*.jsonl \
        --extra-inputs '{"temperature":0.6,"top_p":0.95,"top_k":20}' \
        --responses PATH-TO-RESPONSES \
        --target-hidden-states PATH-TO-HIDDEN-STATES \
        --output-artifact-dir PATH-TO-OUTPUT

Subsequent uses: score another speculator on saved responses (from a first use,
or other files in the same format). Each response's recorded sampling settings
are used. Responses whose hidden states are in --target-hidden-states skip the
target; the others are extracted first (by default into the output directory).

    python scripts/evaluate/evaluate_mal.py \
        --model Qwen/Qwen3-4B \
        --speculator PATH-TO-SPECULATOR \
        --responses PATH-TO-RESPONSES \
        --target-hidden-states PATH-TO-HIDDEN-STATES \
        --output-artifact-dir PATH-TO-OUTPUT

Results: acceptance.csv (the columns of scripts/evaluate/evaluate.py) and
per_response.jsonl, plus eval_command.txt.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import hashlib
import json
import logging
import os
import shlex
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoConfig

from speculators import SpeculatorModel, SpeculatorModelConfig, provenance

logger = logging.getLogger("evaluate_mal")

DEVICE = "cuda"
DTYPE = torch.bfloat16
ANCHORS_PER_FORWARD = 512  # round starts per drafter forward
SELECT_ANCHORS = "speculators.models.dflash.core.select_anchors"
SAMPLING_KEYS = ("temperature", "top_p", "top_k")  # what p(x_t) depends on
# Tokens per extraction batch: vLLM writes hidden states asynchronously from host
# memory, so batches bound that memory (about 2 GB for Qwen3-4B).
EXTRACT_TOKENS_PER_BATCH = 65536
# vLLM copies each response's hidden states on the GPU before writing them (about
# 1 GB for 32k tokens of Qwen3-4B), so extraction leaves 20% of GPU memory free.
EXTRACT_GPU_MEMORY_UTILIZATION = 0.8
WRITE_TIMEOUT_S = 600
# Same generation defaults as scripts/evaluate/evaluate.py.
DEFAULT_EXTRA_INPUTS = (
    '{"temperature":1,"chat_template_kwargs":{"enable_thinking":true},'
    '"max_completion_tokens":32768}'
)


def generate_responses(
    model: str, prompts: list[Path], out_dir: Path, extra: dict, tp: int
) -> None:
    """Write one target response per prompt to <out_dir>/<dataset>.jsonl.

    Prompt rows hold a "prompt" string or a "messages" list. Response rows use
    the regenerate-responses format: input_ids, loss_mask and metadata.
    """
    # CUDA is already initialized here, so vLLM's engine process must be spawned.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM, SamplingParams  # noqa: PLC0415 - only needed here

    sampling = {
        "temperature": extra.get("temperature", 1.0),
        "top_p": extra.get("top_p", 1.0),
        "top_k": extra.get("top_k", -1),
    }
    max_tokens = extra.get("max_completion_tokens", extra.get("max_tokens"))
    params = SamplingParams(**sampling, max_tokens=max_tokens, seed=extra.get("seed"))
    llm = LLM(model, tensor_parallel_size=tp)
    for path in prompts:
        out = out_dir / f"{path.stem}.jsonl"
        if out.exists():
            raise SystemExit(f"{out} exists; remove it or run without --prompts")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        chats = [
            r.get("messages") or [{"role": "user", "content": r["prompt"]}]
            for r in rows
        ]
        outputs = llm.chat(
            chats, params, chat_template_kwargs=extra.get("chat_template_kwargs")
        )
        with out.open("w") as handle:
            for index, output in enumerate(outputs):
                prompt = output.prompt_token_ids or []
                response = output.outputs[0].token_ids
                row = {
                    "id": f"{path.stem}-{index}",
                    "input_ids": [*prompt, *response],
                    "loss_mask": [0] * len(prompt) + [1] * len(response),
                    "metadata": {
                        "finish_reason": output.outputs[0].finish_reason,
                        "sampling_params": sampling,
                    },
                }
                handle.write(json.dumps(row) + "\n")
        logger.info("%s: wrote %d responses", out, len(rows))
    del llm  # free the GPUs for the next step
    gc.collect()
    torch.cuda.empty_cache()


def hidden_states_path(
    cache: Path, model: str, layer_ids: list[int], row: dict
) -> Path:
    key = json.dumps([model, layer_ids, row["input_ids"]])
    return cache / f"{hashlib.sha256(key.encode()).hexdigest()}.safetensors"


def extract_hidden_states(
    model: str, rows: list[dict], layer_ids: list[int], cache: Path, tp: int
) -> None:
    """Save the target's hidden states for each response not yet in *cache*.

    Uses vLLM's extract_hidden_states method, as scripts/launch_vllm.py does for
    training data: one prefill per response, saved as [tokens, layers, hidden].
    """
    # Identical responses share one file; extract each file once, since two
    # requests writing one path in the same batch wait on each other's lock.
    todo: dict[Path, dict] = {}
    for row in rows:
        path = hidden_states_path(cache, model, layer_ids, row)
        if not path.exists():
            todo.setdefault(path, row)
    if not todo:
        return
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM, SamplingParams, TokensPrompt  # noqa: PLC0415

    aux = {"eagle_aux_hidden_state_layer_ids": layer_ids}
    llm = LLM(
        model,
        tensor_parallel_size=tp,
        gpu_memory_utilization=EXTRACT_GPU_MEMORY_UTILIZATION,
        speculative_config={
            "method": "extract_hidden_states",
            "num_speculative_tokens": 1,
            "draft_model_config": {"hf_config": aux},
        },
        kv_transfer_config={
            "kv_connector": "ExampleHiddenStatesConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {
                "shared_storage_path": str(cache),
                "allow_custom_save_path": True,
            },
        },
    )
    batch: list[tuple[Path, dict]] = []
    for index, item in enumerate(todo.items()):
        batch.append(item)
        tokens = sum(len(r["input_ids"]) for _, r in batch)
        if tokens < EXTRACT_TOKENS_PER_BATCH and index + 1 < len(todo):
            continue
        paths = [path for path, _ in batch]
        prompts = [TokensPrompt(prompt_token_ids=r["input_ids"]) for _, r in batch]
        params = [
            SamplingParams(
                max_tokens=1,
                extra_args={"kv_transfer_params": {"hidden_states_path": str(path)}},
            )
            for path in paths
        ]
        llm.generate(prompts, params, use_tqdm=False)
        for path in paths:  # wait for the writes before the next batch
            wait_for_write(path)
        batch = []
    logger.info("saved hidden states of %d responses", len(todo))
    del llm
    gc.collect()
    torch.cuda.empty_cache()


def wait_for_write(path: Path) -> None:
    """Wait until vLLM's asynchronous write of *path* has finished."""
    deadline = time.monotonic() + WRITE_TIMEOUT_S
    with open(f"{path}.lock") as lock:
        while True:  # vLLM holds LOCK_EX on the lock file while writing
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise SystemExit(f"vLLM did not finish writing {path}") from None
                time.sleep(0.1)


def read_hidden_states(path: Path) -> torch.Tensor:
    """[tokens, layers, hidden] for one response."""
    wait_for_write(path)
    return load_file(path, device=DEVICE)["hidden_states"]


def expected_rounds(accept: np.ndarray) -> np.ndarray:
    """Expected draft rounds that commit at least k tokens, k = 1 .. drafts + 1.

    accept[n, j] is the probability that response token n + j came from draft j
    of the round that starts after n committed tokens. The first response token
    comes from prefill, so the first draft round starts after it.
    """
    num_tokens, num_drafts = accept.shape
    position = np.arange(num_tokens)[:, None] + np.arange(num_drafts)
    accept = np.where(position < num_tokens, accept, 0.0)
    # reach[n, k - 1]: the round after n accepts its first k - 1 drafts.
    reach = np.ones((num_tokens, num_drafts + 1))
    reach[:, 1:] = np.cumprod(accept, axis=1)
    # commit[n][k - 1]: that round commits exactly k tokens.
    commit = reach.copy()
    commit[:, :num_drafts] *= 1.0 - accept
    commit_rows = commit.tolist()

    starts = [0.0] * num_tokens  # probability that a round starts after token t
    if num_tokens > 1:
        starts[1] = 1.0
    for t in range(2, num_tokens):
        for k in range(1, min(num_drafts + 1, t - 1) + 1):
            starts[t] += starts[t - k] * commit_rows[t - k][k - 1]

    # A round after n commits k + 1 tokens only if token n + k exists.
    starts_arr = np.array(starts)
    return np.array(
        [
            starts_arr[: num_tokens - k] @ reach[: num_tokens - k, k]
            for k in range(num_drafts + 1)
        ]
    )


def token_probs(logits, tokens, temperature, top_p, top_k) -> torch.Tensor:
    """Probability of each token after vLLM's temperature, top-k and top-p."""
    logits = logits.float() / temperature
    if top_p >= 1.0 and not 0 < top_k < logits.shape[-1]:
        return logits.log_softmax(-1).gather(-1, tokens[:, None]).squeeze(-1).exp()
    if 0 < top_k < logits.shape[-1]:
        logits, ids = logits.topk(top_k, dim=-1)
    else:
        logits, ids = logits.sort(dim=-1, descending=True)
    probs = logits.softmax(dim=-1)
    # vLLM drops a token once the tokens ranked above it hold top_p mass.
    probs = probs.masked_fill(probs.cumsum(-1) - probs >= top_p, 0.0)
    probs = probs / probs.sum(-1, keepdim=True)
    return (probs * (ids == tokens[:, None])).sum(-1)


class _Drafter:
    """A DFlash or DSpark checkpoint with a draft block at every round start."""

    def __init__(self, path: str, num_drafts: int | None):
        config = SpeculatorModelConfig.from_pretrained(path)
        if config.speculators_model_type not in ("dflash", "dspark"):
            raise SystemExit(f"{path}: only DFlash and DSpark are supported")
        # Dense SDPA masks: flex attention would recompile for every length.
        config.transformer_layer_config._attn_implementation = "sdpa"
        model: Any = SpeculatorModel.from_pretrained(path, config=config)  # type: ignore[call-arg]
        if model.use_draft_vocab:
            raise SystemExit(f"{path}: reduced draft vocabularies are not supported")
        self.model = model.to(DEVICE, DTYPE).eval()
        self.name = path.rstrip("/").split("/")[-1]
        self.verifier = config.speculators_config.verifier.name_or_path
        self.layer_ids = list(model.target_layer_ids)
        self.first_slot = 0 if config.sample_from_anchor else 1  # DFlash: anchor
        self.num_drafts = num_drafts or config.block_size - self.first_slot
        self.model.block_size = self.first_slot + self.num_drafts

    @torch.no_grad()
    def acceptance(self, features, row, p, methods) -> dict[str, np.ndarray]:
        """min(1, q / p) per method; [n, j] is draft j of the round after n.

        features: [tokens, layers * hidden], the target hidden states it reads.
        """
        prompt_len = row["prompt_len"]
        num_tokens = len(row["input_ids"]) - prompt_len
        # Pad so the last blocks fit; the padding is after every anchor.
        pad = self.model.block_size
        ids = torch.tensor([row["input_ids"] + [0] * pad], device=DEVICE)
        states = torch.nn.functional.pad(features[None], (0, 0, 0, pad))
        drafts = torch.arange(self.num_drafts, device=DEVICE)
        temperature = row["sampling"]["temperature"]
        result = {m: np.zeros((num_tokens, len(drafts)), np.float32) for m in methods}

        for first in range(0, num_tokens, ANCHORS_PER_FORWARD):
            last = min(first + ANCHORS_PER_FORWARD, num_tokens)
            starts = torch.arange(first, last, device=DEVICE)
            # The round after n committed tokens is anchored at the n-th one.
            logits = self._block_logits(states, ids, prompt_len - 1 + starts)
            target = starts[:, None] + drafts  # response index each draft guesses
            valid = target < num_tokens
            target = target.clamp(max=num_tokens - 1)
            tokens, p_target = ids[0, prompt_len + target], p[target]
            for method in methods:
                if method == "greedy":
                    q = (logits.argmax(-1) == tokens).float()
                else:
                    log_q = (logits.float() / temperature).log_softmax(-1)
                    q = log_q.gather(-1, tokens[..., None]).squeeze(-1).exp()
                # p = 0 only if the recomputed target drops a sampled token.
                accept = torch.where(
                    p_target > 0, (q / p_target).clamp(max=1.0), (q > 0).float()
                )
                accept = torch.where(valid, accept, 0.0)
                result[method][first : first + len(starts)] = accept.cpu().numpy()
        return result

    def _block_logits(self, states, ids, anchors) -> torch.Tensor:
        """Draft logits [anchors, drafts, vocab] of the blocks at the anchors."""
        mask, docs = torch.ones_like(ids, dtype=torch.bool), torch.zeros_like(ids)
        positions = torch.arange(ids.shape[1], device=DEVICE)[None]
        valid = torch.ones_like(anchors, dtype=torch.bool)
        # prepare_backbone_inputs draws random training anchors; use ours.
        with mock.patch(SELECT_ANCHORS, return_value=(anchors, valid)):
            inputs, layout = self.model.prepare_backbone_inputs(
                states, ids, mask, docs, positions, len(anchors)
            )
        hidden = self.model.backbone(*inputs)
        logits = self.model.lm_head(hidden)
        # DSpark adds its Markov bias here; DFlash returns None.
        correction = self.model.apply_training_correction(
            hidden, logits, None, layout, ids, docs
        )
        if correction is not None:
            logits = correction[0]
        return logits.view(len(anchors), -1, logits.shape[-1])[:, self.first_slot :]


def load_responses(path: Path, limit: int | None, given: dict | None) -> list[dict]:
    """Rows of one prompt and one response, with the sampling they were drawn with.

    Each row's recorded sampling_params are used; --extra-inputs (*given*) fills
    in rows that record none and must agree with rows that do.
    """
    rows = []
    for line in path.read_text().splitlines()[:limit]:  # limit None: all
        row = json.loads(line)
        row["prompt_len"] = row["loss_mask"].index(1)
        recorded = row.get("metadata", {}).get("sampling_params") or given
        if recorded is None:
            raise SystemExit(f"{path}: responses record no sampling; pass it")
        for key in SAMPLING_KEYS:
            if (
                given
                and key in given
                and key in recorded
                and given[key] != recorded[key]
            ):
                raise SystemExit(f"{path}: --extra-inputs {key} differs from responses")
        params = {"top_p": 1.0, "top_k": -1, **recorded}
        row["sampling"] = {key: params[key] for key in SAMPLING_KEYS}
        rows.append(row)
    return rows


def summarize(dataset: str, records: list[dict], drafter, methods) -> list[dict]:
    """acceptance.csv rows, with the column names of scripts/evaluate."""
    drafted = sum(r["response_tokens"] - 1 for r in records)  # prefill gives one
    rows = []
    for method in methods:
        at_least = np.array([r["results"][method] for r in records])
        rounds = at_least[:, 0].sum()
        length = drafted / rounds
        row = {
            "dataset": dataset,
            "speculator": drafter.name,
            "draft_sample_method": method,
            "responses": len(records),
            "acceptance_length": round(length, 4),
            "acceptance_rate_pct": round(100 * (length - 1) / drafter.num_drafts, 2),
        }
        for k in range(1, drafter.num_drafts + 1):
            rate = at_least[:, k].sum() / rounds
            row[f"acceptance_rate_pos_{k}_pct"] = round(100 * rate, 2)
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def save_eval_provenance(output_dir: Path) -> None:
    """Write ``eval_command.txt`` into *output_dir*, as scripts/evaluate does."""
    try:
        sha = provenance.git_sha(provenance.find_package_repo("speculators"))
        lines = [f"# Timestamp: {datetime.now(UTC).isoformat()}", f"# Git SHA: {sha}"]
        lines += [*provenance.package_versions(), shlex.join(sys.argv)]
        path = output_dir / "eval_command.txt"
        provenance.atomic_write(path, "\n".join(lines) + "\n")
    except OSError:
        logger.warning("Failed to save eval_command.txt", exc_info=True)


@torch.no_grad()
def score(row: dict, drafter: _Drafter, path: Path, layer_ids, methods) -> dict:
    """Expected rounds with >= k tokens, per draft method, for one response."""
    states = read_hidden_states(path)
    order = [layer_ids.index(i) for i in drafter.layer_ids]
    features = states[:, order].flatten(1)
    # p from the target's last layer, through its final norm and LM head.
    start = row["prompt_len"]  # the state at position i predicts token i + 1
    last, tokens = states[start - 1 : -1, -1], torch.tensor(row["input_ids"][start:])
    model = drafter.model
    probs = [
        token_probs(
            model.verifier_lm_head(model.verifier_norm(h)), x, **row["sampling"]
        )
        for h, x in zip(last.split(2048), tokens.to(DEVICE).split(2048), strict=True)
    ]
    p = torch.cat(probs)
    accept = drafter.acceptance(features, row, p, methods)
    return {method: expected_rounds(a).tolist() for method, a in accept.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    add = parser.add_argument
    add("--model", required=True, help="target model")
    add("--speculator", required=True, help="DFlash or DSpark checkpoint")
    add("--responses", type=Path, required=True, help="directory of JSONL files")
    add("--prompts", nargs="+", type=Path, help="JSONL files to generate from")
    add("--extra-inputs", help="generation settings as JSON; see DEFAULT_EXTRA_INPUTS")
    add("--output-artifact-dir", type=Path, required=True)
    choices = ["greedy", "probabilistic"]
    add("--draft-sample-method", nargs="+", default=["greedy"], choices=choices)
    add("--num-speculative-tokens", type=int, help="default: the block size")
    add("--target-hidden-states", type=Path, help="default: in the output dir")
    add("--tensor-parallel-size", type=int, default=1, help="for the target in vLLM")
    add("--max-samples", type=int, help="first N responses of each file")
    args = parser.parse_args(argv)
    logging.basicConfig(format="%(asctime)s %(message)s")
    logger.setLevel(logging.INFO)

    args.output_artifact_dir.mkdir(parents=True, exist_ok=False)
    save_eval_provenance(args.output_artifact_dir)
    given = json.loads(args.extra_inputs) if args.extra_inputs else None
    tp = args.tensor_parallel_size
    if args.prompts:
        args.responses.mkdir(parents=True, exist_ok=True)
        extra = {**json.loads(DEFAULT_EXTRA_INPUTS), **(given or {})}
        generate_responses(args.model, args.prompts, args.responses, extra, tp)
        files = [args.responses / f"{path.stem}.jsonl" for path in args.prompts]
    else:  # regenerate-responses also writes *.errors.jsonl next to its output
        files = sorted(args.responses.glob("*.jsonl"))
        files = [path for path in files if not path.name.endswith(".errors.jsonl")]
    if not files:
        parser.error(f"no responses in {args.responses}; pass --prompts")
    rows = {path: load_responses(path, args.max_samples, given) for path in files}

    # The speculator's input layers, plus the target's last layer for p.
    config = SpeculatorModelConfig.from_pretrained(args.speculator)
    target_config = AutoConfig.from_pretrained(args.model)
    num_layers = getattr(target_config, "text_config", target_config).num_hidden_layers
    layer_ids = sorted({*config.aux_hidden_state_layer_ids, num_layers})
    cache = (
        args.target_hidden_states or args.output_artifact_dir / "target_hidden_states"
    )
    cache.mkdir(parents=True, exist_ok=True)
    all_rows = [row for file_rows in rows.values() for row in file_rows]
    extract_hidden_states(args.model, all_rows, layer_ids, cache, tp)
    missing = [
        r["id"]
        for r in all_rows
        if not hidden_states_path(cache, args.model, layer_ids, r).exists()
    ]
    if missing:
        raise SystemExit(f"hidden states missing for {len(missing)} responses")

    methods = args.draft_sample_method
    drafter = _Drafter(args.speculator, args.num_speculative_tokens)
    if drafter.verifier != args.model:
        logger.warning("%s was trained for %s", drafter.name, drafter.verifier)
    csv_rows = []
    with (args.output_artifact_dir / "per_response.jsonl").open("w") as handle:
        for path, file_rows in rows.items():
            records = []
            for row in file_rows:
                states = hidden_states_path(cache, args.model, layer_ids, row)
                record = {
                    "dataset": path.stem,
                    "id": row["id"],
                    "primary_id": row.get("primary_id", row["id"]),
                    "response_tokens": len(row["input_ids"]) - row["prompt_len"],
                    "results": score(row, drafter, states, layer_ids, methods),
                }
                handle.write(json.dumps(record) + "\n")
                records.append(record)
            csv_rows += summarize(path.stem, records, drafter, methods)
            logger.info("%s: scored %d responses", path.stem, len(records))
    write_csv(args.output_artifact_dir / "acceptance.csv", csv_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

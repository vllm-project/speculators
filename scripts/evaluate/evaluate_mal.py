#!/usr/bin/env python3
"""Offline acceptance length of DFlash/DSpark speculators on target responses.

Scores speculators on responses written by the target alone, without running
speculative decoding (Zhao and Cai, arXiv 2610.10411, Section 3.4): min(1, q / p)
per response token gives the expected number of draft rounds, counted as in vLLM.
Needs one GPU; the first use also needs vLLM.

First use: the target writes one response per prompt, then they are scored.
Prompt files are JSONL with a "prompt" string or a "messages" list per row.
--responses receives one JSONL file per prompt file. The optional
--target-hidden-states-and-prob-cache receives, per response, the target's hidden
states at the layers the speculator reads (about 26 KB per response token for
Qwen3-4B) and the target probability of each response token (4 bytes per token).

    python scripts/evaluate/evaluate_mal.py \
        --model Qwen/Qwen3-4B \
        --speculator RedHatAI/Qwen3-4B-speculator.dspark \
        --prompts PATH-TO-PROMPTS/*.jsonl \
        --extra-inputs '{"temperature":0.6,"top_p":0.95,"top_k":20}' \
        --responses PATH-TO-RESPONSES \
        --target-hidden-states-and-prob-cache PATH-TO-CACHE \
        --output-artifact-dir PATH-TO-OUTPUT

Subsequent uses: score another speculator on saved responses (from a first use,
or other files in the same format). Each response's recorded sampling settings
are used. Responses with an entry in --target-hidden-states-and-prob-cache skip
the target model; without the flag, or for responses not yet cached, the target
runs (and, with the flag, its outputs are cached).

    python scripts/evaluate/evaluate_mal.py \
        --model Qwen/Qwen3-4B \
        --speculator PATH-TO-SPECULATOR \
        --responses PATH-TO-RESPONSES \
        --target-hidden-states-and-prob-cache PATH-TO-CACHE \
        --output-artifact-dir PATH-TO-OUTPUT

Results: acceptance.csv (the columns of scripts/evaluate/evaluate.py) and
per_response.jsonl, plus eval_command.txt.
"""

from __future__ import annotations

import argparse
import csv
import functools
import gc
import hashlib
import json
import logging
import os
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from speculators import SpeculatorModel, SpeculatorModelConfig, provenance

logger = logging.getLogger("evaluate_mal")

DEVICE = "cuda"
DTYPE = torch.bfloat16
ANCHORS_PER_FORWARD = 512  # round starts per drafter forward
SELECT_ANCHORS = "speculators.models.dflash.core.select_anchors"
SAMPLING_KEYS = ("temperature", "top_p", "top_k")  # what p(x_t) depends on
# Same generation defaults as scripts/evaluate/evaluate.py.
DEFAULT_EXTRA_INPUTS = (
    '{"temperature":1,"chat_template_kwargs":{"enable_thinking":true},'
    '"max_completion_tokens":32768}'
)


def generate_responses(model: str, prompts: list[Path], out_dir: Path, extra: dict):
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
    llm = LLM(model)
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
    del llm  # free the GPU for the target and speculators
    gc.collect()
    torch.cuda.empty_cache()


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


@functools.cache
def load_target(name: str, layer_ids: tuple[int, ...]) -> tuple[Any, dict]:
    """The target, with hooks that capture the hidden states drafters read.

    Layer id i is the input of decoder layer i, as in vLLM's
    ``eagle_aux_hidden_state_layer_ids``; the last id is the final norm's input.
    """
    model: Any = AutoModelForCausalLM.from_pretrained(name, dtype=DTYPE)
    model = model.to(DEVICE).eval()
    layers, captured = model.model.layers, {}
    for i in layer_ids:
        module = model.model.norm if i == len(layers) else layers[i]

        def hook(_module, args, kwargs, i=i):
            captured[i] = args[0] if args else kwargs["hidden_states"]

        module.register_forward_pre_hook(hook, with_kwargs=True)
    return model, captured


@torch.no_grad()
def target_outputs(row: dict, name: str, layer_ids: list[int], cache: Path | None):
    """Hidden states per layer id and p(x_t) for one response, cached if asked."""
    key = json.dumps([name, layer_ids, row["sampling"], row["input_ids"]])
    path = cache / f"{hashlib.sha256(key.encode()).hexdigest()}.pt" if cache else None
    if path and path.exists():
        return torch.load(path, map_location=DEVICE)

    model, captured = load_target(name, tuple(layer_ids))
    input_ids = torch.tensor([row["input_ids"]], device=DEVICE)
    final = model.model(input_ids=input_ids, use_cache=False).last_hidden_state[0]
    start = row["prompt_len"]  # the state at position i predicts token i + 1
    states, tokens = final[start - 1 : -1], input_ids[0, start:]
    chunks = zip(states.split(2048), tokens.split(2048), strict=True)
    probs = [token_probs(model.lm_head(h), x, **row["sampling"]) for h, x in chunks]
    outputs = ({i: captured[i] for i in layer_ids}, torch.cat(probs))
    if path:
        torch.save(outputs, path)
    return outputs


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
    def acceptance(self, hidden, row, p, methods) -> dict[str, np.ndarray]:
        """min(1, q / p) per method; [n, j] is draft j of the round after n."""
        prompt_len = row["prompt_len"]
        num_tokens = len(row["input_ids"]) - prompt_len
        # Pad so the last blocks fit; the padding is after every anchor.
        pad = self.model.block_size
        ids = torch.tensor([row["input_ids"] + [0] * pad], device=DEVICE)
        states = torch.cat([hidden[i] for i in self.layer_ids], dim=-1)
        states = torch.nn.functional.pad(states, (0, 0, 0, pad))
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


def score(row: dict, drafter: _Drafter, args: argparse.Namespace) -> dict:
    """Expected rounds with >= k tokens, per draft method."""
    hidden, p = target_outputs(
        row, args.model, drafter.layer_ids, args.target_hidden_states_and_prob_cache
    )
    accept = drafter.acceptance(hidden, row, p, args.draft_sample_method)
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
    add(
        "--target-hidden-states-and-prob-cache",
        type=Path,
        help="saves the target's hidden states and token probabilities per "
        "response; reruns skip the target",
    )
    add("--max-samples", type=int, help="first N responses of each file")
    args = parser.parse_args(argv)
    logging.basicConfig(format="%(asctime)s %(message)s")
    logger.setLevel(logging.INFO)

    args.output_artifact_dir.mkdir(parents=True, exist_ok=False)
    save_eval_provenance(args.output_artifact_dir)
    given = json.loads(args.extra_inputs) if args.extra_inputs else None
    if args.prompts:
        args.responses.mkdir(parents=True, exist_ok=True)
        extra = {**json.loads(DEFAULT_EXTRA_INPUTS), **(given or {})}
        generate_responses(args.model, args.prompts, args.responses, extra)
        files = [args.responses / f"{path.stem}.jsonl" for path in args.prompts]
    else:  # regenerate-responses also writes *.errors.jsonl next to its output
        files = sorted(args.responses.glob("*.jsonl"))
        files = [path for path in files if not path.name.endswith(".errors.jsonl")]
    if not files:
        parser.error(f"no responses in {args.responses}; pass --prompts")

    methods = args.draft_sample_method
    drafter = _Drafter(args.speculator, args.num_speculative_tokens)
    if drafter.verifier != args.model:
        logger.warning("%s was trained for %s", drafter.name, drafter.verifier)
    if args.target_hidden_states_and_prob_cache:
        args.target_hidden_states_and_prob_cache.mkdir(parents=True, exist_ok=True)

    csv_rows = []
    with (args.output_artifact_dir / "per_response.jsonl").open("w") as handle:
        for path in files:
            records = []
            for row in load_responses(path, args.max_samples, given):
                record = {
                    "dataset": path.stem,
                    "id": row["id"],
                    "primary_id": row.get("primary_id", row["id"]),
                    "response_tokens": len(row["input_ids"]) - row["prompt_len"],
                    "results": score(row, drafter, args),  # method -> rounds
                }
                handle.write(json.dumps(record) + "\n")
                records.append(record)
            csv_rows += summarize(path.stem, records, drafter, methods)
            logger.info("%s: scored %d responses", path.stem, len(records))
    write_csv(args.output_artifact_dir / "acceptance.csv", csv_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

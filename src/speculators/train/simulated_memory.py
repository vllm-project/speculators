"""DNeo rejection memory from simulated speculative rounds (on-policy, offline).

Serving drafts greedily, so a round's draft is a function of its context. With
speculative sampling, a greedy draft token ``d`` is accepted with probability
``p(d)`` and, when rejected, the replacement is drawn from ``p`` without ``d``:
the law of a target-sampled rollout's token at that position, ``= d`` or not. So
walking a target-sampled rollout round by round with the current drafter,
accepting drafts while they match the rollout, gives the rounds, rejected drafts
and next anchors of serving that rollout's prompt with this drafter, in
distribution.

Per training batch: draft greedily (no gradients), walk each document's rounds into
a trace, take its rejected branches (``branches_from_trace``), fetch the target's
features at them (``ExtractedBranchFeatures``) and attach them as the rejection
memory of the block each rejection anchors. The memory is packed on pinned CPU
memory in a pool thread and moved to the device with one non-blocking copy per
field.

Approximation: the drafts are made without memory, while in serving each round
after a rejection drafts with the previous round's memory.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import torch

from speculators.train.rejection_memory import Branch, branches_from_trace

__all__ = ["SimulatedMemory", "walk_rounds"]

FeaturesFn = Callable[[list[int], list[Branch]], list[torch.Tensor]]


def walk_rounds(
    tokens: list[int], start: int, end: int, drafts: dict[int, list[int]]
) -> list[dict]:
    """The speculative rounds along ``tokens[start:end]`` (one document), as trace
    records (``anchor_index``, ``proposed``, ``accepted``, ``memory_positions``).

    ``drafts[a]``: the drafter's tokens for positions ``a + 1, a + 2, ..`` when
    anchored at ``a``. The first round anchors at ``start``; a round accepts its
    drafts while they equal the rollout's tokens, and the next round anchors at
    the first position not accepted. Rounds stop at ``end`` or at an anchor with
    no drafts. Drafts past ``end`` are dropped (nothing verifies them)."""
    trace, anchor = [], start
    while anchor < end - 1 and anchor in drafts:
        proposed = list(drafts[anchor][: end - 1 - anchor])
        k = 0
        while k < len(proposed) and proposed[k] == tokens[anchor + 1 + k]:
            k += 1
        fork = anchor + 1 + k
        trace.append(
            {
                "anchor_index": anchor,
                "proposed": proposed,
                "accepted": k,
                "memory_positions": list(range(fork, anchor + 1 + len(proposed))),
            }
        )
        anchor = fork
    return trace


def _visited(anchors: torch.Tensor, accepted: torch.Tensor, documents) -> torch.Tensor:
    """Which ``anchors`` the documents' rounds visit, as ``walk_rounds`` walks them:
    from each round's anchor ``a``, the next is ``a + 1 + accepted`` (capped at
    the document's end)."""
    acc = dict(zip(anchors.tolist(), accepted.tolist(), strict=True))
    seen = set()
    for _, start, e in documents:
        a = start
        while a < e - 1 and a in acc:
            seen.add(a)
            a += 1 + min(acc[a], e - 1 - a)
    return torch.tensor(
        [a in seen for a in acc], dtype=torch.bool, device=anchors.device
    )


class SimulatedMemory:
    """Attaches simulated on-policy rejection memory to a training batch.

    Args:
        features: the target's features at rejected branches of one document:
            ``features(document tokens, branches)`` -> one ``[n, layers, H]`` tensor
            per branch (``ExtractedBranchFeatures``).
        max_rows: memory rows per batch, padded (static shapes).
        max_branches: rejected branches per document given memory (a random
            subset; each costs one extraction request). The other rejecting
            rounds' blocks train without memory, like fully accepted ones.
        anchors: ``"walk"`` drafts at every candidate anchor and walks each
            document's rounds (serving's anchor distribution); ``"sampled"``
            drafts only at ``max_branches`` random anchors per document, one
            round each (anchors not conditioned on a previous rejection).
        lookahead: return each batch one call late, its branch features
            extracted in the background while the previous batch trains. The
            drafts are then one optimizer step old. The first batch trains once
            without memory as well; the last one is left out.
        chunk: anchors drafted per forward (``"walk"``; ``"sampled"`` drafts
            ``max_branches`` at a time). Larger chunks draft faster and take
            more memory (~``chunk * block_size`` hidden rows per forward).
    """

    def __init__(
        self,
        features: FeaturesFn,
        *,
        max_rows: int = 8192,
        max_branches: int = 1024,
        anchors: str = "walk",
        lookahead: bool = False,
        chunk: int = 2048,
        seed: int = 0,
    ):
        if anchors not in ("walk", "sampled"):
            raise ValueError(f"anchors must be 'walk' or 'sampled', got {anchors!r}")
        self.features, self.max_rows = features, max_rows
        self.max_branches, self.anchors, self.lookahead = (
            max_branches,
            anchors,
            lookahead,
        )
        self.chunk = max_branches if anchors == "sampled" else chunk
        self._rng = random.Random(seed)
        self._pool = ThreadPoolExecutor(2)  # collection + packing, one per batch
        self._pool_features = ThreadPoolExecutor(8)  # one features call per document
        self._pending: dict | None = None
        self.stats: dict[str, float] = {}

    @torch.no_grad()
    def __call__(self, model, batch: dict, cpu_batch: dict | None = None) -> dict:
        """``batch`` on the training device; ``cpu_batch`` the same batch on the CPU
        (what the trainer moved), read instead of ``batch`` so that nothing here
        waits for the GPU."""
        if not self.lookahead:
            out = self._finish(self._prepare(model, batch, cpu_batch))
        else:
            pending = self._pending
            self._pending = self._prepare(model, batch, cpu_batch)
            out = batch if pending is None else self._finish(pending)
        return out

    @staticmethod
    def _documents(document_ids: torch.Tensor, loss_mask: torch.Tensor):
        """``(document start, first anchor, end)`` per document of the pack: the
        first round anchors at the first generated token."""
        docs, mask = document_ids[0].tolist(), loss_mask[0].tolist()
        out, i, n = [], 0, len(docs)
        while i < n:
            if docs[i] == -1:
                i += 1
                continue
            j = i
            while j < n and docs[j] == docs[i]:
                j += 1
            first = next((q for q in range(i + 1, j) if mask[q]), None)
            if first is not None:
                out.append((i, first, j))
            i = j
        return out

    def _traces(self, model, batch: dict, tokens: list[int], documents):
        """Each document's simulated rounds, as a trace in packed positions."""
        input_ids, loss_mask = batch["input_ids"], batch["loss_mask"]
        if self.anchors == "walk":
            spans = [list(range(s, e - 1)) for _, s, e in documents]
        else:  # max_branches random anchors per document
            spans = [
                sorted(
                    self._rng.sample(range(s, e - 1), min(self.max_branches, e - 1 - s))
                )
                for _, s, e in documents
            ]
        candidates = torch.tensor([a for span in spans for a in span], dtype=torch.long)
        anchor_mask = torch.zeros_like(loss_mask)
        anchor_mask[0, candidates.to(input_ids.device)] = 1
        anchors, drafts = model.greedy_drafts(
            batch["hidden_states"],
            input_ids,
            anchor_mask,
            batch["document_ids"],
            candidates.to(input_ids.device),
            position_ids=batch.get("position_ids"),
            chunk=self.chunk,
            # drafts are completed only at the anchors the walks visit
            select=(lambda at, acc: _visited(at, acc, documents))
            if self.anchors == "walk"
            else None,
        )
        drafts_at = dict(zip(anchors.tolist(), drafts.tolist(), strict=True))
        if self.anchors == "walk":
            return [walk_rounds(tokens, s, e, drafts_at) for _, s, e in documents]
        # one round at each sampled anchor
        return [
            [
                r
                for a in span
                if a in drafts_at
                for r in walk_rounds(tokens, a, e, {a: drafts_at[a]})
            ]
            for span, (_, _, e) in zip(spans, documents, strict=True)
        ]

    def _prepare(self, model, batch: dict, cpu_batch: dict | None) -> dict:
        """Draft and walk, then submit the branch extraction and the packing of the
        batch's memory to a pool thread (no waiting here)."""
        cpu = cpu_batch if cpu_batch is not None else batch
        documents = self._documents(cpu["document_ids"], cpu["loss_mask"])
        tokens = cpu["input_ids"][0].tolist()
        positions = (
            cpu["position_ids"][0].tolist()
            if "position_ids" in cpu
            else list(range(len(tokens)))
        )
        t0 = time.perf_counter()
        traces = self._traces(model, batch, tokens, documents) if documents else []
        t1 = time.perf_counter()
        # each document's branches, in document-local positions (its extraction
        # requests start at the document, as its context request did)
        docs = []
        for (d0, _, e), trace in zip(documents, traces, strict=True):
            local = [
                {
                    **r,
                    "anchor_index": r["anchor_index"] - d0,
                    "memory_positions": [q - d0 for q in r["memory_positions"]],
                }
                for r in trace
            ]
            branches = branches_from_trace(tokens[d0:e], local)
            if len(branches) > self.max_branches:
                branches = sorted(
                    self._rng.sample(branches, self.max_branches), key=lambda b: b.fork
                )
            if branches:
                docs.append((d0, tokens[d0:e], branches))
        job = self._pool.submit(
            self._collect, docs, positions, batch["hidden_states"].dtype
        )
        return {"batch": batch, "traces": traces, "job": job, "draft_s": t1 - t0}

    def _collect(self, docs, positions: list[int], dtype: torch.dtype) -> dict:
        """(Pool thread.) The documents' branch features, packed into the batch's
        memory on pinned CPU memory: rows ``[max_rows, layers * H]``, their RoPE
        positions and the anchor of the block reading each (-1: padding). Branches
        past ``max_rows`` are dropped, whole, latest first."""
        jobs = [
            self._pool_features.submit(self.features, seq, br) for _, seq, br in docs
        ]
        rows: list[torch.Tensor] = []
        pos: list[int] = []
        anchor: list[int] = []
        for (d0, _, branches), job in zip(docs, jobs, strict=True):
            for branch, feats in zip(branches, job.result(), strict=True):
                n = len(branch.token_ids)
                if len(anchor) + n > self.max_rows:
                    break
                rows.append(feats.flatten(1))
                fork = d0 + branch.fork
                pos.extend(range(positions[fork], positions[fork] + n))
                anchor.extend([fork] * n)
        pin = torch.cuda.is_available()
        width = rows[0].shape[1] if rows else 0
        h = torch.zeros(self.max_rows, width, dtype=dtype, pin_memory=pin)
        p = torch.zeros(self.max_rows, dtype=torch.long, pin_memory=pin)
        a = torch.full((self.max_rows,), -1, dtype=torch.long, pin_memory=pin)
        if rows:
            n = len(anchor)
            h[:n] = torch.cat(rows)
            p[:n] = torch.tensor(pos)
            a[:n] = torch.tensor(anchor)
        return {"h": h, "p": p, "a": a, "n": len(anchor)}

    def _finish(self, pending: dict) -> dict:
        """Wait for the packed memory and move it to the device: one non-blocking
        copy per field, from pinned memory."""
        batch, traces = pending["batch"], pending["traces"]
        t1 = time.perf_counter()
        packed = pending["job"].result()
        n_rounds = sum(len(t) for t in traces)
        n_accepted = sum(r["accepted"] for t in traces for r in t)
        self.stats = {
            "sim/rounds": float(n_rounds),
            "sim/al": (n_accepted + n_rounds) / max(1, n_rounds),
            "sim/memory_rows": float(packed["n"]),
            "sim/draft_walk_ms": pending["draft_s"] * 1000,
            # time the forward waited for the memory (with lookahead: what the
            # previous step's training did not hide)
            "sim/features_wait_ms": (time.perf_counter() - t1) * 1000,
        }
        # the features client's per-request breakdown (ms); the same keys every
        # step (0 without requests), as ranks all-reduce them together
        timings = getattr(self.features, "timings", None) or []
        for i, name in enumerate(("response", "dump_ready", "read")):
            values = sorted(t[i] for t in timings) or [0.0]
            self.stats[f"sim/req_{name}_p50_ms"] = 1000 * values[len(values) // 2]
            self.stats[f"sim/req_{name}_max_ms"] = 1000 * values[-1]
        if not packed["n"]:
            return batch
        device = batch["input_ids"].device
        out = dict(batch)
        out["memory_hidden_states"] = packed["h"].to(device, non_blocking=True)[None]
        out["memory_positions"] = packed["p"].to(device, non_blocking=True)[None]
        out["memory_anchors"] = packed["a"].to(device, non_blocking=True)
        return out

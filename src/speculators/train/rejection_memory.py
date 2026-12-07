"""DNeo rejection memory for training: the target's features at rejected drafts,
computed by vLLM's ``extract_hidden_states``.

A verify round anchored at ``P`` proposes drafts for ``P + 1, P + 2, ...``; the
target accepts ``count`` of them and the round's rejected drafts start at
``fork = P + 1 + count``. Serving's next round attends, K/V only, to the target's
features at those rejected drafts, each computed over ``committed[:fork]`` and
the branch's earlier drafts, at its original position.

That is exactly a causal forward of ``committed[:fork] + rejected``. Two ways to
get it from vLLM, both computing only the branch tokens (the prefix cache serves
the committed sequence, left by the sample's context request) and saving only
their rows (the ``dump_from`` transfer parameter):

- per branch (default): one request ``committed[:fork] + rejected`` each. Any
  attention backend, any target vLLM serves.
- masked (``masked=True``): one request per sequence, ``committed`` followed by
  all its branches, with ``branches = [[fork, length], ...]``: the server's model
  masks each branch to ``committed[:fork]`` and itself, at positions from
  ``fork`` (vLLM's branch prefill model state).

The trace contract (``branches_from_trace``) and its consistency checks follow
seongyun1104/dneo-rejection-memory.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import multiprocessing as mp
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

__all__ = ["Branch", "ExtractedBranchFeatures", "branches_from_trace"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Branch:
    """A verify round's rejected drafts: ``token_ids`` at ``fork, fork + 1, ...``."""

    round: int
    fork: int
    token_ids: tuple[int, ...]

    @property
    def positions(self) -> range:
        return range(self.fork, self.fork + len(self.token_ids))


def branches_from_trace(sequence: list[int], trace: list[dict]) -> list[Branch]:
    """The rejected branches of a trace, in round order (fully accepted rounds have
    none). Each record holds ``anchor_index`` (P), ``proposed`` (the drafts),
    ``accepted`` (their count) and, optionally, ``memory_positions``.

    Raises ``ValueError`` when the accepted drafts are not in the committed
    ``sequence``, or ``memory_positions`` disagrees with the acceptance boundary.
    The first check is partial: a sequence may end inside an accepted run."""
    branches = []
    for index, record in enumerate(trace):
        anchor, count = record["anchor_index"], record["accepted"]
        proposed = list(record["proposed"])
        fork = anchor + 1 + count
        committed = list(sequence[anchor + 1 : fork])
        if committed != proposed[: len(committed)]:
            raise ValueError(
                f"round {index}: accepted drafts are not in the committed sequence"
            )
        rejected = tuple(proposed[count:])
        positions = record.get("memory_positions")
        if positions is not None and list(positions) != list(
            range(fork, fork + len(rejected))
        ):
            raise ValueError(
                f"round {index}: memory positions disagree with the acceptance boundary"
            )
        if rejected:
            branches.append(Branch(index, fork, rejected))
    return branches


class ExtractedBranchFeatures:
    """The target's features at rejected branches, from an ``extract_hidden_states``
    server (the one serving the training context features).

    The requests go out from a separate process (``_ProcessTransport``: one asyncio
    loop, every request of a call in flight at once), so they never compete with
    the training loop for the interpreter; only the dumps are read here.

    Args:
        endpoint: the server's OpenAI base URL (``--vllm-endpoint``).
        model: its served model name (the verifier's).
        num_layers: captured layers the drafter reads (the dump's first ones; the
            server may also capture the final hidden state).
        concurrency: requests in flight at once.
        masked: masked requests (a sequence's branches together) instead of one per
            branch.
        max_prompt_tokens: masked requests' prompt budget: a sequence's branches
            are split across requests that fit it. Default: the server's
            ``max_model_len`` (from ``/models``) less the generated token.
        transport: sends ``[(prompt ids, kv_transfer_params), ...]`` and returns,
            per request, ``(dump path, seconds to response, seconds to dump
            ready)``; default ``_ProcessTransport``.
    """

    def __init__(
        self,
        endpoint: str,
        model: str,
        num_layers: int,
        *,
        concurrency: int = 256,
        timeout: float = 600.0,
        masked: bool = False,
        max_prompt_tokens: int | None = None,
        transport=None,
    ):
        self.num_layers = num_layers
        self.masked = masked
        if masked and max_prompt_tokens is None and transport is None:
            max_prompt_tokens = _server_max_model_len(endpoint, model, timeout) - 1
        self.max_prompt_tokens = max_prompt_tokens
        self.transport = transport or _ProcessTransport(
            endpoint, model, concurrency, timeout
        )
        self._warned_full_dump = False
        # per-request timings of the last call (seconds): response, dump ready, read
        self.timings: list[tuple[float, float, float]] = []

    @staticmethod
    def _request(sequence: list[int], branch: Branch) -> tuple[list[int], dict]:
        """The branch's extraction request: ``committed[:fork] + rejected``, saving
        rows from ``fork`` on (the prefix comes from the prefix cache)."""
        prompt = list(sequence[: branch.fork]) + list(branch.token_ids)
        return prompt, {"dump_from": branch.fork}

    @staticmethod
    def _masked_request(
        sequence: list[int], branches: list[Branch]
    ) -> tuple[list[int], dict]:
        """Branches in one masked request: the committed tokens up to the last
        fork (no branch sees past it), then each branch."""
        prompt = list(sequence[: max(b.fork for b in branches)])
        committed = len(prompt)
        for b in branches:
            prompt += b.token_ids
        params = {
            "dump_from": committed,
            "branches": [[b.fork, len(b.token_ids)] for b in branches],
        }
        return prompt, params

    def _masked_groups(self, branches: list[Branch]) -> list[list[Branch]]:
        """Consecutive branches packed into requests of at most
        ``max_prompt_tokens`` prompt tokens."""
        limit = self.max_prompt_tokens
        groups: list[list[Branch]] = []
        fork = tokens = 0  # the last group's last fork and branch tokens
        for b in branches:
            n = len(b.token_ids)
            if limit is not None and b.fork + n > limit:
                raise ValueError(
                    f"branch at {b.fork} ({n} tokens) exceeds the {limit}-token "
                    "prompt budget"
                )
            if groups and (limit is None or max(fork, b.fork) + tokens + n <= limit):
                groups[-1].append(b)
                fork, tokens = max(fork, b.fork), tokens + n
            else:
                groups.append([b])
                fork, tokens = b.fork, n
        return groups

    def __call__(
        self, sequence: list[int], branches: list[Branch]
    ) -> list[torch.Tensor]:
        """One ``[len(branch), num_layers, hidden]`` tensor per branch, in order."""
        if not branches:
            self.timings = []
            return []
        if self.masked:
            groups = self._masked_groups(branches)
            requests = [self._masked_request(sequence, g) for g in groups]
        else:
            groups = [[b] for b in branches]
            requests = [self._request(sequence, b) for b in branches]
        results = self.transport.fetch(requests)
        out, timings = [], []
        for k, (group, (prompt, _), (path, t_resp, t_ready)) in enumerate(
            zip(groups, requests, results, strict=True)
        ):
            t0 = time.perf_counter()
            try:
                hidden = self._read(group, prompt, Path(path))
            except Exception:
                _remove([later for later, _, _ in results[k + 1 :]])  # not read
                raise
            out += hidden.split([len(b.token_ids) for b in group])
            timings.append((t_resp, t_ready, time.perf_counter() - t0))
        self.timings = timings
        return out

    def _read(self, group: list[Branch], prompt: list[int], dump: Path) -> torch.Tensor:
        """The dump's rows (the group's branch tokens, in order), checked."""
        try:
            with safe_open(str(dump), "pt") as f:
                hidden = f.get_tensor("hidden_states")  # [n, layers (+ final), H]
                token_ids = f.get_tensor("token_ids").tolist()
        finally:
            with contextlib.suppress(OSError):
                dump.unlink()
        expected = [t for b in group for t in b.token_ids]
        # The dump ends at the prompt's end: exactly the branch rows (dump_from
        # honored), from a block boundary (SuffixHiddenStatesConnector), or the
        # whole prompt (dump_from ignored). The branch rows are its tail.
        if len(token_ids) > len(expected):
            if len(token_ids) == len(prompt) and not self._warned_full_dump:
                logger.warning(
                    "the extraction server ignores dump_from and saves whole "
                    "sequences; slicing branch rows client-side (slower)"
                )
                self._warned_full_dump = True
            skip = len(token_ids) - len(expected)
            hidden, token_ids = hidden[skip:], token_ids[skip:]
        if token_ids != expected or hidden.shape[0] != len(expected):
            raise ValueError(
                f"branches at {[b.fork for b in group]}: the dump holds "
                f"{len(token_ids)} tokens, not the branches' {len(expected)}"
            )
        return hidden[:, : self.num_layers]


class _ProcessTransport:
    """Extraction requests from a spawned process: one asyncio loop sends every
    request of a job at once and returns each dump's path once it is written."""

    def __init__(self, endpoint: str, model: str, concurrency: int, timeout: float):
        ctx = mp.get_context("spawn")
        self._jobs, self._results = ctx.Queue(), ctx.Queue()
        self._process = ctx.Process(
            target=_transport_main,
            args=(endpoint, model, concurrency, timeout, self._jobs, self._results),
            daemon=True,
        )
        self._process.start()
        self.timeout = timeout
        self._futures: dict[int, Future] = {}
        self._lock = threading.Lock()
        self._next = 0
        threading.Thread(target=self._collect, daemon=True).start()

    def fetch(self, requests: list[tuple[list[int], dict]]) -> list[tuple]:
        future: Future = Future()
        with self._lock:
            job, self._next = self._next, self._next + 1
            self._futures[job] = future
        self._jobs.put((job, requests))
        deadline = time.monotonic() + self.timeout
        while True:  # fail fast if the transport process died
            try:
                return future.result(timeout=min(5.0, self.timeout))
            except TimeoutError:
                if not self._process.is_alive():
                    raise RuntimeError(
                        "the extraction transport process exited (code "
                        f"{self._process.exitcode})"
                    ) from None
                if time.monotonic() >= deadline:
                    raise

    def _collect(self) -> None:
        while True:
            job, result = self._results.get()
            with self._lock:
                future = self._futures.pop(job)
            if isinstance(result, str):  # the error, as text
                future.set_exception(RuntimeError(result))
            else:
                future.set_result(result)


async def _post(client, url: str, body: dict, attempts: int = 3):
    """POST, retrying connection errors (a request only adds a dump file)."""
    import httpx  # noqa: PLC0415

    for attempt in range(attempts):
        try:
            return await client.post(url, json=body)
        except httpx.TransportError:
            if attempt == attempts - 1:
                raise
            await asyncio.sleep(0.05 * (attempt + 1))
    raise AssertionError("unreachable")


def _server_max_model_len(endpoint: str, model: str, timeout: float) -> int:
    """The served model's ``max_model_len``, from ``/models``."""
    import json  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    url = endpoint.rstrip("/") + "/models"
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
        models = json.loads(response.read())["data"]
    match = [m for m in models if m.get("id") == model] or models
    return int(match[0]["max_model_len"])


def _exists(*paths: Path) -> bool:
    """Whether any of ``paths`` exists (a plain stat: cheap, never blocks long)."""
    return any(p.exists() for p in paths)


def _transport_main(endpoint, model, concurrency, timeout, jobs, results) -> None:
    asyncio.run(_transport_loop(endpoint, model, concurrency, timeout, jobs, results))


def _remove(paths: list[str]) -> None:
    for path in paths:
        with contextlib.suppress(OSError):
            Path(path).unlink()


async def _transport_loop(endpoint, model, concurrency, request_timeout, jobs, results):
    import httpx  # noqa: PLC0415

    from speculators.data_generation.vllm_client import (  # noqa: PLC0415
        wait_for_lock_async,
    )

    # Idle connections expire before the server's keep-alive timeout (uvicorn: 5
    # s), so the pool does not reuse one the server is closing; one that drops
    # anyway is retried (_post).
    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=concurrency,
        keepalive_expiry=2.0,
    )
    slots = asyncio.Semaphore(concurrency)
    loop = asyncio.get_running_loop()
    async with httpx.AsyncClient(timeout=request_timeout, limits=limits) as client:

        async def one(prompt, params):
            async with slots:
                t0 = time.perf_counter()
                body = {
                    "model": model,
                    "prompt": prompt,
                    "max_tokens": 1,
                    "kv_transfer_params": params,
                }
                url = endpoint.rstrip("/") + "/completions"
                response = await _post(client, url, body)
                response.raise_for_status()
                path = Path(response.json()["kv_transfer_params"]["hidden_states_path"])
                t1 = time.perf_counter()
                lock = path.with_name(path.name + ".lock")
                # the connector writes the dump after responding: poll the
                # filesystem for it (no notification to wait on)
                while not _exists(lock, path):  # noqa: ASYNC110
                    await asyncio.sleep(0.001)
                if _exists(lock):
                    with contextlib.suppress(FileNotFoundError):
                        await wait_for_lock_async(
                            str(lock), timeout=request_timeout, poll_interval=0.001
                        )
                return str(path), t1 - t0, time.perf_counter() - t1

        async def run(job, requests):
            out = await asyncio.gather(
                *(one(p, d) for p, d in requests), return_exceptions=True
            )
            errors = [r for r in out if isinstance(r, BaseException)]
            if not errors:
                results.put((job, out))
                return
            # the job fails: remove the dumps its other requests wrote
            _remove([r[0] for r in out if not isinstance(r, BaseException)])
            results.put((job, f"{type(errors[0]).__name__}: {errors[0]}"))

        tasks = set()
        while True:
            item = await loop.run_in_executor(None, jobs.get)
            if item is None:
                break
            task = asyncio.create_task(run(*item))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

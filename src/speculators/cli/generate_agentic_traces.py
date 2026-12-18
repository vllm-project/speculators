"""
Generate agentic traces with Pi and convert them to speculator-format rows.

For each SWE-smith-style dataset instance, a Pi agent runs inside the task
container against a vLLM endpoint and writes a raw execution trace. The command
then renders and tokenizes each trace into speculator-format rows with
``input_ids`` and ``loss_mask``, ready for training.

Usage::

    speculators generate-agentic-traces \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --data ./swe_smith_tasks.jsonl \\
        --render-endpoint http://localhost:8000 \\
        --pi-runtime ./pi-runtime \\
        --output ./traces.jsonl
"""

import json
import logging
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Annotated, NoReturn

import httpx
import typer

from speculators.data_generation.agentic_runner import (
    find_missing_branches,
    generate_traces,
    load_trace_tasks,
    validate_pi_runtime,
    verify_pi_runtime_in_images,
)
from speculators.data_generation.agentic_traces import rows_from_pi_trace
from speculators.data_generation.logging_utils import PipelineLogger
from speculators.data_generation.preprocessing import ProcessorLike, load_processor
from speculators.data_generation.render_client import RenderError, render_conversation
from speculators.data_generation.vllm_client import InvalidResponseError
from speculators.provenance import atomic_write

log = PipelineLogger(__name__)

PI_SETUP_DOCS = (
    "https://docs.vllm.ai/projects/speculators/en/latest/cli/"
    "generate_agentic_traces/#prepare-the-pi-runtime"
)
RenderTrace = Callable[[dict], list[dict] | None]


def _pi_setup_error(detail: str) -> NoReturn:
    typer.echo(
        f"Pi runtime preflight failed: {detail}\nSetup: {PI_SETUP_DOCS}", err=True
    )
    raise typer.Exit(1)


def _resolve_pi_runtime(path: str) -> Path:
    try:
        return validate_pi_runtime(path)
    except (OSError, RuntimeError, ValueError) as exc:
        _pi_setup_error(str(exc))


def _preflight_pi_runtime(runtime: Path, tasks: list[dict]) -> None:
    try:
        verify_pi_runtime_in_images(runtime, tasks)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        _pi_setup_error(str(exc))


def _cleanup_traces(
    trace_path: Path,
    existing_names: set[str],
    results: list[dict],
    output_path: Path,
    trace_path_existed: bool,
) -> None:
    created_ids = {
        result["instance_id"] for result in results if result.get("instance_id")
    }
    for name in created_ids - existing_names:
        entry = trace_path / name
        if not entry.is_dir():
            continue
        if output_path.resolve().is_relative_to(entry.resolve()):
            continue
        shutil.rmtree(entry, ignore_errors=True)
    if not trace_path_existed and trace_path.is_dir() and not any(trace_path.iterdir()):
        trace_path.rmdir()


def _report_rollouts(path: Path, tasks: list[dict], results: list[dict]) -> list[dict]:
    succeeded = []
    errors = {}
    for result in results:
        if not result.get("error") and result.get("trace_path"):
            succeeded.append(result)
        else:
            errors[result["instance_id"]] = {
                "error": result.get("error") or "No trace was collected",
                "error_kind": result.get("error_kind") or "unknown",
            }
    summary = f"Rollouts: {len(succeeded)} succeeded, {len(errors)} failed"
    if errors:
        counts = Counter(error["error_kind"] for error in errors.values())
        breakdown = ", ".join(f"{count} {kind}" for kind, count in counts.most_common())
        summary += f" ({breakdown})"
    log.info(summary)

    if errors:
        rows = (
            {**task, **errors[task["instance_id"]]}
            for task in tasks
            if task["instance_id"] in errors
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, "".join(json.dumps(row) + "\n" for row in rows))
        log.info(f"Failed tasks: {path}")
    else:
        path.unlink(missing_ok=True)
    return succeeded


def _validate_generation_options(
    limit: int | None, max_samples: int | None, seq_length: int, row_mode: str
) -> None:
    if row_mode not in ("per_turn", "per_trace"):
        raise typer.BadParameter("--row-mode must be per_turn or per_trace")
    if seq_length <= 0:
        raise typer.BadParameter(f"--seq-length must be positive, got {seq_length}")
    if limit is not None and limit < 0:
        raise typer.BadParameter(f"--limit must be non-negative, got {limit}")
    if max_samples is not None and max_samples < 0:
        raise typer.BadParameter(
            f"--max-samples must be non-negative, got {max_samples}"
        )


def _preflight_render(endpoint: str, seq_length: int) -> None:
    try:
        token_ids = render_conversation(
            endpoint,
            [{"role": "user", "content": "Hello"}],
            add_generation_prompt=True,
            truncate_prompt_tokens=seq_length,
            truncation_side="right",
            timeout=5.0,
            max_retries=0,
        )
        if not isinstance(token_ids, list) or not token_ids:
            raise InvalidResponseError("Render probe returned no token IDs")
    except (
        httpx.HTTPError,
        InvalidResponseError,
        RenderError,
        ValueError,
        TypeError,
    ) as exc:
        log.error(f"Render preflight failed for --render-endpoint {endpoint}: {exc}")
        raise typer.Exit(1) from exc


def _preflight_branches(tasks: list[dict]) -> None:
    try:
        missing = find_missing_branches(tasks)
    except (OSError, RuntimeError) as exc:
        log.error(f"Branch preflight failed: {exc}")
        raise typer.Exit(1) from exc
    if missing:
        log.error("Branch preflight failed: missing instance branches by image")
        for image, instance_ids in missing.items():
            log.error(f"{image}: {', '.join(instance_ids)}")
        raise typer.Exit(1)


def _render_trace(
    result: dict,
    *,
    processor: ProcessorLike,
    render_endpoint: str,
    seq_length: int,
    row_mode: str,
) -> list[dict] | None:
    try:
        return rows_from_pi_trace(
            result["trace_path"],
            processor=processor,
            render_endpoint=render_endpoint,
            seq_length=seq_length,
            primary_id=result["instance_id"],
            row_mode=row_mode,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning(f"Failed to convert trace for {result['instance_id']}: {exc!r}")
        return None


@contextmanager
def _render_pipeline(
    render: RenderTrace, partial_path: Path | None
) -> Iterator[tuple[Callable[[dict], None] | None, RenderTrace]]:
    if partial_path is None:
        yield None, render
        return

    partial_path.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"Live rows: {partial_path}")
    futures: dict[str, Future[list[dict] | None]] = {}
    with (
        partial_path.open("w", encoding="utf-8") as stream,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):

        def write_rows(result: dict) -> list[dict] | None:
            rows = render(result)
            if rows:
                stream.writelines(
                    json.dumps(row, ensure_ascii=False) + "\n" for row in rows
                )
                stream.flush()
            return rows

        def submit(result: dict) -> None:
            if not result.get("error") and result.get("trace_path"):
                futures[result["instance_id"]] = executor.submit(write_rows, result)

        def rendered(result: dict) -> list[dict] | None:
            return futures[result["instance_id"]].result()

        yield submit, rendered
        # Surface write errors even if the final row limit skipped reading a future.
        for future in futures.values():
            future.result()


def _convert_traces(
    succeeded: list[dict], render: RenderTrace, max_samples: int | None
) -> tuple[list[dict], int]:
    rows: list[dict] = []
    converted = conversion_failed = empty = 0
    for result in succeeded:
        if max_samples is not None and len(rows) >= max_samples:
            break
        trace_rows = render(result)
        if trace_rows is None:
            conversion_failed += 1
        elif trace_rows:
            converted += 1
            rows.extend(trace_rows)
        else:
            empty += 1

    skipped = len(succeeded) - converted - conversion_failed - empty
    log.info(
        f"Conversion: {converted} produced rows, {conversion_failed} failed, "
        f"{empty} produced no rows, {skipped} skipped"
    )
    if max_samples is not None:
        rows = rows[:max_samples]
    return rows, converted


def _run_generate(
    model: str,
    data: list[str],
    output: str,
    render_endpoint: str,
    pi_runtime: str,
    pi_endpoint: str,
    pi_provider: str,
    pi_model: str | None,
    workers: int,
    timeout: int,
    seq_length: int,
    limit: int | None,
    max_samples: int | None,
    tools: str,
    trace_dir: str | None,
    keep_traces: bool,
    row_mode: str = "per_turn",
    resume_from: Path | None = None,
    verify_branches: bool = False,
    incremental_render: bool = False,
) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    _validate_generation_options(limit, max_samples, seq_length, row_mode)

    output_path = Path(output)
    if resume_from is not None and not keep_traces:
        raise typer.BadParameter("--resume-from requires --keep-traces")
    trace_path = Path(trace_dir) if trace_dir is not None else Path(f"{output}.traces")
    failure_path = trace_path / "failed_tasks.jsonl"
    partial_path = Path(f"{output}.partial.jsonl") if incremental_render else None
    paths = [
        p.resolve()
        for p in (output_path, failure_path, partial_path, resume_from)
        if p is not None
    ]
    if len(paths) != len(set(paths)):
        raise typer.BadParameter(
            "Output, failure manifest, partial output and resume paths must be distinct"
        )
    resolved_pi_model = pi_model or model
    trace_path_existed = trace_path.is_dir()
    existing_trace_names = (
        {entry.name for entry in trace_path.iterdir()} if trace_path_existed else set()
    )

    log.section("Generating agentic traces")
    log.config(
        {
            "Target Model": model,
            "Datasets": data,
            "Output": str(output_path),
            "Trace Dir": str(trace_path),
            "Render Endpoint": render_endpoint,
            "Pi Endpoint": pi_endpoint,
            "Pi Model": resolved_pi_model,
            "Workers": workers,
            "Tools": tools,
        }
    )

    runtime = _resolve_pi_runtime(pi_runtime)

    tasks = load_trace_tasks(data)
    if limit is not None:
        tasks = tasks[:limit]
    log.info(f"Loaded {len(tasks)} task(s)")
    if not tasks:
        log.warning("No tasks to run")
        raise typer.Exit(1)

    _preflight_render(render_endpoint, seq_length)
    _preflight_pi_runtime(runtime, tasks)
    processor = load_processor(model)
    if verify_branches:
        _preflight_branches(tasks)

    render = partial(
        _render_trace,
        processor=processor,
        render_endpoint=render_endpoint,
        seq_length=seq_length,
        row_mode=row_mode,
    )
    with _render_pipeline(render, partial_path) as (on_result, get_rows):
        results = generate_traces(
            tasks,
            out_dir=trace_path,
            workers=workers,
            pi_runtime=runtime,
            pi_endpoint=pi_endpoint,
            pi_provider=pi_provider,
            pi_model=resolved_pi_model,
            tools=tools,
            timeout=timeout,
            resume_from=resume_from,
            on_result=on_result,
        )
        succeeded = _report_rollouts(failure_path, tasks, results)
        rows, converted = _convert_traces(succeeded, get_rows, max_samples)

    if not rows:
        log.warning("No training rows were produced")
        raise typer.Exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if partial_path is not None:
        partial_path.unlink()

    if not keep_traces:
        _cleanup_traces(
            trace_path,
            existing_trace_names,
            results,
            output_path,
            trace_path_existed,
        )

    log.section("Done")
    log.success(f"Wrote {len(rows)} row(s) from {converted} trace(s)")
    log.info(f"Output: {output_path}")


def generate_agentic_traces_command(
    model: Annotated[
        str | None,
        typer.Option(
            help="HuggingFace model ID or local path used for tokenizer/processor",
        ),
    ] = None,
    data: Annotated[
        list[str] | None,
        typer.Option(
            "--data",
            help=(
                "SWE-smith-style task dataset: local JSON/JSONL file or directory, "
                "HuggingFace id, or hf: prefix (repeatable)"
            ),
        ),
    ] = None,
    output: Annotated[
        str | None,
        typer.Option(help="Output JSONL path, e.g. traces.jsonl"),
    ] = None,
    render_endpoint: Annotated[
        str | None,
        typer.Option(
            help=(
                "Base URL of a running vLLM server used to render traces "
                "(e.g. http://localhost:8000)"
            ),
        ),
    ] = None,
    pi_runtime: Annotated[
        str | None,
        typer.Option(help=f"Path to the prepared Pi runtime. Setup: {PI_SETUP_DOCS}"),
    ] = None,
    pi_endpoint: Annotated[
        str,
        typer.Option(
            help="OpenAI-compatible endpoint as seen from inside the task container",
        ),
    ] = "http://host.docker.internal:8000/v1",
    pi_provider: Annotated[
        str,
        typer.Option(help="Pi model provider name"),
    ] = "vllm",
    pi_model: Annotated[
        str | None,
        typer.Option(
            help="Model name exposed to Pi by the endpoint (defaults to --model)"
        ),
    ] = None,
    workers: Annotated[
        int,
        typer.Option(help="Number of tasks to run concurrently"),
    ] = 4,
    timeout: Annotated[
        int,
        typer.Option(help="Per-task timeout in seconds"),
    ] = 900,
    seq_length: Annotated[
        int,
        typer.Option(help="Maximum sequence length of an output row"),
    ] = 32768,
    row_mode: Annotated[
        str,
        typer.Option(
            "--row-mode",
            help="Row layout: per_turn, or per_trace when turns share a token prefix",
        ),
    ] = "per_turn",
    limit: Annotated[
        int | None,
        typer.Option(help="Maximum number of tasks to run"),
    ] = None,
    max_samples: Annotated[
        int | None,
        typer.Option(help="Maximum number of output rows to write"),
    ] = None,
    tools: Annotated[
        str,
        typer.Option(help="Comma-separated list of tools enabled for the agent"),
    ] = "read,bash,edit,write",
    trace_dir: Annotated[
        str | None,
        typer.Option(
            help="Directory for raw traces (defaults to <output>.traces)",
        ),
    ] = None,
    incremental_render: Annotated[
        bool,
        typer.Option(
            help="Render completed traces in the background and write live rows"
        ),
    ] = False,
    verify_branches: Annotated[
        bool,
        typer.Option(help="Check selected instance branches before starting rollouts"),
    ] = False,
    resume_from: Annotated[
        Path | None,
        typer.Option(
            dir_okay=False,
            help="Create or reuse a JSON checkpoint of successful rollouts",
        ),
    ] = None,
    keep_traces: Annotated[
        bool,
        typer.Option(
            "--keep-traces/--no-keep-traces",
            help="Keep the raw trace directory after conversion",
        ),
    ] = True,
) -> None:
    """Generate agentic traces and convert them to speculator-format rows.

    Runs a Pi agent for each task in ``--data`` against the vLLM endpoint, then
    renders and tokenizes each trace into rows with ``input_ids``/``loss_mask``
    and writes them to ``--output`` as JSONL. Prepare the Pi runtime before
    running this command (see the setup link under ``--pi-runtime``).
    """

    required = {
        "--model": model,
        "--data": data,
        "--output": output,
        "--render-endpoint": render_endpoint,
        "--pi-runtime": pi_runtime,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        typer.echo(f"Missing option: {', '.join(missing)}", err=True)
        if "--pi-runtime" in missing:
            typer.echo(f"Pi runtime setup: {PI_SETUP_DOCS}", err=True)
        raise typer.Exit(1)

    assert model is not None  # noqa: S101
    assert data is not None  # noqa: S101
    assert output is not None  # noqa: S101
    assert render_endpoint is not None  # noqa: S101
    assert pi_runtime is not None  # noqa: S101

    _run_generate(
        model=model,
        data=data,
        output=output,
        render_endpoint=render_endpoint,
        pi_runtime=pi_runtime,
        pi_endpoint=pi_endpoint,
        pi_provider=pi_provider,
        pi_model=pi_model,
        workers=workers,
        timeout=timeout,
        seq_length=seq_length,
        row_mode=row_mode,
        limit=limit,
        max_samples=max_samples,
        tools=tools,
        trace_dir=trace_dir,
        keep_traces=keep_traces,
        resume_from=resume_from,
        verify_branches=verify_branches,
        incremental_render=incremental_render,
    )

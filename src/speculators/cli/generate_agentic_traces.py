"""
Generate agentic traces with Pi and convert them to speculator-format rows.

For each SWE-smith-style dataset instance, a Pi agent runs inside the task
container against a vLLM endpoint and writes a raw execution trace. The command
then renders and tokenizes each trace into speculator-format rows with
``input_ids`` and ``loss_mask``, ready for training.

Usage::

    speculators generate-agentic-traces setup-pi --path ./pi-runtime

    speculators generate-agentic-traces \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --data ./swe_smith_tasks.jsonl \\
        --render-endpoint http://localhost:8000 \\
        --pi-runtime ./pi-runtime \\
        --output ./traces.jsonl
"""

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Annotated

import httpx
import typer

from speculators.data_generation.agentic_runner import (
    find_missing_branches,
    generate_traces,
    load_trace_tasks,
)
from speculators.data_generation.agentic_traces import rows_from_pi_trace
from speculators.data_generation.logging_utils import PipelineLogger
from speculators.data_generation.preprocessing import ProcessorLike, load_processor
from speculators.data_generation.render_client import RenderError, render_conversation
from speculators.data_generation.vllm_client import InvalidResponseError
from speculators.provenance import atomic_write

log = PipelineLogger(__name__)

DEFAULT_NODE_VERSION = "v24.22.2"
PI_PACKAGE = "@earendil-works/pi-coding-agent@1.5.0"
RIPGREP_VERSION = "15.2.0"
_RIPGREP_ASSETS = {
    "linux-x64": (
        "x86_64",
        "33e15bcf1624b25cdd2a55813a47a2f95dbe126268203e76aa6a585d1e7b149c",
    ),
    "linux-arm64": (
        "aarch64",
        "800b1e7206afe799dfb5a6901f23147cfaabe0e52210538100f61e86e1740915",
    ),
}
RenderTrace = Callable[[dict], list[dict] | None]

generate_agentic_traces_app = typer.Typer(
    help="Generate agentic traces with Pi and convert them to speculator rows.",
)


def _node_platform() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system != "linux":
        raise typer.BadParameter(
            f"unsupported platform {system!r}; only Linux is supported"
        )
    if machine in ("x86_64", "amd64"):
        return "linux-x64"
    if machine in ("aarch64", "arm64"):
        return "linux-arm64"
    raise typer.BadParameter(
        f"unsupported architecture {machine!r}; only x86_64 and arm64 are supported"
    )


def _download_node(version: str, destination: Path) -> None:
    node_platform = _node_platform()
    filename = f"node-{version}-{node_platform}.tar.xz"
    url = f"https://nodejs.org/dist/{version}/{filename}"
    log.info(f"Downloading {url}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        archive = tmp_path / filename
        with urllib.request.urlopen(url) as response, archive.open("wb") as handle:
            shutil.copyfileobj(response, handle)

        extract_dir = tmp_path / "node"
        extract_dir.mkdir()
        with tarfile.open(archive) as tar:
            tar.extractall(extract_dir, filter="data")

        roots = list(extract_dir.iterdir())
        if len(roots) != 1 or not roots[0].is_dir():
            raise typer.BadParameter(f"unexpected layout in {filename}")
        for entry in roots[0].iterdir():
            shutil.move(str(entry), str(destination / entry.name))


def _install_ripgrep(destination: Path) -> None:
    arch, expected_sha256 = _RIPGREP_ASSETS[_node_platform()]
    release = f"ripgrep-{RIPGREP_VERSION}-{arch}-unknown-linux-musl"
    url = f"https://github.com/BurntSushi/ripgrep/releases/download/{RIPGREP_VERSION}/{release}.tar.gz"
    log.info(f"Downloading {url}")

    with tempfile.TemporaryFile() as archive:
        with urllib.request.urlopen(url, timeout=30) as response:
            shutil.copyfileobj(response, archive)
        archive.seek(0)
        if hashlib.file_digest(archive, "sha256").hexdigest() != expected_sha256:
            raise typer.BadParameter(f"SHA-256 mismatch for {release}.tar.gz")
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode="r:gz") as tar:
            member = tar.getmember(f"{release}/rg")
            binary = tar.extractfile(member) if member.isfile() else None
            if binary is None:
                raise typer.BadParameter(
                    f"Expected a regular rg binary in {release}.tar.gz"
                )
            with binary, destination.open("wb") as handle:
                shutil.copyfileobj(binary, handle)
    destination.chmod(0o755)


def _verify_pi(pi_launcher: Path, env: dict[str, str]) -> None:
    log.info(f"Verifying {pi_launcher}")
    version = subprocess.run(  # noqa: S603
        [str(pi_launcher), "--version"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if version.returncode != 0:
        log.error(f"{pi_launcher} --version failed with exit code {version.returncode}")
        if version.stderr:
            log.error(version.stderr.strip())
        raise typer.Exit(1)


def _install_pi(
    path: Path,
    node_version: str,
    force: bool,
) -> None:
    pi_launcher = path / "bin" / "pi"
    env = os.environ.copy()
    env["PATH"] = f"{path / 'bin'}{os.pathsep}{env.get('PATH', '')}"

    if pi_launcher.exists() and not force:
        _verify_pi(pi_launcher, env)
        log.info(f"Pi runtime already installed at {path} (use --force to replace)")
        return

    if path.exists() and any(path.iterdir()) and not pi_launcher.exists() and not force:
        raise typer.BadParameter(
            f"{path} exists and is not an empty Pi runtime; pass --force to replace it"
        )

    if force and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

    _download_node(node_version, path)

    log.info(f"Installing {PI_PACKAGE}")
    npm = shutil.which("npm", path=env["PATH"])
    if npm is None:
        log.error("npm was not found in the downloaded Node runtime")
        raise typer.Exit(1)
    result = subprocess.run(  # noqa: S603
        [npm, "install", "--prefix", str(path), PI_PACKAGE],
        env=env,
        check=False,
    )
    if result.returncode != 0:
        log.error(f"npm install failed with exit code {result.returncode}")
        raise typer.Exit(1)

    bin_dir = path / "bin"
    bin_dir.mkdir(exist_ok=True)
    _install_ripgrep(bin_dir / "rg")
    pi_package_bin = path / "node_modules" / ".bin" / "pi"
    pi_launcher.unlink(missing_ok=True)
    pi_launcher.symlink_to(os.path.relpath(pi_package_bin, bin_dir))

    _verify_pi(pi_launcher, env)

    log.success(f"Pi runtime installed at {path}")
    log.info(f"Next: speculators generate-agentic-traces --pi-runtime {path} ...")


@generate_agentic_traces_app.command("setup-pi")
def setup_pi(
    path: Annotated[
        Path,
        typer.Option(
            "--path",
            "-p",
            help="Directory to install the Pi runtime into",
        ),
    ] = Path("./pi-runtime"),
    node_version: Annotated[
        str,
        typer.Option(help="Node.js version to download"),
    ] = DEFAULT_NODE_VERSION,
    force: Annotated[
        bool,
        typer.Option(help="Replace an existing installation"),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip the confirmation prompt"),
    ] = False,
) -> None:
    """Install a Pi runtime directory for --pi-runtime."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    target = path.resolve()
    if not yes:
        replace_note = " and replace the existing directory" if force else ""
        typer.echo(
            f"Install the Pi runtime in {target}{replace_note}:\n"
            f"  Node.js {node_version} from nodejs.org\n"
            f"  {PI_PACKAGE} from npm\n"
            f"  ripgrep {RIPGREP_VERSION} from GitHub\n"
        )
        if not typer.confirm("Continue?", default=False):
            typer.echo("Aborted.")
            raise typer.Exit(1)
    _install_pi(target, node_version, force)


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

    tasks = load_trace_tasks(data)
    if limit is not None:
        tasks = tasks[:limit]
    log.info(f"Loaded {len(tasks)} task(s)")
    if not tasks:
        log.warning("No tasks to run")
        raise typer.Exit(1)

    _preflight_render(render_endpoint, seq_length)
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
            pi_runtime=pi_runtime,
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


@generate_agentic_traces_app.callback(invoke_without_command=True)
def generate_agentic_traces(
    ctx: typer.Context,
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
        typer.Option(help="Path to the prepared Pi runtime"),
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
    and writes them to ``--output`` as JSONL. Run ``setup-pi`` first to install
    the Pi runtime.
    """
    if ctx.invoked_subcommand is not None:
        return

    required = {
        "--model": model,
        "--data": data,
        "--output": output,
        "--render-endpoint": render_endpoint,
        "--pi-runtime": pi_runtime,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        typer.echo(f"Missing option: {', '.join(missing)}")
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

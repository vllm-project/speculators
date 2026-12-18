"""Run the Pi coding agent inside SWE-smith containers.

Each task row describes a SWE-smith instance: a Docker image checked out at a
buggy revision, plus the problem statement to fix. The runner starts one
container per task, mounts a prepared Pi runtime read-only, points Pi at an
OpenAI-compatible endpoint, and collects the raw Pi event trace and the final
``git diff`` as the candidate patch.

The module imports Docker and Hugging Face ``datasets`` lazily, so it stays
importable and testable without either dependency.
"""

import json
import logging
import os
import shlex
import shutil
import subprocess
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from pathlib import Path
from typing import Any

from speculators.data_generation.agentic_traces import (
    CAPTURE_EXTENSION,
    TOKEN_IDS_FILENAME,
    TokenCaptureError,
    read_pi_token_turns,
)
from speculators.provenance import atomic_write

logger = logging.getLogger(__name__)

__all__ = [
    "build_pi_prompt",
    "find_missing_branches",
    "generate_traces",
    "load_trace_tasks",
    "run_pi_trace",
    "validate_pi_runtime",
    "verify_pi_runtime_in_images",
]

_REQUIRED_FIELDS = ("instance_id", "image_name", "problem_statement")
_OPTIONAL_FIELDS = ("repo", "FAIL_TO_PASS", "PASS_TO_PASS")
_WORKDIR = "/testbed"
_TASK_PLATFORM = "linux/amd64"
_RUNTIME_MOUNT = "/opt/pi-runtime"
_RUNTIME_PATH = (
    f"{_RUNTIME_MOUNT}/bin:{_RUNTIME_MOUNT}/node_modules/.bin:"
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)
_PI_HOME = "/root/.pi/agent"
_PROMPT_PATH = "/run-input/prompt.txt"
_CAPTURE_PATH = "/run-input/capture-token-ids.mjs"
_CAPTURE_OUTPUT = "/tmp/speculators-token-ids.jsonl"  # noqa: S108


def build_pi_prompt(task: dict) -> str:
    """Build the agent prompt for a SWE-smith task row."""
    return (
        "You are working in /testbed, a repository checked out at a commit "
        "that contains a bug.\n"
        "Fix the issue described below with minimal changes to non-test source "
        "files. Do not modify tests.\n"
        "You may inspect files, run commands, and edit files. Stop when the "
        "fix is complete. The harness collects `git diff`.\n\n"
        "<problem_statement>\n"
        f"{task['problem_statement']}\n"
        "</problem_statement>\n"
    )


def _models_config(*, endpoint: str, provider: str, model: str) -> dict:
    return {
        "providers": {
            provider: {
                "name": provider,
                "baseUrl": endpoint,
                "api": "openai-completions",
                "apiKey": "EMPTY",
                "models": [
                    {
                        "id": model,
                        "name": model,
                        "input": ["text"],
                        "cost": {
                            "input": 0,
                            "output": 0,
                            "cacheRead": 0,
                            "cacheWrite": 0,
                        },
                    }
                ],
            }
        }
    }


def _settings_config(tools: str) -> dict:
    return {
        "defaultProjectTrust": "always",
        "defaultTools": [t.strip() for t in tools.split(",") if t.strip()],
        "compaction": {"enabled": False},
    }


def _unsafe_instance_id(instance_id: Any) -> str | None:
    """Return a reason when ``instance_id`` is not a single path component."""
    if not isinstance(instance_id, str) or not instance_id:
        return "instance_id must be a non-empty string"
    path = Path(instance_id)
    if (
        instance_id in (".", "..")
        or "/" in instance_id
        or "\\" in instance_id
        or path.is_absolute()
        or path.name != instance_id
    ):
        return f"unsafe instance_id '{instance_id}': must be a single path component"
    return None


def _child_path(out_dir: str | Path, *parts: str) -> Path:
    root = Path(out_dir).resolve()
    path = Path(out_dir).joinpath(*parts)
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError(f"Refusing to write outside output directory: {resolved}")
    return path


def _normalize_row(row: Any, *, source: str, index: int) -> dict | None:
    if not isinstance(row, dict):
        logger.warning("Skipping %s row %d: not a JSON object", source, index)
        return None
    normalized: dict[str, Any] = {}
    for field in _REQUIRED_FIELDS:
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            logger.warning(
                "Skipping %s row %d: missing or empty '%s'", source, index, field
            )
            return None
        normalized[field] = value.strip()
    unsafe = _unsafe_instance_id(normalized["instance_id"])
    if unsafe:
        logger.warning("Skipping %s row %d: %s", source, index, unsafe)
        return None
    for field in _OPTIONAL_FIELDS:
        if field in row:
            normalized[field] = row[field]
    return normalized


def _rows_from_json_file(path: Path) -> list[Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        rows = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning("Skipping invalid JSON line in %s: %s", path, exc)
        return rows
    payload = json.loads(text)
    if isinstance(payload, list):
        return payload
    logger.warning("Skipping %s: expected a JSON array of task rows", path)
    return []


def _rows_from_local_path(path: Path) -> list[Any]:
    if path.is_dir():
        rows: list[Any] = []
        files = sorted((*path.rglob("*.json"), *path.rglob("*.jsonl")))
        for file in files:
            rows.extend(_rows_from_json_file(file))
        return rows
    return _rows_from_json_file(path)


def _parse_hf_spec(spec: str) -> tuple[str, str | None, str]:
    """Split an ``hf:<id>[:<subset>:<split>]`` spec, or treat it as an id."""
    if not spec.startswith("hf:"):
        return spec, None, "train"
    parts = spec.removeprefix("hf:").split(":")
    match parts:
        case [hf_id]:
            return hf_id, None, "train"
        case [hf_id, split]:
            return hf_id, None, split
        case [hf_id, subset, split]:
            return hf_id, subset, split
        case _:
            raise ValueError(
                f"Invalid hf: spec '{spec}'. "
                f"Expected hf:<dataset_id>[:<subset>:<split>]."
            )


def _rows_from_hf(spec: str) -> list[Any]:
    from datasets import load_dataset  # noqa: PLC0415

    hf_id, subset, split = _parse_hf_spec(spec)
    dataset = load_dataset(hf_id, name=subset, split=split)
    return [dict(row) for row in dataset]


def load_trace_tasks(specs: list[str]) -> list[dict]:
    """Load and normalize SWE-smith trace tasks from local or HF sources.

    Args:
        specs: Local ``.json``/``.jsonl`` files, directories of them, or
            ``hf:<id>[:<subset>:<split>]`` / bare Hugging Face dataset ids.

    Returns:
        Rows with ``instance_id``, ``image_name`` and ``problem_statement``
        (plus any of ``repo``/``FAIL_TO_PASS``/``PASS_TO_PASS``). Malformed
        rows and repeated ``instance_id`` values are skipped with a warning.
    """
    tasks: list[dict] = []
    seen_ids: set[str] = set()
    for spec in specs:
        path = Path(spec)
        rows = _rows_from_local_path(path) if path.exists() else _rows_from_hf(spec)
        for index, row in enumerate(rows):
            normalized = _normalize_row(row, source=spec, index=index)
            if normalized is None:
                continue
            instance_id = normalized["instance_id"]
            if instance_id in seen_ids:
                logger.warning(
                    "Skipping %s row %d: duplicate instance_id '%s'",
                    spec,
                    index,
                    instance_id,
                )
                continue
            seen_ids.add(instance_id)
            tasks.append(normalized)
    return tasks


def _require_docker_cli() -> str:
    docker_cli = shutil.which("docker")
    if docker_cli is None:
        raise RuntimeError(
            "The 'docker' CLI is not on PATH. Install Docker and make the "
            "command available before generating traces."
        )
    return docker_cli


def validate_pi_runtime(path: str | Path) -> Path:
    """Check that the runtime is self-contained before asking Docker to mount it."""
    runtime = Path(path).expanduser().resolve()
    if not runtime.is_dir():
        raise ValueError(f"{runtime} is not a directory")
    for name in ("node", "pi", "rg"):
        binary = runtime / "bin" / name
        target = binary.resolve()
        if not target.is_relative_to(runtime):
            raise ValueError(f"{binary} points outside the runtime")
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"{binary} is missing or not executable")
    return runtime


def verify_pi_runtime_in_images(runtime: Path, tasks: list[dict]) -> None:
    """Check that the mounted runtime starts in each selected task image."""
    docker_cli = _require_docker_cli()
    probe = " && ".join(
        f"{_RUNTIME_MOUNT}/bin/{name} --version" for name in ("node", "pi", "rg")
    )
    for image in dict.fromkeys(task["image_name"] for task in tasks):
        logger.info("Checking Pi runtime in %s", image)
        name = f"pi-check-{uuid.uuid4().hex[:12]}"
        command = [
            docker_cli,
            "run",
            "--rm",
            f"--name={name}",
            "--network=none",
            f"--platform={_TASK_PLATFORM}",
            f"--volume={runtime}:{_RUNTIME_MOUNT}:ro",
            f"--env=PATH={_RUNTIME_PATH}",
            "--env=HOME=/tmp",
            "--env=PI_CODING_AGENT_DIR=/tmp/pi-agent",
            "--workdir=/tmp",
            "--entrypoint=/bin/sh",
            "--",
            image,
            "-ecx",
            probe,
        ]
        try:
            result = subprocess.run(  # noqa: S603
                command,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
                errors="replace",
                check=False,
                timeout=300,
            )
        except subprocess.TimeoutExpired as exc:
            with suppress(OSError, subprocess.SubprocessError):
                subprocess.run(  # noqa: S603
                    [docker_cli, "rm", "-f", name],
                    capture_output=True,
                    check=False,
                    timeout=5,
                )
            raise RuntimeError(
                f"Pi runtime check in {image} timed out (including image pull)"
            ) from exc
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(
                f"Pi runtime check in {image} exited with code {result.returncode}: "
                f"{detail}"
            )


def find_missing_branches(tasks: list[dict]) -> dict[str, list[str]]:
    """List missing local instance branches, using one container per image."""
    docker_cli = _require_docker_cli()
    by_image: dict[str, list[str]] = {}
    for task in tasks:
        by_image.setdefault(task["image_name"], []).append(task["instance_id"])

    missing: dict[str, list[str]] = {}
    for image, instance_ids in by_image.items():
        logger.info("Verifying %d instance branch(es) in %s", len(instance_ids), image)
        # `docker run` pulls the image if needed. Only the Git command runs in it.
        result = subprocess.run(  # noqa: S603
            [
                docker_cli,
                "run",
                "--rm",
                "--network=none",
                f"--platform={_TASK_PLATFORM}",
                "--entrypoint=git",
                "--",
                image,
                "-C",
                _WORKDIR,
                "for-each-ref",
                "--format=%(refname)",
                "refs/heads/",
            ],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            errors="replace",
            check=False,
        )
        if result.returncode:
            raise RuntimeError(
                f"Could not list branches in {image}: {result.stderr.strip()}"
            )
        refs = set(result.stdout.splitlines())
        absent = [name for name in instance_ids if f"refs/heads/{name}" not in refs]
        if absent:
            missing[image] = absent
    return missing


def _docker_exec(
    container_name: str, argv: list[str], *, timeout: float | None = None
) -> subprocess.CompletedProcess:
    """Run one command in a container, capturing bytes."""
    return subprocess.run(  # noqa: S603
        ["docker", "exec", container_name, *argv],  # noqa: S607
        capture_output=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        check=False,
    )


def _collect_file(
    container_name: str, remote: str, dest: Path, *, timeout: float | None = None
) -> None:
    proc = _docker_exec(container_name, ["cat", remote], timeout=timeout)
    if proc.returncode == 0:
        dest.write_bytes(proc.stdout)


def run_pi_trace(
    task: dict,
    *,
    pi_runtime: str | Path,
    out_dir: str | Path,
    pi_endpoint: str,
    pi_provider: str,
    pi_model: str,
    tools: str,
    timeout: int,
) -> dict:
    """Run one Pi trace for a SWE-smith task in its Docker image.

    Writes ``prompt.txt``, ``pi-home/{models.json,settings.json}``,
    ``pi.jsonl``, ``token_ids.jsonl``, ``pi.err``, ``pi.rc`` and ``patch.diff`` under
    ``<out_dir>/<instance_id>/``.

    Returns:
        Dict with ``instance_id``, ``trace_path``, ``patch_path``, ``seconds``,
        ``error`` and ``error_kind`` (both ``None`` on success).
    """
    import docker  # type: ignore[import-not-found, import-untyped]  # noqa: PLC0415

    _require_docker_cli()

    instance_id = task["instance_id"]
    unsafe = _unsafe_instance_id(instance_id)
    if unsafe:
        raise ValueError(unsafe)
    run_dir = _child_path(out_dir, instance_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_path = run_dir / "pi.jsonl"
    patch_path = run_dir / "patch.diff"
    token_path = run_dir / TOKEN_IDS_FILENAME
    rc_path = run_dir / "pi.rc"
    err_path = run_dir / "pi.err"
    # A failed collection must not leave a previous attempt's artifacts in place.
    for path in (
        trace_path,
        token_path,
        patch_path,
        rc_path,
        err_path,
        run_dir / "result.json",
    ):
        path.unlink(missing_ok=True)

    pi_home = run_dir / "pi-home"
    pi_home.mkdir(exist_ok=True)
    if (Path(pi_runtime) / "bin" / "rg").is_file():
        # Pi searches its managed bin directory before the runtime on PATH.
        managed_bin = _child_path(run_dir, "pi-home", "bin")
        (managed_bin / "rg").unlink(missing_ok=True)
    (run_dir / "prompt.txt").write_text(build_pi_prompt(task))
    (run_dir / Path(_CAPTURE_PATH).name).write_text(CAPTURE_EXTENSION, encoding="utf-8")
    (pi_home / "models.json").write_text(
        json.dumps(
            _models_config(endpoint=pi_endpoint, provider=pi_provider, model=pi_model),
            indent=2,
        )
    )
    (pi_home / "settings.json").write_text(
        json.dumps(_settings_config(tools), indent=2)
    )

    result: dict[str, Any] = {
        "instance_id": instance_id,
        "trace_path": str(trace_path),
        "patch_path": str(patch_path),
        "seconds": 0.0,
        "error": None,
        "error_kind": None,
    }

    client = docker.from_env()
    name = f"pi-trace-{uuid.uuid4().hex[:12]}"
    create_kwargs: dict[str, Any] = {
        "image": task["image_name"],
        "name": name,
        "detach": True,
        "command": "tail -f /dev/null",
        "platform": _TASK_PLATFORM,
        "mem_limit": "10g",
        "volumes": {
            str(Path(pi_runtime).resolve()): {
                "bind": _RUNTIME_MOUNT,
                "mode": "ro",
            },
            str(pi_home.resolve()): {"bind": _PI_HOME, "mode": "rw"},
            str(run_dir.resolve()): {"bind": "/run-input", "mode": "ro"},
        },
        "extra_hosts": {"host.docker.internal": "host-gateway"},
        "environment": {
            "HOME": "/root",
            "PI_CODING_AGENT_DIR": _PI_HOME,
            "PATH": _RUNTIME_PATH,
        },
    }
    try:
        container = client.containers.create(**create_kwargs)
    except (docker.errors.ImageNotFound, docker.errors.NotFound):
        logger.info("Image %s missing locally, pulling", task["image_name"])
        client.images.pull(task["image_name"])
        container = client.containers.create(**create_kwargs)

    started = time.time()
    deadline = started + timeout

    def remaining() -> float:
        return max(deadline - time.time(), 1.0)

    stage = "setup"
    try:
        container.start()
        stage = "checkout"
        switched = _docker_exec(
            name,
            ["git", "-C", _WORKDIR, "switch", "--no-guess", "--", instance_id],
            timeout=timeout,
        )
        if switched.returncode != 0:
            stderr = switched.stderr.decode(errors="replace")
            raise RuntimeError(f"git switch {instance_id} failed: {stderr}")

        stage = "pi"
        pi_cmd = (
            f"cd {shlex.quote(_WORKDIR)} && "
            "PATH=/opt/pi-runtime/bin:/opt/pi-runtime/node_modules/.bin:$PATH "
            "/opt/pi-runtime/bin/pi "
            f"--provider {shlex.quote(pi_provider)} "
            f"--model {shlex.quote(pi_model)} --mode json --no-session "
            f"--no-extensions --extension {shlex.quote(_CAPTURE_PATH)} "
            f"--tools {shlex.quote(tools)} "
            f"{shlex.quote('@' + _PROMPT_PATH)} "
            "> /tmp/pi.jsonl 2>/tmp/pi.err; echo $? > /tmp/pi.rc"
        )
        try:
            _docker_exec(name, ["/bin/sh", "-lc", pi_cmd], timeout=timeout)
        except subprocess.TimeoutExpired:
            result["error"] = f"TimeoutExpired: Pi exceeded {timeout}s"
            result["error_kind"] = "timeout"

        stage = "artifact"
        _collect_file(name, "/tmp/pi.jsonl", trace_path, timeout=remaining())  # noqa: S108
        _collect_file(name, "/tmp/pi.err", err_path, timeout=remaining())  # noqa: S108
        _collect_file(name, "/tmp/pi.rc", rc_path, timeout=remaining())  # noqa: S108
        _collect_file(name, _CAPTURE_OUTPUT, token_path, timeout=remaining())
        if result["error"] is None:
            try:
                pi_rc = int(rc_path.read_bytes())
            except (FileNotFoundError, ValueError):
                result["error"] = "Missing or invalid Pi exit status (pi.rc)"
                result["error_kind"] = "artifact"
            else:
                if pi_rc != 0:
                    result["error"] = f"Pi exited with code {pi_rc}"
                    result["error_kind"] = "pi"
                elif not trace_path.is_file() or trace_path.stat().st_size == 0:
                    result["error"] = "Missing or empty Pi trace (pi.jsonl)"
                    result["error_kind"] = "artifact"
                else:
                    try:
                        read_pi_token_turns(trace_path)
                    except TokenCaptureError as exc:
                        result["error"] = str(exc)
                        result["error_kind"] = "token_ids"
                    except ValueError as exc:
                        result["error"] = str(exc)
                        result["error_kind"] = "pi"

        diff = _docker_exec(
            name, ["git", "-C", _WORKDIR, "diff", "HEAD"], timeout=remaining()
        )
        patch_path.write_bytes(diff.stdout)
    except Exception as exc:
        if result["error"] is None:
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["error_kind"] = (
                "timeout" if isinstance(exc, subprocess.TimeoutExpired) else stage
            )
    finally:
        result["seconds"] = time.time() - started
        try:
            container.remove(force=True)
        except Exception as exc:
            logger.warning("Failed to remove container %s: %s", name, exc)

    return result


def generate_traces(
    tasks: list[dict],
    *,
    out_dir: str | Path,
    workers: int,
    resume_from: Path | None = None,
    on_result: Callable[[dict], None] | None = None,
    **run_kwargs: Any,
) -> list[dict]:
    """Run Pi traces, optionally trusting a JSON checkpoint of successful results.

    Each new result is saved to ``<out_dir>/<instance_id>/result.json`` before
    calling ``on_result``. Reused results are also passed to the callback.
    """
    saved: dict[str, dict] = {}
    if resume_from is not None:
        if resume_from.exists():
            saved = json.loads(resume_from.read_text(encoding="utf-8"))
            if not isinstance(saved, dict):
                raise ValueError(f"Expected a JSON object in resume file {resume_from}")
        else:
            resume_from.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(resume_from, "{}\n")

    def _has_capture(result: dict) -> bool:
        trace_path = Path(result["trace_path"])
        return (
            trace_path.is_file() and trace_path.with_name(TOKEN_IDS_FILENAME).is_file()
        )

    results: list[dict | None] = [None] * len(tasks)
    pending = []
    for index, task in enumerate(tasks):
        previous = saved.get(task.get("instance_id", ""))
        if (
            previous
            and not previous.get("error")
            and previous.get("trace_path")
            and _has_capture(previous)
        ):
            results[index] = previous
            if on_result is not None:
                on_result(previous)
        else:
            pending.append((index, task))
    reused = len(tasks) - len(pending)
    if resume_from is not None:
        logger.info("Reusing %d/%d rollouts from %s", reused, len(tasks), resume_from)

    def _run(task: dict) -> dict:
        try:
            result = run_pi_trace(task, out_dir=out_dir, **run_kwargs)
        except Exception as exc:
            result = {
                "instance_id": task.get("instance_id"),
                "trace_path": None,
                "patch_path": None,
                "seconds": 0.0,
                "error": f"{type(exc).__name__}: {exc}",
                "error_kind": "setup",
            }
        instance_id = result.get("instance_id")
        if instance_id:
            try:
                run_dir = _child_path(out_dir, instance_id)
                _child_path(run_dir, "result.json")
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "result.json").write_text(json.dumps(result, indent=2))
            except (OSError, ValueError) as exc:
                logger.warning(
                    "Failed to write result.json for %s: %s", instance_id, exc
                )
                message = f"Failed to write result.json: {exc}"
                if result.get("error"):
                    message = f"{result['error']}; {message}"
                else:
                    result["error_kind"] = "result_write"
                result["error"] = message
        return result

    def _record(index: int, result: dict, completed: int) -> None:
        results[index] = result
        if (
            resume_from is not None
            and not result.get("error")
            and result.get("trace_path")
        ):
            saved[result["instance_id"]] = {
                **result,
                "trace_path": str(Path(result["trace_path"]).resolve()),
            }
            atomic_write(resume_from, json.dumps(saved) + "\n")
        logger.info(
            "Trace %d/%d completed: %s (error=%s)",
            completed,
            len(tasks),
            result.get("instance_id"),
            result.get("error"),
        )
        if on_result is not None:
            on_result(result)

    if workers <= 1:
        for completed, (index, task) in enumerate(pending, start=reused + 1):
            _record(index, _run(task), completed)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_run, task): index for index, task in pending}
            for completed, future in enumerate(as_completed(futures), start=reused + 1):
                _record(futures[future], future.result(), completed)

    return [result for result in results if result is not None]

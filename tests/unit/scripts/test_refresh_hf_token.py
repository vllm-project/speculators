"""Tests for .buildkite/scripts/refresh-hf-token.sh."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / ".buildkite"
    / "scripts"
    / "refresh-hf-token.sh"
)


def _write_executable(path: Path, contents: str) -> None:
    path.write_text(contents)
    path.chmod(0o755)


def test_refresh_loop_rotates_per_job_token_file(tmp_path: Path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    count_file = tmp_path / "oidc-count"
    token_file = tmp_path / "hf-token"

    _write_executable(
        fake_bin / "buildkite-agent",
        """#!/usr/bin/env bash
set -euo pipefail
count=0
if [[ -f "${FAKE_OIDC_COUNT_FILE}" ]]; then
  count="$(<"${FAKE_OIDC_COUNT_FILE}")"
fi
count=$((count + 1))
printf '%s' "${count}" > "${FAKE_OIDC_COUNT_FILE}"
printf 'oidc-%s\n' "${count}"
""",
    )
    _write_executable(
        fake_bin / "hf",
        """#!/usr/bin/env bash
set -euo pipefail
printf 'hf-%s\n' "${HF_OIDC_ID_TOKEN}"
""",
    )

    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "FAKE_OIDC_COUNT_FILE": str(count_file),
        "HF_OIDC_RESOURCE": "modelopt-bot",
        "HF_TOKEN_PATH": str(token_file),
        "HF_TOKEN_REFRESH_INTERVAL_SECONDS": "0.05",
    }

    subprocess.run([SCRIPT, "once"], check=True, env=env)  # noqa: S603
    assert token_file.read_text() == "hf-oidc-1"
    assert token_file.stat().st_mode & 0o777 == 0o600

    refresh_loop = subprocess.Popen([SCRIPT, "loop"], env=env)  # noqa: S603
    try:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if token_file.read_text() == "hf-oidc-2":
                break
            time.sleep(0.01)
        assert token_file.read_text() == "hf-oidc-2"
    finally:
        refresh_loop.terminate()
        refresh_loop.wait(timeout=2)

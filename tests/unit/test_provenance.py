from __future__ import annotations

import contextlib
import os
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from speculators.provenance import (
    atomic_write,
    find_package_repo,
    find_repo_root,
    git_diff,
    git_sha,
    package_versions,
    pkg_version,
    run_git,
)


class TestAtomicWrite:
    def test_creates_file(self, tmp_path: Path):
        dest = tmp_path / "out.txt"
        atomic_write(dest, "hello")
        assert dest.read_text() == "hello"

    def test_overwrites_existing(self, tmp_path: Path):
        dest = tmp_path / "out.txt"
        dest.write_text("old")
        atomic_write(dest, "new")
        assert dest.read_text() == "new"

    def test_no_leftover_tmp_files(self, tmp_path: Path):
        dest = tmp_path / "out.txt"
        atomic_write(dest, "data")
        tmp_files = [f for f in tmp_path.iterdir() if f.name.startswith(".")]
        assert tmp_files == []

    def test_closes_fd_and_cleans_up_on_fdopen_error(self, tmp_path: Path):
        dest = tmp_path / "out.txt"
        real_mkstemp = tempfile.mkstemp
        opened_fds: list[int] = []

        def tracking_mkstemp(*args, **kwargs):
            fd, name = real_mkstemp(*args, **kwargs)
            opened_fds.append(fd)
            return fd, name

        with (
            patch(
                "speculators.provenance.tempfile.mkstemp", side_effect=tracking_mkstemp
            ),
            patch(
                "speculators.provenance.os.fdopen", side_effect=OSError("fdopen failed")
            ),
            pytest.raises(OSError, match="fdopen failed"),
        ):
            atomic_write(dest, "data")

        assert len(opened_fds) == 1
        try:
            with pytest.raises(OSError, match="Bad file descriptor"):
                os.fstat(opened_fds[0])
        finally:
            with contextlib.suppress(OSError):
                os.close(opened_fds[0])
        tmp_files = [f for f in tmp_path.iterdir() if f.name.startswith(".")]
        assert tmp_files == []


class TestPkgVersion:
    def test_known_package(self):
        assert pkg_version("speculators") != "not installed"

    def test_unknown_package(self):
        assert pkg_version("nonexistent_pkg_xyz") == "not installed"


class TestFindRepoRoot:
    def test_finds_from_file(self):
        root = find_repo_root(Path(__file__))
        assert root is not None
        assert (root / ".git").exists()

    def test_finds_from_directory(self):
        root = find_repo_root(Path(__file__).parent)
        assert root is not None
        assert (root / ".git").exists()

    def test_returns_none_for_root(self):
        assert find_repo_root(Path("/")) is None


class TestFindPackageRepo:
    def test_finds_speculators(self):
        root = find_package_repo("speculators")
        if root is not None:
            assert (root / ".git").exists()

    def test_returns_none_for_missing(self):
        assert find_package_repo("nonexistent_pkg_xyz") is None


class TestGitSha:
    def test_returns_sha_or_unknown(self):
        sha = git_sha(find_repo_root(Path(__file__)))
        is_hex = len(sha) == 40 and all(c in "0123456789abcdef" for c in sha)
        assert sha == "unknown" or is_hex

    def test_none_returns_unknown(self):
        assert git_sha(None) == "unknown"

    def test_fallback_on_oserror(self):
        with patch("speculators.provenance.subprocess.run", side_effect=OSError):
            assert git_sha(Path("/tmp")) == "unknown"

    def test_fallback_on_timeout(self):
        with patch(
            "speculators.provenance.subprocess.run",
            side_effect=subprocess.TimeoutExpired("git", 5),
        ):
            assert git_sha(Path("/tmp")) == "unknown"

    def test_nonzero_returncode_returns_unknown(self):
        completed = subprocess.CompletedProcess(
            ["git", "rev-parse", "HEAD"],
            128,
            stdout="HEAD\n",
            stderr="fatal: ambiguous argument 'HEAD'",
        )
        with patch("speculators.provenance.subprocess.run", return_value=completed):
            assert git_sha(Path("/tmp")) == "unknown"

    def test_unborn_head_returns_unknown(self, tmp_path: Path):
        repo = tmp_path / "empty_repo"
        repo.mkdir()
        subprocess.run(
            ["git", "init"],  # noqa: S607
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        assert git_sha(repo) == "unknown"


class TestGitDiff:
    def test_none_returns_empty(self):
        assert git_diff(None) == ""

    def test_returns_string(self):
        root = find_repo_root(Path(__file__))
        result = git_diff(root)
        assert isinstance(result, str)

    def test_preserves_trailing_blank_context_line(self, tmp_path: Path):
        diff = "@@ -1,2 +1,2 @@\n-old\n+new\n \n"
        completed = subprocess.CompletedProcess(["git", "diff", "HEAD"], 0, stdout=diff)
        with patch("speculators.provenance.subprocess.run", return_value=completed):
            assert git_diff(tmp_path) == diff

    def test_fallback_on_oserror(self):
        with patch("speculators.provenance.subprocess.run", side_effect=OSError):
            assert git_diff(Path("/tmp")) is None

    def test_nonzero_returncode_returns_none(self):
        completed = subprocess.CompletedProcess(
            ["git", "diff", "HEAD"],
            1,
            stdout="diff --git a/f b/f\n",
            stderr="fatal: not a git repository",
        )
        with patch("speculators.provenance.subprocess.run", return_value=completed):
            assert git_diff(Path("/tmp")) is None

    def test_timeout_returns_none(self):
        with patch(
            "speculators.provenance.subprocess.run",
            side_effect=subprocess.TimeoutExpired("git", 30),
        ):
            assert git_diff(Path("/tmp")) is None


class TestRunGit:
    def test_rev_parse(self):
        root = find_repo_root(Path(__file__))
        if root:
            sha = run_git(["git", "rev-parse", "HEAD"], root)
            assert len(sha) == 40

    def test_failure_returns_empty(self):
        assert run_git(["git", "no-such-command"], ".") == ""

    def test_oserror_returns_empty(self):
        with patch("speculators.provenance.subprocess.run", side_effect=OSError):
            assert run_git(["git", "status"], ".") == ""


class TestPackageVersions:
    def test_returns_header_lines(self):
        lines = package_versions(("speculators",))
        assert len(lines) == 1
        assert lines[0].startswith("# speculators:")

    def test_default_packages(self):
        lines = package_versions()
        assert len(lines) == 5

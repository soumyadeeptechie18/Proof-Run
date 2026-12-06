"""Fast unit tests for path validation, output truncation, and Docker security flags."""

import os
from pathlib import Path

import pytest

from sandbox_mcp.docker_runner import (
    DockerSandboxRunner,
    build_docker_run_command,
    truncate_output,
    validate_relative_path,
)
from sandbox_mcp.models import ExecutionStatus, SandboxConfig


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        " main.py",
        "/etc/passwd",
        "\\Windows\\System32\\cmd.exe",
        "C:\\temp\\evil.py",
        "C:evil.py",
        "../secret.py",
        "sub/../../secret.py",
        "./main.py",
        "folder/",
    ],
)
def test_validate_relative_path_rejects_unsafe_paths(bad_path: str) -> None:
    """Path traversal, absolute paths, and directory paths must raise ValueError."""
    with pytest.raises(ValueError):
        validate_relative_path(bad_path)


def test_validate_relative_path_accepts_clean_paths() -> None:
    """Valid relative file paths should normalize cleanly to POSIX paths."""
    assert str(validate_relative_path("main.py")) == "main.py"
    assert str(validate_relative_path("pkg\\helper.py")) == "pkg/helper.py"


def test_truncate_output_keeps_head_and_tail() -> None:
    """Truncation must preserve the start and the end (where tracebacks live)."""
    raw = (b"START_MARKER_" + b"x" * 2000 + b"_END_TRACEBACK").strip()
    text, truncated = truncate_output(raw, max_bytes=120)

    assert truncated is True
    assert "START_MARKER_" in text
    assert "_END_TRACEBACK" in text
    assert "truncated" in text


def test_truncate_output_does_not_modify_short_text() -> None:
    """Outputs under max_bytes must pass through untouched."""
    text, truncated = truncate_output(b"hello world", max_bytes=100)
    assert truncated is False
    assert text == "hello world"


def test_build_docker_run_command_includes_hardening_flags() -> None:
    """Every container invocation must include strict isolation and resource flags."""
    cmd = build_docker_run_command(
        container_name="sandbox-test-123",
        host_workspace=Path("C:/temp/work"),
        config=SandboxConfig(),
        command=["python", "main.py"],
    )

    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges" in cmd
    assert "--memory=128m" in cmd
    assert "--memory-swap=128m" in cmd
    assert "--cpus=1.0" in cmd
    assert "--pids-limit=32" in cmd
    assert any(part.endswith(":/workspace:ro") for part in cmd)
    assert cmd[-2:] == ["python", "main.py"]


def test_runner_rejects_empty_command() -> None:
    """Calling run() with an empty command list returns INTERNAL_ERROR safely."""
    runner = DockerSandboxRunner()
    result = runner.run({"main.py": "print(1)"}, [])
    assert result.status == ExecutionStatus.INTERNAL_ERROR
    assert result.error_message is not None


def test_stage_files_sets_container_readable_permissions(tmp_path: Path, monkeypatch) -> None:
    """Staged temp dirs and files must be chmod'd so Linux non-root containers can read them."""
    chmod_calls: list[tuple[Path, int]] = []
    real_chmod = os.chmod

    def spy_chmod(path, mode):
        chmod_calls.append((Path(path), mode))
        return real_chmod(path, mode)

    monkeypatch.setattr("sandbox_mcp.docker_runner.os.chmod", spy_chmod)

    runner = DockerSandboxRunner()
    runner._stage_files(tmp_path, {"pkg/helper.py": "x = 1\n"})

    assert (tmp_path, 0o755) in chmod_calls
    assert (tmp_path / "pkg", 0o755) in chmod_calls
    assert (tmp_path / "pkg" / "helper.py", 0o644) in chmod_calls

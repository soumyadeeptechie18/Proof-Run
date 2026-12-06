"""Live integration tests running real untrusted snippets inside Docker containers."""

import pytest

from sandbox_mcp.docker_runner import DockerSandboxRunner
from sandbox_mcp.models import ExecutionStatus, SandboxConfig


@pytest.fixture
def runner() -> DockerSandboxRunner:
    """Fast-timeout sandbox runner for integration tests."""
    config = SandboxConfig(
        timeout_seconds=4.0,
        memory_limit="128m",
        cpus="1.0",
        pids_limit=32,
        max_output_bytes=4_096,
        hard_output_limit_bytes=32_768,
    )
    return DockerSandboxRunner(config=config)


def test_docker_health_check(runner: DockerSandboxRunner) -> None:
    """Docker daemon must be running and live-code-sandbox:latest must exist."""
    healthy, message = runner.check_health()
    assert healthy is True, message


def test_runs_valid_python_with_unicode(runner: DockerSandboxRunner) -> None:
    """Valid Python code executes cleanly and preserves UTF-8 output."""
    result = runner.run(
        {"main.py": 'print("hello café 🚀")\nprint(2 + 3)'},
        ["python", "main.py"],
    )
    assert result.status == ExecutionStatus.SUCCESS
    assert result.exit_code == 0
    assert "hello café 🚀" in result.stdout
    assert "5" in result.stdout


def test_detects_syntax_error(runner: DockerSandboxRunner) -> None:
    """Broken syntax is classified distinctly as SYNTAX_ERROR."""
    result = runner.run(
        {"main.py": "def broken(:\n    pass\n"},
        ["python", "main.py"],
    )
    assert result.status == ExecutionStatus.SYNTAX_ERROR
    assert "SyntaxError" in result.stderr


def test_detects_runtime_error(runner: DockerSandboxRunner) -> None:
    """Unhandled exceptions return RUNTIME_ERROR with a traceback."""
    result = runner.run(
        {"main.py": "print(10 / 0)"},
        ["python", "main.py"],
    )
    assert result.status == ExecutionStatus.RUNTIME_ERROR
    assert "ZeroDivisionError" in result.stderr


def test_kills_infinite_loop_on_timeout(runner: DockerSandboxRunner) -> None:
    """Infinite loops are killed cleanly at the configured timeout."""
    result = runner.run(
        {"main.py": "while True:\n    pass\n"},
        ["python", "main.py"],
    )
    assert result.status == ExecutionStatus.TIMEOUT
    assert result.timed_out is True


def test_stops_output_flooding(runner: DockerSandboxRunner) -> None:
    """Infinite print loops trigger OUTPUT_LIMIT quickly without waiting for timeout."""
    result = runner.run(
        {"main.py": 'while True:\n    print("SPAM_" * 50)\n'},
        ["python", "main.py"],
    )
    assert result.status == ExecutionStatus.OUTPUT_LIMIT
    assert result.stdout_truncated is True


def test_enforces_memory_limit(runner: DockerSandboxRunner) -> None:
    """Memory exhaustion beyond 128m is OOM-killed and classified as MEMORY_LIMIT."""
    result = runner.run(
        {"main.py": "data = bytearray(256 * 1024 * 1024)\nprint(len(data))"},
        ["python", "main.py"],
    )
    assert result.status == ExecutionStatus.MEMORY_LIMIT


def test_blocks_network_access(runner: DockerSandboxRunner) -> None:
    """Containers have --network=none, so outbound connections must fail."""
    code = (
        "import socket\n"
        'socket.create_connection(("1.1.1.1", 80), timeout=1)\n'
    )
    result = runner.run({"main.py": code}, ["python", "main.py"])
    assert result.status == ExecutionStatus.RUNTIME_ERROR
    assert "Network is unreachable" in result.stderr or "OSError" in result.stderr


def test_workspace_and_root_are_read_only(runner: DockerSandboxRunner) -> None:
    """Untrusted code cannot modify /workspace or the container root filesystem."""
    code = (
        "for path in ['/workspace/hack.txt', '/hack.txt']:\n"
        "    try:\n"
        "        with open(path, 'w') as f:\n"
        "            f.write('owned')\n"
        "        raise AssertionError(f'Should not be able to write {path}')\n"
        "    except OSError as e:\n"
        "        print('blocked:', path, type(e).__name__)\n"
    )
    result = runner.run({"main.py": code}, ["python", "main.py"])
    assert result.status == ExecutionStatus.SUCCESS
    assert "blocked: /workspace/hack.txt" in result.stdout
    assert "blocked: /hack.txt" in result.stdout


def test_blocks_fork_bomb_with_pids_limit(runner: DockerSandboxRunner) -> None:
    """Process limit (--pids-limit) stops runaway child-process creation."""
    code = (
        "import os, time\n"
        "for _ in range(100):\n"
        "    pid = os.fork()\n"
        "    if pid == 0:\n"
        "        time.sleep(2)\n"
        "        os._exit(0)\n"
    )
    result = runner.run({"main.py": code}, ["python", "main.py"])
    assert result.status == ExecutionStatus.RUNTIME_ERROR
    assert "BlockingIOError" in result.stderr or "Resource temporarily unavailable" in result.stderr

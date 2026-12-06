"""Additional security hardening and regression tests for the Docker sandbox."""

import os
import subprocess

import anyio

from sandbox_mcp.docker_runner import DockerSandboxRunner
from sandbox_mcp.models import ExecutionStatus, SandboxConfig
from sandbox_mcp.server import create_server


def test_host_environment_secrets_are_not_leaked(monkeypatch) -> None:
    """Host environment variables must never enter the sandbox container."""
    monkeypatch.setenv("SANDBOX_TEST_SECRET_TOKEN", "top-secret-value-123")
    runner = DockerSandboxRunner(config=SandboxConfig(timeout_seconds=5.0))

    code = (
        "import os\n"
        'print("SECRET=" + str(os.environ.get("SANDBOX_TEST_SECRET_TOKEN")))\n'
    )
    result = runner.run({"main.py": code}, ["python", "main.py"])

    assert result.status == ExecutionStatus.SUCCESS
    assert "SECRET=None" in result.stdout
    assert "top-secret-value-123" not in result.stdout


def test_container_runs_as_non_root_with_all_capabilities_dropped() -> None:
    """Container must execute as UID 10001 (non-root) with CapEff == 0."""
    runner = DockerSandboxRunner(config=SandboxConfig(timeout_seconds=5.0))
    code = (
        "import os\n"
        "print('UID=' + str(os.getuid()))\n"
        "with open('/proc/self/status', 'r', encoding='utf-8') as f:\n"
        "    for line in f:\n"
        "        if line.startswith('CapEff:'):\n"
        "            print(line.strip())\n"
    )
    result = runner.run({"main.py": code}, ["python", "main.py"])

    assert result.status == ExecutionStatus.SUCCESS
    assert "UID=10001" in result.stdout
    assert "CapEff:\t0000000000000000" in result.stdout


def test_no_leaked_containers_after_timeout() -> None:
    """Timed-out runs must force-remove their container so zero orphans remain."""
    runner = DockerSandboxRunner(config=SandboxConfig(timeout_seconds=1.5))
    result = runner.run({"main.py": "while True:\n    pass\n"}, ["python", "main.py"])
    assert result.status == ExecutionStatus.TIMEOUT

    ps = subprocess.run(
        ["docker", "ps", "-a", "--filter", "name=sandbox-run-", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert ps.returncode == 0
    assert ps.stdout.strip() == ""


def test_multi_file_nested_imports_work_inside_readonly_workspace() -> None:
    """Nested helper modules in extra_files should import cleanly inside Docker."""
    runner = DockerSandboxRunner(config=SandboxConfig(timeout_seconds=5.0))
    files = {
        "pkg/__init__.py": "",
        "pkg/math_utils.py": "def square(n: int) -> int:\n    return n * n\n",
        "main.py": "from pkg.math_utils import square\nprint(square(7))\n",
    }
    result = runner.run(files, ["python", "main.py"])

    assert result.status == ExecutionStatus.SUCCESS
    assert result.stdout.strip() == "49"


def test_mcp_rejects_path_traversal_in_extra_files() -> None:
    """Path traversal via MCP tool arguments must fail safely without writing outside."""
    server = create_server(runner=DockerSandboxRunner())

    async def _call() -> str:
        res = await server.call_tool(
            "run_python",
            {
                "code": "print('ok')",
                "extra_files": {"../escaped.py": "print('nope')"},
            },
        )
        return res.content[0].text

    payload = anyio.run(_call)
    assert "internal_error" in payload
    assert "Path traversal" in payload

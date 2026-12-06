"""In-process MCPServer tests verifying tool registration, dual modes, and guardrails."""

import json
from typing import Any

import anyio

from sandbox_mcp.models import ExecutionResult, ExecutionStatus
from sandbox_mcp.server import create_server


class _StubRunner:
    """Predictable stub runner to test MCP tool wiring without Docker."""

    def check_health(self) -> tuple[bool, str]:
        return True, "Stub Docker ready"

    def run(self, files: dict[str, str], command: list[str]) -> ExecutionResult:
        if command[:3] == ["python", "-m", "pytest"]:
            if "return False" in files.get("solution.py", ""):
                return ExecutionResult(
                    status=ExecutionStatus.RUNTIME_ERROR,
                    exit_code=1,
                    stdout=(
                        "test_solution.py::test_one FAILED\n"
                        "=== 1 failed in 0.02s ===\n"
                    ),
                    stderr="",
                    duration_seconds=0.05,
                )
            return ExecutionResult(
                status=ExecutionStatus.SUCCESS,
                exit_code=0,
                stdout=(
                    "test_solution.py::test_one PASSED\n"
                    "=== 1 passed in 0.02s ===\n"
                ),
                stderr="",
                duration_seconds=0.05,
            )

        return ExecutionResult(
            status=ExecutionStatus.SUCCESS,
            exit_code=0,
            stdout="stub output\n",
            stderr="",
            duration_seconds=0.02,
        )


def _extract_payload(call_result: Any) -> Any:
    """Decode structured or text JSON payload from MCPServer.call_tool()."""
    if getattr(call_result, "structured_content", None) is not None:
        return call_result.structured_content
    text = call_result.content[0].text
    return json.loads(text)


def test_mcp_server_exposes_all_expected_tools() -> None:
    """MCPServer must register all 6 sandbox and problem-catalog tools."""
    server = create_server(runner=_StubRunner())

    async def _check() -> list[str]:
        tools = await server.list_tools()
        return [tool.name for tool in tools]

    tool_names = anyio.run(_check)
    assert set(tool_names) == {
        "check_sandbox_health",
        "list_problems",
        "get_problem",
        "run_python",
        "run_tests",
        "reset_attempts",
    }


def test_mcp_server_dual_mode_and_guardrails() -> None:
    """Verify fixed_tests lock, self_test retries, loop_warning, and reset_attempts."""
    server = create_server(runner=_StubRunner(), max_consecutive_failures=2)

    async def _scenario() -> None:
        health = _extract_payload(await server.call_tool("check_sandbox_health", {}))
        assert health["healthy"] is True

        problems_res = await server.call_tool("list_problems", {})
        problems = _extract_payload(problems_res)
        # Depending on MCP structured wrapper, handle list or {'result': list}
        if isinstance(problems, dict) and "result" in problems:
            problems = problems["result"]
        assert any(p["id"] == "palindrome" for p in problems)

        prob = _extract_payload(
            await server.call_tool("get_problem", {"problem_id": "palindrome"})
        )
        assert prob["found"] is True
        assert "test_simple_palindromes" in prob["locked_test_names"]

        # Attempt to pass test_code in fixed_tests mode must be blocked
        locked_err = _extract_payload(
            await server.call_tool(
                "run_tests",
                {
                    "mode": "fixed_tests",
                    "solution_code": "def is_palindrome(t): return True",
                    "test_code": "def test_cheat(): assert True",
                    "problem_id": "palindrome",
                },
            )
        )
        assert locked_err["status"] == ExecutionStatus.INTERNAL_ERROR.value
        assert "locked" in locked_err["error_message"]

        # Trigger 2 consecutive failures in self_test mode -> loop_warning fires
        for attempt in (1, 2):
            fail = _extract_payload(
                await server.call_tool(
                    "run_tests",
                    {
                        "mode": "self_test",
                        "solution_code": "def f(): return False",
                        "test_code": "def test_one(): assert True",
                        "task_id": "demo",
                    },
                )
            )
            assert fail["passed"] is False
            assert fail["attempt_number"] == attempt
            if attempt == 2:
                assert fail["loop_warning"] is not None

        # Reset and verify counter starts cleanly from 1 again
        await server.call_tool("reset_attempts", {"task_id": "demo"})
        after_reset = _extract_payload(
            await server.call_tool(
                "run_tests",
                {
                    "mode": "self_test",
                    "solution_code": "def f(): return True",
                    "test_code": "def test_one(): assert True",
                    "task_id": "demo",
                },
            )
        )
        assert after_reset["passed"] is True
        assert after_reset["attempt_number"] == 1
        assert after_reset["loop_warning"] is None

        # Standalone run_python
        py_res = _extract_payload(
            await server.call_tool("run_python", {"code": "print('hi')"})
        )
        assert py_res["status"] == ExecutionStatus.SUCCESS.value

    anyio.run(_scenario)

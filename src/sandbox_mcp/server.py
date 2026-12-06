"""MCP server exposing the Docker code-execution and dual-mode pytest sandbox."""

from dataclasses import asdict
import logging
from pathlib import Path
import sys
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from sandbox_mcp.docker_runner import DockerSandboxRunner
from sandbox_mcp.models import ExecutionStatus, SandboxRunner
from sandbox_mcp.problems import ProblemCatalog, ProblemNotFoundError
from sandbox_mcp.session import SessionTracker
from sandbox_mcp.test_runner import PytestTestRunner, TestRunResult

logger = logging.getLogger(__name__)

SERVER_INSTRUCTIONS = (
    "You are connected to an isolated Docker-based Python execution and pytest sandbox. "
    "Always verify code by running it here instead of guessing correctness.\n\n"
    "Two testing modes are supported via `run_tests`:\n"
    "1. `self_test`: You write both `solution_code` and `test_code` from the student's prompt.\n"
    "2. `fixed_tests`: The student picks a built-in challenge (`list_problems`) and you submit "
    "only `solution_code` against locked tests.\n\n"
    "Explain each failure clearly to the student before editing code, and obey any `loop_warning`."
)


def configure_server_logging() -> None:
    """Send all server diagnostics strictly to stderr so stdio JSON-RPC stays clean."""
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _format_test_result(
    result: TestRunResult,
    attempt_number: int,
    consecutive_failures: int,
    integrity_warning: str | None,
    loop_warning: str | None,
) -> dict[str, Any]:
    """Convert internal TestRunResult + guardrail metadata into a clean JSON-ready dict."""
    exec_res = result.execution
    return {
        "mode": result.mode.value,
        "problem_id": result.problem_id,
        "status": exec_res.status.value,
        "passed": result.all_passed,
        "exit_code": exec_res.exit_code,
        "duration_seconds": exec_res.duration_seconds,
        "total_tests": result.total_tests,
        "passed_count": result.passed_count,
        "failed_count": result.failed_count,
        "error_count": result.error_count,
        "passed_tests": result.passed_tests,
        "failed_tests": result.failed_tests,
        "errored_tests": result.errored_tests,
        "stdout": exec_res.stdout,
        "stderr": exec_res.stderr,
        "stdout_truncated": exec_res.stdout_truncated,
        "stderr_truncated": exec_res.stderr_truncated,
        "timed_out": exec_res.timed_out,
        "error_message": exec_res.error_message,
        "attempt_number": attempt_number,
        "consecutive_failures": consecutive_failures,
        "integrity_warning": integrity_warning,
        "loop_warning": loop_warning,
    }


def create_server(
    runner: SandboxRunner | None = None,
    problems_dir: Path | None = None,
    max_consecutive_failures: int = 5,
) -> MCPServer:
    """Build and configure the MCPServer instance with all sandbox tools."""
    sandbox = runner or DockerSandboxRunner()
    catalog = ProblemCatalog(problems_dir=problems_dir)
    test_runner = PytestTestRunner(sandbox=sandbox, catalog=catalog)
    tracker = SessionTracker(max_consecutive_failures=max_consecutive_failures)

    server = MCPServer(
        name="live-code-sandbox",
        instructions=SERVER_INSTRUCTIONS,
    )

    @server.tool()
    def check_sandbox_health() -> dict[str, Any]:
        """Check whether Docker Desktop is running and the sandbox image is built."""
        healthy, message = sandbox.check_health()
        return {"healthy": healthy, "message": message}

    @server.tool()
    def list_problems() -> list[dict[str, Any]]:
        """List all built-in coding problems available for `fixed_tests` mode."""
        return [asdict(problem) for problem in catalog.list_problems()]

    @server.tool()
    def get_problem(problem_id: str) -> dict[str, Any]:
        """Get the prompt, starter code, and locked test names for a built-in problem."""
        try:
            problem = catalog.get_problem(problem_id)
        except ProblemNotFoundError as exc:
            return {"found": False, "error": str(exc)}
        return {
            "found": True,
            "id": problem.id,
            "title": problem.title,
            "difficulty": problem.difficulty,
            "description": problem.description,
            "starter_code": problem.starter_code,
            "locked_test_names": problem.test_names,
        }

    @server.tool()
    def run_python(
        code: str,
        extra_files: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Run a standalone Python script (`main.py`) inside the hardened Docker sandbox.

        Containers have no network access, read-only filesystems, 128 MB memory limit,
        and a strict execution timeout.
        """
        if not code.strip():
            return {
                "status": ExecutionStatus.INTERNAL_ERROR.value,
                "error_message": "code cannot be empty.",
            }
        if extra_files and "main.py" in extra_files:
            return {
                "status": ExecutionStatus.INTERNAL_ERROR.value,
                "error_message": "extra_files cannot overwrite 'main.py'.",
            }

        files = dict(extra_files or {})
        files["main.py"] = code
        result = sandbox.run(files=files, command=["python", "main.py"])
        return {
            "status": result.status.value,
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "duration_seconds": result.duration_seconds,
            "timed_out": result.timed_out,
            "stdout_truncated": result.stdout_truncated,
            "stderr_truncated": result.stderr_truncated,
            "error_message": result.error_message,
        }

    @server.tool()
    def run_tests(
        mode: Literal["self_test", "fixed_tests"],
        solution_code: str,
        test_code: str | None = None,
        problem_id: str | None = None,
        extra_files: dict[str, str] | None = None,
        task_id: str = "default",
    ) -> dict[str, Any]:
        """Run pytest unit tests inside the isolated Docker sandbox.

        - In `self_test` mode, provide both `solution_code` and `test_code`.
        - In `fixed_tests` mode, provide `solution_code` and `problem_id` (tests are locked).
        """
        if mode == "self_test":
            if not test_code or not test_code.strip():
                return {
                    "status": ExecutionStatus.INTERNAL_ERROR.value,
                    "error_message": "In 'self_test' mode, `test_code` is required.",
                }
            result = test_runner.run_self_test(
                solution_code=solution_code,
                test_code=test_code,
                extra_files=extra_files,
            )
            task_key = f"self_test:{task_id}"
        else:
            if test_code is not None:
                return {
                    "status": ExecutionStatus.INTERNAL_ERROR.value,
                    "error_message": (
                        "In 'fixed_tests' mode, `test_code` cannot be supplied because "
                        "tests are locked to the selected `problem_id`."
                    ),
                }
            if not problem_id or not problem_id.strip():
                return {
                    "status": ExecutionStatus.INTERNAL_ERROR.value,
                    "error_message": "In 'fixed_tests' mode, `problem_id` is required.",
                }
            result = test_runner.run_fixed_tests(
                solution_code=solution_code,
                problem_id=problem_id,
                extra_files=extra_files,
            )
            task_key = f"fixed_tests:{problem_id}:{task_id}"

        feedback = tracker.record(task_key, result)
        return _format_test_result(
            result=result,
            attempt_number=feedback.attempt_number,
            consecutive_failures=feedback.consecutive_failures,
            integrity_warning=feedback.integrity_warning,
            loop_warning=feedback.loop_warning,
        )

    @server.tool()
    def reset_attempts(task_id: str | None = None) -> dict[str, str]:
        """Reset retry counters and test-integrity tracking before starting a new task."""
        if task_id is None:
            tracker.reset(None)
            return {"status": "reset", "scope": "all"}
        tracker.reset_by_task_id(task_id)
        return {"status": "reset", "scope": task_id}

    return server


def main() -> None:
    """Entrypoint for running the MCP server over stdio."""
    configure_server_logging()
    logger.info("Starting live-code-sandbox MCP server on stdio transport")
    server = create_server()
    server.run(transport="stdio")

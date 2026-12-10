"""MCP server exposing the Docker code-execution and dual-mode pytest sandbox."""

from dataclasses import asdict
import inspect
import logging
from pathlib import Path
import sys
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from sandbox_mcp.docker_runner import DockerSandboxRunner
from sandbox_mcp.models import ActiveTargetState, ExecutionStatus, SandboxRunner
from sandbox_mcp.problems import ProblemCatalog, ProblemNotFoundError
from sandbox_mcp.session import SessionTracker, compute_line_diff_summary
from sandbox_mcp.test_runner import (
    DEFAULT_MAX_EXTRA_BYTES,
    DEFAULT_MAX_EXTRA_FILES,
    PytestTestRunner,
    TestRunResult,
    validate_extra_files,
)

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
    diff_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert internal TestRunResult + guardrail metadata into a clean JSON-ready dict."""
    exec_res = result.execution
    payload: dict[str, Any] = {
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
        "skipped_count": result.skipped_count,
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
    if diff_info is not None:
        payload["added_lines"] = diff_info["added_lines"]
        payload["removed_lines"] = diff_info["removed_lines"]
        payload["diff_summary"] = diff_info["diff_summary"]
    return payload


class SandboxServices:
    """Shared application services used by the stdio MCP and web entrypoints."""

    def __init__(
        self,
        runner: SandboxRunner | None = None,
        problems_dir: Path | None = None,
        max_consecutive_failures: int = 5,
        max_extra_files: int = DEFAULT_MAX_EXTRA_FILES,
        max_extra_bytes: int = DEFAULT_MAX_EXTRA_BYTES,
    ) -> None:
        self.sandbox = runner or DockerSandboxRunner()
        self.catalog = ProblemCatalog(problems_dir=problems_dir)
        self.tracker = SessionTracker(max_consecutive_failures=max_consecutive_failures)
        self.test_runner = PytestTestRunner(
            sandbox=self.sandbox,
            catalog=self.catalog,
            max_extra_files=max_extra_files,
            max_extra_bytes=max_extra_bytes,
        )
        self.max_extra_files = max_extra_files
        self.max_extra_bytes = max_extra_bytes

    def get_session_state(self, task_id: str) -> dict[str, Any]:
        """Return serialized active target code and guardrail state for task_id."""
        target = self.tracker.get_target(task_id)
        return {
            "task_id": target.task_id,
            "active_code": target.active_code,
            "active_filename": target.active_filename,
            "active_entrypoint": target.active_entrypoint,
            "problem_id": target.problem_id,
            "has_target": bool(target.active_code and target.active_code.strip()),
            "loop_warning": self.tracker.loop_warning_for_task_id(task_id),
        }

    def set_active_target(
        self,
        task_id: str,
        code: str | None,
        *,
        filename: str = "solution.py",
        entrypoint: str | None = None,
        problem_id: str | None = None,
        clear_problem_id: bool = False,
        active_test_code: str | None = None,
    ) -> ActiveTargetState:
        """Explicitly update the active target code tracked for task_id."""
        return self.tracker.set_target(
            task_id,
            code,
            filename=filename,
            entrypoint=entrypoint,
            problem_id=problem_id,
            clear_problem_id=clear_problem_id,
            active_test_code=active_test_code,
        )

    def get_problem(self, problem_id: str, task_id: str | None = None) -> dict[str, Any]:
        """Load a built-in problem and seed starter code onto task_id if needed."""
        try:
            problem = self.catalog.get_problem(problem_id)
        except ProblemNotFoundError as exc:
            return {"found": False, "error": str(exc)}

        if task_id is not None:
            existing = self.tracker.get_target(task_id)
            has_code = bool(existing.active_code and existing.active_code.strip())
            if not has_code or existing.problem_id != problem.id:
                self.tracker.set_target(
                    task_id,
                    problem.starter_code,
                    filename="solution.py",
                    problem_id=problem.id,
                    preserve_test_code=False,
                )

        return {
            "found": True,
            "id": problem.id,
            "title": problem.title,
            "difficulty": problem.difficulty,
            "description": problem.description,
            "starter_code": problem.starter_code,
            "locked_test_names": problem.test_names,
        }

    def run_python(
        self,
        code: str,
        extra_files: dict[str, str] | None = None,
        task_id: str = "default",
        update_target: bool = True,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        if not code.strip():
            return {
                "status": ExecutionStatus.INTERNAL_ERROR.value,
                "error_message": "code cannot be empty.",
            }
        try:
            validate_extra_files(
                extra_files,
                max_file_count=self.max_extra_files,
                max_total_bytes=self.max_extra_bytes,
            )
        except ValueError as exc:
            return {
                "status": ExecutionStatus.INTERNAL_ERROR.value,
                "error_message": str(exc),
            }
        if extra_files and "main.py" in extra_files:
            return {
                "status": ExecutionStatus.INTERNAL_ERROR.value,
                "error_message": "extra_files cannot overwrite 'main.py'.",
            }

        if update_target:
            self.tracker.set_target(task_id, code, filename="main.py")

        files = dict(extra_files or {})
        files["main.py"] = code

        if timeout_seconds is not None and "timeout_seconds" in inspect.signature(self.sandbox.run).parameters:
            result = self.sandbox.run(
                files=files,
                command=["python", "main.py"],
                timeout_seconds=timeout_seconds,
            )
        else:
            result = self.sandbox.run(files=files, command=["python", "main.py"])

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

    def run_tests(
        self,
        mode: Literal["self_test", "fixed_tests"],
        solution_code: str,
        test_code: str | None = None,
        problem_id: str | None = None,
        extra_files: dict[str, str] | None = None,
        task_id: str = "default",
    ) -> dict[str, Any]:
        with self.tracker.task_lock(task_id):
            loop_warning = self.tracker.loop_warning_for_task_id(task_id)
            if loop_warning:
                return {
                    "status": "guardrail_blocked",
                    "error_message": loop_warning,
                    "loop_warning": loop_warning,
                }

            try:
                validate_extra_files(
                    extra_files,
                    max_file_count=self.max_extra_files,
                    max_total_bytes=self.max_extra_bytes,
                )
            except ValueError as exc:
                return {
                    "status": ExecutionStatus.INTERNAL_ERROR.value,
                    "error_message": str(exc),
                }

            prev_target = self.tracker.get_target(task_id)
            diff_info = compute_line_diff_summary(prev_target.active_code, solution_code)

            if mode == "self_test":
                if not test_code or not test_code.strip():
                    return {
                        "status": ExecutionStatus.INTERNAL_ERROR.value,
                        "error_message": "In 'self_test' mode, `test_code` is required.",
                    }
                if solution_code.strip():
                    self.tracker.set_target(
                        task_id,
                        solution_code,
                        filename="solution.py",
                        active_test_code=test_code,
                    )
                result = self.test_runner.run_self_test(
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
                if solution_code.strip():
                    self.tracker.set_target(
                        task_id,
                        solution_code,
                        filename="solution.py",
                        problem_id=problem_id,
                    )
                result = self.test_runner.run_fixed_tests(
                    solution_code=solution_code,
                    problem_id=problem_id,
                    extra_files=extra_files,
                )
                task_key = f"fixed_tests:{problem_id}:{task_id}"

            feedback = self.tracker.record(task_key, result)
            return _format_test_result(
                result=result,
                attempt_number=feedback.attempt_number,
                consecutive_failures=feedback.consecutive_failures,
                integrity_warning=feedback.integrity_warning,
                loop_warning=feedback.loop_warning,
                diff_info=diff_info,
            )

    def reset_attempts(self, task_id: str | None = None) -> dict[str, str]:
        if task_id is None:
            self.tracker.reset(None)
            return {"status": "reset", "scope": "all"}
        with self.tracker.task_lock(task_id):
            self.tracker.reset_by_task_id(task_id)
        return {"status": "reset", "scope": task_id}


def create_server(
    runner: SandboxRunner | None = None,
    problems_dir: Path | None = None,
    max_consecutive_failures: int = 5,
    max_extra_files: int = DEFAULT_MAX_EXTRA_FILES,
    max_extra_bytes: int = DEFAULT_MAX_EXTRA_BYTES,
) -> MCPServer:
    """Build and configure the MCPServer instance with all sandbox tools."""
    services = SandboxServices(
        runner=runner,
        problems_dir=problems_dir,
        max_consecutive_failures=max_consecutive_failures,
        max_extra_files=max_extra_files,
        max_extra_bytes=max_extra_bytes,
    )

    server = MCPServer(
        name="live-code-sandbox",
        instructions=SERVER_INSTRUCTIONS,
    )

    @server.tool()
    def check_sandbox_health() -> dict[str, Any]:
        """Check whether Docker Desktop is running and the sandbox image is built."""
        healthy, message = services.sandbox.check_health()
        return {"healthy": healthy, "message": message}

    @server.tool()
    def list_problems() -> list[dict[str, Any]]:
        """List all built-in coding problems available for `fixed_tests` mode."""
        return [asdict(problem) for problem in services.catalog.list_problems()]

    @server.tool()
    def get_problem(problem_id: str, task_id: str = "default") -> dict[str, Any]:
        """Get the prompt, starter code, and locked test names for a built-in problem."""
        return services.get_problem(problem_id, task_id=task_id)

    @server.tool()
    def run_python(
        code: str,
        extra_files: dict[str, str] | None = None,
        task_id: str = "default",
    ) -> dict[str, Any]:
        """Run a standalone Python script (`main.py`) inside the hardened Docker sandbox.

        Containers have no network access, read-only filesystems, 128 MB memory limit,
        and a strict execution timeout.
        """
        return services.run_python(code, extra_files, task_id=task_id)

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
        return services.run_tests(
            mode=mode,
            solution_code=solution_code,
            test_code=test_code,
            problem_id=problem_id,
            extra_files=extra_files,
            task_id=task_id,
        )

    @server.tool()
    def reset_attempts(task_id: str | None = None) -> dict[str, str]:
        """Reset retry counters and test-integrity tracking before starting a new task."""
        return services.reset_attempts(task_id)

    return server


def main() -> None:
    """Entrypoint for running the MCP server over stdio."""
    configure_server_logging()
    logger.info("Starting live-code-sandbox MCP server on stdio transport")
    server = create_server()
    server.run(transport="stdio")
"""Dual-mode pytest orchestrator running inside the isolated sandbox."""

from dataclasses import dataclass, replace
from enum import Enum
import re

from sandbox_mcp.models import ExecutionResult, ExecutionStatus, SandboxRunner
from sandbox_mcp.problems import ProblemCatalog, ProblemNotFoundError


class TestMode(str, Enum):
    """Supported unit-testing modes."""

    SELF_TEST = "self_test"
    FIXED_TESTS = "fixed_tests"


PYTEST_COMMAND = [
    "python",
    "-m",
    "pytest",
    "test_solution.py",
    "-v",
    "--tb=short",
    "-p",
    "no:cacheprovider",
    "--color=no",
]

_SYNTAX_MARKERS = ("SyntaxError:", "IndentationError:", "TabError:")
_VERBOSE_LINE_RE = re.compile(
    r"^([^\s]+::[^\s]+)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b",
    re.MULTILINE,
)
_SUMMARY_COUNT_RE = re.compile(r"\b(\d+)\s+(passed|failed|errors?|skipped)\b")


@dataclass(frozen=True)
class ParsedPytestOutput:
    """Test names and counts extracted from `pytest -v` output."""

    passed_tests: list[str]
    failed_tests: list[str]
    errored_tests: list[str]
    passed_count: int
    failed_count: int
    error_count: int

    @property
    def total_tests(self) -> int:
        return self.passed_count + self.failed_count + self.error_count


@dataclass(frozen=True)
class TestRunResult:
    """Complete result from a dual-mode pytest execution inside the sandbox."""

    mode: TestMode
    problem_id: str | None
    execution: ExecutionResult
    passed_tests: list[str]
    failed_tests: list[str]
    errored_tests: list[str]
    passed_count: int
    failed_count: int
    error_count: int
    total_tests: int

    @property
    def all_passed(self) -> bool:
        return (
            self.execution.status == ExecutionStatus.SUCCESS
            and self.total_tests > 0
            and self.failed_count == 0
            and self.error_count == 0
        )


def parse_pytest_output(stdout: str) -> ParsedPytestOutput:
    """Parse test node results and summary counts from `pytest -v --color=no`."""
    passed_tests: list[str] = []
    failed_tests: list[str] = []
    errored_tests: list[str] = []

    for node_id, outcome in _VERBOSE_LINE_RE.findall(stdout):
        short_name = node_id.split("::", 1)[-1]
        if outcome in ("PASSED", "XFAIL"):
            if short_name not in passed_tests:
                passed_tests.append(short_name)
        elif outcome in ("FAILED", "XPASS"):
            if short_name not in failed_tests:
                failed_tests.append(short_name)
        elif outcome == "ERROR":
            if short_name not in errored_tests:
                errored_tests.append(short_name)

    summary_counts: dict[str, int] = {}
    for count_str, label in _SUMMARY_COUNT_RE.findall(stdout):
        key = "error" if label.startswith("error") else label
        summary_counts[key] = int(count_str)

    passed_count = max(len(passed_tests), summary_counts.get("passed", 0))
    failed_count = max(len(failed_tests), summary_counts.get("failed", 0))
    error_count = max(len(errored_tests), summary_counts.get("error", 0))

    return ParsedPytestOutput(
        passed_tests=passed_tests,
        failed_tests=failed_tests,
        errored_tests=errored_tests,
        passed_count=passed_count,
        failed_count=failed_count,
        error_count=error_count,
    )


def _classify_pytest_result(exec_result: ExecutionResult) -> ExecutionResult:
    """Refine raw process ExecutionResult using pytest exit code conventions."""
    passthrough_statuses = {
        ExecutionStatus.SUCCESS,
        ExecutionStatus.TIMEOUT,
        ExecutionStatus.MEMORY_LIMIT,
        ExecutionStatus.OUTPUT_LIMIT,
        ExecutionStatus.DOCKER_UNAVAILABLE,
        ExecutionStatus.INTERNAL_ERROR,
    }
    if exec_result.status in passthrough_statuses:
        return exec_result

    combined = f"{exec_result.stdout}\n{exec_result.stderr}"
    if exec_result.exit_code == 1:
        return replace(
            exec_result,
            status=ExecutionStatus.TEST_FAILURE,
            error_message="One or more unit tests failed.",
        )
    if exec_result.exit_code == 5:
        return replace(
            exec_result,
            status=ExecutionStatus.TEST_FAILURE,
            error_message="No tests were collected by pytest. Ensure test functions start with 'test_'.",
        )
    if any(marker in combined for marker in _SYNTAX_MARKERS):
        return replace(
            exec_result,
            status=ExecutionStatus.SYNTAX_ERROR,
            error_message="Python syntax error detected during pytest collection.",
        )
    if exec_result.exit_code == 2:
        return replace(
            exec_result,
            status=ExecutionStatus.RUNTIME_ERROR,
            error_message="pytest failed during test collection or module import.",
        )
    return exec_result


def _merge_extra_files(
    base_files: dict[str, str],
    extra_files: dict[str, str] | None,
) -> dict[str, str]:
    """Combine extra helper files without letting them overwrite reserved files."""
    if not extra_files:
        return dict(base_files)
    reserved = set(base_files)
    for path in extra_files:
        if path.replace("\\", "/").strip("/") in reserved:
            raise ValueError(f"extra_files cannot overwrite reserved file {path!r}.")
    merged = dict(extra_files)
    merged.update(base_files)
    return merged


class PytestTestRunner:
    """Runs Python unit tests inside the sandbox in self_test or fixed_tests mode."""

    def __init__(
        self,
        sandbox: SandboxRunner,
        catalog: ProblemCatalog | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.catalog = catalog or ProblemCatalog()

    def run_self_test(
        self,
        solution_code: str,
        test_code: str,
        extra_files: dict[str, str] | None = None,
    ) -> TestRunResult:
        """Run AI-supplied solution and test code together inside the sandbox."""
        if not solution_code.strip():
            return self._validation_error(TestMode.SELF_TEST, None, "solution_code cannot be empty.")
        if not test_code.strip():
            return self._validation_error(TestMode.SELF_TEST, None, "test_code cannot be empty.")

        try:
            files = _merge_extra_files(
                {"solution.py": solution_code, "test_solution.py": test_code},
                extra_files,
            )
        except ValueError as exc:
            return self._validation_error(TestMode.SELF_TEST, None, str(exc))

        return self._execute_and_parse(TestMode.SELF_TEST, None, files)

    def run_fixed_tests(
        self,
        solution_code: str,
        problem_id: str,
        extra_files: dict[str, str] | None = None,
    ) -> TestRunResult:
        """Run solution_code against the locked pytest suite for a built-in problem."""
        if not solution_code.strip():
            return self._validation_error(
                TestMode.FIXED_TESTS, problem_id, "solution_code cannot be empty."
            )

        try:
            problem = self.catalog.get_problem(problem_id)
            files = _merge_extra_files(
                {"solution.py": solution_code, "test_solution.py": problem.test_code},
                extra_files,
            )
        except (ProblemNotFoundError, ValueError) as exc:
            return self._validation_error(TestMode.FIXED_TESTS, problem_id, str(exc))

        return self._execute_and_parse(TestMode.FIXED_TESTS, problem.id, files)

    def _execute_and_parse(
        self,
        mode: TestMode,
        problem_id: str | None,
        files: dict[str, str],
    ) -> TestRunResult:
        raw_exec = self.sandbox.run(files=files, command=PYTEST_COMMAND)
        classified = _classify_pytest_result(raw_exec)
        parsed = parse_pytest_output(classified.stdout)
        return TestRunResult(
            mode=mode,
            problem_id=problem_id,
            execution=classified,
            passed_tests=parsed.passed_tests,
            failed_tests=parsed.failed_tests,
            errored_tests=parsed.errored_tests,
            passed_count=parsed.passed_count,
            failed_count=parsed.failed_count,
            error_count=parsed.error_count,
            total_tests=parsed.total_tests,
        )

    @staticmethod
    def _validation_error(
        mode: TestMode,
        problem_id: str | None,
        message: str,
    ) -> TestRunResult:
        exec_result = ExecutionResult(
            status=ExecutionStatus.INTERNAL_ERROR,
            exit_code=None,
            stdout="",
            stderr="",
            duration_seconds=0.0,
            error_message=message,
        )
        return TestRunResult(
            mode=mode,
            problem_id=problem_id,
            execution=exec_result,
            passed_tests=[],
            failed_tests=[],
            errored_tests=[],
            passed_count=0,
            failed_count=0,
            error_count=0,
            total_tests=0,
        )

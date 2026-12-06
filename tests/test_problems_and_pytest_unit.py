"""Unit tests for ProblemCatalog, PytestTestRunner, and SessionTracker."""

from sandbox_mcp.models import ExecutionResult, ExecutionStatus
from sandbox_mcp.problems import ProblemCatalog, ProblemNotFoundError
from sandbox_mcp.session import SessionTracker
from sandbox_mcp.test_runner import PytestTestRunner, TestMode, TestRunResult, parse_pytest_output


class _FakeSandbox:
    """In-memory stub recording staged files and returning canned ExecutionResults."""

    def __init__(self, result: ExecutionResult) -> None:
        self.result = result
        self.last_files: dict[str, str] = {}
        self.last_command: list[str] = []

    def check_health(self) -> tuple[bool, str]:
        return True, "Fake sandbox healthy"

    def run(self, files: dict[str, str], command: list[str]) -> ExecutionResult:
        self.last_files = dict(files)
        self.last_command = list(command)
        return self.result


def test_problem_catalog_loads_builtin_challenges() -> None:
    """Built-in problems should load with valid metadata and locked test names."""
    catalog = ProblemCatalog()
    summaries = catalog.list_problems()
    ids = {p.id for p in summaries}

    assert {"palindrome", "merge_intervals", "valid_brackets"}.issubset(ids)

    palindrome = catalog.get_problem("palindrome")
    assert "def is_palindrome" in palindrome.starter_code
    assert "test_simple_palindromes" in palindrome.test_names


def test_problem_catalog_rejects_unknown_id() -> None:
    """Unknown or path-like problem IDs must raise ProblemNotFoundError."""
    catalog = ProblemCatalog()
    try:
        catalog.get_problem("../secret")
        raise AssertionError("Expected ProblemNotFoundError")
    except ProblemNotFoundError as exc:
        assert "Unknown problem_id" in str(exc)


def test_parse_pytest_output_extracts_names_and_counts() -> None:
    """Verbose pytest lines should map cleanly into passed/failed/errored lists."""
    stdout = (
        "test_solution.py::test_alpha PASSED                                      [ 33%]\n"
        "test_solution.py::test_beta FAILED                                       [ 66%]\n"
        "test_solution.py::test_gamma ERROR                                       [100%]\n"
        "=== 1 passed, 1 failed, 1 error in 0.05s ===\n"
    )
    parsed = parse_pytest_output(stdout)

    assert parsed.passed_tests == ["test_alpha"]
    assert parsed.failed_tests == ["test_beta"]
    assert parsed.errored_tests == ["test_gamma"]
    assert parsed.total_tests == 3


def test_pytest_runner_classifies_exit_code_5_zero_tests() -> None:
    """Exit code 5 (no tests collected) must be reported clearly as TEST_FAILURE."""
    fake = _FakeSandbox(
        ExecutionResult(
            status=ExecutionStatus.RUNTIME_ERROR,
            exit_code=5,
            stdout="=== no tests ran in 0.01s ===",
            stderr="",
            duration_seconds=0.1,
        )
    )
    runner = PytestTestRunner(sandbox=fake)
    result = runner.run_self_test("def f(): return 1", "def helper(): pass")

    assert result.execution.status == ExecutionStatus.TEST_FAILURE
    assert result.all_passed is False
    assert "No tests were collected" in (result.execution.error_message or "")


def test_pytest_runner_classifies_syntax_error_in_stdout() -> None:
    """Pytest prints collection SyntaxErrors to stdout; classify as SYNTAX_ERROR."""
    fake = _FakeSandbox(
        ExecutionResult(
            status=ExecutionStatus.RUNTIME_ERROR,
            exit_code=2,
            stdout="E     SyntaxError: invalid syntax\n",
            stderr="",
            duration_seconds=0.1,
        )
    )
    runner = PytestTestRunner(sandbox=fake)
    result = runner.run_self_test("def broken(:", "def test_x(): pass")

    assert result.execution.status == ExecutionStatus.SYNTAX_ERROR


def test_fixed_tests_mode_uses_locked_tests_and_blocks_overwrite() -> None:
    """fixed_tests mode must load locked tests and block overwriting test_solution.py."""
    fake = _FakeSandbox(
        ExecutionResult(
            status=ExecutionStatus.SUCCESS,
            exit_code=0,
            stdout="test_solution.py::test_simple_palindromes PASSED\n=== 1 passed in 0.01s ===",
            stderr="",
            duration_seconds=0.1,
        )
    )
    runner = PytestTestRunner(sandbox=fake)

    blocked = runner.run_fixed_tests(
        solution_code="def is_palindrome(t): return True",
        problem_id="palindrome",
        extra_files={"test_solution.py": "def test_fake(): assert True"},
    )
    assert blocked.execution.status == ExecutionStatus.INTERNAL_ERROR

    ok = runner.run_fixed_tests(
        solution_code="def is_palindrome(t): return True",
        problem_id="palindrome",
    )
    assert ok.mode == TestMode.FIXED_TESTS
    assert ok.problem_id == "palindrome"
    assert "from solution import is_palindrome" in fake.last_files["test_solution.py"]


def test_session_tracker_loop_guardrail_and_test_integrity() -> None:
    """Tracker must flag dropped self-tests and warn after max consecutive failures."""
    tracker = SessionTracker(max_consecutive_failures=2)

    fail_exec = ExecutionResult(
        status=ExecutionStatus.RUNTIME_ERROR,
        exit_code=1,
        stdout="",
        stderr="",
        duration_seconds=0.1,
    )
    pass_exec = ExecutionResult(
        status=ExecutionStatus.SUCCESS,
        exit_code=0,
        stdout="",
        stderr="",
        duration_seconds=0.1,
    )

    attempt1 = TestRunResult(
        mode=TestMode.SELF_TEST,
        problem_id=None,
        execution=fail_exec,
        passed_tests=["test_a"],
        failed_tests=["test_b"],
        errored_tests=[],
        passed_count=1,
        failed_count=1,
        error_count=0,
        total_tests=2,
    )
    fb1 = tracker.record("self_test:demo", attempt1)
    assert fb1.attempt_number == 1
    assert fb1.consecutive_failures == 1
    assert fb1.integrity_warning is None
    assert fb1.loop_warning is None

    # Attempt 2 drops test_b (test tampering!) and still fails -> hits both warnings
    attempt2 = TestRunResult(
        mode=TestMode.SELF_TEST,
        problem_id=None,
        execution=fail_exec,
        passed_tests=[],
        failed_tests=["test_a"],
        errored_tests=[],
        passed_count=0,
        failed_count=1,
        error_count=0,
        total_tests=1,
    )
    fb2 = tracker.record("self_test:demo", attempt2)
    assert fb2.consecutive_failures == 2
    assert "test_b" in (fb2.integrity_warning or "")
    assert fb2.loop_warning is not None

    # Passing resets consecutive failures
    attempt3 = TestRunResult(
        mode=TestMode.SELF_TEST,
        problem_id=None,
        execution=pass_exec,
        passed_tests=["test_a", "test_b"],
        failed_tests=[],
        errored_tests=[],
        passed_count=2,
        failed_count=0,
        error_count=0,
        total_tests=2,
    )
    fb3 = tracker.record("self_test:demo", attempt3)
    assert fb3.consecutive_failures == 0
    assert fb3.loop_warning is None

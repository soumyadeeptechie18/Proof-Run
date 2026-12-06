"""Live Docker integration tests for dual-mode pytest execution."""

import pytest

from sandbox_mcp.docker_runner import DockerSandboxRunner
from sandbox_mcp.models import ExecutionStatus, SandboxConfig
from sandbox_mcp.test_runner import PytestTestRunner, TestMode


@pytest.fixture
def pytest_runner() -> PytestTestRunner:
    """PytestTestRunner backed by a real hardened Docker container."""
    config = SandboxConfig(timeout_seconds=10.0, memory_limit="128m", cpus="1.0")
    return PytestTestRunner(sandbox=DockerSandboxRunner(config=config))


def test_self_test_mode_fail_then_fix_in_docker(pytest_runner: PytestTestRunner) -> None:
    """Simulate the AI self-correction loop: failing assertion -> fixed solution."""
    tests = (
        "from solution import add\n\n"
        "def test_add_positive():\n"
        "    assert add(2, 3) == 5\n\n"
        "def test_add_negative():\n"
        "    assert add(-1, 4) == 3\n"
    )

    buggy = pytest_runner.run_self_test("def add(a, b):\n    return a - b\n", tests)
    assert buggy.mode == TestMode.SELF_TEST
    assert buggy.execution.status == ExecutionStatus.TEST_FAILURE
    assert buggy.all_passed is False
    assert buggy.failed_count == 2
    assert set(buggy.failed_tests) == {"test_add_positive", "test_add_negative"}

    fixed = pytest_runner.run_self_test("def add(a, b):\n    return a + b\n", tests)
    assert fixed.execution.status == ExecutionStatus.SUCCESS
    assert fixed.all_passed is True
    assert fixed.passed_count == 2


def test_fixed_tests_mode_palindrome_in_docker(pytest_runner: PytestTestRunner) -> None:
    """fixed_tests mode runs against locked problem tests in Docker."""
    buggy_code = "def is_palindrome(text: str) -> bool:\n    return text == text[::-1]\n"
    buggy = pytest_runner.run_fixed_tests(buggy_code, "palindrome")
    assert buggy.execution.status == ExecutionStatus.TEST_FAILURE
    assert "test_ignores_case_spaces_and_punctuation" in buggy.failed_tests

    good_code = (
        "def is_palindrome(text: str) -> bool:\n"
        "    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n"
        "    return cleaned == cleaned[::-1]\n"
    )
    good = pytest_runner.run_fixed_tests(good_code, "palindrome")
    assert good.execution.status == ExecutionStatus.SUCCESS
    assert good.all_passed is True
    assert good.passed_count == 4


def test_pytest_infinite_loop_hits_sandbox_timeout() -> None:
    """Even unit tests running inside pytest cannot hang the host machine."""
    fast_timeout_runner = PytestTestRunner(
        sandbox=DockerSandboxRunner(config=SandboxConfig(timeout_seconds=3.0))
    )
    infinite_solution = "def spin():\n    while True:\n        pass\n"
    tests = "from solution import spin\n\ndef test_spin():\n    spin()\n"
    result = fast_timeout_runner.run_self_test(infinite_solution, tests)

    assert result.execution.status == ExecutionStatus.TIMEOUT
    assert result.execution.timed_out is True
    assert result.all_passed is False

"""Tests for shared service guardrails and the FastAPI web endpoints."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
import httpx

from sandbox_mcp.models import ExecutionResult, ExecutionStatus
from sandbox_mcp.server import SandboxServices
from sandbox_mcp.web_app import create_app


class _FakeRunner:
    def __init__(self) -> None:
        self.calls = 0

    def check_health(self) -> tuple[bool, str]:
        return True, "Fake Docker ready"

    def run(self, files: dict[str, str], command: list[str]) -> ExecutionResult:
        self.calls += 1
        is_test_run = command[:3] == ["python", "-m", "pytest"]
        if is_test_run and "FAIL" in files.get("solution.py", ""):
            return ExecutionResult(
                status=ExecutionStatus.RUNTIME_ERROR,
                exit_code=1,
                stdout="test_solution.py::test_value FAILED\n=== 1 failed in 0.01s ===",
                stderr="",
                duration_seconds=0.01,
            )
        return ExecutionResult(
            status=ExecutionStatus.SUCCESS,
            exit_code=0,
            stdout="test_solution.py::test_value PASSED\n=== 1 passed in 0.01s ==="
            if is_test_run
            else "ran safely",
            stderr="",
            duration_seconds=0.01,
        )


def test_services_enforce_loop_guardrail_until_reset() -> None:
    runner = _FakeRunner()
    services = SandboxServices(runner=runner, max_consecutive_failures=1)

    first = services.run_tests(
        mode="self_test",
        solution_code="FAIL",
        test_code="def test_value(): assert True",
        task_id="guardrail",
    )
    blocked = services.run_tests(
        mode="self_test",
        solution_code="FAIL",
        test_code="def test_value(): assert True",
        task_id="guardrail",
    )

    assert first["loop_warning"]
    assert blocked["status"] == "guardrail_blocked"
    assert "Automated retries are paused" in blocked["loop_warning"]
    assert runner.calls == 1

    services.reset_attempts("guardrail")
    resumed = services.run_tests(
        mode="self_test",
        solution_code="PASS",
        test_code="def test_value(): assert True",
        task_id="guardrail",
    )
    assert resumed["attempt_number"] == 1
    assert runner.calls == 2


def test_run_python_rejects_extra_files_before_staging() -> None:
    runner = _FakeRunner()
    services = SandboxServices(
        runner=runner,
        max_extra_files=1,
        max_extra_bytes=3,
    )

    too_many = services.run_python("print(1)", {"one.py": "1", "two.py": "2"})
    too_large = services.run_python("print(1)", {"helper.py": "éé"})

    assert too_many["status"] == ExecutionStatus.INTERNAL_ERROR.value
    assert too_large["status"] == ExecutionStatus.INTERNAL_ERROR.value
    assert runner.calls == 0


def test_services_serialize_runs_per_task_id() -> None:
    entered_first = threading.Event()
    release_first = threading.Event()
    entered_second = threading.Event()

    class BlockingRunner(_FakeRunner):
        def run(self, files: dict[str, str], command: list[str]) -> ExecutionResult:
            if not entered_first.is_set():
                entered_first.set()
                assert release_first.wait(timeout=3)
            else:
                entered_second.set()
            return super().run(files, command)

    runner = BlockingRunner()
    services = SandboxServices(runner=runner)
    args = {
        "mode": "self_test",
        "solution_code": "PASS",
        "test_code": "def test_value(): assert True",
        "task_id": "concurrent",
    }

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(services.run_tests, **args)
        assert entered_first.wait(timeout=2)
        second = pool.submit(services.run_tests, **args)
        time.sleep(0.05)
        assert not entered_second.is_set()
        release_first.set()
        first_result = first.result(timeout=3)
        second_result = second.result(timeout=3)

    assert (first_result["attempt_number"], second_result["attempt_number"]) == (1, 2)


def test_web_health_problems_reset_and_chat(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("SANDBOX_MODEL", "test-model")

    def model_response(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        assert body["stream"] is True
        payload = {
            "choices": [
                {"message": {"role": "assistant", "content": "Let us solve it.", "tool_calls": []}}
            ]
        }
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(model_response)
    client = TestClient(create_app(runner=_FakeRunner(), model_transport=transport))

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["sandbox"]["healthy"] is True
    assert health.json()["model_configured"] is True

    problems = client.get("/api/problems")
    assert problems.status_code == 200
    palindrome = next(item for item in problems.json() if item["id"] == "palindrome")
    assert palindrome["starter_code"]
    assert "test_simple_palindromes" in palindrome["locked_test_names"]

    reset = client.post("/api/reset", json={"task_id": "web-test"})
    assert reset.status_code == 200
    assert reset.json() == {"status": "reset", "scope": "web-test"}

    chat = client.post(
        "/api/chat",
        json={"message": "Explain the challenge", "task_id": "web-test"},
    )
    assert chat.status_code == 200
    assert chat.json()["assistant_message"] == "Let us solve it."
    assert any(event["type"] == "assistant_message" for event in chat.json()["events"])


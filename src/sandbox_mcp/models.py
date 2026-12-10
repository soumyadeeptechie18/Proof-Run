"""Shared data contracts and runner protocol for the code-execution sandbox."""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class ExecutionStatus(str, Enum):
    """High-level outcome categories returned by every sandbox run."""

    SUCCESS = "success"
    TEST_FAILURE = "test_failure"
    SYNTAX_ERROR = "syntax_error"
    RUNTIME_ERROR = "runtime_error"
    TIMEOUT = "timeout"
    MEMORY_LIMIT = "memory_limit"
    OUTPUT_LIMIT = "output_limit"
    DOCKER_UNAVAILABLE = "docker_unavailable"
    INTERNAL_ERROR = "internal_error"


@dataclass(frozen=True)
class ActiveTargetState:
    """Active target code metadata tracked per task_id."""

    task_id: str
    active_code: str | None = None
    active_filename: str = "solution.py"
    active_entrypoint: str | None = None
    problem_id: str | None = None
    active_test_code: str | None = None


@dataclass(frozen=True)
class SandboxConfig:
    """Strict resource and isolation limits enforced on each container run."""

    image: str = "live-code-sandbox:latest"
    timeout_seconds: float = 10.0
    memory_limit: str = "128m"
    cpus: str = "1.0"
    pids_limit: int = 32
    tmpfs_size: str = "32m"
    max_output_bytes: int = 16_384
    hard_output_limit_bytes: int = 262_144


@dataclass(frozen=True)
class ExecutionResult:
    """Structured outcome from executing code or tests inside the sandbox."""

    status: ExecutionStatus
    exit_code: int | None
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool = False
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    error_message: str | None = None


class SandboxRunner(Protocol):
    """Interface that any sandbox backend (Docker, etc.) must implement."""

    def check_health(self) -> tuple[bool, str]:
        """Return (is_healthy, human_readable_message) for the sandbox backend."""
        ...

    def run(self, files: dict[str, str], command: list[str]) -> ExecutionResult:
        """Write files into an isolated workspace and run command inside the sandbox."""
        ...

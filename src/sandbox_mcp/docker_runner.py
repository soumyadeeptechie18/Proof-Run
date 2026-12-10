"""Docker-backed sandbox runner for executing untrusted Python code safely."""

import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import threading
import time
import uuid

from sandbox_mcp.models import ExecutionResult, ExecutionStatus, SandboxConfig


_SYNTAX_ERROR_MARKERS = ("SyntaxError:", "IndentationError:", "TabError:")
_DOCKER_DAEMON_MARKERS = (
    "cannot connect to the docker daemon",
    "error during connect",
    "the system cannot find the file specified",
    "docker_cli",
    "is the docker daemon running",
)
_DOCKER_IMAGE_MARKERS = (
    "unable to find image",
    "no such image",
    "pull access denied",
)


def validate_relative_path(raw_path: str) -> PurePosixPath:
    """Validate and normalize a file path so it stays strictly inside /workspace."""
    if not raw_path or raw_path.strip() != raw_path:
        raise ValueError(f"Invalid empty or whitespace-padded file path: {raw_path!r}")
    if ":" in raw_path or raw_path.startswith(("/", "\\")):
        raise ValueError(f"Absolute or drive-prefixed paths are not allowed: {raw_path!r}")

    normalized = raw_path.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part != ""]
    if not parts or normalized.endswith("/"):
        raise ValueError(f"File path must point to a file, not a directory: {raw_path!r}")
    if any(part in (".", "..") for part in parts):
        raise ValueError(f"Path traversal segments ('.' or '..') are not allowed: {raw_path!r}")

    return PurePosixPath(*parts)


def truncate_output(data: bytes, max_bytes: int) -> tuple[str, bool]:
    """Decode bytes to UTF-8, keeping head + tail if output exceeds max_bytes."""
    if len(data) <= max_bytes:
        return data.decode("utf-8", errors="replace"), False

    head_budget = max(1, max_bytes // 4)
    tail_budget = max(1, max_bytes - head_budget)
    dropped = len(data) - (head_budget + tail_budget)

    head = data[:head_budget].decode("utf-8", errors="replace")
    tail = data[-tail_budget:].decode("utf-8", errors="replace")
    marker = f"\n... [truncated {dropped} bytes to protect context window] ...\n"
    return f"{head}{marker}{tail}", True


def build_docker_run_command(
    *,
    container_name: str,
    host_workspace: Path,
    config: SandboxConfig,
    command: list[str],
) -> list[str]:
    """Build the hardened `docker run` CLI argument list."""
    return [
        "docker",
        "run",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--memory={config.memory_limit}",
        f"--memory-swap={config.memory_limit}",
        f"--cpus={config.cpus}",
        f"--pids-limit={config.pids_limit}",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,size={config.tmpfs_size}",
        "-e",
        "HOME=/tmp",
        "-v",
        f"{host_workspace.resolve()}:/workspace:ro",
        "-w",
        "/workspace",
        config.image,
        *command,
    ]


class _OutputCollector:
    """Reads stdout and stderr safely in background threads with a hard byte ceiling."""

    def __init__(self, hard_limit_bytes: int) -> None:
        self._hard_limit = hard_limit_bytes
        self._lock = threading.Lock()
        self._total_bytes = 0
        self.stdout_buf = bytearray()
        self.stderr_buf = bytearray()
        self.overflow_event = threading.Event()

    def read_stream(
        self,
        pipe,
        target: bytearray,
        wakeup_event: threading.Event,
    ) -> None:
        """Drain a subprocess pipe until EOF or hard output limit breach."""
        try:
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                with self._lock:
                    self._total_bytes += len(chunk)
                    if len(target) < self._hard_limit:
                        remaining = self._hard_limit - len(target)
                        target.extend(chunk[:remaining])
                    if self._total_bytes > self._hard_limit:
                        self.overflow_event.set()
                        wakeup_event.set()
                        break
        finally:
            pipe.close()


class DockerSandboxRunner:
    """Executes Python scripts and pytest suites inside isolated Docker containers."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()

    def check_health(self) -> tuple[bool, str]:
        """Verify Docker Desktop is running and the sandbox image is built."""
        try:
            info = subprocess.run(
                ["docker", "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except FileNotFoundError:
            return False, "Docker CLI was not found on PATH. Please install Docker Desktop."
        except subprocess.TimeoutExpired:
            return False, "Docker CLI timed out while checking daemon health."

        if info.returncode != 0:
            return (
                False,
                "Docker Desktop does not appear to be running. Please start Docker Desktop and try again.",
            )

        inspect_img = subprocess.run(
            ["docker", "image", "inspect", self.config.image],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if inspect_img.returncode != 0:
            return (
                False,
                f"Sandbox image '{self.config.image}' is not built yet. "
                f"Run: docker build -t {self.config.image} -f docker/Dockerfile docker",
            )

        version = info.stdout.strip() or "unknown"
        return True, f"Docker {version} ready with image '{self.config.image}'."

    def run(
        self,
        files: dict[str, str],
        command: list[str],
        timeout_seconds: float | None = None,
    ) -> ExecutionResult:
        """Stage files in a temp folder and execute command inside a fresh container."""
        if not command:
            return ExecutionResult(
                status=ExecutionStatus.INTERNAL_ERROR,
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=0.0,
                error_message="No command was provided to execute in the sandbox.",
            )

        effective_timeout = (
            max(0.1, float(timeout_seconds))
            if timeout_seconds is not None
            else self.config.timeout_seconds
        )
        start_time = time.monotonic()
        container_name = f"sandbox-run-{uuid.uuid4().hex[:12]}"

        try:
            with tempfile.TemporaryDirectory(
                prefix="sandbox_", ignore_cleanup_errors=True
            ) as tmp_dir:
                workspace = Path(tmp_dir)
                self._stage_files(workspace, files)
                return self._execute_container(
                    container_name,
                    workspace,
                    command,
                    start_time,
                    timeout_seconds=effective_timeout,
                )
        except ValueError as exc:
            return ExecutionResult(
                status=ExecutionStatus.INTERNAL_ERROR,
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=round(time.monotonic() - start_time, 3),
                error_message=str(exc),
            )
        except FileNotFoundError:
            return ExecutionResult(
                status=ExecutionStatus.DOCKER_UNAVAILABLE,
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=round(time.monotonic() - start_time, 3),
                error_message="Docker CLI was not found. Please install Docker Desktop.",
            )

    def _stage_files(self, workspace: Path, files: dict[str, str]) -> None:
        """Write validated relative files with Unix line endings and container-readable modes."""
        # TemporaryDirectory defaults to 0700 on Linux, which blocks non-root UID 10001
        # inside the container from traversing /workspace.
        os.chmod(workspace, 0o755)
        for raw_path, content in files.items():
            rel_path = validate_relative_path(raw_path)
            current_dir = workspace
            for part in rel_path.parts[:-1]:
                current_dir = current_dir / part
                current_dir.mkdir(exist_ok=True)
                os.chmod(current_dir, 0o755)

            dest = current_dir / rel_path.parts[-1]
            dest.write_text(content, encoding="utf-8", newline="\n")
            os.chmod(dest, 0o644)

    def _execute_container(
        self,
        container_name: str,
        workspace: Path,
        command: list[str],
        start_time: float,
        timeout_seconds: float | None = None,
    ) -> ExecutionResult:
        """Run the Docker container, enforce timeout/output caps, and always clean up."""
        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self.config.timeout_seconds
        )
        docker_cmd = build_docker_run_command(
            container_name=container_name,
            host_workspace=workspace,
            config=self.config,
            command=command,
        )

        proc = subprocess.Popen(
            docker_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        collector = _OutputCollector(self.config.hard_output_limit_bytes)
        wakeup_event = threading.Event()

        def wait_for_proc() -> None:
            proc.wait()
            wakeup_event.set()

        t_out = threading.Thread(
            target=collector.read_stream,
            args=(proc.stdout, collector.stdout_buf, wakeup_event),
            daemon=True,
        )
        t_err = threading.Thread(
            target=collector.read_stream,
            args=(proc.stderr, collector.stderr_buf, wakeup_event),
            daemon=True,
        )
        t_wait = threading.Thread(target=wait_for_proc, daemon=True)

        t_out.start()
        t_err.start()
        t_wait.start()

        timed_out = False
        oom_killed = False
        try:
            woke_up = wakeup_event.wait(timeout=effective_timeout)
            if not woke_up:
                timed_out = True
                self._force_remove_container(container_name)
                proc.kill()
            elif collector.overflow_event.is_set():
                self._force_remove_container(container_name)
                proc.kill()

            t_wait.join(timeout=2)
            t_out.join(timeout=2)
            t_err.join(timeout=2)

            exit_code = proc.returncode
            if exit_code == 137 and not timed_out and not collector.overflow_event.is_set():
                oom_killed = self._was_oom_killed(container_name)
        finally:
            self._force_remove_container(container_name)

        duration = round(time.monotonic() - start_time, 3)
        stdout_text, stdout_trunc = truncate_output(
            bytes(collector.stdout_buf), self.config.max_output_bytes
        )
        stderr_text, stderr_trunc = truncate_output(
            bytes(collector.stderr_buf), self.config.max_output_bytes
        )

        return self._build_result(
            exit_code=exit_code,
            stdout_text=stdout_text,
            stderr_text=stderr_text,
            duration=duration,
            timed_out=timed_out,
            output_overflow=collector.overflow_event.is_set(),
            oom_killed=oom_killed,
            stdout_trunc=stdout_trunc,
            stderr_trunc=stderr_trunc,
            timeout_seconds=effective_timeout,
        )

    def _build_result(
        self,
        *,
        exit_code: int | None,
        stdout_text: str,
        stderr_text: str,
        duration: float,
        timed_out: bool,
        output_overflow: bool,
        oom_killed: bool,
        stdout_trunc: bool,
        stderr_trunc: bool,
        timeout_seconds: float | None = None,
    ) -> ExecutionResult:
        """Classify raw process signals into a clear ExecutionResult."""
        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self.config.timeout_seconds
        )
        if timed_out:
            return ExecutionResult(
                status=ExecutionStatus.TIMEOUT,
                exit_code=exit_code,
                stdout=stdout_text,
                stderr=stderr_text,
                duration_seconds=duration,
                timed_out=True,
                stdout_truncated=stdout_trunc,
                stderr_truncated=stderr_trunc,
                error_message=(
                    f"Execution timed out after {effective_timeout}s "
                    "(possible infinite loop)."
                ),
            )

        if output_overflow:
            return ExecutionResult(
                status=ExecutionStatus.OUTPUT_LIMIT,
                exit_code=exit_code,
                stdout=stdout_text,
                stderr=stderr_text,
                duration_seconds=duration,
                stdout_truncated=stdout_trunc,
                stderr_truncated=stderr_trunc,
                error_message=(
                    f"Execution stopped: output exceeded hard limit of "
                    f"{self.config.hard_output_limit_bytes} bytes."
                ),
            )

        if oom_killed:
            return ExecutionResult(
                status=ExecutionStatus.MEMORY_LIMIT,
                exit_code=exit_code,
                stdout=stdout_text,
                stderr=stderr_text,
                duration_seconds=duration,
                stdout_truncated=stdout_trunc,
                stderr_truncated=stderr_trunc,
                error_message=(
                    f"Execution killed: memory usage exceeded {self.config.memory_limit}."
                ),
            )

        if exit_code == 0:
            return ExecutionResult(
                status=ExecutionStatus.SUCCESS,
                exit_code=0,
                stdout=stdout_text,
                stderr=stderr_text,
                duration_seconds=duration,
                stdout_truncated=stdout_trunc,
                stderr_truncated=stderr_trunc,
            )

        lower_err = stderr_text.lower()
        if exit_code in (125, 126, 127) and any(m in lower_err for m in _DOCKER_DAEMON_MARKERS):
            return ExecutionResult(
                status=ExecutionStatus.DOCKER_UNAVAILABLE,
                exit_code=exit_code,
                stdout=stdout_text,
                stderr=stderr_text,
                duration_seconds=duration,
                stdout_truncated=stdout_trunc,
                stderr_truncated=stderr_trunc,
                error_message="Docker Desktop is not running. Start Docker Desktop and try again.",
            )

        if any(m in lower_err for m in _DOCKER_IMAGE_MARKERS):
            return ExecutionResult(
                status=ExecutionStatus.DOCKER_UNAVAILABLE,
                exit_code=exit_code,
                stdout=stdout_text,
                stderr=stderr_text,
                duration_seconds=duration,
                stdout_truncated=stdout_trunc,
                stderr_truncated=stderr_trunc,
                error_message=(
                    f"Sandbox image '{self.config.image}' not found. "
                    f"Build it with: docker build -t {self.config.image} -f docker/Dockerfile docker"
                ),
            )

        if any(marker in stderr_text for marker in _SYNTAX_ERROR_MARKERS):
            return ExecutionResult(
                status=ExecutionStatus.SYNTAX_ERROR,
                exit_code=exit_code,
                stdout=stdout_text,
                stderr=stderr_text,
                duration_seconds=duration,
                stdout_truncated=stdout_trunc,
                stderr_truncated=stderr_trunc,
                error_message="Python syntax error detected.",
            )

        return ExecutionResult(
            status=ExecutionStatus.RUNTIME_ERROR,
            exit_code=exit_code,
            stdout=stdout_text,
            stderr=stderr_text,
            duration_seconds=duration,
            stdout_truncated=stdout_trunc,
            stderr_truncated=stderr_trunc,
            error_message=f"Process exited with non-zero status code {exit_code}.",
        )

    @staticmethod
    def _was_oom_killed(container_name: str) -> bool:
        """Query Docker to confirm whether a container was killed for exceeding memory."""
        try:
            inspect = subprocess.run(
                ["docker", "inspect", "--format", "{{.State.OOMKilled}}", container_name],
                capture_output=True,
                text=True,
                timeout=3,
            )
            return inspect.returncode == 0 and inspect.stdout.strip().lower() == "true"
        except (subprocess.SubprocessError, OSError):
            return False

    @staticmethod
    def _force_remove_container(container_name: str) -> None:
        """Best-effort removal of a container so timed-out runs never leave orphans."""
        for _ in range(2):
            try:
                removed = subprocess.run(
                    ["docker", "rm", "-f", container_name],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if removed.returncode == 0:
                    return
            except (subprocess.SubprocessError, OSError):
                pass

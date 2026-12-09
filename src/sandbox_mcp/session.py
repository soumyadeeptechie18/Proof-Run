"""Session-level guardrails for retry limits and self-test integrity."""

from dataclasses import dataclass, field
from collections import OrderedDict
from contextlib import contextmanager
import threading
from typing import Iterator

from sandbox_mcp.test_runner import TestMode, TestRunResult


@dataclass
class _TaskState:
    attempt_count: int = 0
    consecutive_failures: int = 0
    seen_test_names: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class SessionFeedback:
    """Guardrail metadata attached to each test run response."""

    attempt_number: int
    consecutive_failures: int
    integrity_warning: str | None = None
    loop_warning: str | None = None


class SessionTracker:
    """Tracks attempt counts, retry limits, and dropped tests per problem/task."""

    def __init__(
        self,
        max_consecutive_failures: int = 5,
        max_tracked_tasks: int = 1000,
    ) -> None:
        self.max_consecutive_failures = max_consecutive_failures
        self.max_tracked_tasks = max(1, max_tracked_tasks)
        self._lock = threading.Lock()
        self._tasks: OrderedDict[str, _TaskState] = OrderedDict()
        self._task_locks: dict[str, tuple[threading.Lock, int]] = {}

    @contextmanager
    def task_lock(self, task_id: str) -> Iterator[None]:
        """Serialize a task's complete run-and-record cycle without retaining idle locks."""
        with self._lock:
            lock, references = self._task_locks.get(task_id, (threading.Lock(), 0))
            self._task_locks[task_id] = (lock, references + 1)
        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._lock:
                current_lock, references = self._task_locks[task_id]
                if references == 1:
                    del self._task_locks[task_id]
                else:
                    self._task_locks[task_id] = (current_lock, references - 1)

    def record(self, task_key: str, result: TestRunResult) -> SessionFeedback:
        """Record a test run outcome and return any integrity or loop warnings."""
        with self._lock:
            state = self._tasks.setdefault(task_key, _TaskState())
            self._tasks.move_to_end(task_key)
            state.attempt_count += 1

            integrity_warning = self._check_test_integrity(state, result)

            if result.all_passed:
                state.consecutive_failures = 0
                loop_warning = None
            else:
                state.consecutive_failures += 1
                loop_warning = self._check_loop_guardrail(state)

            while len(self._tasks) > self.max_tracked_tasks:
                self._tasks.popitem(last=False)

            return SessionFeedback(
                attempt_number=state.attempt_count,
                consecutive_failures=state.consecutive_failures,
                integrity_warning=integrity_warning,
                loop_warning=loop_warning,
            )

    def reset(self, task_key: str | None = None) -> None:
        """Clear tracking state for one exact task key or for all tasks."""
        with self._lock:
            if task_key is None:
                self._tasks.clear()
            else:
                self._tasks.pop(task_key, None)

    def reset_by_task_id(self, task_id: str) -> None:
        """Clear tracking state for any self_test or fixed_tests session with task_id."""
        with self._lock:
            keys_to_drop = [
                key
                for key in self._tasks
                if key == f"self_test:{task_id}" or key.endswith(f":{task_id}")
            ]
            for key in keys_to_drop:
                self._tasks.pop(key, None)

    def loop_warning_for_task_id(self, task_id: str) -> str | None:
        """Return the blocking guardrail message if any mode for this task hit its limit."""
        with self._lock:
            matching = [
                state
                for key, state in self._tasks.items()
                if key == f"self_test:{task_id}" or key.endswith(f":{task_id}")
            ]
            failures = max((state.consecutive_failures for state in matching), default=0)
            if failures < self.max_consecutive_failures:
                return None
            return self._loop_guardrail_message(failures)

    def _check_test_integrity(
        self,
        state: _TaskState,
        result: TestRunResult,
    ) -> str | None:
        if result.mode != TestMode.SELF_TEST or result.total_tests == 0:
            return None

        current_names = (
            set(result.passed_tests)
            | set(result.failed_tests)
            | set(result.errored_tests)
        )
        if not current_names:
            return None

        dropped = sorted(state.seen_test_names - current_names)
        state.seen_test_names |= current_names

        if not dropped:
            return None

        return (
            f"Integrity notice: {len(dropped)} test(s) from earlier attempts were "
            f"removed or renamed ({', '.join(dropped)}). Fix solution.py rather "
            "than deleting or weakening failing tests."
        )

    def _check_loop_guardrail(self, state: _TaskState) -> str | None:
        if state.consecutive_failures < self.max_consecutive_failures:
            return None
        return self._loop_guardrail_message(state.consecutive_failures)

    @staticmethod
    def _loop_guardrail_message(consecutive_failures: int) -> str:
        return (
            f"Loop guardrail triggered after {consecutive_failures} consecutive failed "
            "attempts. Automated retries are paused. Summarize what you tried, explain "
            "the exact failure to the student, and ask how to proceed. Call "
            "reset_attempts only when the user explicitly asks to resume retries."
        )

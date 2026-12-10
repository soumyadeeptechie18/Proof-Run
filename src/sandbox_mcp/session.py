"""Session-level guardrails, retry limits, and per-task active target code state."""

import ast
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
import difflib
import re
import threading
from typing import Any, Iterator

from sandbox_mcp.models import ActiveTargetState
from sandbox_mcp.test_runner import TestMode, TestRunResult


_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\n([\s\S]*?)```", re.IGNORECASE)


@dataclass
class _TaskState:
    attempt_count: int = 0
    consecutive_failures: int = 0
    seen_test_names: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class TargetSymbol:
    """Extracted top-level Python function or class metadata."""

    kind: str
    name: str
    params: list[str]
    signature: str


@dataclass(frozen=True)
class TargetInspection:
    """AST inspection summary for a Python solution module."""

    entrypoint: str | None
    symbols: list[TargetSymbol]
    syntax_error: str | None = None


@dataclass(frozen=True)
class SessionFeedback:
    """Guardrail metadata attached to each test run response."""

    attempt_number: int
    consecutive_failures: int
    integrity_warning: str | None = None
    loop_warning: str | None = None


def _extract_func_params(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Extract ordered parameter names from a Python function AST node."""
    params: list[str] = []
    for arg in node.args.posonlyargs:
        params.append(arg.arg)
    for arg in node.args.args:
        params.append(arg.arg)
    if node.args.vararg:
        params.append(f"*{node.args.vararg.arg}")
    for arg in node.args.kwonlyargs:
        params.append(arg.arg)
    if node.args.kwarg:
        params.append(f"**{node.args.kwarg.arg}")
    return params


def _format_func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Format a readable Python function signature from an AST node."""
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args_str = ast.unparse(node.args)
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({args_str}){ret}"


def inspect_python_target(code: str) -> TargetInspection:
    """Inspect Python source using AST to extract top-level symbols and primary entrypoint."""
    if not code or not code.strip():
        return TargetInspection(entrypoint=None, symbols=[])

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        location = f"line {exc.lineno}" if exc.lineno is not None else "unknown line"
        return TargetInspection(
            entrypoint=None,
            symbols=[],
            syntax_error=f"{exc.msg} ({location})",
        )

    symbols: list[TargetSymbol] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            symbols.append(
                TargetSymbol(
                    kind=kind,
                    name=node.name,
                    params=_extract_func_params(node),
                    signature=_format_func_signature(node),
                )
            )
        elif isinstance(node, ast.ClassDef):
            init_params: list[str] = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "__init__":
                    init_params = [p for p in _extract_func_params(item) if p != "self"]
                    break
            symbols.append(
                TargetSymbol(
                    kind="class",
                    name=node.name,
                    params=init_params,
                    signature=f"class {node.name}",
                )
            )

    non_test_funcs = [
        sym.name for sym in symbols if sym.kind in ("function", "async_function") and not sym.name.startswith("test_")
    ]
    classes = [sym.name for sym in symbols if sym.kind == "class"]
    test_funcs = [
        sym.name for sym in symbols if sym.kind in ("function", "async_function") and sym.name.startswith("test_")
    ]
    entrypoint = (non_test_funcs or classes or test_funcs or [None])[0]
    return TargetInspection(entrypoint=entrypoint, symbols=symbols)


def _is_non_trivial_python_ast(text: str) -> bool:
    """Return True if text parses as non-trivial Python code (not bare words/constants)."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    if not tree.body:
        return False
    return any(
        not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, (ast.Name, ast.Constant)))
        for stmt in tree.body
    )


def _looks_like_test_module(code: str) -> bool:
    """Return True when code appears to be solely a pytest test module rather than solution code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    if not tree.body:
        return False

    has_test_func = False
    has_solution_symbol = False
    imports_solution = False
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "solution":
            imports_solution = True
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                has_test_func = True
            else:
                has_solution_symbol = True
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("Test"):
                has_test_func = True
            else:
                has_solution_symbol = True

    return has_test_func and not has_solution_symbol and (imports_solution or not has_solution_symbol)


def extract_python_code_from_message(message: str) -> str | None:
    """Extract Python target code from fenced ```python blocks or valid Python snippets."""
    if not message or not isinstance(message, str):
        return None

    explicit_blocks: list[str] = []
    untagged_blocks: list[str] = []

    for lang, body in _FENCE_RE.findall(message):
        lang_norm = lang.strip().lower()
        code = body.strip("\n")
        if not code.strip():
            continue
        if lang_norm in ("python", "py"):
            if not _looks_like_test_module(code):
                explicit_blocks.append(code)
        elif lang_norm == "":
            if _is_non_trivial_python_ast(code) and not _looks_like_test_module(code):
                untagged_blocks.append(code)

    if explicit_blocks:
        return "\n\n".join(explicit_blocks)
    if untagged_blocks:
        return "\n\n".join(untagged_blocks)

    stripped = message.strip()
    if _is_non_trivial_python_ast(stripped) and not _looks_like_test_module(stripped):
        return stripped
    return None


def compute_line_diff_summary(prev_code: str | None, next_code: str | None) -> dict[str, Any]:
    """Compute added/removed line counts between two code versions."""
    if prev_code is None or next_code is None:
        return {"changed": False, "added_lines": 0, "removed_lines": 0, "diff_summary": None}
    if prev_code == next_code:
        return {"changed": False, "added_lines": 0, "removed_lines": 0, "diff_summary": "unchanged"}

    old_lines = prev_code.splitlines()
    new_lines = next_code.splitlines()
    added = 0
    removed = 0
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            removed += i2 - i1
            added += j2 - j1
        elif tag == "delete":
            removed += i2 - i1
        elif tag == "insert":
            added += j2 - j1

    return {
        "changed": added > 0 or removed > 0,
        "added_lines": added,
        "removed_lines": removed,
        "diff_summary": f"+{added} / -{removed} lines",
    }


class SessionTracker:
    """Tracks attempt counts, retry limits, dropped tests, and active target code per task."""

    def __init__(
        self,
        max_consecutive_failures: int = 5,
        max_tracked_tasks: int = 1000,
    ) -> None:
        self.max_consecutive_failures = max_consecutive_failures
        self.max_tracked_tasks = max(1, max_tracked_tasks)
        self._lock = threading.Lock()
        self._tasks: OrderedDict[str, _TaskState] = OrderedDict()
        self._targets: OrderedDict[str, ActiveTargetState] = OrderedDict()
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

    def get_target(self, task_id: str) -> ActiveTargetState:
        """Return the active target code state for task_id, or an empty state if unset."""
        with self._lock:
            state = self._targets.get(task_id)
            if state is None:
                return ActiveTargetState(task_id=task_id)
            self._targets.move_to_end(task_id)
            return state

    def set_target(
        self,
        task_id: str,
        active_code: str | None,
        *,
        filename: str | None = None,
        entrypoint: str | None = None,
        problem_id: str | None = None,
        clear_problem_id: bool = False,
        active_test_code: str | None = None,
        preserve_test_code: bool = True,
    ) -> ActiveTargetState:
        """Update and return the active target code state for task_id."""
        with self._lock:
            prev = self._targets.get(task_id)
            resolved_filename = filename or (prev.active_filename if prev else "solution.py")
            if clear_problem_id:
                resolved_problem_id = None
            elif problem_id is not None:
                resolved_problem_id = problem_id
            else:
                resolved_problem_id = prev.problem_id if prev else None

            if active_test_code is not None:
                resolved_test_code = active_test_code
            elif preserve_test_code and prev is not None:
                resolved_test_code = prev.active_test_code
            else:
                resolved_test_code = None

            resolved_entrypoint = entrypoint
            if active_code is not None and resolved_entrypoint is None:
                resolved_entrypoint = inspect_python_target(active_code).entrypoint

            state = ActiveTargetState(
                task_id=task_id,
                active_code=active_code,
                active_filename=resolved_filename,
                active_entrypoint=resolved_entrypoint,
                problem_id=resolved_problem_id,
                active_test_code=resolved_test_code,
            )
            self._targets[task_id] = state
            self._targets.move_to_end(task_id)
            while len(self._targets) > self.max_tracked_tasks:
                self._targets.popitem(last=False)
            return state

    def clear_target(self, task_id: str | None = None) -> None:
        """Clear stored active target state for one task_id or for all tasks."""
        with self._lock:
            if task_id is None:
                self._targets.clear()
            else:
                self._targets.pop(task_id, None)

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

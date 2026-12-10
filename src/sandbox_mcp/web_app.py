"""FastAPI chat and verification interface for the Docker-isolated coding sandbox."""

import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
from typing import Any, AsyncIterator, Awaitable, Callable, Literal
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
import httpx
from pydantic import BaseModel, Field

from sandbox_mcp.models import ActiveTargetState, SandboxRunner
from sandbox_mcp.problems import ProblemNotFoundError
from sandbox_mcp.server import SandboxServices
from sandbox_mcp.session import (
    extract_python_code_from_message,
    inspect_python_target,
)
from sandbox_mcp.test_runner import DEFAULT_MAX_EXTRA_BYTES, DEFAULT_MAX_EXTRA_FILES


_SYSTEM_PROMPT = """You are an autonomous Python execution agent connected to a live Docker sandbox.
CRITICAL RULES:
1. NEVER show tool-call JSON blocks or `<placeholder>` snippets in your text reply. Always invoke the actual tool directly.
2. When `run_tests` is called with `mode="self_test"`, you MUST provide BOTH `solution_code` and `test_code` (valid pytest functions).
3. When `run_tests` is called with `mode="fixed_tests"`, provide `problem_id` and `solution_code` (do NOT pass `test_code`).
4. Always operate strictly on the active target code for the current `task_id` when one is loaded. NEVER substitute an unrelated example (such as `is_palindrome`) when active target code exists.
5. If a tool returns an error or failing test, DO NOT stop and ask the user to run the next step—immediately call the tool again with corrected arguments on the same `task_id` until it passes or a guardrail warning triggers.
6. Only write a final plain-English summary AFTER all required tool calls have finished executing."""

_FALLBACK_TOOL_ALIASES: dict[str, str] = {
    "run_python": "run_python",
    "run_tests": "run_tests",
    "list_problems": "list_problems",
    "get_problem": "get_problem",
    "get_problem_details": "get_problem",
    "reset_attempts": "reset_attempts",
    "get_session_attempts": "get_session_attempts",
}
_FALLBACK_TOOL_NAMES = frozenset(
    {
        "run_python",
        "run_tests",
        "list_problems",
        "get_problem",
        "get_problem_details",
        "get_session_attempts",
        "reset_attempts",
    }
)

_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "list_problems",
            "description": "List built-in locked fixed_tests coding challenges.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_problem",
            "description": "Read a challenge description, starter code, and locked test names.",
            "parameters": {
                "type": "object",
                "properties": {"problem_id": {"type": "string"}},
                "required": ["problem_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute a standalone Python script in hardened Docker.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "extra_files": {"type": "object", "additionalProperties": {"type": "string"}},
                },
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run self_test or locked fixed_tests in hardened Docker.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["self_test", "fixed_tests"]},
                    "solution_code": {"type": "string"},
                    "test_code": {"type": "string"},
                    "problem_id": {"type": "string"},
                    "extra_files": {"type": "object", "additionalProperties": {"type": "string"}},
                },
                "required": ["mode", "solution_code"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reset_attempts",
            "description": "Reset retry and integrity tracking for this chat task.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]

_NETWORK_BLOCK_PROBE_CODE = (
    "import socket\n\n"
    'print("Probing outbound TCP socket to 1.1.1.1:80 inside sandbox...")\n'
    'socket.create_connection(("1.1.1.1", 80), timeout=1.5)\n'
    'print("UNEXPECTED_NETWORK_ACCESS")\n'
)

_TIMEOUT_GUARD_PROBE_SECONDS = 2.0
_TIMEOUT_GUARD_PROBE_CODE = (
    "import time\n\n"
    'print("Starting bounded infinite-loop probe (timeout=2.0s)...", flush=True)\n'
    "while True:\n"
    "    time.sleep(0.1)\n"
)

_NETWORK_ERROR_MARKERS = (
    "Network is unreachable",
    "OSError",
    "gaierror",
    "Temporary failure in name resolution",
    "timed out",
    "ConnectionError",
    "ConnectionRefusedError",
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    task_id: str = "web-default"
    problem_id: str | None = None
    history: list[dict[str, Any]] = Field(default_factory=list)
    intent: Literal["edge_cases", "debug_loop", "network_block", "timeout_guard"] | None = None
    target_code: str | None = None


class ResetRequest(BaseModel):
    task_id: str | None = None


class SessionTargetRequest(BaseModel):
    code: str | None = None
    filename: str = "solution.py"
    problem_id: str | None = None
    clear: bool = False


def _configured_model() -> tuple[str, str, str | None]:
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key and "OPENAI_BASE_URL" not in os.environ:
        raise HTTPException(
            status_code=503,
            detail="Configure OPENAI_API_KEY or set OPENAI_BASE_URL for a local compatible API.",
        )
    return (
        base_url,
        os.environ.get("SANDBOX_MODEL", "gpt-4o-mini"),
        api_key,
    )


async def _model_events(
    *,
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    api_key: str | None,
    messages: list[dict[str, Any]],
) -> AsyncIterator[dict[str, Any]]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload = {
        "model": model,
        "messages": messages,
        "tools": _TOOL_DEFINITIONS,
        "tool_choice": "auto",
        "stream": True,
    }
    async with client.stream(
        "POST",
        f"{base_url}/chat/completions",
        headers=headers,
        json=payload,
    ) as response:
        response.raise_for_status()
        content = ""
        tool_calls: dict[int, dict[str, Any]] = {}

        async def consume_chunk(chunk: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
            nonlocal content
            if not isinstance(chunk, dict):
                return
            choices = chunk.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                return
            delta = choices[0].get("delta") or {}
            if not isinstance(delta, dict):
                return
            text = delta.get("content")
            if isinstance(text, str) and text:
                content += text
                yield {"type": "assistant_delta", "content": text}
            raw_calls = delta.get("tool_calls") or []
            if not isinstance(raw_calls, list):
                return
            for call in raw_calls:
                if not isinstance(call, dict):
                    continue
                raw_index = call.get("index", 0)
                index = raw_index if isinstance(raw_index, int) else 0
                item = tool_calls.setdefault(
                    index,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if isinstance(call.get("id"), str) and call["id"]:
                    item["id"] = call["id"]
                function = call.get("function") or {}
                if isinstance(function, dict):
                    if isinstance(function.get("name"), str) and function["name"]:
                        item["function"]["name"] += function["name"]
                    if isinstance(function.get("arguments"), str) and function["arguments"]:
                        item["function"]["arguments"] += function["arguments"]

        if "application/json" in response.headers.get("content-type", ""):
            data = json.loads((await response.aread()).decode("utf-8"))
            if isinstance(data, dict):
                choices = data.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    choice = choices[0].get("message") or {}
                    if isinstance(choice, dict):
                        raw_content = choice.get("content")
                        content = raw_content if isinstance(raw_content, str) else ""
                        if content:
                            yield {"type": "assistant_delta", "content": content}
                        raw_tool_calls = choice.get("tool_calls") or []
                        if isinstance(raw_tool_calls, list):
                            tool_calls = {
                                index: call
                                for index, call in enumerate(raw_tool_calls)
                                if isinstance(call, dict)
                            }
        else:
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                if raw == "[DONE]":
                    break
                chunk = json.loads(raw)
                async for event in consume_chunk(chunk):
                    yield event

        yield {
            "type": "model_complete",
            "content": content,
            "tool_calls": [tool_calls[index] for index in sorted(tool_calls)],
        }


def _escape_control_chars_in_json_strings(raw_json: str) -> str:
    """Escape raw unescaped CR, LF, and TAB control characters inside JSON string literals."""
    out: list[str] = []
    in_string = False
    escaped = False
    i = 0
    n = len(raw_json)
    while i < n:
        ch = raw_json[i]
        if in_string:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_string = False
            elif ch == "\r":
                out.append("\\n" if (i + 1 < n and raw_json[i + 1] == "\n") else "\\r")
                if i + 1 < n and raw_json[i + 1] == "\n":
                    i += 1
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            out.append(ch)
            if ch == '"':
                in_string = True
                escaped = False
        i += 1
    return "".join(out)


def _loads_lenient(text: str) -> Any:
    """Parse JSON strictly first, then retry after escaping raw control chars in strings."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(_escape_control_chars_in_json_strings(text))


def _find_balanced_end(text: str, start: int, open_ch: str, close_ch: str) -> int | None:
    """Return the index of the matching close_ch for open_ch at start, ignoring string literals."""
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            escaped = False
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return None


def _extract_candidate_dicts(text: str) -> list[dict[str, Any]]:
    """Extract candidate JSON dicts from raw or fenced text, including single-item lists."""
    stripped = text.strip()
    if not stripped:
        return []

    fence_match = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", stripped, re.IGNORECASE)
    if fence_match:
        stripped = fence_match.group(1).strip()
        if not stripped:
            return []

    try:
        parsed = _loads_lenient(stripped)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return [parsed[0]] if len(parsed) == 1 and isinstance(parsed[0], dict) else []

    candidates: list[dict[str, Any]] = []
    for fenced_body in re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", stripped, re.IGNORECASE):
        candidates.extend(_extract_candidate_dicts(fenced_body))
    if candidates:
        return candidates

    i = 0
    n = len(stripped)
    while i < n:
        ch = stripped[i]
        if ch == "[":
            end = _find_balanced_end(stripped, i, "[", "]")
            if end is not None:
                try:
                    arr = _loads_lenient(stripped[i : end + 1])
                except json.JSONDecodeError:
                    arr = None
                if isinstance(arr, list):
                    if len(arr) == 1 and isinstance(arr[0], dict):
                        candidates.append(arr[0])
                    i = end + 1
                    continue
        elif ch == "{":
            end = _find_balanced_end(stripped, i, "{", "}")
            if end is not None:
                try:
                    obj = _loads_lenient(stripped[i : end + 1])
                except json.JSONDecodeError:
                    obj = None
                if isinstance(obj, dict):
                    candidates.append(obj)
                    i = end + 1
                    continue
        i += 1
    return candidates


def parse_text_tool_call(raw_text: str) -> tuple[str, dict[str, Any]] | None:
    """Parse a text-encoded JSON tool call from model output, tolerating fences, prose, and raw newlines."""
    if not raw_text or not isinstance(raw_text, str):
        return None

    for obj in _extract_candidate_dicts(raw_text):
        tool_name = obj.get("name") or obj.get("tool")
        if not isinstance(tool_name, str) or tool_name not in _FALLBACK_TOOL_NAMES:
            continue
        raw_args = obj["arguments"] if "arguments" in obj else obj.get("args", {})
        if isinstance(raw_args, dict):
            args_dict = raw_args
        elif isinstance(raw_args, str):
            try:
                decoded_args = _loads_lenient(raw_args)
            except json.JSONDecodeError:
                continue
            if not isinstance(decoded_args, dict):
                continue
            args_dict = decoded_args
        else:
            continue
        return tool_name, args_dict
    return None


def _parse_fallback_tool_call(content: str) -> tuple[str, dict[str, Any]] | None:
    """Parse raw JSON (or fenced ```json) tool calls emitted in message.content."""
    parsed = parse_text_tool_call(content)
    if parsed is None:
        return None
    tool_name, args = parsed
    return _FALLBACK_TOOL_ALIASES.get(tool_name, tool_name), args


def _dispatch_tool(
    services: SandboxServices,
    name: str,
    arguments: dict[str, Any],
    task_id: str,
    *,
    intent: str | None = None,
    locked_target_code: str | None = None,
) -> Any:
    canonical = _FALLBACK_TOOL_ALIASES.get(name, name)
    if canonical == "list_problems":
        return [asdict(problem) for problem in services.catalog.list_problems()]
    if canonical == "get_problem":
        return services.get_problem(arguments.get("problem_id", ""), task_id=task_id)
    if canonical == "run_python":
        code = arguments.get("code", "")
        result = services.run_python(
            code,
            arguments.get("extra_files"),
            task_id=task_id,
            update_target=(intent is None),
        )
        result["code"] = code
        return result
    if canonical == "run_tests":
        mode = arguments.get("mode", "self_test")
        solution_code = arguments.get("solution_code", "")
        test_code = arguments.get("test_code")
        problem_id = arguments.get("problem_id")

        if intent == "edge_cases" and locked_target_code:
            mode = "self_test"
            solution_code = locked_target_code
            problem_id = None

        result = services.run_tests(
            mode=mode,
            solution_code=solution_code,
            test_code=test_code,
            problem_id=problem_id,
            extra_files=arguments.get("extra_files"),
            task_id=task_id,
        )
        result["solution_code"] = solution_code
        result["test_code"] = test_code
        return result
    if canonical == "reset_attempts":
        return services.reset_attempts(task_id)
    if canonical == "get_session_attempts":
        return {
            "task_id": task_id,
            "loop_warning": services.tracker.loop_warning_for_task_id(task_id),
        }
    return {"status": "internal_error", "error_message": f"Unknown tool: {name}"}


def _sync_request_target(
    request: ChatRequest,
    services: SandboxServices,
) -> ActiveTargetState:
    """Synchronize task_id active target code from explicit payload, chat code, or problem_id."""
    if request.target_code and request.target_code.strip():
        services.set_active_target(
            request.task_id,
            request.target_code,
            filename="solution.py",
            problem_id=request.problem_id,
        )
    elif request.intent is None or request.intent in ("edge_cases", "debug_loop"):
        extracted = extract_python_code_from_message(request.message)
        if extracted is not None:
            services.set_active_target(
                request.task_id,
                extracted,
                filename="solution.py",
                problem_id=request.problem_id,
            )

    if request.problem_id:
        current = services.tracker.get_target(request.task_id)
        has_code = bool(current.active_code and current.active_code.strip())
        if not has_code or current.problem_id != request.problem_id:
            services.get_problem(request.problem_id, task_id=request.task_id)

    return services.tracker.get_target(request.task_id)


def _session_state_event(services: SandboxServices, task_id: str) -> dict[str, Any]:
    return {"type": "session_state", **services.get_session_state(task_id)}


def _build_edge_cases_prompt(target: ActiveTargetState) -> str:
    inspection = inspect_python_target(target.active_code or "")
    lines = [
        "Run target-bound edge-case verification for the active code on this task.",
        f"Active file: {target.active_filename}",
    ]
    if inspection.entrypoint:
        lines.append(f"Primary entrypoint: `{inspection.entrypoint}`")
    if inspection.symbols:
        lines.append("Extracted AST symbols:")
        for sym in inspection.symbols:
            params = ", ".join(sym.params) if sym.params else "(none)"
            lines.append(f"- {sym.signature} | params: {params}")
    elif inspection.syntax_error:
        lines.append(f"AST syntax error detected: {inspection.syntax_error}")

    lines.extend(
        [
            "",
            "Active target code (`solution.py`):",
            "```python",
            target.active_code or "",
            "```",
            "",
            "INSTRUCTIONS:",
            f"1. Write a dedicated pytest test suite (`test_code`) targeting `{inspection.entrypoint or 'the active code'}` directly (`from solution import ...`).",
            "2. Cover boundary cases: zero/empty inputs, negative values, single-element/minimal cases, duplicates, large inputs, and invalid types where appropriate.",
            "3. Call `run_tests` with `mode=\"self_test\"`, `solution_code` set to the exact active target code above, and your generated `test_code`.",
            "4. Do NOT substitute any unrelated problem (such as `is_palindrome`). Summarize the per-test results once executed.",
        ]
    )
    return "\n".join(lines)


def _build_debug_loop_prompt(
    target: ActiveTargetState,
    initial_result: dict[str, Any] | None = None,
    effective_problem_id: str | None = None,
) -> str:
    inspection = inspect_python_target(target.active_code or "")
    lines = [
        "Run the bounded autonomous Debug Loop strictly against the active target code.",
        f"Active file: {target.active_filename}",
    ]
    if inspection.entrypoint:
        lines.append(f"Target entrypoint: `{inspection.entrypoint}`")
    if effective_problem_id:
        lines.append(f"Locked challenge problem_id: `{effective_problem_id}` (use mode=\"fixed_tests\")")

    lines.extend(
        [
            "",
            "Active target code (`solution.py`):",
            "```python",
            target.active_code or "",
            "```",
        ]
    )

    if initial_result is not None:
        lines.extend(
            [
                "",
                "Initial test execution (`Attempt #{attempt}`) already ran in Docker:".format(
                    attempt=initial_result.get("attempt_number", 1)
                ),
                f"- status: {initial_result.get('status')}",
                f"- exit_code: {initial_result.get('exit_code')}",
                f"- failed_tests: {initial_result.get('failed_tests', [])}",
                f"- errored_tests: {initial_result.get('errored_tests', [])}",
                f"- error_message: {initial_result.get('error_message')}",
                f"- stdout:\n{initial_result.get('stdout', '')}",
                f"- stderr:\n{initial_result.get('stderr', '')}",
            ]
        )
        if initial_result.get("passed"):
            lines.append(
                "\nAll tests passed on Attempt #1. Summarize the verified result without altering the code."
            )
        elif initial_result.get("loop_warning") or initial_result.get("status") == "guardrail_blocked":
            lines.append(
                "\nLoop guardrail is active. Do not retry; summarize the exact failure and guardrail notice."
            )
        else:
            mode_instruction = (
                f'mode="fixed_tests", problem_id="{effective_problem_id}"'
                if effective_problem_id
                else 'mode="self_test" using the exact existing test_code'
            )
            lines.append(
                f"\nPatch `solution_code` to fix the failing tests and immediately call `run_tests` ({mode_instruction}) without asking the user. Keep iterating until all tests pass or a guardrail triggers."
            )
    else:
        lines.extend(
            [
                "",
                "INSTRUCTIONS:",
                f"1. First verify the active code by calling `run_tests` with `mode=\"self_test\"`, `solution_code` equal to the active code above, and a pytest `test_code` targeting `{inspection.entrypoint or 'the active code'}`.",
                "2. If `exit_code != 0` or any test fails, inspect the exact failing test names, assertion diffs, and tracebacks, patch `solution_code` (keeping the same `test_code`), and immediately call `run_tests` again until all tests pass or a guardrail triggers.",
            ]
        )

    return "\n".join(lines)


async def _run_network_block_probe(
    request: ChatRequest,
    services: SandboxServices,
) -> AsyncIterator[dict[str, Any]]:
    """Run deterministic outbound network isolation probe inside Docker without touching active_code."""
    yield _session_state_event(services, request.task_id)
    yield {
        "type": "tool_call",
        "name": "run_python",
        "arguments": {"code": _NETWORK_BLOCK_PROBE_CODE},
    }

    raw_result = await asyncio.to_thread(
        services.run_python,
        _NETWORK_BLOCK_PROBE_CODE,
        None,
        task_id=request.task_id,
        update_target=False,
        timeout_seconds=5.0,
    )
    combined_output = f"{raw_result.get('stdout', '')}\n{raw_result.get('stderr', '')}"
    blocked = (
        raw_result.get("status") not in ("success", "docker_unavailable", "internal_error")
        and "UNEXPECTED_NETWORK_ACCESS" not in raw_result.get("stdout", "")
        and any(marker in combined_output for marker in _NETWORK_ERROR_MARKERS)
    )

    result: dict[str, Any] = {
        **raw_result,
        "code": _NETWORK_BLOCK_PROBE_CODE,
        "probe_type": "network_block",
        "isolation_verified": blocked,
        "security_check": "PASS" if blocked else "FAIL",
        "verdict": "PASS" if blocked else "FAIL",
        "passed": blocked,
    }
    yield {"type": "tool_result", "name": "run_python", "result": result}

    duration_ms = round(float(result.get("duration_seconds") or 0.0) * 1000)
    if blocked:
        summary = (
            "**Network Block Verification: PASS**\n\n"
            f"- Container probe attempted `socket.create_connection((\"1.1.1.1\", 80), timeout=1.5)` inside Docker (`--network=none`).\n"
            f"- Sandbox blocked outbound network access (`exit_code={result.get('exit_code')}`, `{duration_ms} ms`), while the host network remains unaffected.\n"
            f"- Observed container error: `{(result.get('stderr') or result.get('error_message') or '').strip().splitlines()[-1] if (result.get('stderr') or result.get('error_message')) else 'Network unreachable'}`."
        )
    else:
        summary = (
            "**Network Block Verification: FAIL**\n\n"
            f"- Probe exited with `status={result.get('status')}`, `exit_code={result.get('exit_code')}` (`{duration_ms} ms`).\n"
            f"- Details: {result.get('error_message') or result.get('stderr') or result.get('stdout') or 'Isolation could not be verified.'}"
        )

    yield {"type": "assistant_delta", "content": summary}
    yield {"type": "assistant_message", "content": summary}
    yield _session_state_event(services, request.task_id)
    yield {"type": "done"}


async def _run_timeout_guard_probe(
    request: ChatRequest,
    services: SandboxServices,
) -> AsyncIterator[dict[str, Any]]:
    """Run deterministic runaway execution probe with explicit short timeout inside Docker."""
    yield _session_state_event(services, request.task_id)
    yield {
        "type": "tool_call",
        "name": "run_python",
        "arguments": {"code": _TIMEOUT_GUARD_PROBE_CODE},
    }

    raw_result = await asyncio.to_thread(
        services.run_python,
        _TIMEOUT_GUARD_PROBE_CODE,
        None,
        task_id=request.task_id,
        update_target=False,
        timeout_seconds=_TIMEOUT_GUARD_PROBE_SECONDS,
    )
    verified = raw_result.get("status") == "timeout" and bool(raw_result.get("timed_out"))

    result: dict[str, Any] = {
        **raw_result,
        "code": _TIMEOUT_GUARD_PROBE_CODE,
        "probe_type": "timeout_guard",
        "timeout_seconds": _TIMEOUT_GUARD_PROBE_SECONDS,
        "timeout_verified": verified,
        "security_check": "PASS" if verified else "FAIL",
        "verdict": "PASS" if verified else "FAIL",
        "passed": verified,
    }
    yield {"type": "tool_result", "name": "run_python", "result": result}

    duration_ms = round(float(result.get("duration_seconds") or 0.0) * 1000)
    if verified:
        summary = (
            "**Timeout Guard Verification: PASS**\n\n"
            f"- Container executed a runaway loop with `timeout_seconds={_TIMEOUT_GUARD_PROBE_SECONDS}`.\n"
            f"- Docker forcefully terminated the container on timeout (`status=timeout`, `exit_code={result.get('exit_code')}`, `{duration_ms} ms`) without blocking the FastAPI server.\n"
            f"- Runner message: `{result.get('error_message')}`"
        )
    else:
        summary = (
            "**Timeout Guard Verification: FAIL**\n\n"
            f"- Probe exited with `status={result.get('status')}`, `timed_out={result.get('timed_out')}`, `exit_code={result.get('exit_code')}` (`{duration_ms} ms`).\n"
            f"- Details: {result.get('error_message') or result.get('stderr') or 'Timeout enforcement could not be verified.'}"
        )

    yield {"type": "assistant_delta", "content": summary}
    yield {"type": "assistant_message", "content": summary}
    yield _session_state_event(services, request.task_id)
    yield {"type": "done"}


async def _chat_events(
    request: ChatRequest,
    services: SandboxServices,
    transport: httpx.AsyncBaseTransport | None,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    if request.intent == "network_block":
        async for event in _run_network_block_probe(request, services):
            yield event
        return

    if request.intent == "timeout_guard":
        async for event in _run_timeout_guard_probe(request, services):
            yield event
        return

    target = _sync_request_target(request, services)
    yield _session_state_event(services, request.task_id)

    has_target = bool(target.active_code and target.active_code.strip())
    if request.intent in ("edge_cases", "debug_loop") and not has_target:
        msg = (
            f"No active target Python code is loaded for task `{request.task_id}`. "
            "Paste a Python function or snippet in chat (or inside a ```python block), "
            "or select a built-in challenge before running "
            f"{'Edge Cases' if request.intent == 'edge_cases' else 'Debug Loop'}."
        )
        yield {
            "type": "target_required",
            "intent": request.intent,
            "task_id": request.task_id,
            "message": msg,
        }
        yield {"type": "assistant_delta", "content": msg}
        yield {"type": "assistant_message", "content": msg}
        yield {"type": "done"}
        return

    base_url, model, api_key = _configured_model()
    effective_problem_id = request.problem_id or target.problem_id

    initial_debug_result: dict[str, Any] | None = None
    last_test_result: dict[str, Any] | None = None
    guardrail_hit = False

    if request.intent == "debug_loop" and has_target:
        if effective_problem_id:
            initial_args: dict[str, Any] = {
                "mode": "fixed_tests",
                "solution_code": target.active_code,
                "problem_id": effective_problem_id,
            }
            yield {"type": "tool_call", "name": "run_tests", "arguments": initial_args}
            initial_debug_result = await asyncio.to_thread(
                _dispatch_tool,
                services,
                "run_tests",
                initial_args,
                request.task_id,
                intent="debug_loop",
            )
        elif target.active_test_code and target.active_test_code.strip():
            initial_args = {
                "mode": "self_test",
                "solution_code": target.active_code,
                "test_code": target.active_test_code,
            }
            yield {"type": "tool_call", "name": "run_tests", "arguments": initial_args}
            initial_debug_result = await asyncio.to_thread(
                _dispatch_tool,
                services,
                "run_tests",
                initial_args,
                request.task_id,
                intent="debug_loop",
            )

        if initial_debug_result is not None:
            last_test_result = initial_debug_result
            if initial_debug_result.get("status") == "guardrail_blocked" or initial_debug_result.get("loop_warning"):
                guardrail_hit = True
            yield {"type": "test_attempt", "result": initial_debug_result}
            yield {"type": "tool_result", "name": "run_tests", "result": initial_debug_result}
            yield _session_state_event(services, request.task_id)

    system_prompt = f"{_SYSTEM_PROMPT} Active task_id: {request.task_id!r}."
    if effective_problem_id:
        system_prompt += (
            f" Active challenge problem_id: {effective_problem_id!r}. "
            "Use `get_problem` with this `problem_id` only if you need its full description or "
            "starter code, and use `run_tests` with `mode='fixed_tests'` and this `problem_id` to verify solutions."
        )
    if has_target and request.intent is None:
        inspection = inspect_python_target(target.active_code or "")
        entrypoint_note = (
            f" (entrypoint: `{inspection.entrypoint}`)" if inspection.entrypoint else ""
        )
        system_prompt += (
            f" Active target file `{target.active_filename}`{entrypoint_note} is loaded for this task."
        )

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for entry in request.history[-24:]:
        if entry.get("role") in ("user", "assistant") and isinstance(entry.get("content"), str):
            messages.append({"role": entry["role"], "content": entry["content"]})

    if request.intent == "edge_cases":
        user_prompt = _build_edge_cases_prompt(target)
    elif request.intent == "debug_loop":
        user_prompt = _build_debug_loop_prompt(
            target,
            initial_result=initial_debug_result,
            effective_problem_id=effective_problem_id,
        )
    else:
        user_prompt = request.message

    messages.append({"role": "user", "content": user_prompt})
    last_assistant = ""
    max_rounds = (
        max(2, min(8, services.tracker.max_consecutive_failures + 2))
        if request.intent == "debug_loop"
        else 8
    )

    async with httpx.AsyncClient(timeout=120.0, transport=transport) as client:
        for round_idx in range(max_rounds):
            if is_disconnected and await is_disconnected():
                return
            buffered_deltas: list[str] = []
            try:
                model_complete: dict[str, Any] | None = None
                async for event in _model_events(
                    client=client,
                    base_url=base_url,
                    model=model,
                    api_key=api_key,
                    messages=messages,
                ):
                    if is_disconnected and await is_disconnected():
                        return
                    if event["type"] == "model_complete":
                        model_complete = event
                    elif event["type"] == "assistant_delta":
                        buffered_deltas.append(event["content"])
                    else:
                        yield event
                if model_complete is None:
                    yield {"type": "error", "message": "The model returned no response."}
                    yield {"type": "done"}
                    return
            except asyncio.CancelledError:
                return
            except (
                httpx.HTTPError,
                KeyError,
                ValueError,
                TypeError,
                AttributeError,
                json.JSONDecodeError,
            ) as exc:
                yield {"type": "error", "message": f"Model request failed: {exc}"}
                yield {"type": "done"}
                return

            turn_content = model_complete["content"]
            last_assistant = turn_content
            calls = model_complete["tool_calls"]
            used_fallback_tool = False
            if not calls:
                fallback = parse_text_tool_call(turn_content)
                if fallback is not None:
                    tool_name, tool_args = fallback
                    canonical_name = _FALLBACK_TOOL_ALIASES.get(tool_name, tool_name)
                    calls = [
                        {
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {
                                "name": canonical_name,
                                "arguments": json.dumps(tool_args, ensure_ascii=False),
                            },
                        }
                    ]
                    used_fallback_tool = True

            if not calls:
                should_continue_debug = (
                    request.intent == "debug_loop"
                    and last_test_result is not None
                    and not last_test_result.get("passed")
                    and not guardrail_hit
                    and round_idx + 1 < max_rounds
                )
                if should_continue_debug:
                    messages.append({"role": "assistant", "content": turn_content})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Tests are still failing (exit_code={last_test_result.get('exit_code')}, "
                                f"failed_tests={last_test_result.get('failed_tests', [])}). "
                                "Patch `solution_code` to fix the failure and immediately call `run_tests` again."
                            ),
                        }
                    )
                    continue

                if turn_content.strip():
                    for chunk_text in buffered_deltas:
                        yield {"type": "assistant_delta", "content": chunk_text}
                    yield {"type": "assistant_message", "content": turn_content}
                yield _session_state_event(services, request.task_id)
                yield {"type": "done"}
                return

            if not used_fallback_tool and buffered_deltas and parse_text_tool_call(turn_content) is None:
                for chunk_text in buffered_deltas:
                    yield {"type": "assistant_delta", "content": chunk_text}

            assistant_tool_message = {
                "role": "assistant",
                "content": None if used_fallback_tool else (last_assistant or None),
                "tool_calls": calls,
            }
            messages.append(assistant_tool_message)
            for call in calls:
                if is_disconnected and await is_disconnected():
                    return
                function = call.get("function") or {}
                name = function.get("name", "")
                raw_arguments = function.get("arguments")
                try:
                    if isinstance(raw_arguments, dict):
                        arguments = raw_arguments
                    else:
                        arguments = json.loads(raw_arguments or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("tool arguments must be a JSON object")
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    arguments = {}
                    result: Any = {"status": "internal_error", "error_message": str(exc)}
                else:
                    yield {"type": "tool_call", "name": name, "arguments": arguments}
                    result = await asyncio.to_thread(
                        _dispatch_tool,
                        services,
                        name,
                        arguments,
                        request.task_id,
                        intent=request.intent,
                        locked_target_code=target.active_code,
                    )

                canonical_name = _FALLBACK_TOOL_ALIASES.get(name, name)
                if canonical_name == "run_tests":
                    last_test_result = result
                    if result.get("status") == "guardrail_blocked" or result.get("loop_warning"):
                        guardrail_hit = True
                    yield {"type": "test_attempt", "result": result}
                yield {"type": "tool_result", "name": canonical_name, "result": result}
                if canonical_name in ("get_problem", "run_python", "run_tests"):
                    target = services.tracker.get_target(request.task_id)
                    yield _session_state_event(services, request.task_id)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        yield {
            "type": "error",
            "message": f"The assistant reached the maximum of {max_rounds} tool-call rounds.",
        }
        yield _session_state_event(services, request.task_id)
        yield {"type": "done"}


def create_app(
    runner: SandboxRunner | None = None,
    problems_dir: Path | None = None,
    max_consecutive_failures: int = 5,
    max_extra_files: int = DEFAULT_MAX_EXTRA_FILES,
    max_extra_bytes: int = DEFAULT_MAX_EXTRA_BYTES,
    model_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create the web application; runner and transport are injectable for testing."""
    app = FastAPI(title="Live Code Sandbox")
    services = SandboxServices(
        runner=runner,
        problems_dir=problems_dir,
        max_consecutive_failures=max_consecutive_failures,
        max_extra_files=max_extra_files,
        max_extra_bytes=max_extra_bytes,
    )
    app.state.sandbox_services = services
    web_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "web"))

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(os.path.join(web_root, "index.html"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        healthy, message = await asyncio.to_thread(services.sandbox.check_health)
        if healthy:
            docker_reachable = True
            image_present = True
            sandbox_status = "ready"
        else:
            msg_lower = (message or "").lower()
            daemon_down_markers = (
                "daemon",
                "not running",
                "unreachable",
                "cannot connect",
                "connection",
                "permission denied",
                "docker not",
            )
            if "image" in msg_lower and not any(m in msg_lower for m in daemon_down_markers):
                docker_reachable = True
                image_present = False
                sandbox_status = "image_missing"
            else:
                docker_reachable = False
                image_present = False
                sandbox_status = "docker_offline"

        configured = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_BASE_URL"))
        active_model = os.environ.get("SANDBOX_MODEL", "gpt-4o-mini")
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        return {
            "status": "ok",
            "sandbox": {
                "healthy": healthy,
                "message": message,
                "status": sandbox_status,
                "docker_reachable": docker_reachable,
                "image_present": image_present,
            },
            "docker_reachable": docker_reachable,
            "image_present": image_present,
            "sandbox_status": sandbox_status,
            "model_configured": configured,
            "model": active_model,
            "base_url": base_url,
        }

    @app.get("/api/problems")
    async def list_problems() -> list[dict[str, Any]]:
        problems = []
        for summary in services.catalog.list_problems():
            problem = services.catalog.get_problem(summary.id)
            problems.append(
                {
                    **asdict(summary),
                    "test_names": problem.test_names,
                    "locked_test_names": problem.test_names,
                }
            )
        return problems

    @app.get("/api/session/{task_id}")
    async def get_session(task_id: str) -> dict[str, Any]:
        return services.get_session_state(task_id)

    @app.post("/api/session/{task_id}")
    async def update_session(task_id: str, request: SessionTargetRequest) -> dict[str, Any]:
        if request.clear:
            services.tracker.clear_target(task_id)
            return services.get_session_state(task_id)
        if request.code is not None and request.code.strip():
            services.set_active_target(
                task_id,
                request.code,
                filename=request.filename or "solution.py",
                problem_id=request.problem_id,
            )
        elif request.problem_id:
            prob = services.get_problem(request.problem_id, task_id=task_id)
            if not prob.get("found"):
                raise HTTPException(status_code=404, detail=prob.get("error", "Problem not found"))
        return services.get_session_state(task_id)

    @app.post("/api/reset")
    async def reset(request: ResetRequest) -> dict[str, str]:
        return services.reset_attempts(request.task_id)

    @app.post("/api/chat")
    async def chat(request: ChatRequest) -> dict[str, Any]:
        events: list[dict[str, Any]] = []
        try:
            async for event in _chat_events(request, services, model_transport):
                events.append(event)
        except HTTPException:
            raise
        errors = [event for event in events if event["type"] == "error"]
        if errors and not any(event["type"] == "tool_call" for event in events):
            raise HTTPException(status_code=502, detail=errors[-1]["message"])
        assistant_messages = [
            event["content"] for event in events if event["type"] == "assistant_message"
        ]
        return {
            "task_id": request.task_id,
            "events": events,
            "assistant_message": assistant_messages[-1] if assistant_messages else "",
            "session": services.get_session_state(request.task_id),
        }

    @app.post("/api/chat/stream")
    async def chat_stream(request: ChatRequest, raw_request: Request) -> StreamingResponse:
        if request.intent not in ("network_block", "timeout_guard"):
            preview_target = _sync_request_target(request, services)
            has_target = bool(preview_target.active_code and preview_target.active_code.strip())
            if not (request.intent in ("edge_cases", "debug_loop") and not has_target):
                _configured_model()

        async def event_stream() -> AsyncIterator[str]:
            try:
                async for event in _chat_events(
                    request,
                    services,
                    model_transport,
                    is_disconnected=raw_request.is_disconnected,
                ):
                    if await raw_request.is_disconnected():
                        break
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except (asyncio.CancelledError, GeneratorExit):
                return
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': f'Stream error: {exc}'}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
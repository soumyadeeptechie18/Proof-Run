"""FastAPI chat interface for the Docker-isolated coding sandbox."""

from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Any, AsyncIterator
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
import httpx
from pydantic import BaseModel, Field

from sandbox_mcp.models import SandboxRunner
from sandbox_mcp.problems import ProblemNotFoundError
from sandbox_mcp.server import SandboxServices
from sandbox_mcp.test_runner import DEFAULT_MAX_EXTRA_BYTES, DEFAULT_MAX_EXTRA_FILES


_SYSTEM_PROMPT = (
    "You are a patient programming tutor using a real, isolated Docker Python sandbox. "
    "Use the supplied tools to inspect challenges and verify code. Explain test failures "
    "before proposing fixes. Never claim code ran unless a tool confirms it. Respect "
    "loop_warning: stop automated retries and ask the user before continuing."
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


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    task_id: str = "web-default"
    problem_id: str | None = None
    history: list[dict[str, Any]] = Field(default_factory=list)


class ResetRequest(BaseModel):
    task_id: str | None = None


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
            choices = chunk.get("choices") or []
            if not choices:
                return
            delta = choices[0].get("delta") or {}
            text = delta.get("content")
            if isinstance(text, str) and text:
                content += text
                yield {"type": "assistant_delta", "content": text}
            for call in delta.get("tool_calls") or []:
                index = call.get("index", 0)
                item = tool_calls.setdefault(
                    index,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if call.get("id"):
                    item["id"] = call["id"]
                function = call.get("function") or {}
                if function.get("name"):
                    item["function"]["name"] += function["name"]
                if function.get("arguments"):
                    item["function"]["arguments"] += function["arguments"]

        if "application/json" in response.headers.get("content-type", ""):
            data = json.loads((await response.aread()).decode("utf-8"))
            choice = data["choices"][0]["message"]
            content = choice.get("content") or ""
            if content:
                yield {"type": "assistant_delta", "content": content}
            tool_calls = {
                index: call for index, call in enumerate(choice.get("tool_calls") or [])
            }
        else:
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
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


def _dispatch_tool(
    services: SandboxServices,
    name: str,
    arguments: dict[str, Any],
    task_id: str,
) -> dict[str, Any]:
    if name == "list_problems":
        return [asdict(problem) for problem in services.catalog.list_problems()]
    if name == "get_problem":
        try:
            problem = services.catalog.get_problem(arguments.get("problem_id", ""))
        except ProblemNotFoundError as exc:
            return {"found": False, "error": str(exc)}
        return {
            "found": True,
            "id": problem.id,
            "title": problem.title,
            "difficulty": problem.difficulty,
            "description": problem.description,
            "starter_code": problem.starter_code,
            "locked_test_names": problem.test_names,
        }
    if name == "run_python":
        return services.run_python(
            arguments.get("code", ""),
            arguments.get("extra_files"),
        )
    if name == "run_tests":
        result = services.run_tests(
            mode=arguments.get("mode", "self_test"),
            solution_code=arguments.get("solution_code", ""),
            test_code=arguments.get("test_code"),
            problem_id=arguments.get("problem_id"),
            extra_files=arguments.get("extra_files"),
            task_id=task_id,
        )
        result["solution_code"] = arguments.get("solution_code", "")
        result["test_code"] = arguments.get("test_code")
        return result
    if name == "reset_attempts":
        return services.reset_attempts(task_id)
    return {"status": "internal_error", "error_message": f"Unknown tool: {name}"}


async def _chat_events(
    request: ChatRequest,
    services: SandboxServices,
    transport: httpx.AsyncBaseTransport | None,
) -> AsyncIterator[dict[str, Any]]:
    base_url, model, api_key = _configured_model()
    system_prompt = _SYSTEM_PROMPT
    if request.problem_id:
        system_prompt += (
            f" The selected challenge is {request.problem_id!r}; inspect its locked "
            "description/tests with get_problem before solving."
        )
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for entry in request.history[-24:]:
        if entry.get("role") in ("user", "assistant") and isinstance(entry.get("content"), str):
            messages.append({"role": entry["role"], "content": entry["content"]})
    messages.append({"role": "user", "content": request.message})
    last_assistant = ""

    async with httpx.AsyncClient(timeout=120.0, transport=transport) as client:
        for _ in range(8):
            try:
                model_complete: dict[str, Any] | None = None
                async for event in _model_events(
                    client=client,
                    base_url=base_url,
                    model=model,
                    api_key=api_key,
                    messages=messages,
                ):
                    if event["type"] == "model_complete":
                        model_complete = event
                    else:
                        yield event
                if model_complete is None:
                    yield {"type": "error", "message": "The model returned no response."}
                    return
            except (httpx.HTTPError, KeyError, ValueError, json.JSONDecodeError) as exc:
                yield {"type": "error", "message": f"Model request failed: {exc}"}
                return

            last_assistant = model_complete["content"]
            calls = model_complete["tool_calls"]
            if not calls:
                yield {"type": "assistant_message", "content": last_assistant}
                yield {"type": "done"}
                return

            assistant_tool_message = {
                "role": "assistant",
                "content": last_assistant or None,
                "tool_calls": calls,
            }
            messages.append(assistant_tool_message)
            for call in calls:
                function = call.get("function") or {}
                name = function.get("name", "")
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("tool arguments must be a JSON object")
                except (json.JSONDecodeError, ValueError) as exc:
                    arguments = {}
                    result: Any = {"status": "internal_error", "error_message": str(exc)}
                else:
                    yield {"type": "tool_call", "name": name, "arguments": arguments}
                    result = _dispatch_tool(services, name, arguments, request.task_id)

                if name == "run_tests":
                    yield {"type": "test_attempt", "result": result}
                yield {"type": "tool_result", "name": name, "result": result}
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        yield {
            "type": "error",
            "message": "The assistant reached the maximum of 8 tool-call rounds.",
        }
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
        healthy, message = services.sandbox.check_health()
        configured = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_BASE_URL"))
        return {
            "status": "ok",
            "sandbox": {"healthy": healthy, "message": message},
            "model_configured": configured,
            "model": os.environ.get("SANDBOX_MODEL", "gpt-4o-mini"),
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
        }

    @app.post("/api/chat/stream")
    async def chat_stream(request: ChatRequest) -> StreamingResponse:
        try:
            _configured_model()
        except HTTPException as exc:
            raise exc

        async def event_stream() -> AsyncIterator[str]:
            async for event in _chat_events(request, services, model_transport):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()

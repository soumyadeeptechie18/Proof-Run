# Live Code-Execution & Unit-Test Sandbox

An educational **Model Context Protocol (MCP)** server that gives an AI assistant in **VS Code** a real, locked-down Python execution & `pytest` workbench inside Docker.

Instead of guessing whether code works in chat, the AI writes code, runs it inside an isolated container, observes real tracebacks or `pytest` diffs, and iterates until tests pass—showing students how real debugging works and why untrusted code needs strict limits.

---

## Architecture

```text
VS Code (GitHub Copilot Free / Cline)
   │  MCP over stdio (JSON-RPC)
   ▼
Python MCP Server  (src/sandbox_mcp/)
   │  Validates paths, tracks retries & test integrity, enforces timeouts
   ▼
Docker Container   (docker/Dockerfile -> live-code-sandbox:latest)
   └─ Non-root user, --network=none, --read-only, --memory=128m, --pids-limit=32
```

### Dual Testing Modes
Students can choose between two modes:
1. **`self_test` Mode (Exploratory):** Give the AI any coding prompt. It writes both `solution.py` and `test_solution.py`, runs `pytest` inside Docker, and iterates until all tests pass. An integrity tracker warns if previously failing tests are dropped or renamed.
2. **`fixed_tests` Mode (Locked Challenge):** Pick a built-in challenge from [`problems/`](problems/) (`palindrome`, `merge_intervals`, `valid_brackets`). The AI submits *only* `solution.py` against locked, read-only unit tests—so it cannot alter the tests to cheat.

---

## Prerequisites

* **Python 3.10+** (verified on Python 3.11)
* **Docker Desktop** running (Windows WSL 2 backend, macOS, or Linux)
* **VS Code** with **GitHub Copilot** (Free tier works out of the box in Agent Mode) or an MCP-compatible extension such as **Cline**

---

## Quick Setup (Windows PowerShell)

1. **Clone the repository and enter it:**
   ```powershell
   git clone https://github.com/<your-username>/Live-Code-Execution-Unit-Test-Sandbox.git
   cd Live-Code-Execution-Unit-Test-Sandbox
   ```

2. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   ```
   *(Tip for Windows 11 users: always run `.\.venv\Scripts\python.exe -m pytest` rather than `pytest.exe` directly if Smart App Control blocks unsigned pip `.exe` wrappers.)*

3. **Build the hardened Docker sandbox image (one-time step):**
   Make sure Docker Desktop is running, then build:
   ```powershell
   docker build -t live-code-sandbox:latest -f docker/Dockerfile docker
   ```

4. **Verify everything with the test suite:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

> **macOS / Linux users:** Use `.venv/bin/python -m pip install -e ".[dev]"` and `.venv/bin/python -m pytest -v`, and update `"command"` in [`.vscode/mcp.json`](.vscode/mcp.json) from `.venv/Scripts/python.exe` to `.venv/bin/python`.

## Web Tutor

The optional web interface provides a split-pane chat and live sandbox inspector while
keeping the existing stdio MCP server available as `python -m sandbox_mcp`.

1. Install the web dependencies and build the sandbox image using the steps above:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -e ".[web]"
   ```
2. Configure an OpenAI-compatible chat-completions endpoint:
   ```powershell
   $env:OPENAI_API_KEY = "your-api-key"
   # Optional, for a local OpenAI-compatible API such as Ollama:
   $env:OPENAI_BASE_URL = "http://localhost:11434/v1"
   $env:SANDBOX_MODEL = "your-model-name"
   ```
3. Start the interface:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn sandbox_mcp.web_app:app --app-dir src --reload
   ```
   Open `http://127.0.0.1:8000`. The browser sends chat requests to the local app;
   model credentials remain server-side. The model endpoint is used for tutor chat,
   while every code or test run still uses the hardened Docker sandbox.

---

## Using It in VS Code

1. Open this folder in **VS Code** (`code .`).
2. Open **Copilot Chat**, switch to **Agent** mode, and send any prompt (VS Code reads [`.vscode/mcp.json`](.vscode/mcp.json) and automatically starts `live-code-sandbox` once a chat session begins). Try prompts like:

   * **Self-test mode:**
     > *"Write a Python function to flatten nested lists, write comprehensive pytest tests covering edge cases, and run them in the sandbox until all tests pass."*
   * **Fixed-test challenge mode:**
     > *"List the available coding problems, let me pick one, and solve it using `fixed_tests` mode step-by-step."*
   * **Sandbox safety demo:**
     > *"Run an infinite loop and a 256 MB memory allocation inside `run_python` to show how the sandbox protects my machine."*

Workspace tutor rules in [`.github/copilot-instructions.md`](.github/copilot-instructions.md) guide Copilot to explain failures clearly before fixing code.

---

## Available MCP Tools

| Tool | Purpose |
| :--- | :--- |
| `check_sandbox_health` | Verifies Docker is running and `live-code-sandbox:latest` is built. |
| `list_problems` | Lists all built-in `fixed_tests` challenges in `problems/`. |
| `get_problem` | Returns a challenge description, starter code, and locked test names. |
| `run_python` | Runs a standalone `main.py` snippet inside the hardened Docker container. |
| `run_tests` | Runs `pytest` in `self_test` or `fixed_tests` mode with retry & integrity guardrails. |
| `reset_attempts` | Clears consecutive-failure and test-integrity counters for a new task. |

---

## Adding Your Own Locked Challenges

Create a new folder under `problems/` (e.g. `problems/04_two_sum/`) with two files:
1. `problem.json` (`id`, `title`, `difficulty`, `description`, `starter_code`)
2. `test_solution.py` (imports from `solution`, e.g., `from solution import two_sum`)

It will immediately appear in `list_problems`!

---

## Security

See [SECURITY.md](SECURITY.md) for the full threat model, container flags, and sandbox boundaries.

## License

MIT — see [LICENSE](LICENSE).

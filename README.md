# ProofRun — Live Code-Execution & Unit-Test Sandbox

> **Stop trusting raw LLM claims. Execute code inside a locked-down Docker container, verify with `pytest`, and inspect real execution telemetry.**

**ProofRun** is a **Model Context Protocol (MCP)** server and split-pane **Web Sandbox Inspector** that gives AI assistants a real, isolated Python execution & `pytest` workbench inside Docker.

Instead of guessing whether code works in chat, the agent writes code, runs it inside an ephemeral container, observes real tracebacks, exit codes, and `pytest` diffs, and iterates until tests pass—proving every claim with auditable telemetry while protecting the host machine from untrusted code.

---

## Architecture

```text
Browser Web UI (127.0.0.1:8000)         VS Code (Copilot Agent / Cline)
   │  SSE Chat + Execution Telemetry       │  MCP over stdio (JSON-RPC)
   └───────────────────┬───────────────────┘
                       ▼
        Sandbox Services & MCP Server (src/sandbox_mcp/)
         ├─ Target-bound session state, retry & test-integrity guardrails
         ├─ OpenAI-compatible tool loop + fallback JSON tool-call parser
         └─ Problem catalog (problems/) & pytest runner
                       │
                       ▼
        Hardened Docker Container (docker/Dockerfile -> live-code-sandbox:latest)
         └─ Non-root user, --network=none, --read-only, --memory=128m, --pids-limit=32
```

---

## Core Capabilities

### 1. Split-Pane Web UI & Live Execution Telemetry
* **Left Pane — Agent & Chat Workspace:** Run freeform Python tasks or select a locked challenge from the dropdown, trigger verification modes (**Edge Cases**, **Debug Loop**, **Network Block**, **Timeout Guard**), and read clean explanations without raw tool-call JSON clutter.
* **Right Pane — Execution Telemetry:** Streams real container executions (`run_python`, `run_tests`) with `PASS` / `FAIL` badges, exit codes, millisecond runtimes, per-test `pytest` outcomes, line diffs (`+X / -Y`), failure-streak alerts, and session reset controls.

### 2. Dual Testing Modes
1. **`self_test` Mode (Exploratory):** Give the AI any coding prompt. It writes both `solution.py` and `test_solution.py`, runs `pytest` inside Docker, and iterates until all tests pass. An integrity tracker warns if previously failing tests are dropped or renamed.
2. **`fixed_tests` Mode (Locked Challenge):** Pick a built-in challenge from [`problems/`](problems/) (`palindrome`, `merge_intervals`, `valid_brackets`). The AI submits *only* `solution.py` against locked, read-only unit tests—so it cannot alter the tests to cheat.

### 3. Model-Agnostic OpenAI-Compatible Backend
* Connects to any OpenAI-compatible `/chat/completions` endpoint (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `SANDBOX_MODEL`)—including free-tier hosted providers like **OpenRouter** (`https://openrouter.ai/api/v1`) or **Cerebras** (`https://api.cerebras.ai/v1`), as well as local **Ollama** endpoints—with built-in fallback parsing for models that emit JSON tool calls in text.

---

## Prerequisites

* **Python 3.10+** (verified on Python 3.11+)
* **Docker** installed and running (`docker info` succeeds)
* **For the Web UI:** A free API key from an OpenAI-compatible provider (e.g., OpenRouter or Cerebras) — no local GPU required
* **For VS Code MCP Mode:** VS Code with **GitHub Copilot** (Agent Mode) or an MCP-compatible extension such as **Cline**

---

## Quick Setup (Linux / macOS)

1. **Clone the repository and enter it:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/Proof-Run.git
   cd Proof-Run
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev,web]"
   ```

3. **Build the hardened Docker sandbox image (one-time step):**
   ```bash
   docker build -t live-code-sandbox:latest -f docker/Dockerfile docker
   ```

4. **Configure your `.env` file (do not commit `.env`):**
   ```env
   OPENAI_API_KEY=your_api_key_here
   OPENAI_BASE_URL=[https://openrouter.ai/api/v1](https://openrouter.ai/api/v1)
   SANDBOX_MODEL=openrouter/free
   ```

5. **Launch the Web UI:**
   ```bash
   uvicorn sandbox_mcp.web_app:app --env-file .env --port 8000
   ```
   Open **`http://127.0.0.1:8000`** in your browser.

6. **Verify the test suite:**
   ```bash
   pytest -v
   ```

---

## Quick Setup (Windows PowerShell)

1. **Clone and set up the virtual environment:**
   ```powershell
   git clone [https://github.com/](https://github.com/)<your-username>/Proof-Run.git
   cd Proof-Run
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -e ".[dev,web]"
   ```
   *(Tip for Windows 11 users: run `.\.venv\Scripts\python.exe -m pytest` rather than `pytest.exe` directly if Smart App Control blocks unsigned pip `.exe` wrappers.)*

2. **Build the hardened Docker sandbox image:**
   ```powershell
   docker build -t live-code-sandbox:latest -f docker/Dockerfile docker
   ```

3. **Configure environment variables and launch the Web UI:**
   ```powershell
   $env:OPENAI_API_KEY = "your-api-key"
   $env:OPENAI_BASE_URL = "[https://openrouter.ai/api/v1](https://openrouter.ai/api/v1)"
   $env:SANDBOX_MODEL = "openrouter/free"
   .\.venv\Scripts\python.exe -m uvicorn sandbox_mcp.web_app:app --port 8000
   ```

4. **Verify with `pytest`:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

---

## Using ProofRun in VS Code (MCP Mode)

The stdio MCP server (`python -m sandbox_mcp`) works alongside the web interface:

1. Open this folder in **VS Code** (`code .`).
   *(macOS / Linux users: update `"command"` in [`.vscode/mcp.json`](.vscode/mcp.json) from `.venv/Scripts/python.exe` to `.venv/bin/python`.)*
2. Open **Copilot Chat**, switch to **Agent** mode, and try prompts like:
   * **Self-test mode:**
     > *"Write a Python function to flatten nested lists, write comprehensive pytest tests covering edge cases, and run them in the sandbox until all tests pass."*
   * **Fixed-test challenge mode:**
     > *"List the available coding problems, let me pick one, and solve it using `fixed_tests` mode step-by-step."*
   * **Sandbox safety demo:**
     > *"Run an infinite loop and a 256 MB memory allocation inside `run_python` to show how the sandbox protects my machine."*

Workspace tutor rules in [`.github/copilot-instructions.md`](.github/copilot-instructions.md) guide Copilot to explain failures clearly before fixing code.

---

## Available MCP & Sandbox Tools

| Tool | Purpose |
| :--- | :--- |
| `check_sandbox_health` | Verifies Docker is running and `live-code-sandbox:latest` is built. |
| `list_problems` | Lists all built-in `fixed_tests` challenges in `problems/`. |
| `get_problem` | Returns a challenge description, starter code, and locked test names. |
| `run_python` | Runs a standalone `main.py` snippet inside the hardened Docker container. |
| `run_tests` | Runs `pytest` in `self_test` or `fixed_tests` mode with retry & integrity guardrails. |
| `get_session_attempts` | Inspects recorded execution attempts and guardrail status for a `task_id`. |
| `reset_attempts` | Clears consecutive-failure and test-integrity counters for a new task. |

---

## Adding Your Own Locked Challenges

Create a new folder under `problems/` (e.g., `problems/04_two_sum/`) with two files:
1. `problem.json` (`id`, `title`, `difficulty`, `description`, `starter_code`)
2. `test_solution.py` (imports from `solution`, e.g., `from solution import two_sum`)

It will immediately appear in `list_problems` and the Web UI challenge dropdown.

---

## Project Structure

```text
Proof-Run/
├── docker/                 # Hardened sandbox image (live-code-sandbox:latest)
├── problems/               # Built-in locked fixed_tests challenges
├── src/sandbox_mcp/
│   ├── models.py           # Execution and runner contracts
│   ├── session.py          # Per-task attempt tracking, integrity & failure guardrails
│   ├── docker_runner.py    # Isolated Docker container execution & resource limits
│   ├── test_runner.py      # Pytest execution (fixed_tests & self_test modes)
│   ├── server.py           # Sandbox services & MCP server (stdio)
│   └── web_app.py          # FastAPI web UI, SSE streaming & fallback tool parser
├── tests/                  # Automated unit and integration test suite
└── web/                    # Split-pane chat & telemetry frontend
```

---

## Security & License

* **Security:** See [SECURITY.md](SECURITY.md) for the full threat model, container flags, and sandbox boundaries.
* **License:** MIT — see [LICENSE](LICENSE).

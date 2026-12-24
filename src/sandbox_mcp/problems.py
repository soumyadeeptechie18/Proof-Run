"""Catalog loader for built-in coding challenges and locked pytest suites."""

import ast
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def default_problems_dir() -> Path:
    """Resolve the built-in problems directory, honoring SANDBOX_PROBLEMS_DIR if set."""
    override = os.environ.get("SANDBOX_PROBLEMS_DIR")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent.parent.parent / "problems"


def extract_test_names(test_code: str) -> list[str]:
    """Extract top-level test function names from Python test source using AST."""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return []
    return [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    ]


@dataclass(frozen=True)
class ProblemSummary:
    """Lightweight metadata describing a built-in coding problem."""

    id: str
    title: str
    difficulty: str
    description: str
    starter_code: str


@dataclass(frozen=True)
class ProblemInfo:
    """Full built-in coding problem including its locked pytest suite."""

    id: str
    title: str
    difficulty: str
    description: str
    starter_code: str
    test_code: str
    test_names: list[str]


class ProblemNotFoundError(KeyError):
    """Raised when a requested problem_id does not exist in the catalog."""


class ProblemCatalog:
    """Loads and validates built-in fixed-test coding problems from disk."""

    def __init__(self, problems_dir: Path | None = None) -> None:
        self.problems_dir = problems_dir or default_problems_dir()

    def _load_all(self) -> dict[str, ProblemInfo]:
        if not self.problems_dir.is_dir():
            return {}

        problems: dict[str, ProblemInfo] = {}
        for folder in sorted(self.problems_dir.iterdir()):
            if not folder.is_dir():
                continue
            meta_file = folder / "problem.json"
            test_file = folder / "test_solution.py"
            if not meta_file.is_file() or not test_file.is_file():
                continue

            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    raise ValueError("problem.json must contain a JSON object")
                required = ("id", "title", "difficulty", "description", "starter_code")
                missing = [key for key in required if key not in meta]
                if missing:
                    raise ValueError(
                        f"problem.json is missing required key(s): {', '.join(missing)}"
                    )
                values = {key: meta[key] for key in required}
                if not all(isinstance(value, str) and value.strip() for value in values.values()):
                    raise ValueError("required problem metadata values must be non-empty strings")
                test_code = test_file.read_text(encoding="utf-8")
                problem_id = values["id"]
                if problem_id in problems:
                    logger.warning("Duplicate problem ID found: %s", problem_id)
                    continue
                problems[problem_id] = ProblemInfo(
                    id=problem_id,
                    title=values["title"],
                    difficulty=values["difficulty"],
                    description=values["description"],
                    starter_code=values["starter_code"],
                    test_code=test_code,
                    test_names=extract_test_names(test_code),
                )
            except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                logger.warning("Skipping malformed challenge entry %s: %s", folder, exc)
        return problems

    def list_problems(self) -> list[ProblemSummary]:
        """Return summaries for all available fixed-test problems."""
        return [
            ProblemSummary(
                id=p.id,
                title=p.title,
                difficulty=p.difficulty,
                description=p.description,
                starter_code=p.starter_code,
            )
            for p in self._load_all().values()
        ]

    def get_problem(self, problem_id: str) -> ProblemInfo:
        """Fetch a problem by exact ID; raises ProblemNotFoundError if missing."""
        problems = self._load_all()
        if problem_id not in problems:
            available = ", ".join(sorted(problems)) or "(none)"
            raise ProblemNotFoundError(
                f"Unknown problem_id {problem_id!r}. Available problems: {available}"
            )
        return problems[problem_id]

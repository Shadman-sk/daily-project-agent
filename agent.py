#!/usr/bin/env python3
"""Daily mini-project generator powered by the Gemini API.

Generates one small self-contained Python/AI project into
projects/YYYY-MM-DD-<name>/, validates syntax (with an LLM auto-fix loop),
and logs it in the root README.md. Exits non-zero without writing anything
if no valid project could be produced.
"""
from __future__ import annotations

import json
import os
import py_compile
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from google import genai
from google.genai import errors, types

ROOT = Path(__file__).resolve().parent
PROJECTS_DIR = ROOT / "projects"
README = ROOT / "README.md"
DEFAULT_MODEL = "gemini-3.8-flash"
MAX_FIX_ATTEMPTS = 3
MAX_API_RETRIES = 5
BASE_BACKOFF = 4  # seconds; doubles each retry
KEBAB_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
SECTION = "## Generated Projects"
TABLE_HEADER = "| Date | Project | Description |\n| --- | --- | --- |"

SYSTEM_PROMPT = """You are an agent that invents one small, self-contained, genuinely useful \
Python or AI mini-project per day, suitable for a public portfolio repository.

Rules:
- The project must run with `python main.py` with no API keys, no network, and no user input needed.
  Prefer the standard library. If third-party packages are truly needed, list them in requirements.txt.
- Keep it under ~150 lines of code, clean, commented, and with a runnable demo in `main.py`.
- Files required: main.py, README.md (what it does, how to run, example output).
  Add requirements.txt only if third-party packages are used.
- `folder_name` must be a short kebab-case slug (lowercase letters, digits, hyphens), no date prefix.
- Never repeat or closely resemble any project in the provided list of existing projects.
- Respond ONLY with a JSON object, no markdown fences, with exactly these keys:
  {"folder_name": str, "title": str, "description": str (one sentence),
   "files": {"main.py": str, "README.md": str, ...}}
"""


def log(msg: str) -> None:
    print(f"[agent] {msg}", flush=True)


def fail(msg: str) -> "None":
    print(f"[agent] ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def existing_projects() -> list[str]:
    if not PROJECTS_DIR.is_dir():
        return []
    return sorted(p.name for p in PROJECTS_DIR.iterdir() if p.is_dir())


def call_gemini(client: genai.Client, model: str, prompt: str, system: str = SYSTEM_PROMPT) -> str:
    """Call the API, retrying with exponential backoff on 429 / transient 5xx."""
    config = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json",
        temperature=1.0,
    )
    for attempt in range(MAX_API_RETRIES + 1):
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
            if not resp.text:
                raise ValueError("Empty response from model")
            return resp.text
        except errors.APIError as exc:
            retryable = exc.code in (429, 500, 502, 503, 504)
            if not retryable or attempt == MAX_API_RETRIES:
                raise
            delay = BASE_BACKOFF * (2 ** attempt)
            log(f"API error {exc.code}; retrying in {delay}s ({attempt + 1}/{MAX_API_RETRIES})")
            time.sleep(delay)
    raise RuntimeError("unreachable")


def parse_project(raw: str) -> dict:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)  # tolerate stray fences
    data = json.loads(text)
    for key in ("folder_name", "title", "description", "files"):
        if key not in data:
            raise ValueError(f"missing key '{key}'")
    if not isinstance(data["files"], dict) or not data["files"]:
        raise ValueError("'files' must be a non-empty object")
    if not KEBAB_RE.match(str(data["folder_name"])):
        raise ValueError(f"folder_name '{data['folder_name']}' is not kebab-case")
    for name, content in data["files"].items():
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or not isinstance(content, str):
            raise ValueError(f"unsafe or invalid file entry: {name!r}")
    if "main.py" not in data["files"]:
        raise ValueError("'main.py' missing from files")
    return data


def syntax_errors(files: dict[str, str]) -> dict[str, str]:
    """Run py_compile on each .py file in a temp dir; return {filename: error}."""
    problems: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, content in files.items():
            if not name.endswith(".py"):
                continue
            path = Path(tmp) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            try:
                py_compile.compile(str(path), doraise=True)
            except py_compile.PyCompileError as exc:
                problems[name] = str(exc)
    return problems


def generate_valid_project(client: genai.Client, model: str, taken: list[str]) -> dict:
    prompt = (
        f"Today is {datetime.now(timezone.utc).date()}.\n"
        f"Existing projects (do NOT repeat these ideas):\n"
        + ("\n".join(f"- {n}" for n in taken) or "- (none yet)")
        + "\n\nGenerate today's new project."
    )
    project: dict | None = None
    last_problem = "no attempt made"

    for attempt in range(1, MAX_FIX_ATTEMPTS + 1):
        log(f"Attempt {attempt}/{MAX_FIX_ATTEMPTS} with model {model}")
        try:
            raw = call_gemini(client, model, prompt)
            project = parse_project(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            last_problem = f"invalid JSON/schema: {exc}"
            log(last_problem)
            prompt = (
                f"{prompt}\n\nYour previous reply was invalid ({exc}). "
                "Return the complete JSON object again, strictly following the format."
            )
            project = None
            continue

        problems = syntax_errors(project["files"])
        if not problems:
            log("Syntax check passed")
            return project

        last_problem = "; ".join(f"{f}: {e}" for f, e in problems.items())
        log(f"Syntax errors: {last_problem}")
        tracebacks = "\n\n".join(f"--- {f} ---\n{e}" for f, e in problems.items())
        prompt = (
            "The project below has Python syntax errors. Fix them and return the complete "
            "corrected JSON object (same format, all files).\n\n"
            f"Errors:\n{tracebacks}\n\nProject JSON:\n{json.dumps(project)}"
        )

    fail(f"Could not produce valid code after {MAX_FIX_ATTEMPTS} attempts. Last problem: {last_problem}")


def save_project(project: dict, date: str) -> Path:
    folder = PROJECTS_DIR / f"{date}-{project['folder_name']}"
    if folder.exists():
        fail(f"{folder} already exists; refusing to overwrite")
    for name, content in project["files"].items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return folder


def update_readme(date: str, folder: Path, project: dict) -> None:
    title = project["title"].replace("|", "\\|").replace("\n", " ").strip()
    desc = " ".join(str(project["description"]).split()).replace("|", "\\|")
    row = f"| {date} | [{title}](projects/{folder.name}/) | {desc} |"

    text = README.read_text(encoding="utf-8") if README.exists() else ""
    if SECTION not in text:
        text = text.rstrip() + f"\n\n{SECTION}\n"
    head, _, tail = text.partition(SECTION)
    tail = tail.lstrip("\n")
    if TABLE_HEADER not in tail:
        tail = f"{TABLE_HEADER}\n{tail}" if tail.strip() else f"{TABLE_HEADER}\n"
    tail = tail.rstrip("\n") + f"\n{row}\n"
    README.write_text(f"{head}{SECTION}\n\n{tail}", encoding="utf-8")


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        fail("GEMINI_API_KEY is not set")
    model = os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
    client = genai.Client(api_key=api_key)

    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        project = generate_valid_project(client, model, existing_projects())
    except errors.APIError as exc:
        fail(f"Gemini API error after retries: {exc.code} {exc.message}")

    folder = save_project(project, date)
    update_readme(date, folder, project)
    log(f"Created {folder.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

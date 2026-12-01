"""Parent-side candidate evaluator with a hard subprocess timeout."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKER = HERE / "worker.py"

FORBIDDEN = (
    "import os",
    "import sys",
    "import subprocess",
    "import socket",
    "import requests",
    "__import__",
    "eval(",
    "exec(",
    "open(",
    "pathlib",
)


def validate_code(code: str) -> str | None:
    if "def robust_location" not in code:
        return "missing def robust_location(x)"
    if len(code) > 8000:
        return "candidate too long"
    for token in FORBIDDEN:
        if token in code:
            return f"forbidden token: {token}"
    return None


def evaluate_candidate(path: str | Path, timeout: int = 20) -> dict:
    path = Path(path)
    code = path.read_text(encoding="utf-8")
    problem = validate_code(code)
    if problem:
        return {"valid": False, "combined_score": -10.0, "error": problem}
    out = HERE / ".worker_result.json"
    if out.exists():
        out.unlink()
    try:
        proc = subprocess.run(
            [sys.executable, str(WORKER), str(path), str(out)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0 or not out.exists():
            return {"valid": False, "combined_score": -10.0, "error": f"worker exit {proc.returncode}"}
        return json.loads(out.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        return {"valid": False, "combined_score": -10.0, "error": "timeout"}
    finally:
        if out.exists():
            try:
                out.unlink()
            except OSError:
                pass

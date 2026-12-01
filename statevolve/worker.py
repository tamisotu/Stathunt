"""Evaluate one candidate program in an isolated subprocess.

Usage:
    python statevolve/worker.py path/to/candidate.py path/to/result.json

The parent controller uses a subprocess timeout.  The candidate only sees
numpy arrays and a fixed function signature.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from statevolve.data import load  # noqa: E402


def _load_program(path: str):
    spec = importlib.util.spec_from_file_location("candidate", path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load candidate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "robust_location"):
        raise AttributeError("candidate must define robust_location(x)")
    return module.robust_location


def _score_function(fn, x: np.ndarray, theta: float) -> float:
    preds = np.array([fn(row) for row in x], dtype=float)
    if not np.all(np.isfinite(preds)):
        return float("-inf")
    return float(np.mean((preds - theta) ** 2))


def main() -> None:
    candidate_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])
    code = candidate_path.read_text(encoding="utf-8")
    arrays, meta = load()

    result = {
        "valid": False,
        "combined_score": -10.0,
        "mean_log_ratio": -10.0,
        "normal_score": -10.0,
        "heavy_score": -10.0,
        "equivariance_error": 999.0,
        "per_case": {},
        "error": "",
    }
    try:
        fn = _load_program(str(candidate_path))
        case_scores = {}
        case_kinds = {}
        for name, info in meta["cases"].items():
            x = arrays[f"{name}_x"]
            theta = float(info["theta"])
            mse = _score_function(fn, x, theta)
            if not math.isfinite(mse) or mse <= 0:
                raise ValueError(f"invalid MSE on {name}: {mse}")
            ratio = math.log(info["median_mse"] / mse)
            case_scores[name] = ratio
            case_kinds[name] = (ratio, info["kind"])

        # Shift-equivariance check: T(x + 5) - T(x) should equal 5.
        x_eq = arrays["normal_n20_x"][:60]
        base = np.array([fn(row) for row in x_eq], dtype=float)
        shifted = np.array([fn(row + 5.0) for row in x_eq], dtype=float)
        eq_err = float(np.mean(np.abs((shifted - base) - 5.0)))

        normal = [v for v, kind in case_kinds.values() if kind == "normal"]
        heavy = [v for v, kind in case_kinds.values() if kind == "heavy"]
        mean_ratio = float(np.mean(list(case_scores.values())))
        complexity_penalty = 0.00005 * max(0, len(code) - 1800)
        combined = mean_ratio - 0.5 * eq_err - complexity_penalty
        result.update(
            {
                "valid": True,
                "combined_score": float(combined),
                "mean_log_ratio": mean_ratio,
                "normal_score": float(np.mean(normal)),
                "heavy_score": float(np.mean(heavy)),
                "equivariance_error": eq_err,
                "per_case": {k: round(v, 5) for k, v in case_scores.items()},
            }
        )
    except Exception as exc:  # noqa: BLE001 - report to the controller
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-1200:]
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

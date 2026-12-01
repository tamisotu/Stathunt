"""Held-out evaluation of the evolved estimator.

None of these cases were used by the evolutionary evaluator: different seeds,
sample sizes, contamination levels and an extra logistic family.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

from statevolve.estimators import hodges_lehmann, sample_median, trimmed_mean

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BEST = RESULTS / "best_program.py"
REPS = 1200
SEED = 9901


def load_best():
    spec = importlib.util.spec_from_file_location("best", BEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.robust_location


def make_cases(rng):
    return {
        "normal_n30_shift-1": (-1.0 + rng.standard_normal((REPS, 30)), -1.0, "normal"),
        "normal_n60_shift4": (4.0 + rng.standard_normal((REPS, 60)), 4.0, "normal"),
        "cn_15_8_shift2": (
            2.0
            + np.where(
                rng.random((REPS, 40)) < 0.15,
                8.0 * rng.standard_normal((REPS, 40)),
                rng.standard_normal((REPS, 40)),
            ),
            2.0,
            "heavy",
        ),
        "t7_n40_shift0": (rng.standard_t(7, size=(REPS, 40)), 0.0, "heavy"),
        "logistic_n40_shift3": (3.0 + rng.logistic(size=(REPS, 40)), 3.0, "heavy"),
    }


def mse(pred, theta):
    pred = np.asarray(pred, dtype=float)
    return float(np.mean((pred - theta) ** 2))


def main() -> None:
    rng = np.random.default_rng(SEED)
    best = load_best()
    rows = []
    for name, (x, theta, kind) in make_cases(rng).items():
        estimators = {
            "mean": np.mean(x, axis=1),
            "median": sample_median(x),
            "HL": hodges_lehmann(x),
            "trimmed20": trimmed_mean(x, 0.2),
            "evolved": np.array([best(row) for row in x]),
        }
        scores = {key: mse(value, theta) for key, value in estimators.items()}
        base = scores["median"]
        for key, value in scores.items():
            rows.append(
                {
                    "case": name,
                    "kind": kind,
                    "estimator": key,
                    "mse": value,
                    "log_ratio_vs_median": float(np.log(base / value)),
                }
            )

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "heldout.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for estimator in ("mean", "median", "HL", "trimmed20", "evolved"):
        subset = [r for r in rows if r["estimator"] == estimator]
        summary[estimator] = {
            "mean_log_ratio_vs_median": float(
                np.mean([r["log_ratio_vs_median"] for r in subset])
            ),
            "mse": {r["case"]: r["mse"] for r in subset},
        }
    (RESULTS / "heldout.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Fixed evaluation suite for StatEvolve.

The suite is deliberately fixed and cached so that every candidate estimator
is scored on exactly the same samples.  Cases mix normal data, shifted data,
contaminated normal data and Student-t data; shifts prevent a constant
estimator from cheating on MSE.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from statevolve.estimators import hodges_lehmann, sample_median, trimmed_mean

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache.npz"
META = HERE / "cache_meta.json"
REPS = 300
SEED = 20261124


def _contaminated(rng, reps: int, n: int, eps: float, tau: float) -> np.ndarray:
    comp = rng.random((reps, n)) < eps
    z = rng.standard_normal((reps, n))
    return np.where(comp, tau * z, z)


def build() -> dict:
    rng = np.random.default_rng(SEED)
    cases = {
        "normal_n20": (rng.standard_normal((REPS, 20)), 0.0, "normal"),
        "normal_n50_shift3": (3.0 + rng.standard_normal((REPS, 50)), 3.0, "normal"),
        "cn_10_5_shift-2": (-2.0 + _contaminated(rng, REPS, 30, 0.10, 5.0), -2.0, "heavy"),
        "cn_20_10": (_contaminated(rng, REPS, 30, 0.20, 10.0), 0.0, "heavy"),
        "t5_n30_shift1": (1.0 + rng.standard_t(5, size=(REPS, 30)), 1.0, "heavy"),
    }
    arrays = {}
    meta = {"reps": REPS, "seed": SEED, "cases": {}}
    for name, (x, theta, kind) in cases.items():
        med = sample_median(x)
        hl = hodges_lehmann(x)
        trim = trimmed_mean(x, 0.2)
        arrays[f"{name}_x"] = x
        arrays[f"{name}_theta"] = np.array([theta])
        meta["cases"][name] = {
            "n": int(x.shape[1]),
            "theta": float(theta),
            "kind": kind,
            "median_mse": float(np.mean((med - theta) ** 2)),
            "hl_mse": float(np.mean((hl - theta) ** 2)),
            "trimmed_mse": float(np.mean((trim - theta) ** 2)),
        }
    np.savez_compressed(CACHE, **arrays)
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load() -> tuple[dict, dict]:
    if not CACHE.exists() or not META.exists():
        meta = build()
    else:
        meta = json.loads(META.read_text(encoding="utf-8"))
    return dict(np.load(CACHE)), meta


if __name__ == "__main__":
    info = build()
    print(json.dumps(info, indent=2))

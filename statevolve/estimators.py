"""Core estimators used by StatEvolve.

All functions accept a 2-D array of shape (replicates, n) and return a 1-D
array of length ``replicates``.  Keeping the vectorised contract explicit makes
it hard for the agent to accidentally mix up observations and replicates.
"""

from __future__ import annotations

import numpy as np


def sample_median(x: np.ndarray) -> np.ndarray:
    """Sample median along the observation axis."""
    return np.median(x, axis=1)


def trimmed_mean(x: np.ndarray, proportion: float = 0.2) -> np.ndarray:
    """Symmetric trimmed mean.

    ``proportion`` is the fraction removed from *each* tail, so 0.2 removes
    20% of the sample at the low end and 20% at the high end.
    """
    if not 0.0 <= proportion < 0.5:
        raise ValueError("proportion must be in [0, 0.5)")
    n = x.shape[1]
    k = int(np.floor(proportion * n))
    if k == 0:
        return x.mean(axis=1)
    xs = np.sort(x, axis=1)
    return xs[:, k : n - k].mean(axis=1)


def hodges_lehmann(x: np.ndarray) -> np.ndarray:
    """Hodges-Lehmann location estimator: median of all pairwise averages.

    For n observations there are n(n-1)/2 pairwise averages.  The estimator has
    a normal-efficiency of about 0.955 and a breakdown point of about 0.293.
    """
    n = x.shape[1]
    if n < 2:
        raise ValueError("Hodges-Lehmann requires at least two observations")
    iu = np.triu_indices(n, 1)
    pair_averages = (x[:, iu[0]] + x[:, iu[1]]) / 2.0
    return np.median(pair_averages, axis=1)


def estimate_all(x: np.ndarray, trim: float = 0.2) -> dict[str, np.ndarray]:
    """Compute all pilot estimators on the same replicate matrix."""
    return {
        "median": sample_median(x),
        "trimmed": trimmed_mean(x, trim),
        "hl": hodges_lehmann(x),
    }

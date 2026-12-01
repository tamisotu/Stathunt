"""Initial candidate for StatEvolve.

The function signature is fixed: ``robust_location(x) -> float``.
The agent may rewrite the body, but it must keep this signature and remain
location-equivariant.

This seed is a 20% symmetric trimmed mean.  It is deliberately simple: the
evolutionary agent is supposed to discover whether a data-dependent trimming
rule or another robust structure improves the Pareto trade-off.
"""

import numpy as np


def robust_location(x):
    x = np.asarray(x, dtype=float)
    n = x.size
    k = max(1, int(0.20 * n))
    xs = np.sort(x)
    if n - 2 * k <= 0:
        return float(np.median(x))
    return float(np.mean(xs[k : n - k]))

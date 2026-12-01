import numpy as np


def robust_location(x):
    x = np.asarray(x, dtype=float)
    n = x.size
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    if mad <= 0:
        return med
    scale = 1.4826 * mad
    z = np.abs(x - med) / scale
    keep = z <= 3.0
    if keep.sum() < max(5, n // 2):
        k = max(1, int(0.20 * n))
        xs = np.sort(x)
        if n - 2 * k <= 0:
            return med
        trimmed = float(np.mean(xs[k:n - k]))
    else:
        trimmed = float(np.mean(x[keep]))
    # Huber-type clipped location for stability under heavy tails
    c = 1.345 * scale
    clipped = med + np.clip(x - med, -c, c)
    huber = float(np.mean(clipped))
    return 0.5 * trimmed + 0.5 * huber
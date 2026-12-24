"""Metrics for real floating arrays and median wall times."""

from collections import defaultdict
from math import isfinite
from statistics import median
import numpy as np


def compare(reference, candidate, *, atol, rtol):
    """Compare finite real fields. The first argument sets the relative scale."""
    if any(not isfinite(t) or t < 0 for t in (atol, rtol)):
        raise ValueError("Tolerances must be finite and nonnegative")
    a, b = map(np.asarray, (reference, candidate))
    if a.shape != b.shape or not a.size:
        raise ValueError("Expected identical, nonempty shapes")
    if any(x.dtype.kind != "f" or x.itemsize > 8 for x in (a, b)):
        raise ValueError("Use float16, float32 or float64 fields")
    result = dict(
        shape=list(a.shape),
        reference_nonfinite=int((~np.isfinite(a)).sum()),
        candidate_nonfinite=int((~np.isfinite(b)).sum()),
    )
    if result["reference_nonfinite"] or result["candidate_nonfinite"]:
        return dict(result, ok=False)
    a, b = a.astype(float), b.astype(float)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        d = np.abs(a - b)
        bad = d > atol + rtol * np.abs(a)

        # Scale before squaring to avoid overflow for large finite fields.
        def rms(x):
            m = np.max(np.abs(x))
            return m * np.sqrt(np.mean((x / m) ** 2)) if m else 0.0

        error, base = rms(d), rms(a)
        return dict(
            result,
            ok=not bad.any(),
            mismatches=int(bad.sum()),
            max_abs=float(d.max()),
            worst_index=[int(i) for i in np.unravel_index(d.argmax(), d.shape)],
            rmse=float(error),
            relative_l2=float(error / base) if base else None,
            atol=atol,
            rtol=rtol,
        )


def scaling_table(rows, mode="strong"):
    """Group (worker count, seconds) by count. Use smallest group as baseline."""
    if mode not in ("strong", "weak"):
        raise ValueError("Expected strong or weak scaling")
    groups = defaultdict(list)
    for p, t in rows:
        if type(p) is not int or p < 1 or not isfinite(t) or t <= 0:
            raise ValueError(
                "Expected positive integer workers and finite positive seconds"
            )
        groups[p].append(t)
    if len(groups) < 2:
        raise ValueError("Need at least two worker counts")
    start = min(groups)
    base = median(groups[start])
    out = []
    for p in sorted(groups):
        t = median(groups[p])
        ratio = base / t
        item = dict(
            workers=p,
            repeats=len(groups[p]),
            seconds=t,
            baseline_workers=start,
            efficiency=ratio,
        )
        if mode == "strong":
            item.update(speedup=ratio, efficiency=ratio / (p / start))
        out.append(item)
    return out

"""Metrics for real floating arrays and median wall times."""

from collections import defaultdict
from math import isfinite
from numbers import Real
import numpy as np


def compare(reference, candidate, *, atol, rtol):
    """Compare finite real fields. The first argument sets the relative scale."""
    if any(
        isinstance(t, bool) or not isinstance(t, Real) or not isfinite(t) or t < 0
        for t in (atol, rtol)
    ):
        raise ValueError("Tolerances must be finite and nonnegative")
    atol, rtol = float(atol), float(rtol)
    a, b = map(np.asarray, (reference, candidate))
    if a.shape != b.shape or not a.size:
        raise ValueError("Expected identical, nonempty shapes")
    if any(x.dtype.kind != "f" or x.itemsize > 8 for x in (a, b)):
        raise ValueError("Use float16, float32 or float64 fields")
    result = dict(
        shape=list(a.shape),
        atol=atol,
        rtol=rtol,
        reference_dtype=str(a.dtype),
        candidate_dtype=str(b.dtype),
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
        if (base == 0 and a.any()) or (error == 0 and d.any()):
            raise FloatingPointError("RMS underflow. Rescale both arrays and atol.")
        first = None
        if bad.any():
            first = [int(i) for i in np.unravel_index(bad.argmax(), bad.shape)]
        return dict(
            result,
            ok=not bad.any(),
            mismatches=int(bad.sum()),
            max_abs=float(d.max()),
            worst_index=[int(i) for i in np.unravel_index(d.argmax(), d.shape)],
            rmse=float(error),
            relative_l2=float(error / base) if base else None,
            first_failed_index=first,
        )


def _median(times):
    """Avoid overflowing the sum of two large positive middle values."""
    middle = len(times) // 2
    if len(times) % 2:
        return times[middle]
    low, high = times[middle - 1 : middle + 1]
    return low + (high - low) / 2


def scaling_table(rows, mode="strong"):
    """Group (worker count, seconds) by count. Use smallest group as baseline."""
    if mode not in ("strong", "weak"):
        raise ValueError("Expected strong or weak scaling")
    groups = defaultdict(list)
    for p, t in rows:
        if (
            type(p) is not int
            or p < 1
            or isinstance(t, bool)
            or not isinstance(t, Real)
            or not isfinite(t)
            or t <= 0
        ):
            raise ValueError(
                "Expected positive integer workers and finite positive seconds"
            )
        groups[p].append(float(t))
    if len(groups) < 2:
        raise ValueError("Need at least two worker counts")
    start = min(groups)
    for times in groups.values():
        times.sort()
    base = _median(groups[start])
    out = []
    for p in sorted(groups):
        t = _median(groups[p])
        ratio = base / t
        item = dict(
            workers=p,
            repeats=len(groups[p]),
            seconds=t,
            min_seconds=groups[p][0],
            max_seconds=groups[p][-1],
            baseline_workers=start,
            efficiency=ratio,
        )
        if mode == "strong":
            item.update(speedup=ratio, efficiency=ratio / (p / start))
        if not isfinite(ratio) or item["efficiency"] <= 0:
            raise ValueError("Scaling ratio outside float64 range")
        out.append(item)
    return out

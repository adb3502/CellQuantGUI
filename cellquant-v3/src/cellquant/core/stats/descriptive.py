"""Descriptive statistics of one group of values."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as ss


def finite(values) -> np.ndarray:
    a = np.asarray(values, dtype=float).ravel()
    return a[np.isfinite(a)]


def num(x) -> float | None:
    """A float for JSON, or None when it is not a finite number."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def describe(values) -> dict:
    """n, mean, SD (n - 1), SEM, median, quartiles (linear interpolation), IQR, 95% CI of the
    mean (t distribution) and the coefficient of variation in percent (SD / |mean|)."""
    a = finite(values)
    n = int(a.size)
    out = {"n": n, "mean": None, "sd": None, "sem": None, "median": None, "q1": None, "q3": None,
           "iqr": None, "ci95_low": None, "ci95_high": None, "cv_percent": None}
    if n == 0:
        return out
    m = float(a.mean())
    q1, med, q3 = (float(v) for v in np.quantile(a, [0.25, 0.5, 0.75]))
    out.update(mean=m, median=med, q1=q1, q3=q3, iqr=q3 - q1)
    if n >= 2:
        sd = float(a.std(ddof=1))
        sem = sd / math.sqrt(n)
        half = float(ss.t.ppf(0.975, n - 1)) * sem
        out.update(sd=sd, sem=sem, ci95_low=m - half, ci95_high=m + half,
                   cv_percent=(100.0 * sd / abs(m)) if m != 0 else None)
    return {k: (num(v) if k != "n" else v) for k, v in out.items()}

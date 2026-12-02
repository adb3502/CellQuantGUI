"""Intensity statistics of one channel, from a bounded sample (setup helper).

The plane is read decimated (``imageread``), so at most ``max_pixels`` are
ever in memory, whatever the image size.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from cellquant.ai.tools.imageread import open_inside, read_decimated


def channel_intensity_stats(path: Path, root: Path, max_pixels: int = 1_000_000) -> dict:
    """``p1, p50, p99, max, saturated_fraction, dtype, sampled_shape`` of a strided sample.

    Saturated pixels are those at the dtype's maximum (integer images) or at
    the observed maximum (floating-point images).
    """
    edge = max(1, math.isqrt(max_pixels))
    with open_inside(path, root) as fh:
        sample, shape = read_decimated(fh, max_edge=edge)
    values = np.asarray(sample)
    dtype = values.dtype
    flat = values.ravel()
    if flat.size == 0:
        return {"dtype": str(dtype), "sampled_shape": list(values.shape), "source_shape": list(shape)}
    p1, p50, p99 = (float(v) for v in np.percentile(flat, [1, 50, 99]))
    vmax = float(flat.max())
    ceiling = float(np.iinfo(dtype).max) if np.issubdtype(dtype, np.integer) else vmax
    saturated = float(np.count_nonzero(flat >= ceiling)) / flat.size if ceiling > 0 else 0.0
    return {
        "p1": round(p1, 2), "p50": round(p50, 2), "p99": round(p99, 2), "max": round(vmax, 2),
        "saturated_fraction": round(saturated, 4), "dtype": str(dtype),
        "sampled_shape": list(values.shape), "source_shape": list(shape),
    }

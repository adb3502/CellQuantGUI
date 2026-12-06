"""Intensity statistics of one channel, from a bounded sample (setup helper).

The plane is the one the analysis measures (``load_image``'s choice: the
middle slice of a deep z-stack, the first channel of a multi-channel file),
read decimated (``imageread``), so at most ``max_pixels`` samples are kept and
the memory bound of ``imageread`` holds, whatever the image size.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from cellquant.ai.tools.imageread import open_inside, read_analysed_plane, step_for


def channel_intensity_stats(path: Path, root: Path, max_pixels: int = 1_000_000) -> dict:
    """Statistics of a strided sample of the analysed plane: ``p1, p50, p99,
    sample_max`` (the largest sampled value, not necessarily the image's),
    ``saturated_fraction``, ``dtype``, ``sample_step`` (every n-th pixel in each
    direction), ``sampled_shape``, ``source_shape`` and ``plane``.

    Saturated pixels are those at the integer type's maximum. A floating-point
    image has no fixed ceiling, so its ``saturated_fraction`` is ``None``.
    """
    edge = max(1, math.isqrt(max_pixels))
    with open_inside(path, root) as fh:
        sample, shape, plane = read_analysed_plane(fh, max_edge=edge)
    values = np.asarray(sample)
    dtype = values.dtype
    flat = values.ravel()
    out = {"dtype": str(dtype), "sample_step": step_for(*shape, max_edge=edge),
           "sampled_shape": list(values.shape), "source_shape": list(shape), "plane": plane}
    if flat.size == 0:
        return out
    p1, p50, p99 = (float(v) for v in np.percentile(flat, [1, 50, 99]))
    saturated = None
    if np.issubdtype(dtype, np.integer):
        saturated = round(float(np.count_nonzero(flat >= np.iinfo(dtype).max)) / flat.size, 4)
    out.update({"p1": round(p1, 2), "p50": round(p50, 2), "p99": round(p99, 2),
                "sample_max": round(float(flat.max()), 2), "saturated_fraction": saturated})
    return out

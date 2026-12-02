"""Turn ImageJ ROIs into a label mask.

Rasterisation follows ImageJ's rule: pixel ``(x, y)`` belongs to a polygon when
its centre ``(x + 0.5, y + 0.5)`` is inside by even-odd fill. Rectangles are
exact. Ovals use the centre-inside-ellipse rule, which is approximate against
ImageJ's own polygonised oval.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from cellquant.core.io.roi_export import RoiShape, load_roiset

_CELL_NAME = re.compile(r"Cell_(\d+)")
_ROW_CHUNK = 256


@dataclass
class ImportResult:
    labels: np.ndarray
    n_rois: int
    skipped: list[str]


def import_rois(path: Path, shape: tuple[int, int]) -> ImportResult:
    """Read a ``.roi`` or ``.zip`` and rasterise it onto ``shape`` (height, width).

    ``skipped`` lists ROIs left out: unsupported types and ROIs with no pixel
    inside the image. ``n_rois`` counts the ROIs that were drawn. Raises
    ``ValueError`` (not an ROI file) or ``OSError`` (unreadable).
    """
    skipped: list[str] = []
    named = load_roiset(path, skipped)
    labels, empty = rasterize_rois(named, shape)
    skipped.extend(empty)
    return ImportResult(labels, len(named) - len(empty), skipped)


def rasterize_rois(
    named_shapes: Sequence[tuple[str, RoiShape]], shape: tuple[int, int]
) -> tuple[np.ndarray, list[str]]:
    """``(labels, empty)``: an int32 label image of ``shape`` and the names of
    the ROIs that cover no pixel of it.

    Ids: when every name is ``Cell_<n>`` with ``n >= 1`` and the numbers are
    unique, they are the ids (so an export keeps its ``CellID``s on re-import);
    otherwise ROIs are numbered 1..n in order. A later ROI wins an overlap.
    """
    ids = _ids_from_names([name for name, _ in named_shapes])
    labels = np.zeros(shape, dtype=np.int32)
    empty: list[str] = []
    for (name, roi), rid in zip(named_shapes, ids):
        inside = _rasterize(roi, shape)
        if not inside.any():
            empty.append(name)
            continue
        labels[inside] = rid
    return labels, empty


def _ids_from_names(names: list[str]) -> list[int]:
    found = [_CELL_NAME.fullmatch(n) for n in names]
    if names and all(found):
        ids = [int(m.group(1)) for m in found]
        if min(ids) >= 1 and len(set(ids)) == len(ids):
            return ids
    return list(range(1, len(names) + 1))


def _rasterize(roi: RoiShape, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    out = np.zeros(shape, dtype=bool)
    if roi.kind == "rect":
        x, y, rw, rh = roi.rect
        xs, ys = _centre_span(x, x + rw, w), _centre_span(y, y + rh, h)
        out[ys[0]:ys[1], xs[0]:xs[1]] = True
    elif roi.kind == "oval":
        x, y, rw, rh = roi.oval
        if rw > 0 and rh > 0:
            ys = np.arange(h)[:, None] + 0.5
            xs = np.arange(w)[None, :] + 0.5
            out = (((xs - (x + rw / 2)) / (rw / 2)) ** 2 + ((ys - (y + rh / 2)) / (rh / 2)) ** 2) < 1
    else:
        _fill_even_odd(roi.polygons, out)
    return out


def _centre_span(lo: float, hi: float, limit: int) -> tuple[int, int]:
    """Pixels ``p`` in ``[0, limit)`` whose centre ``p + 0.5`` lies in ``[lo, hi)``."""
    a = max(0, int(np.ceil(lo - 0.5)))
    b = min(limit, int(np.ceil(hi - 0.5)))
    return a, max(a, b)


def _fill_even_odd(polygons: list[np.ndarray], out: np.ndarray) -> None:
    """Even-odd fill of every polygon together into ``out`` (boolean, modified)."""
    h, w = out.shape
    polys = [np.asarray(p, dtype=float) for p in polygons if len(p) >= 3]
    if not polys:
        return
    x1 = np.concatenate([p[:, 0] for p in polys])
    y1 = np.concatenate([p[:, 1] for p in polys])
    x2 = np.concatenate([np.roll(p[:, 0], -1) for p in polys])
    y2 = np.concatenate([np.roll(p[:, 1], -1) for p in polys])
    straddles = y1 != y2                       # horizontal edges never cross a pixel-centre row
    x1, y1, x2, y2 = x1[straddles], y1[straddles], x2[straddles], y2[straddles]
    if len(x1) == 0:
        return
    row_lo = max(0, int(np.ceil(min(y1.min(), y2.min()) - 0.5)))
    row_hi = min(h, int(np.ceil(max(y1.max(), y2.max()) - 0.5)) + 1)
    slope = (x2 - x1) / (y2 - y1)
    for start in range(row_lo, row_hi, _ROW_CHUNK):
        rows = np.arange(start, min(start + _ROW_CHUNK, row_hi))
        yc = rows[:, None] + 0.5
        crosses = ((y1 <= yc) & (yc < y2)) | ((y2 <= yc) & (yc < y1))
        xi = np.where(crosses, x1 + (yc - y1) * slope, np.inf)
        xi.sort(axis=1)
        n_pairs = xi.shape[1] // 2
        if n_pairs == 0:
            continue
        a = np.ceil(xi[:, 0:2 * n_pairs:2] - 0.5)
        b = np.ceil(xi[:, 1:2 * n_pairs:2] - 0.5)
        valid = np.isfinite(a) & np.isfinite(b)
        a = np.clip(np.where(valid, a, 0), 0, w).astype(np.int64)
        b = np.clip(np.where(valid, b, 0), 0, w).astype(np.int64)
        diff = np.zeros((len(rows), w + 1), dtype=np.int32)
        r_idx = np.repeat(np.arange(len(rows)), n_pairs).reshape(len(rows), n_pairs)
        keep = valid & (a < b)
        np.add.at(diff, (r_idx[keep], a[keep]), 1)
        np.add.at(diff, (r_idx[keep], b[keep]), -1)
        out[rows] |= np.cumsum(diff, axis=1)[:, :w] > 0

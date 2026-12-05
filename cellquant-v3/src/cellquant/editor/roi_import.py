"""Turn ImageJ ROIs into a label mask.

Rasterisation follows ImageJ's rule: pixel ``(x, y)`` belongs to a polygon when
its centre ``(x + 0.5, y + 0.5)`` is inside by even-odd fill, a centre exactly on
an edge counting on the right and bottom edges only, and every edge crossing
moved right by ImageJ's 1e-8 (ImageJ 1.54p's ``PolygonFiller``). Rectangles are
filled in ImageJ's integer box (see ``_pixel_box``); ovals use the
centre-inside-ellipse rule in that box, which gives ImageJ's own oval masks on
every case checked, but is not ImageJ's code. Checked with ImageJ itself in
``tests/editor/imagej_oracle``: 18 000 seeded random ROIs of every area kind
(integer, quarter-pixel and float vertices, composites) give ImageJ's mask exactly.

Everything here is bounded by the image and the bytes of the file, never by a
value the file declares: each ROI is drawn only over its bounding box clipped
to the image, the work of one ROI (its crossings with pixel rows) is counted
from its edges before anything is allocated, and the work of all ROIs
together is capped (:data:`RASTER_BUDGET_FACTOR` times the image).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from cellquant.core.io.roi_export import RoiShape, geometry_digest, iter_roiset, load_roiset

_CELL_NAME = re.compile(r"Cell_(\d+)")
# Largest label the editor accepts (its journal's limit, i32::MAX).
MAX_LABEL = 2**31 - 1
# All ROIs together may cover at most this many times the image's pixels
# (their clipped bounding boxes); honest cell sets cover about 1-2 times.
RASTER_BUDGET_FACTOR = 16
# Crossings of one ROI's edges with pixel rows, at most; and of all ROIs
# together, at most this many per image pixel (or one ROI's worth).
# (Each crossing costs about 40 bytes while one ROI is drawn: 4 M is ~160 MB.)
MAX_CROSSINGS_PER_ROI = 4_000_000
CROSSINGS_PER_PIXEL = 8

OUTSIDE = "outside the image"
# What ImageJ's PolygonFiller adds to each edge crossing (see _fill_even_odd).
_IJ_EPSILON = 1e-8


@dataclass
class ImportResult:
    labels: np.ndarray
    n_rois: int
    skipped: list[str]
    clipped: list[str] = field(default_factory=list)


@dataclass
class RasterResult:
    labels: np.ndarray
    # "<name>: <reason>" for every ROI that drew nothing.
    skipped: list[str]
    # ROIs that reach past the image's edge (drawn, cut at the edge).
    clipped: list[str]
    n_drawn: int


def import_rois(path: Path, shape: tuple[int, int]) -> ImportResult:
    """Read a ``.roi`` or ``.zip`` and rasterise it onto ``shape`` (height, width).

    ``skipped`` lists ROIs left out, as ``"<name>: <reason>"``: unsupported
    types, damaged entries, ROIs outside the image and ROIs entirely covered
    by later ones. ``n_rois`` counts the ROIs that are in the result. Raises
    ``ValueError`` (not an ROI file) or ``OSError`` (unreadable).
    """
    skipped: list[str] = []
    named = load_roiset(path, skipped)
    r = rasterize(named, shape)
    return ImportResult(r.labels, r.n_drawn, skipped + r.skipped, r.clipped)


def rasterize_rois(
    named_shapes: Sequence[tuple[str, RoiShape]], shape: tuple[int, int]
) -> tuple[np.ndarray, list[str]]:
    """``(labels, empty)``: an int32 label image of ``shape`` and the names of
    the ROIs that are not in it (no pixel inside the image, too large to
    draw, or covered by later ROIs).

    Ids: when every name is ``Cell_<n>`` with ``1 <= n <= 2**31 - 1`` and the
    numbers are unique, they are the ids (so a RoiSet written by this app
    keeps its ``CellID``s on re-import); otherwise ROIs are numbered 1..n in
    order. A later ROI wins an overlap.
    """
    r = rasterize(named_shapes, shape)
    return r.labels, [s.split(": ", 1)[0] for s in r.skipped]


def rasterize(named_shapes: Sequence[tuple[str, RoiShape]], shape: tuple[int, int]) -> RasterResult:
    h, w = int(shape[0]), int(shape[1])
    ids = _ids_from_names([name for name, _ in named_shapes])
    labels = np.zeros((h, w), dtype=np.int32)
    skipped: list[str] = []
    clipped: list[str] = []
    drawn: list[tuple[str, int]] = []
    budget = RASTER_BUDGET_FACTOR * max(1, h * w)
    crossings = [max(MAX_CROSSINGS_PER_ROI, CROSSINGS_PER_PIXEL * h * w)]
    work = _Work(budget, crossings)
    for (name, roi), rid in zip(named_shapes, ids):
        if _draw_one(labels, name, roi, rid, work, skipped, clipped):
            drawn.append((name, rid))
    present = _present_ids(labels, [rid for _n, rid in drawn])
    n_drawn = 0
    for name, rid in drawn:
        if rid in present:
            n_drawn += 1
        else:
            skipped.append(f"{name}: covered entirely by later ROIs")
    return RasterResult(labels, skipped, clipped, n_drawn)


@dataclass
class _Work:
    # Pixels (clipped bounding boxes) still allowed, and edge crossings ([0]).
    area: int
    crossings: list[int]


def _draw_one(labels: np.ndarray, name: str, roi: RoiShape, value: int, work: _Work,
              skipped: list[str], clipped: list[str]) -> bool:
    """Draw one ROI into ``labels`` as ``value`` (over what is there); False,
    with the reason in ``skipped``, when it draws nothing."""
    h, w = labels.shape
    box = _bounds(roi)
    if box is None:
        skipped.append(f"{name}: it has no area")
        return False
    x0, y0, x1, y1 = box
    # The pixels whose centre can be inside. Polygons follow ImageJ's PolygonFiller,
    # where a centre exactly on an edge counts on the right and bottom edges only:
    # lo < centre <= hi, i.e. [floor(lo + 0.5), floor(hi + 0.5)). Rectangles and ovals
    # follow ImageJ's own masks for them, which match [ceil(lo - 0.5), ceil(hi - 0.5)).
    edge = _ceil_half if roi.kind in ("rect", "oval") else _round_half
    c0, r0 = max(0, edge(x0)), max(0, edge(y0))
    c1, r1 = min(w, edge(x1)), min(h, edge(y1))
    if c0 >= c1 or r0 >= r1:
        skipped.append(f"{name}: {OUTSIDE}")
        return False
    area = (c1 - c0) * (r1 - r0)
    if area > work.area:
        skipped.append(f"{name}: not drawn, the ROIs together cover too much of the image")
        return False
    try:
        inside = _rasterize(roi, r0, r1, c0, c1, work.crossings)
    except ValueError as exc:
        skipped.append(f"{name}: {exc}")
        return False
    work.area -= area
    if not inside.any():
        skipped.append(f"{name}: {OUTSIDE}" if _partly_outside(box, w, h) else f"{name}: it covers no pixel centre")
        return False
    if _partly_outside(box, w, h):
        clipped.append(name)
    labels[r0:r1, c0:c1][inside] = value
    return True


def _present_ids(labels: np.ndarray, ids: list[int]) -> set[int]:
    if not ids:
        return set()
    found = np.unique(labels)
    return set(int(v) for v in found[found > 0])


def _ceil_half(v: float) -> int:
    return int(np.ceil(v - 0.5))


def _round_half(v: float) -> int:
    return int(np.floor(v + 0.5))


def _partly_outside(box, w, h) -> bool:
    x0, y0, x1, y1 = box
    return x0 < 0 or y0 < 0 or x1 > w or y1 > h


def _bounds(roi: RoiShape):
    """``(x0, y0, x1, y1)`` of the ROI in image coordinates, or ``None``."""
    if roi.kind in ("rect", "oval"):
        box = _pixel_box(roi)
        if box is None:
            return None
        x, y, rw, rh = box
        return x, y, x + rw, y + rh
    pts = [p for p in roi.polygons if len(p) >= 3]
    if not pts:
        return None
    lo = np.min([p.min(axis=0) for p in pts], axis=0)
    hi = np.max([p.max(axis=0) for p in pts], axis=0)
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def _pixel_box(roi: RoiShape):
    """The integer box ImageJ fills for a rectangle or oval: ``((int)x, (int)y,
    ceil(w), ceil(h))``, as ImageJ's ``Roi(double, ...)`` constructor makes it, so
    a sub-pixel rectangle or oval covers what ImageJ's own mask covers (checked
    with ImageJ 1.54p). ``None`` without area."""
    x, y, rw, rh = roi.rect if roi.kind == "rect" else roi.oval
    if not (rw > 0 and rh > 0):
        return None
    return float(int(x)), float(int(y)), float(math.ceil(rw)), float(math.ceil(rh))


def _ids_from_names(names: list[str]) -> list[int]:
    found = [_CELL_NAME.fullmatch(n) for n in names]
    if names and all(found):
        ids = [int(m.group(1)) for m in found]
        if min(ids) >= 1 and max(ids) <= MAX_LABEL and len(set(ids)) == len(ids):
            return ids
    return list(range(1, len(names) + 1))


def _rasterize(roi: RoiShape, r0: int, r1: int, c0: int, c1: int, crossings: list[int]) -> np.ndarray:
    """The ROI's pixels in rows ``r0..r1`` and columns ``c0..c1`` (a boolean crop).
    ``crossings[0]`` is what is left of the shared polygon budget."""
    if roi.kind == "rect":
        # Pixels whose centre lies in [x, x + w) x [y, y + h): the whole crop by construction.
        return np.ones((r1 - r0, c1 - c0), dtype=bool)
    if roi.kind == "oval":
        x, y, rw, rh = _pixel_box(roi)
        ys = np.arange(r0, r1, dtype=float)[:, None] + 0.5
        xs = np.arange(c0, c1, dtype=float)[None, :] + 0.5
        return (((xs - (x + rw / 2)) / (rw / 2)) ** 2 + ((ys - (y + rh / 2)) / (rh / 2)) ** 2) < 1
    return _fill_even_odd(roi.polygons, r0, r1, c0, c1, crossings)


def _fill_even_odd(polygons: list[np.ndarray], r0: int, r1: int, c0: int, c1: int,
                   crossings: list[int]) -> np.ndarray:
    """Even-odd fill of every polygon together, by pixel centres, in a crop.

    Every edge's crossings with pixel-centre rows are listed (their number is
    counted from the edges first and bounded), sorted per row, and paired.
    """
    hh, ww = r1 - r0, c1 - c0
    polys = [np.asarray(p, dtype=float) for p in polygons if len(p) >= 3]
    x1 = np.concatenate([p[:, 0] for p in polys])
    y1 = np.concatenate([p[:, 1] for p in polys])
    x2 = np.concatenate([np.roll(p[:, 0], -1) for p in polys])
    y2 = np.concatenate([np.roll(p[:, 1], -1) for p in polys])
    keep = y1 != y2                       # horizontal edges never cross a pixel-centre row
    x1, y1, x2, y2 = x1[keep], y1[keep], x2[keep], y2[keep]
    out = np.zeros((hh, ww), dtype=bool)
    if len(x1) == 0:
        return out
    ylo, yhi = np.minimum(y1, y2), np.maximum(y1, y2)
    # Rows whose centre y + 0.5 is in (ylo, yhi] (ImageJ's PolygonFiller; checked
    # against ImageJ 1.54p in tests/editor/imagej_oracle): half-open, so a vertex on a
    # centre row counts once for the edge above and once for the one below.
    first = np.maximum(np.floor(ylo + 0.5), r0).astype(np.int64)
    last = np.minimum(np.floor(yhi + 0.5), r1).astype(np.int64)
    counts = np.maximum(last - first, 0)
    total = int(counts.sum())
    if total > MAX_CROSSINGS_PER_ROI or total > crossings[0]:
        raise ValueError("too complex to draw")
    crossings[0] -= total
    if total == 0:
        return out
    edge = np.repeat(np.arange(len(x1)), counts)
    starts = np.cumsum(counts) - counts
    rows = first[edge] + (np.arange(total) - starts[edge])
    yc = rows + 0.5
    # ImageJ 1.54p's PolygonFiller adds 1e-8 to every crossing (buildEdgeTable), which
    # decides centres within 1e-8 px of an edge: the same here, so such ties agree.
    xs = x1[edge] + (yc - y1[edge]) * (x2[edge] - x1[edge]) / (y2[edge] - y1[edge]) + _IJ_EPSILON
    order = np.lexsort((xs, rows))
    rows, xs = rows[order], xs[order]
    # Pair crossings within a row: consecutive (even, odd) of the sorted list.
    # Every row has an even number of crossings (closed polygons).
    a_rows, a = rows[0::2], xs[0::2]
    b = xs[1::2]
    # Pixels whose centre x + 0.5 is in (a, b] (as ImageJ: round half up).
    ca = np.clip(np.floor(a + 0.5).astype(np.int64) - c0, 0, ww)
    cb = np.clip(np.floor(b + 0.5).astype(np.int64) - c0, 0, ww)
    ok = ca < cb
    r = a_rows[ok] - r0
    n = hh * (ww + 1)
    # Spans in a row never overlap (sorted pairs), so +1 at each start and -1
    # at each end, summed along the row, is 1 exactly inside.
    diff = (np.bincount(r * (ww + 1) + ca[ok], minlength=n)
            - np.bincount(r * (ww + 1) + cb[ok], minlength=n))
    return (np.cumsum(diff).reshape(hh, ww + 1) > 0)[:, :ww]


# ── the engine's import endpoint ──────────────────────────────────────────

IMPORT_SUFFIXES = (".roi", ".zip")


PLANE_NOTE = "only ROIs on the first plane, or on every plane, are imported"


def plane_reason(roi: RoiShape) -> str | None:
    """Why an ROI tied to another plane of a stack is not imported (the
    editor edits one plane), or ``None``. ImageJ: ``position`` is the slice of
    a plain stack, ``c``/``z``/``t`` the channel, slice and frame of a
    hyperstack; 0 means "every plane", 1 the first."""
    where = []
    if roi.position > 1:
        where.append(f"slice {roi.position}")
    if roi.c > 1:
        where.append(f"channel {roi.c}")
    if roi.z > 1:
        where.append(f"slice {roi.z}")
    if roi.t > 1:
        where.append(f"frame {roi.t}")
    if not where:
        return None
    return f"drawn on {', '.join(dict.fromkeys(where))} of a stack, not on this image ({PLANE_NOTE})"


@dataclass
class ImportPlan:
    """What an import does to the mask, before anything is applied.

    ROIs fall in one of: ``unchanged`` (``Cell_<id>`` whose geometry is
    exactly what CellQuant last wrote for that cell, which is in the mask: the
    cell is left exactly as it is), ``changed`` (``Cell_<id>`` of a cell in the
    mask, drawn differently: the cell is redrawn from the ROI under its id),
    ``new`` (anything else: a cell from the ROI, under its ``Cell_<id>`` when
    that id is free, else a new id above the mask's largest) and ``skipped``
    (``"<name>: <reason>"``). ``removed``: cells of the mask with no ROI in
    the file (``replace`` only). ``losing``: cells of the mask that end with
    fewer pixels (removed ones included).
    """
    labels: np.ndarray
    unchanged: list[str]
    changed: list[str]
    new: list[str]
    skipped: list[str]
    clipped: list[str]
    removed: list[int]
    losing: list[int]
    # New ROIs that cover pixels of existing cells.
    overlapped: int
    off_plane: int
    # Of the ``changed`` cells, how many end up different from the current mask (a
    # ``Cell_<id>`` ROI drawn exactly like the cell is redrawn but changes nothing).
    changed_differ: int = 0
    # What is known about where the ROI file came from (:func:`roiset.sidecar_state`):
    # "current", "earlier" or "unknown". Set by :func:`stage_import`.
    sidecar: str = "unknown"

    @property
    def n_rois(self) -> int:
        return len(self.unchanged) + len(self.changed) + len(self.new)


def plan_import(path: Path, current: np.ndarray, mode: str,
                known: dict[int, str] | None = None) -> ImportPlan:
    """Read the ROI file at ``path`` one ROI at a time and work out the mask
    after importing it into ``current`` (``replace`` or ``add``).

    ``known``: ``{cell id: geometry digest}`` of what CellQuant last wrote
    into this image's RoiSet (:func:`cellquant.editor.roiset.cell_geometries`).
    ``replace``: the mask becomes the unchanged cells as they are plus every
    drawn ROI; ``add``: the mask keeps its cells, changed cells are redrawn
    from their ROIs and new ROIs are added (a ROI wins the pixels it covers).
    Raises ``ValueError`` (not an ROI file; no free ids) or ``OSError``.
    """
    if mode not in ("replace", "add"):
        raise ValueError(f"unknown import mode {mode!r}")
    known = known or {}
    h, w = current.shape
    ids = np.unique(current[current > 0])
    present = set(int(v) for v in ids)
    skipped: list[str] = []
    clipped: list[str] = []
    unchanged: list[tuple[str, int]] = []
    drawn: list[tuple[str, int | None]] = []      # (name, Cell_<id> it names) per index 1..k
    claimed: set[int] = set()
    # Drawn ROIs by their index (1..k) in the order read; ids are given once all are read.
    index = np.zeros((h, w), dtype=np.int32)
    work = _Work(RASTER_BUDGET_FACTOR * max(1, h * w), [max(MAX_CROSSINGS_PER_ROI, CROSSINGS_PER_PIXEL * h * w)])
    off_plane = 0
    for name, roi in iter_roiset(path, skipped):
        why = plane_reason(roi)
        if why is not None:
            skipped.append(f"{name}: {why}")
            off_plane += 1
            continue
        m = _CELL_NAME.fullmatch(name)
        cid = int(m.group(1)) if m else None
        if cid is not None and not (1 <= cid <= MAX_LABEL):
            cid = None
        if cid is not None and cid in claimed:
            cid = None                             # a second ROI of one name is a new cell
        if cid is not None and cid in present and known.get(cid) == geometry_digest(roi):
            unchanged.append((name, cid))
            claimed.add(cid)
            continue
        if len(drawn) >= MAX_LABEL:
            skipped.append(f"{name}: too many ROIs")
            continue
        if _draw_one(index, name, roi, len(drawn) + 1, work, skipped, clipped):
            drawn.append((name, cid))
            if cid is not None:
                claimed.add(cid)
        del roi

    # Ids: a Cell_<id> keeps its id; every other ROI gets the next id above the
    # mask's largest and every id the file names.
    top = max([int(ids[-1]) if len(ids) else 0] + [c for _n, c in drawn if c is not None]
              + [c for _n, c in unchanged])
    lut = np.zeros(len(drawn) + 1, dtype=np.int64)
    nxt = top
    for k, (_name, cid) in enumerate(drawn, start=1):
        if cid is None:
            nxt += 1
            lut[k] = nxt
        else:
            lut[k] = cid
    if nxt > MAX_LABEL:
        raise ValueError("The mask has no free cell ids left for these ROIs")

    on = index > 0
    shown = set(int(v) for v in np.unique(index[on]))
    changed, new = [], []
    changed_ids: list[int] = []
    for k, (name, cid) in enumerate(drawn, start=1):
        if k not in shown:
            skipped.append(f"{name}: covered entirely by later ROIs")
        elif cid is not None and cid in present:
            changed.append(name)
            changed_ids.append(cid)
        else:
            new.append(name)
    keep_ids = np.array(sorted(c for _n, c in unchanged), dtype=np.int64)
    redrawn = np.array(sorted(int(lut[k]) for k, (_n, c) in enumerate(drawn, start=1)
                              if c is not None and c in present), dtype=np.int64)
    width_needed = max(nxt, int(ids[-1]) if len(ids) else 0)
    fits = current.dtype.kind in "iu" and np.iinfo(current.dtype).max >= width_needed
    out_dtype = current.dtype if fits else np.int32
    if mode == "replace":
        out = np.zeros((h, w), dtype=out_dtype)
        if len(keep_ids):
            keep = np.isin(current, keep_ids)
            out[keep] = current[keep]
            del keep
    else:
        out = current.astype(out_dtype, copy=True)
        if len(redrawn):
            out[np.isin(current, redrawn)] = 0
    # New ROIs drawn over pixels of another existing cell.
    both = on & (current > 0)
    k_both = index[both]
    over_k = set(np.unique(k_both[current[both] != lut[k_both]]).tolist())
    del both, k_both
    overlapped = sum(1 for k, (_n, c) in enumerate(drawn, start=1) if k in over_k and (c is None or c not in present))
    out[on] = lut[index[on]].astype(out_dtype)
    del index, on

    # Cells of the mask that give up any of their pixels (moved, shrunk, covered or removed).
    lost = current != out
    # A redrawn cell differs from the current mask when any pixel it had or has changed.
    touched = set(np.unique(current[lost]).tolist()) | set(np.unique(out[lost]).tolist())
    changed_differ = sum(1 for c in changed_ids if c in touched)
    del touched
    lost &= current > 0
    losing = [int(i) for i in np.unique(current[lost])]
    del lost
    after = set(int(v) for v in np.unique(out[out > 0]))
    removed = [int(i) for i in ids.tolist() if int(i) not in after] if mode == "replace" else []
    return ImportPlan(out, [n for n, _c in unchanged], changed, new, skipped, clipped,
                      removed, losing, overlapped, off_plane, changed_differ=changed_differ)


@dataclass
class StagedImport:
    # None for a preview (nothing staged).
    staged_path: Path | None
    plan: ImportPlan
    # sha256 of the ROI file the plan was made from: an apply names it, so it
    # applies exactly the file the person saw the summary of.
    source_sha256: str


# Largest mask an import may start from when the image has none yet (pixels).
MAX_NEW_MASK_PIXELS = 1 << 31


def _sha256_of(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stage_import(session, condition: str, base_name: str, kind: str, path: str, mode: str,
                 fingerprint, shape: tuple[int, int] | None = None, *, dry_run: bool = False,
                 expect_sha256: str | None = None) -> StagedImport:
    """Read the ROI file ``path``, plan the import into the committed mask
    (:func:`plan_import`, using what CellQuant last wrote into this image's
    RoiSet to recognise unchanged cells) and, unless ``dry_run``, stage the
    whole result for the editor exactly as a Mask-menu operation is staged.

    400: the file is missing, unreadable or not ROIs, or nothing in it can be
    imported, or (``expect_sha256``) it is not the file the preview was made
    from; tracked masks are refused like every edit. 409 (``Conflict``) when
    the mask is not the file ``fingerprint`` names. ``fingerprint`` None means
    the image has no mask file yet: the import starts from an empty mask of
    ``shape`` (and a mask file that appeared meanwhile is a conflict).
    Nothing is written to the project.
    """
    from fastapi import HTTPException

    from cellquant.editor import commit, ops, roiset

    src = Path(path)
    if not src.is_absolute() or src.suffix.lower() not in IMPORT_SUFFIXES:
        raise HTTPException(400, "Choose an ImageJ .roi file or a RoiSet .zip")
    if not src.is_file():
        raise HTTPException(400, f"{src.name} was not found")
    if kind == "tracked":
        raise HTTPException(400, commit.TRACKED_VIEW_ONLY)
    target = commit.target_path(session, condition, base_name, kind)
    if fingerprint is None:
        current = commit.fingerprint(target)
        if current is not None:
            raise commit.Conflict(current)
        if shape is None or shape[0] < 1 or shape[1] < 1 or shape[0] * shape[1] > MAX_NEW_MASK_PIXELS:
            raise HTTPException(400, "The image's size is needed to import ROIs into an image without a mask")
        masks = np.zeros(shape, np.int32)
    else:
        masks, read_fp = ops.read_committed(session, condition, base_name, kind, fingerprint)
    try:
        digest = _sha256_of(src)
        if expect_sha256 is not None and digest != expect_sha256:
            raise HTTPException(400, f"{src.name} changed since its summary was shown: import it again")
        # Only a RoiSet written from this very mask says which ROIs are unchanged.
        known = ({} if fingerprint is None else
                 roiset.cell_geometries(roiset.roiset_path_for(target), read_fp.model_dump()))
        plan = plan_import(src, masks, mode, known)
        plan.sidecar = ("unknown" if fingerprint is None else
                        roiset.sidecar_state(roiset.roiset_path_for(target), read_fp.model_dump(), digest))
    except OSError as exc:
        raise HTTPException(400, f"{src.name} cannot be read: {exc.strerror or exc}")
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if plan.n_rois == 0:
        why = "; ".join(plan.skipped[:5]) or "the file holds no ROIs"
        raise HTTPException(400, f"No ROI in {src.name} could be imported ({why})")
    if dry_run:
        plan.labels = np.zeros((0, 0), np.int32)          # the preview needs only the summary
        return StagedImport(None, plan, digest)
    out = ops._editor_dtype(np.ascontiguousarray(plan.labels), masks.dtype)
    del masks
    plan.labels = np.zeros((0, 0), np.int32)
    staged = ops.write_staged(out)
    return StagedImport(staged, plan, digest)

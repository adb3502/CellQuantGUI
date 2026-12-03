"""``get_segmentation_overview``: how the saved masks of each image set compare
with the rest of their condition (segmentation QC review, spec G6).

For every image set (at most ``MAX_IMAGE_SETS``) it reports the number of
cells and the 10th, 50th and 90th percentiles of cell area, from the saved
mask. An image set is flagged when its cell count is below half or above
twice its condition's median (``few_cells`` / ``many_cells``), or its median
cell area is below half or above twice the condition's median
(``small_cells`` / ``large_cells``): the usual marks of over-segmentation
(cells split into pieces: many small cells) and under-segmentation (cells
merged: few large cells). Flagged image sets come first, each with the
names the editor needs; the person looks and decides.

Masks are read only, through a handle checked to lie inside the project's
output folder, memory-mapped and counted in row chunks of at most
``CHUNK_BYTES``, so a huge mask never sits in memory. Nothing is written and
no mask is ever changed: there is no tool that edits masks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from cellquant.ai.tools import ToolContext, ToolError, ToolOutput, register
from cellquant.ai.tools.context import conditions_of

MAX_IMAGE_SETS = 100
CHUNK_BYTES = 8 * 1024 * 1024
MAX_LABEL = 5_000_000
MAX_PAYLOAD_CHARS = 20_000


class PayloadTooLarge(RuntimeError):
    """The overview could not be brought under ``MAX_PAYLOAD_CHARS``: never sent."""


def mask_areas(fh) -> np.ndarray | None:
    """Pixel count per label (index = label, 0 = background) of a saved ``.npy``
    label mask, counted chunk by chunk; ``None`` if it is not a 2-D integer mask."""
    fmt = np.lib.format
    try:
        version = fmt.read_magic(fh)
        reader = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, fortran, dtype = reader(fh)
    except Exception:
        return None
    if len(shape) != 2 or fortran or not np.issubdtype(dtype, np.integer):
        return None
    full = np.memmap(fh, dtype=dtype, mode="r", offset=fh.tell(), shape=tuple(shape))
    rows = max(1, CHUNK_BYTES // max(1, shape[1] * dtype.itemsize))
    areas = np.zeros(1, np.int64)
    try:
        for y in range(0, shape[0], rows):
            chunk = np.asarray(full[y:y + rows]).ravel()
            if chunk.size and (chunk.min() < 0 or chunk.max() > MAX_LABEL):
                return None  # not a label mask CellQuant writes (and bincount would be huge)
            counts = np.bincount(chunk)
            if len(counts) > len(areas):
                counts[:len(areas)] += areas
                areas = counts
            else:
                areas[:len(counts)] += counts
            del chunk, counts
    finally:
        del full
    return areas


def _image_row(session, condition: str, base: str) -> dict:
    from cellquant.ai.tools.imageread import OutsideDataset, open_inside

    row: dict = {"condition": condition, "base_name": base, "has_masks": False}
    path = Path(session.directory) / "masks" / condition / f"{base}_masks.npy"
    if not path.is_file():
        return row
    try:
        with open_inside(path, Path(session.directory)) as fh:
            areas = mask_areas(fh)
    except (OSError, OutsideDataset):
        return row
    if areas is None:
        return row
    cells = areas[1:][areas[1:] > 0]
    row.update(has_masks=True, n_cells=int(len(cells)))
    if len(cells):
        p10, p50, p90 = (float(v) for v in np.percentile(cells, [10, 50, 90]))
        row.update(area_p10=round(p10, 1), area_p50=round(p50, 1), area_p90=round(p90, 1))
    return row


def overview(session, condition: str | None = None) -> dict:
    sets = [(c, b) for c, cond in sorted(conditions_of(session).items())
            if condition is None or c == condition for b in sorted(cond.get("image_sets") or {})]
    rows = [_image_row(session, c, b) for c, b in sets[:MAX_IMAGE_SETS]]
    per_condition: dict[str, dict] = {}
    for c in sorted({r["condition"] for r in rows}):
        measured = [r for r in rows if r["condition"] == c and r["has_masks"]]
        sizes = [r["area_p50"] for r in measured if "area_p50" in r]
        per_condition[c] = {
            "image_sets_with_masks": len(measured),
            "median_cells": float(np.median([r["n_cells"] for r in measured])) if measured else None,
            "median_area": float(np.median(sizes)) if sizes else None,
        }
    for r in rows:
        r["flags"] = []
        ref = per_condition[r["condition"]]
        if not r["has_masks"] or ref["image_sets_with_masks"] < 2:
            continue
        if ref["median_cells"]:
            if r["n_cells"] < 0.5 * ref["median_cells"]:
                r["flags"].append("few_cells")
            elif r["n_cells"] > 2 * ref["median_cells"]:
                r["flags"].append("many_cells")
        if ref["median_area"] and "area_p50" in r:
            if r["area_p50"] < 0.5 * ref["median_area"]:
                r["flags"].append("small_cells")
            elif r["area_p50"] > 2 * ref["median_area"]:
                r["flags"].append("large_cells")
        if r["flags"]:
            r["editor"] = {"condition": r["condition"], "base_name": r["base_name"]}
    rows.sort(key=lambda r: (not r["flags"], r["condition"], r["base_name"]))
    out = {"n_image_sets": len(sets), "image_sets": rows, "conditions": per_condition,
           "flagged": sum(1 for r in rows if r["flags"]), "truncated": len(sets) > MAX_IMAGE_SETS,
           "flag_rule": "count below 0.5x or above 2x the condition's median; median cell area below 0.5x or "
                        "above 2x the condition's median"}
    # Long names can make even 100 rows too big: unflagged rows go first (they are last).
    while len(json.dumps(out, ensure_ascii=False)) > MAX_PAYLOAD_CHARS and out["image_sets"]:
        out["image_sets"].pop()
        out["truncated"] = True
    kept = {r["condition"] for r in out["image_sets"]}
    out["conditions"] = {c: v for c, v in out["conditions"].items() if c in kept}
    if len(json.dumps(out, ensure_ascii=False)) > MAX_PAYLOAD_CHARS:
        raise PayloadTooLarge("segmentation overview too large")
    return out


class OverviewInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    condition: Optional[str] = Field(default=None, max_length=300)


@register("get_segmentation_overview", "Segmentation quality at a glance, from the saved masks: per image set the "
          "number of cells and the 10th/50th/90th percentile cell area in pixels, with image sets whose count or "
          "cell size is far from their condition's median flagged (likely split or merged cells), flagged ones "
          "first. At most 100 image sets.", OverviewInput, "read")
async def get_segmentation_overview(ctx: ToolContext, args: OverviewInput) -> ToolOutput:
    import anyio

    s = ctx.session
    if s is None:
        return ToolOutput({"has_experiment": False})
    if args.condition is not None and args.condition not in conditions_of(s):
        raise ToolError("condition is not a condition of the open experiment")
    out = await anyio.to_thread.run_sync(overview, s, args.condition)
    return ToolOutput(out, categories={"names", "results_numbers"})

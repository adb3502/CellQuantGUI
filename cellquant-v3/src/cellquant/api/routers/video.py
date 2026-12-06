"""Video analytics endpoints."""
from typing import Optional

from fastapi import APIRouter, HTTPException

from cellquant.api.dependencies import get_session, get_task_queue
from cellquant.api.schemas.video import (
    DoseTableResponse,
    ParsedDoseOut,
    VideoRunRequest,
    VideoRunResponse,
    VideoUpdateRequest,
)
from cellquant.tasks.worker import run_video_task

router = APIRouter(prefix="/video", tags=["video"])


def _records(df):
    """DataFrame rows as JSON-safe dicts: NaN becomes null.

    Starlette refuses NaN outright, and NaN is normal here (a silent cell
    has no latency, a cell without events no decay fit).
    """
    import pandas as pd

    return df.astype(object).where(pd.notna(df), None).to_dict(orient="records")


@router.post("/run", response_model=VideoRunResponse)
async def start_video(req: VideoRunRequest):
    session = get_session(req.session_id)
    queue = get_task_queue()

    task_id = queue.submit(
        session_id=req.session_id,
        task_type="video",
        fn=run_video_task,
        queue=queue,
        session=session,
        video_params=req.model_dump(exclude={"session_id"}),
        # Whole-field traces need no segmentation, hence no model.
        gpu=req.mode != "whole_field",
    )
    return VideoRunResponse(task_id=task_id)


VIDEO_UNRECORDED = ("Run the video analysis once from this page; later ROI edits can then be "
                    "updated here.")


@router.post("/update", response_model=VideoRunResponse)
async def update_video(req: VideoUpdateRequest):
    """Recompute the traces of the videos whose ROIs were edited, from the
    saved ROIs and with the last video run's recorded settings. Nothing is
    segmented, so no model and no GPU."""
    from cellquant.editor import stale as edit_stale
    from cellquant.editor.state import StateUnreadable

    session = get_session(req.session_id)
    try:
        stale = edit_stale.stale_video(session)
    except StateUnreadable:
        raise HTTPException(503, "CellQuant cannot tell which ROIs were edited: the editor's state "
                                 "file cannot be read. Try again in a moment.")
    if not stale:
        raise HTTPException(409, "Nothing to update")
    mode, params = edit_stale.update_mode(session, "video")
    if mode == "unavailable":
        raise HTTPException(409, VIDEO_UNRECORDED)
    only = [(s["condition"], s["base_name"]) for s in stale] if mode == "partial" else None
    queue = get_task_queue()
    task_id = queue.submit(
        session_id=req.session_id,
        task_type="video",
        fn=run_video_task,
        queue=queue,
        session=session,
        video_params=params,
        only=only,
        use_saved_masks=True,
        gpu=False,
    )
    return VideoRunResponse(task_id=task_id)


@router.get("/summary/{session_id}")
async def get_video_summary(session_id: str):
    """Every cell's summary row. A project without a video run answers an empty list (the Video page
    opens on such projects every time: that is a state, not a missing resource)."""
    session = get_session(session_id)
    df = session.trace_summary_df
    if df is None or df.empty:
        return {"rows": [], "n_cells": 0}
    return {"rows": _records(df), "n_cells": len(df)}


@router.get("/traces/{session_id}/{condition}")
async def get_traces(session_id: str, condition: str):
    session = get_session(session_id)
    df = session.traces_df
    if df is None or df.empty:
        raise HTTPException(404, "No traces for this session")
    subset = df[df["Condition"] == condition]
    if subset.empty:
        raise HTTPException(404, f"No traces for condition {condition}")
    return {"rows": _records(subset)}


@router.get("/parse-doses/{session_id}", response_model=DoseTableResponse)
async def parse_doses(session_id: str):
    """Parsed dose table for user confirmation before any EC50 fit."""
    from cellquant.core.quantification.dose_response import parse_dose_table

    session = get_session(session_id)
    names = []
    for cond in session.conditions.values():
        names.extend(cond.get("image_sets", {}).keys())

    doses = parse_dose_table(names)
    out = [
        ParsedDoseOut(
            source=d.source, parsed=d.parsed, molar=d.molar, unit=d.unit,
            volume_ul=d.volume_ul, ambiguous=d.ambiguous, note=d.note,
            group_key=d.group_key,
        )
        for d in doses
    ]
    return DoseTableResponse(
        doses=out,
        needs_confirmation=any((not d.parsed) or d.ambiguous for d in doses),
    )


@router.get("/overlay/{session_id}/{condition}/{base_name}")
async def get_video_overlay(
    session_id: str, condition: str, base_name: str,
    style: str = "outline",
):
    """The projection with its ROIs drawn on top.

    This is the only way to check that the ROIs are real cells rather than
    debris or noise - a summary table cannot show a missed cell.
    """
    import io as _io

    import numpy as np
    from fastapi.responses import StreamingResponse
    from PIL import Image

    from cellquant.core.segmentation.cellpose_engine import (
        _create_outline_overlay,
        _create_simple_overlay,
    )
    from cellquant.tiles.thumbnail import imagej_auto_contrast

    session = get_session(session_id)

    masks = session.video_masks.get(condition, {}).get(base_name)
    proj = session.video_projections.get(condition, {}).get(base_name)

    # Fall back to disk: a session restored after a restart has no arrays in
    # memory, but the files from the run are still there.
    if masks is None:
        p = session.get_video_mask_path(condition, base_name)
        if p.exists():
            masks = np.load(p)
    if proj is None:
        p = session.get_video_projection_path(condition, base_name)
        if p.exists():
            proj = np.load(p)

    if masks is None or proj is None:
        raise HTTPException(404, "No video ROIs for this image set - run video analysis first")

    base = imagej_auto_contrast(np.asarray(proj))
    rgb = (_create_outline_overlay(base, masks) if style == "outline"
           else _create_simple_overlay(base, masks))

    buf = _io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


@router.get("/roi-summary/{session_id}")
async def get_roi_summary(session_id: str):
    """Which image sets have ROIs, and how many cells each found.

    Lets the UI list what can be viewed without downloading any image.
    """
    import numpy as np

    session = get_session(session_id)
    out = []
    for cond, sets in session.video_masks.items():
        for base_name, m in sets.items():
            out.append({
                "condition": cond,
                "image_set": base_name,
                "n_cells": int(np.asarray(m).max()),
            })
    if not out:
        raise HTTPException(404, "No video ROIs for this session")
    return {"rois": sorted(out, key=lambda r: (r["condition"], r["image_set"]))}


def _video_path(session, condition: str, base_name: str) -> str:
    cond = session.conditions.get(condition)
    if not cond:
        raise HTTPException(404, f"No condition {condition}")
    channels = cond.get("image_sets", {}).get(base_name)
    if not channels:
        raise HTTPException(404, f"No image set {base_name}")
    return str(next(iter(channels.values())))


def _load_video_masks(session, condition: str, base_name: str):
    import numpy as np

    masks = session.video_masks.get(condition, {}).get(base_name)
    if masks is None:
        p = session.get_video_mask_path(condition, base_name)
        if p.exists():
            masks = np.load(p)
    return masks


@router.get("/info/{session_id}/{condition}/{base_name}")
async def get_video_info(session_id: str, condition: str, base_name: str):
    """Frame count for the scrubber, and whether ROIs and traces exist yet (the page asks for the
    traces only when there are some)."""
    from cellquant.core.io.timelapse_view import frame_count

    session = get_session(session_id)
    path = _video_path(session, condition, base_name)
    masks = _load_video_masks(session, condition, base_name)
    df = session.traces_df
    has_traces = bool(df is not None and not df.empty
                      and ((df["Condition"] == condition) & (df["ImageSet"] == base_name)).any())
    return {
        "n_frames": frame_count(path),
        "has_rois": masks is not None,
        "n_cells": int(masks.max()) if masks is not None else 0,
        "has_traces": has_traces,
    }


_HEAT_MODES = ("none", "cell", "pixel")


def _require_traces(session, condition: str, base_name: str):
    df = session.traces_df
    if df is None or df.empty:
        raise HTTPException(404, "No traces yet - run video analysis to colour cells by activity")
    sub = df[(df["Condition"] == condition) & (df["ImageSet"] == base_name)]
    if sub.empty:
        raise HTTPException(404, f"No traces for {condition}/{base_name}")
    return df


def _require_masks(session, condition: str, base_name: str):
    masks = _load_video_masks(session, condition, base_name)
    if masks is None:
        raise HTTPException(404, "No ROIs yet - run video analysis first")
    return masks


def _render_frame_png(session, condition: str, base_name: str, frame: int,
                      overlay: bool, heat: str) -> bytes:
    """Synchronous render. 40-110 ms of numpy/scipy/PNG work per frame, so it
    must not run on the event loop: playback preloads every frame, and doing
    that inline would stall every other request - logins, status polls -
    for seconds."""
    import io as _io

    import numpy as np
    from PIL import Image

    from cellquant.core.io import timelapse_view as tv

    path = _video_path(session, condition, base_name)
    try:
        raw = tv.read_frame(path, frame)
    except IndexError as exc:
        raise HTTPException(400, str(exc))

    lo, hi = tv.display_limits(path)
    rgb = tv.to_rgb(tv.to_uint8(raw, lo, hi))

    if heat == "cell":
        df = _require_traces(session, condition, base_name)
        masks = _require_masks(session, condition, base_name)
        lut = tv.cell_values_for_frame(df, condition, base_name, frame, int(masks.max()))
        vlo, vhi = tv.cell_activity_limits(df, condition, base_name)
        rgb = tv.blend_colour(rgb, lut[np.asarray(masks, dtype=np.int64)], vlo, vhi)
    elif heat == "pixel":
        masks = _require_masks(session, condition, base_name)
        n0 = tv.baseline_frame_count(tv.frame_count(path), session.video_params)
        values = tv.pixel_dff_frame(path, frame, masks, n0)
        vlo, vhi = tv.pixel_activity_limits(path, masks, n0)
        rgb = tv.blend_colour(rgb, values, vlo, vhi)

    if overlay:
        masks = _load_video_masks(session, condition, base_name)
        if masks is not None:
            # Red outlines vanish against red (high-response) cells.
            colour = (255, 255, 255) if heat != "none" else (255, 40, 40)
            rgb = tv.draw_outlines(rgb, masks, colour)

    buf = _io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


@router.get("/frame/{session_id}/{condition}/{base_name}/{frame}")
async def get_video_frame(
    session_id: str, condition: str, base_name: str, frame: int,
    overlay: bool = True, heat: str = "none",
):
    """One frame at contrast fixed for the whole recording.

    overlay: draw ROI outlines.
    heat:    "cell"  - fill each ROI with its dF/F0 at this frame (the exact
                       values in the traces table);
             "pixel" - colour each pixel inside the ROIs by its own dF/F0;
             "none"  - plain frame.
    The colour scale is fixed per recording (see /activity-range), so a
    colour means the same dF/F0 in every frame.
    """
    from fastapi.responses import Response
    from starlette.concurrency import run_in_threadpool

    if heat not in _HEAT_MODES:
        raise HTTPException(400, f"heat must be one of {', '.join(_HEAT_MODES)}")
    session = get_session(session_id)
    png = await run_in_threadpool(
        _render_frame_png, session, condition, base_name, frame, overlay, heat)
    # Playback preloads every frame. The URL carries a per-run stamp, so a
    # cached frame is never stale across runs.
    return Response(png, media_type="image/png",
                    headers={"Cache-Control": "private, max-age=3600"})


@router.get("/activity-range/{session_id}/{condition}/{base_name}")
async def get_activity_range(session_id: str, condition: str, base_name: str,
                             mode: str = "cell"):
    """The fixed colour scale of the activity overlay, for the colour bar."""
    from cellquant.core.io import timelapse_view as tv

    session = get_session(session_id)
    if mode == "cell":
        df = _require_traces(session, condition, base_name)
        lo, hi = tv.cell_activity_limits(df, condition, base_name)
    elif mode == "pixel":
        path = _video_path(session, condition, base_name)
        masks = _require_masks(session, condition, base_name)
        n0 = tv.baseline_frame_count(tv.frame_count(path), session.video_params)
        lo, hi = tv.pixel_activity_limits(path, masks, n0)
    else:
        raise HTTPException(400, "mode must be 'cell' or 'pixel'")
    return {"lo": lo, "hi": hi, "mode": mode}


@router.get("/trace-matrix/{session_id}/{condition}/{base_name}")
async def get_trace_matrix(session_id: str, condition: str, base_name: str):
    """dF/F0 for every cell of ONE video, as compact arrays.

    The /traces endpoint returns every row of a whole condition (about 200k
    rows for seven 238-cell, 120-frame videos) - far too much to plot.
    """
    session = get_session(session_id)
    df = session.traces_df
    if df is None or df.empty:
        raise HTTPException(404, "No traces for this session - run video analysis first")
    sub = df[(df["Condition"] == condition) & (df["ImageSet"] == base_name)]
    if sub.empty:
        raise HTTPException(404, f"No traces for {condition}/{base_name}")

    wide = sub.pivot_table(index="Frame", columns="CellID", values="dF_F0")
    wide = wide.sort_index()
    frames = [int(f) for f in wide.index]

    time_s = None
    if "Time_s" in sub.columns and sub["Time_s"].notna().any():
        t = sub.groupby("Frame")["Time_s"].first().reindex(wide.index)
        time_s = [None if v != v else float(v) for v in t]

    def _clean(vals):
        return [None if v != v else float(v) for v in vals]

    return {
        "frames": frames,
        "time_s": time_s,
        "cells": [{"cell_id": int(c), "dff": _clean(wide[c].tolist())}
                  for c in wide.columns],
        "mean": _clean(wide.mean(axis=1).tolist()),
    }


def _num(v):
    import math

    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


# Per-cell response metrics summarised across a population. Each is
# averaged over RESPONDING cells only: a silent cell has no latency or
# duration, and its near-zero amplitude would only dilute the response.
RESPONSE_METRICS = [
    "latency_s", "latency_frames",
    "amplitude_dF_F0",
    "time_to_peak_from_stim_s", "time_to_peak_from_stim_frames",
    "fwhm_s", "fwhm_frames",
    "time_above_threshold_s", "time_above_threshold_frames",
    "n_oscillations", "oscillation_freq_per_min",
    "mean_interpeak_s", "mean_interpeak_frames",
]


def _responder_mask(g):
    if "is_responder" in g:
        return g["is_responder"].fillna(False).astype(bool)
    # Results from before stimulus-locked metrics existed.
    if "n_events" in g:
        return g["n_events"].fillna(0) > 0
    return g["CellID"] != g["CellID"]


def _population_stats(g) -> dict:
    """Counts plus mean / SEM / median of each response metric (responders)."""
    import numpy as np

    n = int(len(g))
    resp = _responder_mask(g)
    n_resp = int(resp.sum())
    r = g[resp]
    stats = {}
    for col in RESPONSE_METRICS:
        vals = (r[col].astype(float).dropna().to_numpy()
                if col in r else np.array([]))
        k = int(vals.size)
        stats[col] = {
            "n": k,
            "mean": _num(vals.mean()) if k else None,
            "sem": _num(vals.std(ddof=1) / np.sqrt(k)) if k > 1 else None,
            "median": _num(np.median(vals)) if k else None,
        }
    return {
        "n_cells": n,
        "n_responders": n_resp,
        "pct_responders": round(100.0 * n_resp / n, 2) if n else 0.0,
        "response": stats,
    }


@router.get("/per-condition/{session_id}")
async def get_per_condition_summary(session_id: str):
    """Cells pooled across every recording of a condition."""
    session = get_session(session_id)
    df = session.trace_summary_df
    if df is None or df.empty:
        raise HTTPException(404, "No video results for this session")
    return {"conditions": _per_condition_rows(df)}


def _per_condition_rows(df) -> list:
    rows = []
    for cond, g in df.groupby("Condition", sort=True):
        rows.append({
            "condition": cond,
            "n_videos": int(g["ImageSet"].nunique()),
            **_population_stats(g),
        })
    return rows


def _per_video_rows(df) -> list:
    rows = []
    for (cond, image_set), g in df.groupby(["Condition", "ImageSet"], sort=True):
        rows.append({
            "condition": cond,
            "image_set": image_set,
            **_population_stats(g),
            # Median, ignoring NaN: one cell with no detectable peak must not
            # drag a recording's value to zero.
            "median_peak_dF_F0": _num(g["peak_dF_F0"].median()) if "peak_dF_F0" in g else None,
            "median_peak_frame": _num(g["peak_frame"].median()) if "peak_frame" in g else None,
            "median_auc": _num(g["auc"].median()) if "auc" in g else None,
        })
    return rows


def _flatten_stats(rows: list):
    """Population rows as a flat table: latency_s_mean, latency_s_sem, ..."""
    import pandas as pd

    flat = []
    for r in rows:
        out = {k: v for k, v in r.items() if k != "response"}
        for metric, st in r["response"].items():
            for stat in ("mean", "sem", "median", "n"):
                out[f"{metric}_{stat}"] = st[stat]
        flat.append(out)
    return pd.DataFrame(flat)


@router.get("/mean-trace/{session_id}/{condition}")
async def get_mean_trace(session_id: str, condition: str,
                         image_set: Optional[str] = None,
                         cells: str = "responders"):
    """Population-average dF/F0 over time, with SEM, for one video or a
    whole condition. Videos are aligned frame by frame, so pooling assumes
    the same acquisition timing (and stimulus frame) in every recording.
    """
    import numpy as np

    if cells not in ("responders", "all"):
        raise HTTPException(400, "cells must be 'responders' or 'all'")
    session = get_session(session_id)
    tdf, sdf = session.traces_df, session.trace_summary_df
    if tdf is None or tdf.empty or sdf is None or sdf.empty:
        raise HTTPException(404, "No video results for this session")

    sub = tdf[tdf["Condition"] == condition]
    summ = sdf[sdf["Condition"] == condition]
    if image_set is not None:
        sub = sub[sub["ImageSet"] == image_set]
        summ = summ[summ["ImageSet"] == image_set]
    if sub.empty:
        raise HTTPException(404, f"No traces for {condition}/{image_set or '*'}")

    if cells == "responders":
        keep = summ[_responder_mask(summ)][["ImageSet", "CellID"]]
        sub = sub.merge(keep, on=["ImageSet", "CellID"], how="inner")

    stim = (session.video_params or {}).get("stim_frame")
    if sub.empty:
        return {"frames": [], "time_s": None, "mean": [], "sem": [],
                "n_cells": 0, "stimulus_frame": stim, "cells": cells}

    wide = sub.pivot_table(index="Frame", columns=["ImageSet", "CellID"],
                           values="dF_F0").sort_index()
    arr = wide.to_numpy(dtype=float)
    k = np.sum(np.isfinite(arr), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(arr, axis=1)
        sem = np.where(k > 1, np.nanstd(arr, axis=1, ddof=1) / np.sqrt(k), np.nan)

    time_s = None
    if "Time_s" in sub.columns and sub["Time_s"].notna().any():
        t = sub.groupby("Frame")["Time_s"].first().reindex(wide.index)
        time_s = [_num(v) for v in t]

    return {
        "frames": [int(f) for f in wide.index],
        "time_s": time_s,
        "mean": [_num(v) for v in mean],
        "sem": [_num(v) for v in sem],
        "n_cells": int(arr.shape[1]),
        "stimulus_frame": stim,
        "cells": cells,
    }


@router.get("/per-video/{session_id}")
async def get_per_video_summary(session_id: str):
    """One row per recording: how many cells, how many responded, how strongly.

    Backs the Results page, where comparing recordings across a dose series
    matters more than any single cell.
    """

    session = get_session(session_id)
    df = session.trace_summary_df
    if df is None or df.empty:
        raise HTTPException(404, "No video results for this session")

    return {"videos": _per_video_rows(df)}


def _export_tables(session) -> dict:
    """Every calculated table that exists, by file name. 404 if none do."""
    summ, traces = session.trace_summary_df, session.traces_df
    tables = {}
    if summ is not None and not summ.empty:
        tables["video_per_cell.csv"] = summ
        tables["video_per_video.csv"] = _flatten_stats(_per_video_rows(summ))
        tables["video_per_condition.csv"] = _flatten_stats(_per_condition_rows(summ))
    if traces is not None and not traces.empty:
        tables["video_traces.csv"] = traces
    if not tables:
        raise HTTPException(404, "No video results for this session")
    return tables


EXPORT_KINDS = {
    "summary": "video_per_cell.csv",
    "per_video": "video_per_video.csv",
    "per_condition": "video_per_condition.csv",
    "traces": "video_traces.csv",
}


@router.get("/export/{session_id}")
async def export_video_csv(session_id: str, kind: str = "summary"):
    """One results table as CSV: per cell, per video, per condition, or the
    full per-frame traces."""
    import io as _io

    from fastapi.responses import StreamingResponse

    if kind not in EXPORT_KINDS:
        raise HTTPException(400, f"kind must be one of {', '.join(EXPORT_KINDS)}")
    session = get_session(session_id)
    name = EXPORT_KINDS[kind]
    df = _export_tables(session).get(name)
    if df is None or df.empty:
        raise HTTPException(404, "No video results for this session")

    buf = _io.StringIO()
    df.to_csv(buf, index=False)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@router.get("/export-all/{session_id}")
async def export_video_all(session_id: str):
    """Every calculated table in one ZIP of CSVs."""
    import io as _io
    import zipfile

    from fastapi.responses import StreamingResponse

    session = get_session(session_id)
    tables = _export_tables(session)
    buf = _io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in tables.items():
            z.writestr(name, df.to_csv(index=False))
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="video_results.zip"'},
    )

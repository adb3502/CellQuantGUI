"""ROI editor endpoints.

The editor is part of the desktop app only: every route here answers 404
unless the engine was started by the app, behind its per-launch token gate
(the same rule as ``/auth/import-db``). These routes hand out and replace
files by path, which no other local process may reach.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from cellquant.api.dependencies import get_session
from cellquant.api.launch_token import launch_gate_active
from cellquant.api.schemas.editor import CommitRequest, CommitResponse, OpRequest, OpResponse, PrepareResponse
from cellquant.api.schemas.editor import CellFlagsResponse, PyramidDirs, PyramidProgress
from cellquant.api.schemas.editor import ImportRoisRequest, ImportRoisResponse, RoisetRequest, RoisetResponse
from cellquant.auth.current import get_current_login
from cellquant.auth.database import get_user_by_username, log_activity
from cellquant.editor import commit as commit_mod
from cellquant.editor import ops as ops_mod
from cellquant.editor import sources
from cellquant.editor import flags as flags_mod
from cellquant.editor import pyramid as pyramid_mod
from cellquant.editor import state as editor_state

logger = logging.getLogger(__name__)


def desktop_only() -> None:
    if not launch_gate_active():
        raise HTTPException(404, "Not Found")


router = APIRouter(prefix="/editor", tags=["editor"], dependencies=[Depends(desktop_only)])


@router.get("/pyramids/progress", response_model=list[PyramidProgress])
def pyramid_progress(dirs: list[str] = Query(...)):
    """How far the background builds of these pyramid folders (from prepare) are."""
    return pyramid_mod.build_progress(dirs)


@router.post("/pyramids/cancel")
def cancel_pyramids(body: PyramidDirs):
    """Stop building these pyramid folders (the image was closed) and wait for the builds to end.
    Whole levels already written stay; the next open writes only what is missing."""
    return {"cancelled": pyramid_mod.cancel_builds(body.dirs)}


@router.get("/{session_id}/prepare", response_model=PrepareResponse)
def prepare(
    session_id: str,
    condition: str = Query(...),
    base_name: str = Query(...),
    kind: sources.Kind = Query("cell"),
):
    """Manifest for opening one image set in the editor.

    A GET on purpose: a read-only window may view. Pyramids go to the
    per-user cache, never the project's output folder. Sync, so it runs in
    the threadpool (building a pyramid reads whole images).
    """
    return sources.prepare(get_session(session_id), condition, base_name, kind)


@router.get("/{session_id}/flags", response_model=CellFlagsResponse)
def cell_flags(
    session_id: str,
    condition: str = Query(...),
    base_name: str = Query(...),
):
    """Outlier and QC-rejected flags of one image's cells, for the cell list.

    A GET: a read-only window may read them. 404 for an unknown image, 503
    when the editor's state file cannot be read (whether the results are
    current is then unknown) or the results file cannot be read.
    """
    session = get_session(session_id)
    try:
        return flags_mod.image_flags(session, condition, base_name)
    except flags_mod.UnknownImage as exc:
        raise HTTPException(404, str(exc))
    except editor_state.StateUnreadable as exc:
        logger.warning("cell flags of %s/%s: %s", condition, base_name, exc)
        raise HTTPException(
            503, "CellQuant cannot tell whether this image's results are up to date: "
                 "the editor's state file cannot be read. Try again in a moment.")
    except (OSError, ValueError) as exc:
        logger.warning("cell flags of %s/%s: %s", condition, base_name, exc)
        raise HTTPException(503, f"The results or the mask of this image cannot be read: {exc}")


@router.post(
    "/{session_id}/commit",
    response_model=CommitResponse,
    responses={409: {"description": "The mask changed since the editor opened it; body has `current`"}},
)
async def commit(session_id: str, body: CommitRequest):
    """Replace a mask with the editor's saved temp file (see ``editor.commit``).

    423 for a read-only session (the guard in ``get_session``), 400 for a
    tracked mask or a temp file that is not the editor's, 409 with the
    mask's ``current`` fingerprint when it changed since it was opened.
    """
    session = get_session(session_id)
    login = get_current_login()
    try:
        result = await run_in_threadpool(
            commit_mod.commit_mask, session, body.condition, body.base_name, body.kind,
            body.tmp_name, body.base_fingerprint, body.force, login)
    except commit_mod.Conflict as exc:
        current = exc.current.model_dump() if exc.current is not None else None
        return JSONResponse(status_code=409, content={"detail": str(exc), "current": current})

    # The mask is committed. A failure to log must not fail the request: the
    # editor would retry, and find its own save as a conflict.
    try:
        user = await get_user_by_username(login)
        if user is not None:
            await log_activity(
                user.id, user.username, "mask_edit",
                resource=f"{body.condition}/{body.base_name}",
                detail={"kind": body.kind, "n_cells": result.n_cells},
            )
    except Exception:  # noqa: BLE001
        logger.exception("logging the edit of %s/%s failed", body.condition, body.base_name)
    return result


@router.post(
    "/{session_id}/op",
    response_model=OpResponse,
    responses={409: {"description": "The mask is not the file the editor is reading; body has `current`"}},
)
def run_op(session_id: str, body: OpRequest):
    """Run a Mask-menu operation on the committed mask and stage the result.

    Sync, so it runs in the threadpool (a whole-image operation takes a
    while). 423 for a read-only session (a POST, so ``get_session`` refuses
    it), 404 when there is no mask, 400 for a tracked mask, 409 with the
    mask's ``current`` fingerprint when it is not the one in the request.
    The result is a file in the per-user staged folder; nothing is written
    to the project.
    """
    session = get_session(session_id)
    params = {"iterations": body.iterations, "sigma": body.sigma,
              "max_hole_size": body.max_hole_size, "min_size": body.min_size}
    try:
        staged = ops_mod.stage_op(session, body.condition, body.base_name, body.kind, body.op,
                                  body.cell_ids, body.fingerprint, **params)
    except commit_mod.Conflict as exc:
        current = exc.current.model_dump() if exc.current is not None else None
        return JSONResponse(status_code=409, content={"detail": str(exc), "current": current})
    return OpResponse(staged_path=str(staged))


# ── ImageJ / Fiji (Task 12) ──

@router.post("/{session_id}/roiset", response_model=RoisetResponse)
def write_roiset(session_id: str, body: RoisetRequest):
    """Write ``<base>_RoiSet.zip`` beside the committed mask (see ``editor.roiset``).

    Never part of a commit: the editor asks after a save has settled. A
    no-op returning the last report when the RoiSet on disk is current.
    423 read-only (a POST, so ``get_session`` refuses it), 404 no mask, 400
    tracked, 409 when the mask changed while it was read.
    """
    from cellquant.editor import roiset as roiset_mod

    session = get_session(session_id)
    try:
        report, path = roiset_mod.write_for_session(session, body.condition, body.base_name,
                                                    body.kind, auto=body.auto)
    except commit_mod.Conflict as exc:
        current = exc.current.model_dump() if exc.current is not None else None
        return JSONResponse(status_code=409, content={"detail": str(exc), "current": current})
    return RoisetResponse(n_cells=report.n_cells, lossy_ids=report.lossy_ids, reused=report.reused,
                          written=report.written, roiset_path=str(path))


@router.post(
    "/{session_id}/import-rois",
    response_model=ImportRoisResponse,
    responses={409: {"description": "The mask is not the file the editor is reading; body has `current`"}},
)
def import_rois(session_id: str, body: ImportRoisRequest):
    """Stage the mask an ImageJ ROI import makes (see ``editor.roi_import``),
    for the editor to apply as one undoable edit. 423 read-only, 400 for a
    missing, unreadable or empty ROI file and for a tracked mask, 404 no
    mask, 409 stale fingerprint. Nothing is written to the project.
    """
    from cellquant.editor import roi_import

    session = get_session(session_id)
    try:
        staged = roi_import.stage_import(session, body.condition, body.base_name, body.kind,
                                         body.path, body.mode, body.fingerprint,
                                         shape=(body.height, body.width) if body.height and body.width else None)
    except commit_mod.Conflict as exc:
        current = exc.current.model_dump() if exc.current is not None else None
        return JSONResponse(status_code=409, content={"detail": str(exc), "current": current})
    return ImportRoisResponse(staged_path=str(staged.staged_path), n_rois=staged.n_rois,
                              skipped=staged.skipped, clipped=staged.clipped,
                              overlapped=staged.overlapped)

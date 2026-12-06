"""ROI editor endpoints.

The editor is part of the desktop app only: every route here answers 404
unless the engine was started by the app, behind its per-launch token gate
(the same rule as ``/auth/import-db``). These routes hand out and replace
files by path, which no other local process may reach.
"""

import logging

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from cellquant.api.dependencies import get_session
from cellquant.api.launch_token import launch_gate_active
from cellquant.api.schemas.editor import CommitRequest, CommitResponse, OpRequest, OpResponse, PrepareResponse
from cellquant.api.schemas.editor import CellFlagsResponse, PyramidDirs, PyramidProgress
from cellquant.api.schemas.editor import (IMPORT_LIST_MAX, ImportRoisRequest, ImportRoisResponse, RoisetRequest,
                                          RoisetResponse)
from cellquant.api.schemas.editor import EditsUnknownCleared, StaleResponse
from cellquant.auth.middleware import CurrentUser, _bearer, get_current_user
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


@router.get("/{session_id}/stale", response_model=StaleResponse)
def stale_results(session_id: str):
    """Which results are out of date after mask edits (``editor.stale``).

    A GET: a read-only window reads the project holder's state. 503 when the
    editor's state file cannot be read (never reported as "up to date")."""
    from cellquant.editor import stale as stale_mod
    from cellquant.editor.state import StateUnreadable

    session = get_session(session_id)
    try:
        ctcf = stale_mod.stale_ctcf(session)
        video = stale_mod.stale_video(session)
    except StateUnreadable:
        raise HTTPException(503, "CellQuant cannot tell which results are out of date: the editor's "
                                 "state file cannot be read. Try again in a moment.")
    return StaleResponse(
        ctcf=ctcf, video=video,
        ctcf_update=stale_mod.update_mode(session, "quantification")[0],
        video_update=stale_mod.update_mode(session, "video")[0],
        edits_unknown=editor_state.edits_unknown(session),
    )


@router.post("/{session_id}/edits-unknown/clear", response_model=EditsUnknownCleared)
async def clear_edits_unknown(session_id: str, request: Request,
                              credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)):
    """"I have checked the masks": clear the unknown-edits flag left when a
    corrupt state file was set aside (``state.edits_unknown``). The set-aside
    files are renamed ``state.json.resolved-*`` (kept), the marker removed,
    and the activity logged. An administrator or the project's owner only;
    423 for a read-only session."""
    session = get_session(session_id)  # first: a read-only window is refused (423) before anything else
    user = await get_current_user(request, credentials)
    if user.role != "admin" and not await _owns_project(user, session):
        raise HTTPException(403, "Only an administrator or the project's owner can clear this.")
    try:
        renamed = await run_in_threadpool(editor_state.resolve_edits_unknown, session)
    except editor_state.StateUnreadable:
        raise HTTPException(503, "The editor's state file cannot be read; nothing was changed. Try again in a moment.")
    except OSError:
        raise HTTPException(503, "A set-aside state file is in use and could not be renamed. Try again in a moment.")
    await log_activity(user.id, user.username, "edits_unknown_cleared",
                       resource=str(session.directory), detail={"renamed": renamed})
    return EditsUnknownCleared(renamed=renamed)


async def _owns_project(user: CurrentUser, session) -> bool:
    """The user has a project whose folder is this session's experiment or output folder."""
    import os

    from cellquant.auth.database import list_projects

    def key(p) -> str:
        return os.path.normcase(os.path.realpath(str(p)))

    mine = {key(session.directory)}
    if getattr(session, "experiment_path", None):
        mine.add(key(session.experiment_path))
    return any(p.folder_path and key(p.folder_path) in mine for p in await list_projects(user.id))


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
                                         shape=(body.height, body.width) if body.height and body.width else None,
                                         dry_run=body.dry_run, expect_sha256=body.expect_sha256)
    except commit_mod.Conflict as exc:
        current = exc.current.model_dump() if exc.current is not None else None
        return JSONResponse(status_code=409, content={"detail": str(exc), "current": current})
    p, cap = staged.plan, IMPORT_LIST_MAX
    return ImportRoisResponse(
        staged_path=str(staged.staged_path) if staged.staged_path is not None else None,
        source_sha256=staged.source_sha256, n_rois=p.n_rois,
        n_unchanged=len(p.unchanged), unchanged=p.unchanged[:cap],
        n_changed=len(p.changed), changed=p.changed[:cap],
        n_new=len(p.new), new=p.new[:cap],
        n_removed=len(p.removed), removed=p.removed[:cap],
        n_losing=len(p.losing), losing=p.losing[:cap],
        n_skipped=len(p.skipped), skipped=p.skipped[:cap], off_plane=p.off_plane,
        clipped=p.clipped[:cap], overlapped=p.overlapped,
        changed_differ=p.changed_differ, sidecar=p.sidecar)

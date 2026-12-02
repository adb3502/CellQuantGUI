"""ROI editor endpoints."""

from fastapi import APIRouter, Query

from cellquant.api.dependencies import get_session
from cellquant.api.schemas.editor import PrepareResponse
from cellquant.editor import sources

router = APIRouter(prefix="/editor", tags=["editor"])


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

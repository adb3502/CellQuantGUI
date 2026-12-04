"""The bundled sample experiment: copy it into a folder the person chose, then open it like any other.

The images are public micrographs (see samples/bpae/README.txt for the credit and licence). The
copy goes into a new sub-folder, so nothing the person already has is overwritten.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from cellquant.auth import activity as act
from cellquant.auth.middleware import CurrentUser, get_current_user

router = APIRouter(prefix="/samples", tags=["samples"])

SAMPLE_ROOT = Path(__file__).resolve().parents[2] / "samples" / "bpae"
FOLDER_NAME = "CellQuant sample images"


class CopySampleRequest(BaseModel):
    destination: str


class CopySampleResponse(BaseModel):
    path: str
    conditions: int
    files: int


def _free_name(parent: Path) -> Path:
    target = parent / FOLDER_NAME
    n = 2
    while target.exists():
        target = parent / f"{FOLDER_NAME} ({n})"
        n += 1
    return target


def _copy(parent: Path) -> tuple[Path, int, int]:
    target = _free_name(parent)
    shutil.copytree(SAMPLE_ROOT, target)
    conditions = sum(1 for p in target.iterdir() if p.is_dir())
    files = sum(1 for p in target.rglob("*.tif"))
    return target, conditions, files


@router.post("/copy", response_model=CopySampleResponse)
async def copy_sample(
    body: CopySampleRequest,
    request: Request,
    current_user: CurrentUser = Depends(get_current_user),
):
    if not SAMPLE_ROOT.is_dir():
        raise HTTPException(status_code=404, detail="The sample images are not included in this installation.")
    parent = Path(body.destination)
    if not parent.is_absolute() or not parent.is_dir():
        raise HTTPException(status_code=400, detail="Choose a folder that exists on this computer.")
    try:
        target, conditions, files = await run_in_threadpool(_copy, parent)
    except OSError as e:
        raise HTTPException(
            status_code=400,
            detail=f"The sample images could not be copied to {parent}: {e.strerror or e}",
        ) from e
    await act.log(current_user, "copy_sample", resource=str(target), detail={"files": files}, request=request)
    return CopySampleResponse(path=str(target), conditions=conditions, files=files)

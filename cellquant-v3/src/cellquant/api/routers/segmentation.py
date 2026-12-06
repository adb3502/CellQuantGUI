"""Segmentation endpoints."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from cellquant.api.dependencies import get_session, get_task_queue
from cellquant.api.schemas.segmentation import (
    SegmentationRequest,
    SegmentationStatusResponse,
    TaskResponse,
    ConditionMaskStatus,
    MaskStatusResponse,
)
from cellquant.editor import state as edit_state
from cellquant.tasks.worker import run_segmentation_task, saved_cell_masks

router = APIRouter(prefix="/segmentation", tags=["segmentation"])


@router.post("/run", response_model=TaskResponse)
async def start_segmentation(req: SegmentationRequest):
    """Start batch segmentation as a background task."""
    session = get_session(req.session_id)
    queue = get_task_queue()

    seg_params = {
        "model_type": req.model_type,
        "diameter": req.diameter,
        "flow_threshold": req.flow_threshold,
        "cellprob_threshold": req.cellprob_threshold,
        "min_size": req.min_size,
        "channels": req.channels,
        "use_gpu": req.use_gpu,
        # req.batch_size is accepted and ignored: images are segmented one at a time.
        "skip_existing": req.skip_existing,
        "segmentation_suffixes": req.segmentation_suffixes,
        "condition_overrides": {
            k: v.model_dump(exclude_none=True)
            for k, v in (req.condition_overrides or {}).items()
        },
    }

    # A fine-tuned model is looked up by name in the model library here; a
    # path from the request is never loaded on trust.
    model_files = _model_files(req)
    if model_files:
        seg_params["custom_model_path"] = model_files.get(req.model_type)
        seg_params["model_files"] = model_files

    # Masks edited in the editor are never overwritten without a choice made
    # for this run: list them, and say how many, before anything is queued.
    # The page asks first (GET /edited), so this 409 is only the guard against a
    # mask edited between that question and this run.
    edited = _edited_images_in_run(session, req.skip_existing)
    if edited:
        if req.edited is None:
            return JSONResponse(status_code=409, content=_edited_body(session, edited))
        seg_params["edited"] = req.edited
        # Only the images listed to the person may be overwritten; an image
        # edited after this point is kept (the worker re-checks each one).
        seg_params["overwrite_edited"] = [list(k) for k in edited] if req.edited == "overwrite" else []

    task_id = queue.submit(
        session_id=req.session_id,
        task_type="segmentation",
        fn=run_segmentation_task,
        queue=queue,
        session=session,
        seg_params=seg_params,
        gpu=req.use_gpu,
    )

    return TaskResponse(task_id=task_id)


def _model_files(req: SegmentationRequest) -> dict:
    """``{model name: weights file}`` of the fine-tuned models the run uses
    (globally and per condition); 400 for a model this engine will not load."""
    from cellquant.core.segmentation.model_library import ModelRefused, resolve

    asked = [(req.model_type, req.custom_model_path)]
    asked += [(o.model_type, None) for o in (req.condition_overrides or {}).values() if o.model_type]
    files = {}
    try:
        for name, path in asked:
            file = resolve(name, path)
            if file is not None:
                files[name] = file
    except ModelRefused as exc:
        raise HTTPException(400, str(exc))
    return files


def _edited_body(session, edited: list[tuple[str, str]]) -> dict:
    body = {
        "detail": "edited_masks",
        "edited_count": len(edited),
        "edited": [{"condition": c, "base_name": b} for c, b in edited],
    }
    # Which masks were edited is unknown (a corrupt state file was set
    # aside): every image with a mask is listed, and the body says why.
    unknown = edit_state.edits_unknown(session)
    if unknown is not None:
        body["edits_unknown"] = unknown
    return body


@router.get("/edited/{session_id}")
async def get_edited_in_run(session_id: str, skip_existing: bool = False):
    """The images a run (with ``skip_existing``) would re-segment whose masks were
    edited by hand, asked before the run so the normal path never meets the
    run's 409. Same body as that 409; ``edited_count`` 0 when there are none."""
    session = get_session(session_id)
    edited = _edited_images_in_run(session, skip_existing)
    if not edited:
        return {"detail": "edited_masks", "edited_count": 0, "edited": []}
    return _edited_body(session, edited)


def _edited_images_in_run(session, skip_existing: bool) -> list[tuple[str, str]]:
    """The images this run would segment whose cell or nuclear mask was
    edited in the editor (an unreadable editor state: all of them)."""
    from cellquant.editor.stale import edited_images

    targets = []
    for cond_name, cond_data in (getattr(session, "conditions", None) or {}).items():
        for base_name in cond_data.get("image_sets", {}):
            if skip_existing and session.get_mask_path(cond_name, base_name).exists():
                continue
            targets.append((cond_name, base_name))
    return edited_images(session, targets) if targets else []


@router.get("/masks/status/{session_id}", response_model=MaskStatusResponse)
async def get_mask_status(session_id: str):
    """Check which masks exist on disk for a session."""
    session = get_session(session_id)

    masks_root = session.directory / "masks"
    conditions_status = []
    total_masks = 0

    expected_total = sum(
        len(cond.get("image_sets", {}))
        for cond in session.conditions.values()
    )

    if masks_root.exists():
        for cond_name in session.conditions:
            cond_dir = masks_root / cond_name
            if cond_dir.exists():
                base_names = [b for b, _ in saved_cell_masks(session, cond_name, cond_dir)]
                conditions_status.append(ConditionMaskStatus(
                    name=cond_name,
                    mask_count=len(base_names),
                    base_names=sorted(base_names),
                ))
                total_masks += len(base_names)
            else:
                conditions_status.append(ConditionMaskStatus(
                    name=cond_name,
                    mask_count=0,
                    base_names=[],
                ))

    has_nuclear = any(
        list(cond_dir.glob("*_nuclear_masks.npy"))
        for cond_dir in [masks_root / cn for cn in session.conditions]
        if cond_dir.exists()
    ) if masks_root.exists() else False

    # Check for existing results
    has_results = False
    results_n_cells = 0
    results_path = session.get_results_path()
    if results_path.exists():
        has_results = True
        if session.results_df is not None:
            results_n_cells = len(session.results_df)
        else:
            try:
                import pandas as pd
                df = pd.read_parquet(results_path)
                results_n_cells = len(df)
            except Exception:
                pass

    return MaskStatusResponse(
        conditions=conditions_status,
        total_masks=total_masks,
        expected_total=expected_total,
        is_complete=(total_masks >= expected_total and expected_total > 0),
        has_results=has_results,
        results_n_cells=results_n_cells,
        has_nuclear=has_nuclear,
    )


@router.get("/status/{task_id}", response_model=SegmentationStatusResponse)
async def get_status(task_id: str):
    """Poll segmentation task status."""
    queue = get_task_queue()
    task = queue.get_task(task_id)
    if not task:
        from fastapi import HTTPException
        raise HTTPException(404, "Task not found")

    return SegmentationStatusResponse(
        task_id=task.id,
        status=task.status,
        progress=task.progress,
        message=task.message,
        elapsed_seconds=task.elapsed,
        result=task.result,
        error=task.error,
        error_code=task.error_code,
    )


@router.post("/cancel/{task_id}")
async def cancel_segmentation(task_id: str):
    queue = get_task_queue()
    cancelled = queue.cancel_task(task_id)
    return {"cancelled": cancelled}

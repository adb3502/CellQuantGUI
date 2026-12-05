"""Pydantic schemas for segmentation endpoints."""

from pydantic import BaseModel
from typing import Dict, List, Literal, Optional


class ConditionOverride(BaseModel):
    """Per-condition parameter overrides."""
    diameter: Optional[float] = None
    flow_threshold: Optional[float] = None
    cellprob_threshold: Optional[float] = None
    min_size: Optional[int] = None
    segmentation_suffixes: Optional[List[str]] = None
    model_type: Optional[str] = None
    pre_smooth_sigma: Optional[float] = None


class SegmentationRequest(BaseModel):
    session_id: str
    model_type: str = "cpsam"
    diameter: Optional[float] = 30.0
    flow_threshold: float = 0.4
    cellprob_threshold: float = 0.0
    min_size: int = 15
    channels: List[int] = [0, 0]
    use_gpu: bool = True
    # Accepted from older clients and ignored: the worker segments one image
    # at a time, so this never changed a run. The app no longer offers it.
    batch_size: int = 4
    skip_existing: bool = False
    custom_model_path: Optional[str] = None
    segmentation_suffixes: Optional[List[str]] = None
    condition_overrides: Optional[Dict[str, ConditionOverride]] = None
    # What to do, for this run only, with images whose masks were edited in
    # the editor. None: answer 409 listing them when there are any.
    edited: Optional[Literal["overwrite", "skip"]] = None


class SegmentationStatusResponse(BaseModel):
    task_id: str
    status: str
    progress: float
    message: str
    elapsed_seconds: float = 0.0
    result: Optional[dict] = None
    # Why the task failed, as one plain sentence (the traceback is in the engine
    # log). Without it a client that missed the websocket event has no way to
    # learn why the task failed.
    error: Optional[str] = None
    # "gpu": the GPU failed and the page offers the CPU; "memory"; or None.
    error_code: Optional[str] = None


class TaskResponse(BaseModel):
    task_id: str
    status: str = "submitted"


class ConditionMaskStatus(BaseModel):
    name: str
    mask_count: int
    base_names: List[str]


class MaskStatusResponse(BaseModel):
    conditions: List[ConditionMaskStatus]
    total_masks: int
    expected_total: int
    is_complete: bool
    has_results: bool = False
    results_n_cells: int = 0
    has_nuclear: bool = False

"""Schemas for the ROI editor endpoints."""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel


class EditorChannel(BaseModel):
    name: str
    source_path: str
    dtype: str  # "u16" | "f32"
    pyramid_dir: str
    levels: int
    display_min: float
    display_max: float
    plane_min: float
    plane_max: float


class MaskFingerprint(BaseModel):
    size: int
    mtime_ns: int


class PrepareResponse(BaseModel):
    width: int
    height: int
    kind: str
    editable: bool
    view_only_reason: Optional[str] = None
    available_kinds: List[str]
    login: str
    mask_path: str
    mask_exists: bool
    mask_fingerprint: Optional[MaskFingerprint] = None
    journal_path: Optional[str] = None
    roiset_path: Optional[str] = None
    fiji_image_path: Optional[str] = None
    staged_dir: str
    channels: List[EditorChannel]


class CommitRequest(BaseModel):
    condition: str
    base_name: str
    kind: Literal["cell", "nuclear", "video", "tracked"]
    # ".<mask file name>.cq-<pid>-<16 hex>.tmp", in the mask's own folder.
    tmp_name: str
    # The mask file the editor opened; None when there was none.
    base_fingerprint: Optional[MaskFingerprint] = None
    # Replace the mask even if it changed since (the person chose "Keep my edits").
    force: bool = False


class CommitResponse(BaseModel):
    fingerprint: MaskFingerprint
    n_cells: int
    saved_at: str


class CellFlagsResponse(BaseModel):
    # The image has result rows.
    quantified: bool
    # Its masks were edited since quantification (or a save is pending).
    stale: bool
    # cell id -> ["outlier:<x>", ...] or ["qc_rejected"]; JSON keys are strings.
    flags: Dict[int, List[str]]
    # The project has CTCF results at all: an image without rows in a quantified
    # project may have had every cell rejected by QC (nothing records which).
    project_quantified: bool
    # "ctcf", "other" (results without CTCF columns: Nellie's alone) or None.
    results_source: Optional[str] = None
    # The saved mask is newer than the results (or they cannot be dated): stale.
    results_older_than_mask: bool = False

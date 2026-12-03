"""Schemas for the ROI editor endpoints."""

from typing import Annotated, List, Literal, Optional

from pydantic import BaseModel, Field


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


class OpRequest(BaseModel):
    """A Mask-menu operation on the committed mask of one image."""
    condition: str
    base_name: str
    kind: Literal["cell", "nuclear", "video", "tracked"]
    op: Literal["dilate", "erode", "smooth", "fill_holes", "clean_small"]
    # The cells to act on; empty means every cell.
    cell_ids: List[Annotated[int, Field(ge=1, le=2**31 - 1)]] = Field(default_factory=list, max_length=5_000_000)
    iterations: int = Field(1, ge=1, le=100)
    sigma: float = Field(1.0, gt=0, le=20, allow_inf_nan=False)
    max_hole_size: Optional[int] = Field(None, ge=0, le=1_000_000_000)
    min_size: int = Field(50, ge=0, le=1_000_000_000)
    # The mask file the editor's store is reading; the op runs on exactly that file.
    fingerprint: MaskFingerprint


class OpResponse(BaseModel):
    # ``<uuid>.npy`` in the per-user staged folder: the whole mask after the op.
    staged_path: str


class StaleImage(BaseModel):
    condition: str
    base_name: str
    kinds: List[Literal["cell", "nuclear"]]


class StaleVideo(BaseModel):
    condition: str
    base_name: str


class StaleResponse(BaseModel):
    """Results out of date after mask edits, and what an update can do."""
    ctcf: List[StaleImage]
    video: List[StaleVideo]
    # partial: only the stale images are recomputed; full: every image, with
    # the recorded settings; unavailable: no run recorded its settings.
    ctcf_update: Literal["partial", "full", "unavailable"]
    video_update: Literal["partial", "full", "unavailable"]
    # Set while which masks were edited is unknown (a corrupt state file was
    # set aside and nobody has checked yet): every image with a mask is listed.
    edits_unknown: Optional["EditsUnknown"] = None


class EditsUnknown(BaseModel):
    since: Optional[str] = None
    set_aside: List[str] = []


class EditsUnknownCleared(BaseModel):
    renamed: List[str]


StaleResponse.model_rebuild()

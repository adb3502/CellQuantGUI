"""Schemas for the ROI editor endpoints."""

from typing import List, Optional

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

"""Pydantic schemas for mask editing endpoints."""

from pydantic import BaseModel, Field
from typing import List, Optional


class DeleteCellRequest(BaseModel):
    cell_id: int


class MergeCellsRequest(BaseModel):
    cell_ids: List[int]


class AddCellPolygonRequest(BaseModel):
    polygon_coords: List[List[float]]  # [[row, col], ...]
    overwrite: bool = False


class AddCellFloodRequest(BaseModel):
    row: int
    col: int
    threshold: float = 0.3


class DilateCellsRequest(BaseModel):
    cell_ids: List[int]
    iterations: int = Field(1, ge=1, le=100)


class ErodeCellsRequest(BaseModel):
    cell_ids: List[int]
    iterations: int = Field(1, ge=1, le=100)


class SmoothRequest(BaseModel):
    cell_ids: Optional[List[int]] = None
    sigma: float = Field(1.0, gt=0, le=20, allow_inf_nan=False)


class FillHolesRequest(BaseModel):
    max_hole_size: Optional[int] = Field(None, ge=0, le=1_000_000_000)


class CleanSmallRequest(BaseModel):
    min_size: int = Field(50, ge=0, le=1_000_000_000)


class MaskStatsResponse(BaseModel):
    n_cells: int
    min_area: float
    max_area: float
    mean_area: float


class MaskEditResponse(BaseModel):
    success: bool
    n_cells: int

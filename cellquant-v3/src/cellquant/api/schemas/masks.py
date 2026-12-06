"""Pydantic schemas for the mask read endpoints."""

from pydantic import BaseModel


class MaskStatsResponse(BaseModel):
    n_cells: int
    min_area: float
    max_area: float
    mean_area: float

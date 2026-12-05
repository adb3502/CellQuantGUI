"""Pydantic schemas for quantification endpoints."""

from pydantic import BaseModel
from typing import Dict, List, Literal, Optional


class QCFilterParams(BaseModel):
    """Post-segmentation quality-control filter settings.

    The area (IQR) filter and each shape filter have a value and a ``use_*``
    flag carrying the checkbox:
    a ticked filter applies at its value, whatever that value is. Requests
    without the flags (older clients) keep their old meaning; see
    ``cellquant.tasks.worker.qc_config_from_request``.
    """

    enabled: bool = True
    remove_border_objects: bool = True
    min_area: Optional[int] = None
    max_area: Optional[int] = None
    area_iqr_factor: Optional[float] = 1.5
    min_solidity: Optional[float] = None
    max_eccentricity: Optional[float] = None
    min_circularity: Optional[float] = None
    max_aspect_ratio: Optional[float] = None
    use_area_iqr: Optional[bool] = None
    use_solidity: Optional[bool] = None
    use_eccentricity: Optional[bool] = None
    use_circularity: Optional[bool] = None
    use_aspect_ratio: Optional[bool] = None


class JC1Params(BaseModel):
    """JC-1 mitochondrial membrane potential ratio settings."""

    enabled: bool = False
    red_marker: str = "JC1_Red"
    green_marker: str = "JC1_Green"
    min_area: int = 50
    require_positive: bool = True


class QuantificationRequest(BaseModel):
    session_id: str
    background_method: str = "auto"
    marker_suffixes: List[str] = []
    marker_names: List[str] = []
    mitochondrial_markers: List[str] = []
    qc_filters: QCFilterParams = QCFilterParams()
    jc1: JC1Params = JC1Params()
    negative_control_path: Optional[str] = None
    manual_background_value: Optional[float] = None
    outlier_threshold: float = 3.5
    use_gpu: bool = True
    # Markers (names from marker_names) also measured inside the nucleus /
    # in the cytoplasm. Omitted or empty: none (older clients unchanged).
    nuclear_quant_markers: List[str] = []
    cyto_quant_markers: List[str] = []
    # Which pixels may be background: "all_objects" = away from every
    # segmented object, kept or removed by edge removal / QC (what the app
    # sends); "kept_cells" = away from the kept cells only. Omitted: the old
    # rule, "kept_cells", and the request's recorded settings stay as before.
    background_scope: Optional[Literal["all_objects", "kept_cells"]] = None


class UpdateRequest(BaseModel):
    """Bring results up to date after mask edits, with the last run's settings."""

    session_id: str


class QuantificationResultRow(BaseModel):
    condition: str
    image_set: str
    cell_id: int
    area: float
    markers: Dict[str, float]


class ResultsPageResponse(BaseModel):
    page: int
    per_page: int
    total_rows: int
    total_pages: int
    columns: List[str]
    data: List[dict]


class ResultsViewResponse(ResultsPageResponse):
    """A page of the sorted/filtered view: rows in view order, with their table positions."""
    row_ids: List[int]
    unfiltered_rows: int
    version: str


class SummaryStatsResponse(BaseModel):
    total_cells: int
    n_conditions: int
    n_image_sets: int
    per_condition: List[dict]


class QCSummaryResponse(BaseModel):
    """Hierarchical summary (cells → FOVs → conditions)."""

    summary: List[dict]
    fov_data: List[dict]


class StatisticsMeasurement(BaseModel):
    """One results column, or a ratio of two (the JC-1 red / green CTCF ratio)."""

    column: Optional[str] = None
    numerator: Optional[str] = None
    denominator: Optional[str] = None


class StatisticsRequest(BaseModel):
    """The cells of a Results figure and how to compare its conditions.

    ``exclude_zeros`` and ``positive_only`` are the figure's "No zeros" and log axis; the
    statistics then use exactly the cells the figure draws (``cellquant.core.stats.selection``).
    """

    measurement: StatisticsMeasurement = StatisticsMeasurement()
    exclude_zeros: bool = False
    positive_only: bool = False
    order: List[str] = []
    reference: Optional[str] = None
    field_value: Literal["median", "mean"] = "median"
    adjust: Literal["bonferroni", "holm"] = "bonferroni"

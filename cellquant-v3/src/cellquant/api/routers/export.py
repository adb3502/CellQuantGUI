"""Export endpoints for CSV, Excel, ROIs."""

import time
import pandas as pd
from pathlib import Path
from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse

from cellquant.api.dependencies import get_session
from cellquant.api.schemas.quantification import StatisticsRequest
from cellquant.api.statistics import export_measurements, statistics_for
from cellquant.core.stats.tables import statistics_csv_frame, statistics_sheets

router = APIRouter(prefix="/export", tags=["export"])


def _filter_outliers(df, include_outliers: bool):
    """Remove rows flagged as outliers unless include_outliers is True."""
    if include_outliers:
        return df
    outlier_cols = [c for c in df.columns if c.startswith("is_outlier_")]
    if not outlier_cols:
        return df
    mask = df[outlier_cols].any(axis=1)
    return df[~mask]


@router.post("/csv/{session_id}")
async def export_csv(session_id: str, include_outliers: bool = False):
    """Export results as CSV."""
    session = get_session(session_id)

    if session.results_df is None:
        session.load_results()
    if session.results_df is None or len(session.results_df) == 0:
        raise HTTPException(404, "No results to export")

    export_dir = session.get_export_dir()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = export_dir / f"ctcf_results_{timestamp}.csv"
    _filter_outliers(session.results_df, include_outliers).to_csv(csv_path, index=False)

    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename=csv_path.name,
    )


@router.post("/excel/{session_id}")
async def export_excel(session_id: str, include_outliers: bool = False,
                       statistics: StatisticsRequest | None = Body(None)):
    """Export results as Excel: the results sheet, then "Summary by condition", "Statistics
    (cells)" and "Statistics (fields)" (and "Statistics (replicates)" when the results have a
    replicate column). The statistics use the cells the Results figure draws (every cell,
    flagged ones included, with the figure's filters when ``statistics`` is sent), whatever
    ``include_outliers`` says about the results sheet."""
    session = get_session(session_id)

    if session.results_df is None:
        session.load_results()
    if session.results_df is None or len(session.results_df) == 0:
        raise HTTPException(404, "No results to export")

    export_dir = session.get_export_dir()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    xlsx_path = export_dir / f"ctcf_results_{timestamp}.xlsx"
    try:
        import openpyxl  # noqa: F401  (pandas' xlsx writer; declared in pyproject and engine-requirements)
    except ImportError as exc:
        # A broken installation: say so plainly (the page shows this sentence), with the way out.
        raise HTTPException(503, "Excel export is not available in this installation (its Excel writer, openpyxl, "
                                 "is missing). Export as CSV instead, or reinstall CellQuant.") from exc
    sheets = statistics_sheets(export_measurements(session.results_df, statistics))
    write_excel_text_safe(_filter_outliers(session.results_df, include_outliers), xlsx_path, extra=sheets)

    return FileResponse(
        xlsx_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=xlsx_path.name,
    )


def write_excel_text_safe(df, path, extra: dict | None = None) -> None:
    """``df.to_excel(path, index=False)``, except that text is always stored as text.

    openpyxl stores a string starting with "=" as a formula, so a condition or image name
    such as "=HYPERLINK(...)" would run when the file is opened. The results hold no
    formulas, so every formula cell came from text: store it as a string (the shown value
    and every number are unchanged).
    """
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
        for name, sheet in (extra or {}).items():
            sheet.to_excel(writer, sheet_name=name, index=False)
        for sheet in writer.sheets.values():
            for row in sheet.iter_rows():
                for cell in row:
                    if cell.data_type == "f":
                        cell.data_type = "s"


@router.post("/statistics/{session_id}")
async def export_statistics(session_id: str, req: StatisticsRequest):
    """The statistics of a Results figure as one CSV table: the summary by condition and the
    statistics at every level, a "Table" column naming the section of each row."""
    session = get_session(session_id)
    if session.results_df is None:
        session.load_results()
    if session.results_df is None or len(session.results_df) == 0:
        raise HTTPException(404, "No results to export")
    result = statistics_for(session.results_df, req)
    export_dir = session.get_export_dir()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = export_dir / f"statistics_{timestamp}.csv"
    statistics_csv_frame([(result["measurement"], result)]).to_csv(csv_path, index=False)
    return FileResponse(csv_path, media_type="text/csv", filename=csv_path.name)


@router.post("/rois/{session_id}/{condition}/{base_name}")
async def export_rois(session_id: str, condition: str, base_name: str):
    """Export ROIs as ImageJ-compatible zip."""
    session = get_session(session_id)

    # Get masks
    import numpy as np
    masks = None
    if condition in session.masks and base_name in session.masks[condition]:
        masks = session.masks[condition][base_name]
    else:
        mask_path = session.get_mask_path(condition, base_name)
        if mask_path.exists():
            masks = np.load(mask_path)

    if masks is None:
        raise HTTPException(404, "No masks found")

    from cellquant.core.io.roi_export import save_rois_imagej

    export_dir = session.get_export_dir()
    roi_path = export_dir / f"{base_name}_rois.zip"
    save_rois_imagej(masks, roi_path)

    return FileResponse(
        roi_path,
        media_type="application/zip",
        filename=roi_path.name,
    )

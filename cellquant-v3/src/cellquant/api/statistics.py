"""The statistics of a Results figure, from the session's results table (shared by the
statistics endpoint and the CSV and Excel exports)."""
from __future__ import annotations

import pandas as pd
from fastapi import HTTPException

from cellquant.api.schemas.quantification import StatisticsMeasurement, StatisticsRequest
from cellquant.core.stats import Measurement, compare_conditions, select_cells
from cellquant.core.stats.selection import SelectionError


def measurement_of(m: StatisticsMeasurement) -> Measurement:
    if m.numerator or m.denominator:
        if not (m.numerator and m.denominator):
            raise HTTPException(422, "A ratio needs a numerator and a denominator column")
        return Measurement(numerator=m.numerator, denominator=m.denominator)
    if not m.column:
        raise HTTPException(422, "Name a measurement column")
    return Measurement(column=m.column)


def statistics_for(df: pd.DataFrame, req: StatisticsRequest, measurement: Measurement | None = None) -> dict:
    meas = measurement or measurement_of(req.measurement)
    try:
        cells = select_cells(df, meas, exclude_zeros=req.exclude_zeros, positive_only=req.positive_only)
    except SelectionError as exc:
        raise HTTPException(422, str(exc)) from exc
    result = compare_conditions(cells, order=req.order, reference=req.reference,
                                field_value=req.field_value, adjust=req.adjust)
    result["measurement"] = meas.label()
    result["filters"] = {"exclude_zeros": req.exclude_zeros, "positive_only": req.positive_only}
    return result


def export_measurements(df: pd.DataFrame, req: StatisticsRequest | None) -> list[tuple[str, dict]]:
    """The figure's measurement first (when one is given), then every other CTCF column with the
    same filters, reference and choices, so the workbook covers all markers."""
    req = req or StatisticsRequest(measurement=StatisticsMeasurement(column=None))
    out: list[tuple[str, dict]] = []
    first = None
    if req.measurement.column or req.measurement.numerator:
        first = measurement_of(req.measurement)
        out.append((first.label(), statistics_for(df, req, first)))
    for col in [c for c in df.columns if str(c).endswith("_CTCF")]:
        if first is not None and not first.is_ratio and first.column == col:
            continue
        m = Measurement(column=col)
        out.append((m.label(), statistics_for(df, req, m)))
    return out

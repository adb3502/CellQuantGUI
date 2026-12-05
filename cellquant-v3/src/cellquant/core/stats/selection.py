"""The cells a Results figure draws, as the statistics see them.

The Results figure takes every row of the results table (flagged outliers included: flags never
remove a cell from the figure), reads one measurement per cell, and keeps the cells whose value
is a finite number. "No zeros" leaves out values that are exactly 0; a log axis leaves out
values at or below 0. The JC-1 ratio is red / green CTCF and is defined only where both are
above 0. The figure code (frontend ``figure/cells.ts``) applies the same rules, and a shared
fixture (``tests/fixtures/stats_contract.json``) pins the two to the same cells.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# A column naming a level above the field of view (independent experiments, biological
# replicates, days or plates), matched case-insensitively. Results from this version of the
# pipeline have none; a table that carries one gets statistics at that level too.
REPLICATE_COLUMNS = ("BiologicalReplicate", "Biological replicate", "Replicate", "Experiment", "Plate", "Date")


@dataclass(frozen=True)
class Measurement:
    """One results column, or the ratio of two (the JC-1 red / green CTCF ratio)."""

    column: str | None = None
    numerator: str | None = None
    denominator: str | None = None

    @property
    def is_ratio(self) -> bool:
        return self.numerator is not None

    def label(self) -> str:
        if self.is_ratio:
            return f"{self.numerator} / {self.denominator}"
        return str(self.column)

    def columns(self) -> list[str]:
        return [self.numerator, self.denominator] if self.is_ratio else [self.column]


class SelectionError(ValueError):
    """The request names a column the results do not have."""


def replicate_column(df: pd.DataFrame) -> str | None:
    lower = {str(c).lower(): c for c in df.columns}
    for name in REPLICATE_COLUMNS:
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def _numeric(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)


def _text(s: pd.Series) -> pd.Series:
    return s.map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))


def select_cells(df: pd.DataFrame, measurement: Measurement, *, exclude_zeros: bool = False,
                 positive_only: bool = False) -> pd.DataFrame:
    """Columns ``condition``, ``field``, ``value``, ``row`` (position in the results table) and,
    when the results have a replicate column, ``replicate``; one row per cell drawn."""
    missing = [c for c in ["Condition", *measurement.columns()] if c not in df.columns]
    if missing:
        raise SelectionError(f"Unknown column {missing[0]}")
    if measurement.is_ratio:
        red = _numeric(df[measurement.numerator])
        green = _numeric(df[measurement.denominator])
        with np.errstate(divide="ignore", invalid="ignore"):
            value = np.where((green > 0) & (red > 0), red / green, np.nan)
    else:
        value = _numeric(df[measurement.column])
    keep = np.isfinite(value)
    if exclude_zeros:
        keep &= value != 0
    if positive_only:
        keep &= value > 0
    condition = _text(df["Condition"]).to_numpy()
    keep &= condition != ""
    field = _text(df["ImageSet"]).to_numpy() if "ImageSet" in df.columns else np.full(len(df), "")
    out = pd.DataFrame({"condition": condition[keep], "field": field[keep], "value": value[keep],
                        "row": np.flatnonzero(keep)})
    rep = replicate_column(df)
    if rep is not None:
        out["replicate"] = _text(df[rep]).to_numpy()[keep]
    return out

"""Statistics for comparing conditions, at every level of the data.

One source of truth for the numbers the Results panel, its figure brackets and the exports
show. Everything here is pure (arrays and data frames in, plain dicts out) and computed with
scipy or with published closed-form formulas; nothing is approximated without saying so.

- ``descriptive``: per-condition summaries (mean, SD, SEM, median, IQR, 95% CI, CV).
- ``inference``: the tests (Mann-Whitney, Welch's t, Kruskal-Wallis with Dunn's test, Welch's
  ANOVA with Holm-adjusted Welch's t tests) and their effect sizes.
- ``selection``: which cells a figure draws, so the statistics use exactly those cells.
- ``compare``: the comparison of conditions at the cell, field and (when the data has one)
  replicate level, side by side.
- ``tables``: the same results as flat tables for CSV and Excel.
"""
from cellquant.core.stats.compare import compare_conditions
from cellquant.core.stats.selection import Measurement, select_cells

__all__ = ["compare_conditions", "Measurement", "select_cells"]

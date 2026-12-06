"""The FOV summary on the Results page (``hierarchical_summary``): undefined spread is empty."""
import math

import numpy as np
import pandas as pd

from cellquant.core.quantification.outliers import hierarchical_summary, per_fov_aggregation


def frame():
    return pd.DataFrame({
        "Condition": ["A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C"],
        "ImageSet": ["s1", "s1", "s1", "s1", "s1", "s2", "s2", "s1", "s1", "s2", "s2"],
        "Area": [10.0] * 11,
        "X_CTCF": [5.0, 6.0, 7.0, 1.0, 2.0, 3.0, 5.0, -4.0, -2.0, -3.0, -1.0],
        "X_Nuc_CTCF": [1.0, np.nan, np.nan, 2.0, np.nan, 4.0, 6.0, 1.0, 1.0, 1.0, 1.0],
    })


def row(s, cond, marker):
    return s[(s.Condition == cond) & (s.Marker == marker)].iloc[0]


def test_one_field_has_no_sd_cv_or_sem():
    df = frame()
    s = hierarchical_summary(df, per_fov_aggregation(df))
    a = row(s, "A", "X")
    assert a["N_FOVs"] == 1 and a["mean_of_fov_medians"] == 6.0
    assert all(a[k] is None or math.isnan(a[k]) for k in ("sd_of_fov_medians", "cv_percent", "sem"))
    b = row(s, "B", "X")
    assert b["sd_of_fov_medians"] > 0 and b["sem"] > 0 and b["cv_percent"] > 0


def test_cv_uses_the_size_of_the_mean_like_the_statistics_panel():
    df = frame()
    c = row(hierarchical_summary(df, per_fov_aggregation(df)), "C", "X")
    assert c["mean_of_fov_medians"] == -2.5
    assert c["cv_percent"] == round(100 * np.std([-3.0, -2.0], ddof=1) / 2.5, 1)


def test_region_rows_count_only_cells_with_a_value():
    df = frame()
    s = hierarchical_summary(df, per_fov_aggregation(df))
    assert row(s, "A", "X")["N_cells"] == 3
    assert row(s, "A", "X_Nuc")["N_cells"] == 1
    assert row(s, "B", "X_Nuc")["N_cells"] == 3

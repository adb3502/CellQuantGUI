"""The comparison results as flat tables: a summary by condition and one statistics table per
level, for the CSV statistics export and the extra sheets of the Excel export."""
from __future__ import annotations

import pandas as pd

FAMILY_LABEL = {"nonparametric": "Rank-based", "parametric": "Mean-based"}
LEVEL_SHEET = {"cells": "Statistics (cells)", "fields": "Statistics (fields)", "replicates": "Statistics (replicates)"}
SUMMARY_SHEET = "Summary by condition"

_DESC = (("mean", "mean"), ("sd", "SD"), ("sem", "SEM"), ("median", "median"), ("q1", "Q1"), ("q3", "Q3"),
         ("iqr", "IQR"), ("ci95_low", "95% CI low"), ("ci95_high", "95% CI high"), ("cv_percent", "CV (%)"))


# P values below this underflow in scipy (they come back as 0 or a subnormal number). A P of 0 is
# not a valid value, so the tables write the bound: 1e-300 in the numeric column (an upper bound,
# so the column still sorts and takes -log10) and "< 1e-300" in the "as reported" text column.
P_FLOOR = 1e-300
P_FLOOR_TEXT = "< 1e-300"


def p_number(p):
    return None if p is None else max(float(p), P_FLOOR)


def p_text(p):
    if p is None:
        return ""
    return P_FLOOR_TEXT if p < P_FLOOR else f"{p:.4g}"


def _p_columns(p, p_adj) -> dict:
    return {"P": p_number(p), "P (as reported)": p_text(p),
            "Adjusted P": p_number(p_adj), "Adjusted P (as reported)": p_text(p_adj)}


def summary_frame(result: dict, measurement: str) -> pd.DataFrame:
    word = result["field_value"]
    rows = []
    for s in result["summary"]:
        row = {"Measurement": measurement, "Condition": s["condition"], "Reference": s["condition"] == result["reference"],
               "Cells (n)": s["n_cells"], "Fields (n)": s["n_fields"]}
        if "n_replicates" in s:
            row["Replicates (n)"] = s["n_replicates"]
        for key, label in _DESC:
            row[f"Cells, {label}"] = s["cells"][key]
        row["Field value"] = f"{word} of the field's cells"
        for key, label in _DESC:
            row[f"Field {word}s, {label}"] = s["fields"][key]
        if "replicates" in s:
            for key, label in _DESC:
                row[f"Replicates, {label}"] = s["replicates"][key]
        rows.append(row)
    return pd.DataFrame(rows)


def level_frame(result: dict, level: str, measurement: str) -> pd.DataFrame:
    lv = result["levels"].get(level)
    if lv is None:
        return pd.DataFrame()
    rows = []
    for fam in ("nonparametric", "parametric"):
        r = lv[fam]
        base = {"Measurement": measurement, "Level": level, "Unit": lv["unit"], "Tests": FAMILY_LABEL[fam],
                "Shown by default": fam == lv["default"]}
        notes = list(r["notes"])
        if level == "cells":
            notes.append(result["caution"])
        o = r["omnibus"]
        if o is not None:
            rows.append({**base, "Comparison": "All conditions", "Condition": "", "Reference": "", "Test": o["test"],
                         "Method": o.get("method"), "Statistic": o["statistic_name"], "Value": o["statistic"],
                         "df": o.get("df"), "df2": o.get("df2"), **_p_columns(o["p"], None), "Adjustment": "",
                         "Effect size": o["effect_name"], "Effect size value": o["effect"],
                         "n": sum(s[f"n_{level}"] if f"n_{level}" in s else 0 for s in result["summary"]
                                  if s["condition"] in r["conditions"]),
                         "n reference": None, "Smallest attainable P": o.get("smallest_p"), "Notes": " ".join(notes)})
            notes = []
        for c in r["comparisons"]:
            rows.append({**base, "Comparison": f"{c['condition']} vs {c['reference']}", "Condition": c["condition"],
                         "Reference": c["reference"], "Test": c["test"], "Method": c["method"],
                         "Statistic": c["statistic_name"], "Value": c["statistic"], "df": c["df"], "df2": None,
                         **_p_columns(c["p"], c["p_adjusted"]), "Adjustment": c["adjustment"],
                         "Effect size": c["effect_name"], "Effect size value": c["effect"], "n": c["n"],
                         "n reference": c["n_reference"], "Smallest attainable P": c["smallest_p"],
                         "Notes": " ".join(notes)})
            notes = []
        if notes:
            rows.append({**base, "Comparison": "", "Test": "Not run", "Notes": " ".join(notes)})
    return pd.DataFrame(rows)


def statistics_sheets(results: list[tuple[str, dict]]) -> dict[str, pd.DataFrame]:
    """Sheet name to table, for one or more measurements (stacked, with a Measurement column)."""
    if not results:
        return {}
    sheets = {SUMMARY_SHEET: pd.concat([summary_frame(r, m) for m, r in results], ignore_index=True)}
    for level in ("cells", "fields", "replicates"):
        frames = [level_frame(r, level, m) for m, r in results if level in r["levels"]]
        if frames:
            sheets[LEVEL_SHEET[level]] = pd.concat(frames, ignore_index=True)
    return sheets


def statistics_csv_frame(results: list[tuple[str, dict]]) -> pd.DataFrame:
    """Every sheet in one long table, a "Table" column naming the sheet each row belongs to."""
    parts = [df.assign(Table=name)[["Table", *df.columns]] for name, df in statistics_sheets(results).items() if len(df)]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    for col in out.columns:
        if col.endswith("(n)") or col in ("n", "n reference"):
            out[col] = out[col].astype("Int64")
    return out

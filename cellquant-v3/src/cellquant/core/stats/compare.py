"""Comparing conditions at every level of the data, side by side.

- Cells as the unit: every cell is one value.
- Fields of view as the unit: one value per field (its median, or its mean), so each field
  counts once however many cells it has.
- Replicates as the unit, when the results carry a replicate column: one value per replicate
  (the mean of its field values).

At each level both test families are computed (rank-based and mean-based), so the person can
switch between them without the numbers being recomputed differently, and the exports carry
them all. Which family the figure's brackets use is the person's choice; the defaults are
rank-based for cells (what the figure always used) and mean-based for fields.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cellquant.core.stats.descriptive import describe, num
from cellquant.core.stats.inference import (
    ADJUSTMENTS, adjust_pvalues, dunn_vs_reference, kruskal_wallis, mann_whitney, welch_anova, welch_t,
)

FAMILIES = ("nonparametric", "parametric")
FIELD_VALUES = ("median", "mean")
DEFAULT_FAMILY = {"cells": "nonparametric", "fields": "parametric", "replicates": "parametric"}

UNITS = {"cells": ("cell", "cells"), "fields": ("field", "fields"), "replicates": ("replicate", "replicates")}

CAUTION = (
    "Cells from the same field of view are not independent samples: they share one dish, one "
    "staining and one image. Counting every cell as a separate sample makes P values far smaller "
    "than the experiment supports (pseudoreplication). Cell-level P values show how clearly the "
    "cell distributions differ; for a claim about the conditions, use the field-level P values "
    "or, better, P values from independent experiments."
)


def _pretty_p(p: float) -> str:
    """0.1, 0.05, 0.0079: the P floor in a note, two significant figures."""
    return f"{float(f'{p:.2g}'):g}"


def _names(order: list[str]) -> str:
    return ", ".join(order[:-1]) + (" and " if len(order) > 1 else "") + order[-1] if order else ""


def _adjust_label(adjust: str) -> str:
    return "Bonferroni" if adjust == "bonferroni" else "Holm"


def level_result(groups: dict[str, np.ndarray], order: list[str], reference: str | None, family: str,
                 adjust: str, level: str) -> dict:
    """The tests of one family at one level. ``groups`` maps each condition to its values."""
    one, many = UNITS[level]
    notes: list[str] = []
    small = [c for c in order if groups.get(c) is not None and 0 < len(groups[c]) < 2]
    present = [c for c in order if groups.get(c) is not None and len(groups[c]) >= 2]
    if small:
        notes.append(f"{_names(small)} {'has' if len(small) == 1 else 'have'} fewer than 2 {many}, "
                     f"so {'it is' if len(small) == 1 else 'they are'} left out of the tests at this level.")
    out = {"family": family, "level": level, "unit": one, "available": False, "conditions": present,
           "omnibus": None, "pairwise_test": None, "adjustment": None, "comparisons": [], "notes": notes}
    if len(present) < 2:
        notes.append(f"Tests at this level need at least 2 conditions with 2 or more {many} each.")
        return out
    # A chosen reference that cannot be tested at this level is never replaced by another
    # condition: the comparisons would carry the wrong reference.
    lost_ref = None
    if reference and reference not in groups:
        lost_ref = f"The reference, {reference}, is not one of the conditions here, so nothing is compared with it."
    elif reference and reference not in present:
        lost_ref = f"The reference, {reference}, has fewer than 2 {many}, so nothing is compared with it at this level."
    vals = [groups[c] for c in present]
    k = len(present)

    if k == 2:
        if lost_ref:
            notes.append(lost_ref)
            return out
        out["available"] = True
        ref = reference if reference in present else present[0]
        other = present[1] if ref == present[0] else present[0]
        if not reference:
            notes.append(f"No reference condition is chosen, so {ref} is used as the reference.")
        res = (mann_whitney if family == "nonparametric" else welch_t)(groups[other], groups[ref])
        test = "Mann-Whitney test" if family == "nonparametric" else "Welch's t test"
        out["pairwise_test"] = f"{test}, two-sided"
        out["adjustment"] = "none"
        out["comparisons"].append(_comparison(other, ref, groups, res, test, res["p"], "none"))
        _floor_note(notes, res, other, ref, groups, many, test)
        if res["p"] is None:
            notes.append(f"The {test} could not be computed: the values do not vary.")
        return out

    out["available"] = True
    if family == "nonparametric":
        omni = kruskal_wallis(vals)
        out["omnibus"] = {"test": "Kruskal-Wallis test", **omni}
        if omni["p"] is None:
            notes.append("The Kruskal-Wallis test could not be computed: every value is the same.")
        elif omni.get("smallest_p") is not None and omni["smallest_p"] > 1e-4:
            notes.append(f"With these numbers of {many}, the Kruskal-Wallis test cannot give a P value below "
                         f"{_pretty_p(omni['smallest_p'])}.")
    else:
        omni = welch_anova(vals)
        out["omnibus"] = {"test": "Welch's ANOVA", **omni}
        if omni["p"] is None:
            notes.append("Welch's ANOVA could not be computed: a condition's values do not vary.")

    if reference not in present:
        notes.append(lost_ref or "No reference condition is chosen, so no condition is compared with a reference.")
        return out
    ri = present.index(reference)
    if family == "nonparametric":
        rows = dunn_vs_reference(vals, ri, adjust)
        test = "Dunn's test"
        out["pairwise_test"] = f"Dunn's multiple comparisons test against {reference}, {_adjust_label(adjust)}-adjusted"
        out["adjustment"] = _adjust_label(adjust)
        for r in rows:
            c = present[r["index"]]
            mw = mann_whitney(groups[c], groups[reference])
            r.update(effect_name=mw["effect_name"], effect=mw["effect"], method="normal approximation, tie-corrected",
                     smallest_p=None)
            out["comparisons"].append(_comparison(c, reference, groups, r, test, r["p_adjusted"], _adjust_label(adjust)))
        if min(len(v) for v in vals) < 5:
            notes.append(f"Dunn's test rests on a normal approximation, which is rough with fewer than 5 {many} "
                         "in a condition; treat its P values as approximate.")
    else:
        # Welch's ANOVA allows unequal variances, so the comparisons with the reference must too:
        # Welch's t test for each, Holm-adjusted over the k - 1 comparisons. (Dunnett's test pools
        # the variances; with unequal spreads its familywise error is several times 5 %.)
        test = "Welch's t test"
        out["pairwise_test"] = f"Welch's t tests against {reference}, Holm-adjusted"
        out["adjustment"] = "Holm"
        others = [c for c in present if c != reference]
        res = [welch_t(groups[c], groups[reference]) for c in others]
        ok = [i for i, r in enumerate(res) if r["p"] is not None]
        adj = dict(zip(ok, adjust_pvalues([res[i]["p"] for i in ok], "holm")))
        for i, (c, r) in enumerate(zip(others, res)):
            out["comparisons"].append(_comparison(c, reference, groups, r, test, adj.get(i), "Holm"))
        if len(ok) < len(others):
            notes.append("Welch's t test could not be computed where neither condition's values vary.")
    return out


def _floor_note(notes, res, other, ref, groups, many, test):
    p0 = res.get("smallest_p")
    if p0 is not None and p0 > 1e-4:
        notes.append(f"With {len(groups[other])} and {len(groups[ref])} {many}, a two-sided {test} cannot give "
                     f"a P value below {_pretty_p(p0)}.")


def _comparison(cond: str, ref: str, groups, res: dict, test: str, p_bracket, adjustment: str) -> dict:
    return {
        "condition": cond,
        "reference": ref,
        "n": int(len(groups[cond])),
        "n_reference": int(len(groups[ref])),
        "test": test,
        "method": res.get("method"),
        "statistic_name": res.get("statistic_name"),
        "statistic": num(res.get("statistic")),
        "df": num(res.get("df")),
        "p": num(res.get("p")) if res.get("p") is not None else None,
        "p_adjusted": num(p_bracket),
        "adjustment": adjustment,
        "effect_name": res.get("effect_name"),
        "effect": num(res.get("effect")),
        "smallest_p": num(res.get("smallest_p")),
    }


def _clean(d):
    if isinstance(d, dict):
        return {k: _clean(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_clean(v) for v in d]
    if isinstance(d, (float, np.floating)):
        return num(d)
    if isinstance(d, np.integer):
        return int(d)
    return d


def field_values(cells: pd.DataFrame, field_value: str) -> pd.DataFrame:
    """One value per (condition, field): the median or mean of its cells, with its cell count."""
    g = cells.groupby(["condition", "field"], sort=False)["value"]
    agg = g.median() if field_value == "median" else g.mean()
    out = agg.rename("value").reset_index()
    out["n_cells"] = g.size().to_numpy()
    if "replicate" in cells.columns:
        out["replicate"] = cells.groupby(["condition", "field"], sort=False)["replicate"].first().to_numpy()
    return out


def compare_conditions(cells: pd.DataFrame, *, order: list[str] | None = None, reference: str | None = None,
                       field_value: str = "median", adjust: str = "bonferroni") -> dict:
    """Every statistic at every level for the cells of a figure (``selection.select_cells``)."""
    if field_value not in FIELD_VALUES:
        raise ValueError(f"Unknown field value {field_value}")
    if adjust not in ADJUSTMENTS:
        raise ValueError(f"Unknown adjustment {adjust}")
    seen = list(dict.fromkeys(cells["condition"].tolist()))
    order = [c for c in (order or []) if c in seen] + [c for c in seen if c not in (order or [])]
    reference = reference if reference else None

    fields = field_values(cells, field_value)
    levels_data = {
        "cells": {c: cells.loc[cells["condition"] == c, "value"].to_numpy(float) for c in order},
        "fields": {c: fields.loc[fields["condition"] == c, "value"].to_numpy(float) for c in order},
    }
    rep_col = "replicate" in cells.columns
    if rep_col:
        reps = fields.groupby(["condition", "replicate"], sort=False)["value"].mean().reset_index()
        levels_data["replicates"] = {c: reps.loc[reps["condition"] == c, "value"].to_numpy(float) for c in order}

    summary = []
    for c in order:
        row = {"condition": c, "n_cells": int(len(levels_data["cells"][c])),
               "n_fields": int(len(levels_data["fields"][c])),
               "cells": describe(levels_data["cells"][c]), "fields": describe(levels_data["fields"][c])}
        if rep_col:
            row["n_replicates"] = int(len(levels_data["replicates"][c]))
            row["replicates"] = describe(levels_data["replicates"][c])
        summary.append(row)

    levels = {}
    for level, groups in levels_data.items():
        levels[level] = {"unit": UNITS[level][0], "default": DEFAULT_FAMILY[level],
                         **{fam: level_result(groups, order, reference, fam, adjust, level) for fam in FAMILIES}}

    word = "median" if field_value == "median" else "mean"
    if rep_col:
        rep_note = ("The results have a replicate column, so statistics are also given with each replicate as "
                    "one value (the mean of its field " + word + "s).")
    else:
        rep_note = ("These results record conditions, fields of view and cells only, with no column for "
                    "independent experiments or biological replicates, so no replicate-level statistics "
                    "are given.")
    return _clean({
        "order": order,
        "reference": reference if reference in order else None,
        "field_value": field_value,
        "adjust": adjust,
        "n_cells": int(len(cells)),
        "n_fields": int(len(fields)),
        "summary": summary,
        "levels": levels,
        "has_replicates": rep_col,
        "replicate_note": rep_note,
        "caution": CAUTION,
    })


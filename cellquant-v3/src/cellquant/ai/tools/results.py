"""``get_results_summary``: what the results table says, computed by the engine.

The model never gets the table. It gets, per condition and marker, the
numbers a biologist would quote (n, mean, median, SD, SEM, CV, 10th and 90th
percentiles), outlier counts and fractions, background methods per image
and how many fell back to a low-confidence estimate, the JC-1 ratio, cells
the QC filters rejected in the last run, edited-but-not-requantified image
sets, and a bounded sample of flagged cells to look at. Every number is
rounded to 4 significant figures and the payload is capped at
``MAX_PAYLOAD_CHARS``.

The rules the prompt states rely on this payload carrying every number the
assistant may quote: no statistic is to be computed in prose, and CellQuant
computes no significance test (``statistics`` says so). Conditions with fewer
than ``MIN_CELLS_FOR_COMPARISON`` cells are flagged ``too_few_cells``.

``methods`` holds only what the runs recorded: the run record
(``results/analysis_runs.json``, read by ``runrecord.py``: the models actually
used, QC filters, counts, background, markers, ...) when it is readable, the
background methods in the table, and the QC rejections; otherwise it says the
run record is unavailable and why. Mito-corrected results are counted
(``mito_corrected`` column).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from cellquant.ai.tools import ToolContext, ToolError, ToolOutput, register
from cellquant.ai.tools.context import conditions_of

MAX_CONDITIONS = 50
MAX_MARKERS = 20
MAX_PAYLOAD_CHARS = 20_000
MAX_EXAMPLES = 5
MAX_METHODS = 20
MAX_NAMED = 50  # per-condition counts in a mapping
MIN_CELLS_FOR_COMPARISON = 30
FALLBACK_SUFFIX = "_fallback_p1"
STATISTICS_NOTE = ("CellQuant computes no significance test (no p-values). These are descriptive numbers only; "
                   "a difference between conditions is not shown to be significant by them.")
NOT_RECORDED = ("The run record is unavailable, so the segmentation model and the settings actually used are "
                "not recorded. The settings on screen may differ from those used. In this version every model "
                "choice loads Cellpose-SAM (see the knowledge base).")


class PayloadTooLarge(RuntimeError):
    """The payload could not be brought under ``MAX_PAYLOAD_CHARS``: never sent."""


def _first(mapping: dict, n: int) -> dict:
    return dict(list(mapping.items())[:n])


def _size(out: dict) -> int:
    return len(json.dumps(out, ensure_ascii=False))


def _fit(out: dict) -> dict:
    """Drop variable-size parts until the payload fits; raise if it still does not."""
    while _size(out) > MAX_PAYLOAD_CHARS and out["per_condition"]:
        out["per_condition"].pop()
        out["truncated"] = True
    for key in ("outlier_examples", "background_methods_per_image", "low_confidence_background",
                "edited_since_quantification"):
        if _size(out) <= MAX_PAYLOAD_CHARS:
            break
        if key in out:
            out[key] = {"omitted": "too large"} if isinstance(out[key], dict) else []
            out["truncated"] = True
    if _size(out) > MAX_PAYLOAD_CHARS and out["methods"].get("run_record", {}).get("available"):
        out["methods"]["run_record"] = {"available": False, "reason": "run record too large"}
        out["truncated"] = True
    if _size(out) > MAX_PAYLOAD_CHARS:
        raise PayloadTooLarge(f"results summary of {_size(out)} characters")
    return out


def sig4(x) -> float | None:
    """``x`` rounded to 4 significant figures; ``None`` if not a finite number."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return float(f"{f:.4g}")


def _describe(series) -> dict:
    s = series.dropna()
    n = int(len(s))
    if n == 0:
        return {"n": 0}
    mean = float(s.mean())
    sd = float(s.std()) if n > 1 else None
    out = {"n": n, "mean": sig4(mean), "median": sig4(s.median()), "sd": sig4(sd),
           "sem": sig4(sd / math.sqrt(n)) if sd is not None else None,
           "cv": sig4(sd / mean) if sd is not None and mean else None,
           "p10": sig4(s.quantile(0.10)), "p90": sig4(s.quantile(0.90))}
    return out


def _per_image(df):
    return df.drop_duplicates(["Condition", "ImageSet"]) if "ImageSet" in df.columns else df


def summarise(df, editor_stale: dict | None = None, qc_rejected: int | None = None,
              run_record: dict | None = None) -> dict:
    """The payload for one results table (already filtered to a condition, if asked)."""
    markers = sorted(str(c)[:-5] for c in df.columns if str(c).endswith("_CTCF"))[:MAX_MARKERS]
    flags = sorted(c for c in df.columns if str(c).startswith("is_outlier_"))
    conds = sorted(df["Condition"].unique(), key=str)
    rows = []
    for c in conds[:MAX_CONDITIONS]:
        g = df[df["Condition"] == c]
        n = int(len(g))
        row: dict = {"condition": str(c), "cells": n, "too_few_cells": n < MIN_CELLS_FOR_COMPARISON,
                     "image_sets": int(g["ImageSet"].nunique()) if "ImageSet" in g.columns else None,
                     "ctcf": {m: _describe(g[f"{m}_CTCF"]) for m in markers}}
        if "Area" in g.columns:
            row["area"] = _describe(g["Area"])
        if flags:
            counts = {f[len("is_outlier_"):]: int(g[f].fillna(False).astype(bool).sum()) for f in flags}
            row["outliers"] = counts
            row["outlier_fraction"] = {k: sig4(v / n) if n else None for k, v in counts.items()}
        if "JC1_Ratio" in g.columns:
            jc = g["JC1_Ratio"].dropna()
            row["jc1_ratio"] = {"n": int(len(jc)), "median": sig4(jc.median()) if len(jc) else None,
                                "mean": sig4(jc.mean()) if len(jc) else None}
        rows.append(row)
    out: dict = {
        "has_results": True,
        "total_cells": int(len(df)),
        "n_conditions": len(conds),
        "markers": markers,
        "min_cells_for_comparison": MIN_CELLS_FOR_COMPARISON,
        "statistics": STATISTICS_NOTE,
        "per_condition": rows,
        "truncated": len(conds) > MAX_CONDITIONS,
    }
    if flags:
        any_flag = df[flags].fillna(False).astype(bool).any(axis=1)
        out["cells_flagged_any"] = int(any_flag.sum())
        examples = []
        for _, r in df[any_flag].head(MAX_EXAMPLES).iterrows():
            examples.append({"condition": str(r["Condition"]), "image_set": str(r.get("ImageSet", "")),
                             "cell_id": int(r["CellID"]) if "CellID" in r and r["CellID"] == r["CellID"] else None,
                             "flags": [f[len("is_outlier_"):] for f in flags if bool(r[f])]})
        out["outlier_examples"] = examples
    methods_used: list[str] = []
    if "background_method" in df.columns:
        per_image = _per_image(df)
        counts = per_image["background_method"].astype(str).value_counts()
        out["background_methods_per_image"] = {str(k)[:120]: int(v) for k, v in counts.head(MAX_METHODS).items()}
        low = per_image[per_image["background_method"].astype(str).str.endswith(FALLBACK_SUFFIX)]
        out["low_confidence_background"] = {
            "images": int(len(low)),
            "by_condition": _first({str(k): int(v) for k, v in low["Condition"].value_counts().sort_index().items()},
                                   MAX_NAMED)}
        methods_used = sorted(str(m)[:120] for m in counts.index[:MAX_METHODS])
    if qc_rejected is not None:
        out["qc_rejected"] = int(qc_rejected)
    if editor_stale is not None:
        out["edited_since_quantification"] = {**editor_stale,
                                               "by_condition": _first(editor_stale.get("by_condition") or {},
                                                                      MAX_NAMED)}
    if "mito_corrected" in df.columns:
        out["mito_corrected_cells"] = int(df["mito_corrected"].fillna(False).astype(bool).sum())
    record = run_record if run_record is not None else {"available": False, "reason": "not read"}
    out["methods"] = {"run_record": record, "background_methods_used": methods_used,
                      "qc_rejected_in_last_run": qc_rejected,
                      "note": None if record.get("available") else NOT_RECORDED}
    return _fit(out)


def _editor_stale(session, conditions: set[str] | None) -> dict | None:
    """Image sets edited in the editor since they were quantified; ``None`` if unknown."""
    try:
        from cellquant.editor.state import load_state
    except ImportError:
        return None
    try:
        state = load_state(session)
    except Exception:
        return None
    if not state.stale and not (Path(session.directory) / "editor" / "state.json").is_file():
        return None
    seen: set[tuple[str, str]] = set()
    for by_cond in state.stale.values():
        if isinstance(by_cond, dict):
            for c, bases in by_cond.items():
                if isinstance(bases, dict) and (conditions is None or c in conditions):
                    seen.update((str(c), str(b)) for b in bases)
    by_condition: dict[str, int] = {}
    for c, _ in sorted(seen):
        by_condition[c] = by_condition.get(c, 0) + 1
    return {"image_sets": len(seen), "by_condition": by_condition}


def read_results(session):
    """The results table, from memory or from disk, without changing the session."""
    df = getattr(session, "results_df", None)
    if df is not None:
        return df
    path = Path(session.directory) / "results" / "ctcf_results.parquet"
    if not path.exists():
        return None
    import pandas as pd

    return pd.read_parquet(path)


class ResultsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    condition: Optional[str] = Field(default=None, max_length=300)


@register("get_results_summary", "Summary statistics of the quantification results, computed by CellQuant: per "
          "condition and marker the cell count, mean, median, SD, SEM, CV and 10th/90th percentiles of CTCF; "
          "outlier counts; background methods and low-confidence fallbacks; JC-1 ratio; QC rejections; image "
          "sets edited since quantification; what the run recorded for a methods section. Quote only these "
          "numbers.", ResultsInput, "read")
async def get_results_summary(ctx: ToolContext, args: ResultsInput) -> ToolOutput:
    import anyio

    s = ctx.session
    if s is None:
        return ToolOutput({"has_experiment": False})
    if args.condition is not None and args.condition not in conditions_of(s):
        raise ToolError("condition is not a condition of the open experiment")
    latest = getattr(ctx.queue, "latest_result", None)
    result = latest(s.id, "quantification") if callable(latest) else None
    qc_rejected = result.get("qc_rejected") if isinstance(result, dict) else None
    if not isinstance(qc_rejected, int) or isinstance(qc_rejected, bool):
        qc_rejected = None

    def work():
        df = read_results(s)
        if df is None or len(df) == 0 or "Condition" not in df.columns:
            return {"has_results": False}
        if args.condition is not None:
            df = df[df["Condition"] == args.condition]
        only = {args.condition} if args.condition is not None else None
        from cellquant.ai.tools.runrecord import read_run_record

        return summarise(df, _editor_stale(s, only), qc_rejected, read_run_record(Path(s.directory)))

    return ToolOutput(await anyio.to_thread.run_sync(work), categories={"results_numbers", "names"})

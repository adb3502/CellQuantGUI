"""Sorted and filtered views of a results table, for the Results workspace's virtual table.

Read-only: nothing here changes a value or the exports. The page endpoint uses
``results_order`` to pick which rows a page shows, and ``results_version`` to tell the
table that the results were replaced (so it never mixes rows of two versions).
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

FlagOp = Literal["ge", "le", "eq", "is_true", "is_false"]
OPS: tuple[str, ...] = ("ge", "le", "eq", "is_true", "is_false")
FLAG_EXACT = frozenset({"is_saturated", "is_dim", "low_confidence_background"})
# Flags whose exception is False: no nucleus found, so the cell's nucleus / cytoplasm values are empty.
FLAG_WHEN_FALSE = frozenset({"has_nucleus"})
CACHE_PER_SESSION = 8


def is_flag_column(col: str) -> bool:
    """The page's flag rule: a row is flagged when any of these columns is true
    (``has_nucleus``: when it is false)."""
    return col.startswith("is_outlier_") or col in FLAG_EXACT or col in FLAG_WHEN_FALSE


@dataclass(frozen=True)
class Filter:
    col: str
    op: FlagOp
    value: float | str | None = None


class ViewError(ValueError):
    """A request names a column or an operation the table does not have."""


def parse_filters(raw: str | None) -> list[Filter]:
    """`filters` query parameter: a JSON list of {col, op, value}."""
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ViewError(f"Filters are not valid JSON: {exc.msg}") from exc
    if not isinstance(items, list):
        raise ViewError("Filters must be a list")
    out = []
    for it in items:
        if not isinstance(it, dict) or not isinstance(it.get("col"), str) or not isinstance(it.get("op"), str):
            raise ViewError("Each filter needs a column and an operation")
        if it["op"] not in OPS:
            raise ViewError(f"Unknown filter {it['op']}")
        out.append(Filter(it["col"], it["op"], it.get("value")))
    return out


def _truthy(s: pd.Series) -> np.ndarray:
    return s.fillna(False).astype(bool).to_numpy() if s.dtype != bool else s.to_numpy()


def results_order(
    df: pd.DataFrame,
    *,
    sort: str | None = None,
    desc: bool = False,
    hide_flagged: bool = False,
    conditions: list[str] | None = None,
    filters: list[Filter] = (),
) -> np.ndarray:
    """Positional indices of the rows to show, in order.

    Stable (ties keep the table's order); missing values sort last in both directions.
    An unknown column raises ViewError.
    """
    keep = np.ones(len(df), dtype=bool)
    if hide_flagged:
        for col in df.columns:
            if str(col) in FLAG_WHEN_FALSE:
                # Only an explicit False flags a cell; a missing value is no finding.
                keep &= ~(df[col].map(lambda v: v is False or v is np.False_).to_numpy(dtype=bool))
            elif is_flag_column(str(col)):
                keep &= ~_truthy(df[col])
    if conditions:
        if "Condition" not in df.columns:
            raise ViewError("Unknown column Condition")
        keep &= df["Condition"].astype(str).isin(conditions).to_numpy()
    for f in filters:
        if f.col not in df.columns:
            raise ViewError(f"Unknown column {f.col}")
        s = df[f.col]
        if f.op == "is_true":
            keep &= _truthy(s)
        elif f.op == "is_false":
            keep &= ~_truthy(s)
        elif f.op == "eq":
            keep &= (s.astype(str) == str(f.value)).to_numpy()
        else:
            try:
                bound = float(f.value)  # type: ignore[arg-type]
            except (TypeError, ValueError) as exc:
                raise ViewError(f"Filter {f.op} on {f.col} needs a number") from exc
            num = pd.to_numeric(s, errors="coerce")
            keep &= (num >= bound if f.op == "ge" else num <= bound).fillna(False).to_numpy()

    idx = np.flatnonzero(keep)
    if sort is None:
        return idx
    if sort not in df.columns:
        raise ViewError(f"Unknown column {sort}")
    col = df[sort].iloc[idx].reset_index(drop=True)
    missing = col.isna().to_numpy()
    present = np.flatnonzero(~missing)
    values = col.iloc[present]
    if values.dtype == object:
        # Mixed objects (text with numbers): compare as text, so the sort never raises.
        values = values.astype(str)
    # pandas sorts descending stably by reversing around a stable sort.
    ordered = values.sort_values(kind="mergesort", ascending=not desc).index.to_numpy()
    return np.concatenate([idx[ordered], idx[np.flatnonzero(missing)]]).astype(np.int64)


_version_cache: tuple[int, pd.DataFrame, str] | None = None


def results_version(df: pd.DataFrame) -> str:
    """A hash of the table's length, columns and values; computed once per frame object."""
    global _version_cache
    if _version_cache is not None and _version_cache[1] is df:
        return _version_cache[2]
    h = hashlib.sha1()
    h.update(str(len(df)).encode())
    h.update(json.dumps([str(c) for c in df.columns]).encode())
    try:
        h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    except TypeError:  # unhashable cells (lists): fall back to their text
        h.update(df.astype(str).to_csv(index=False).encode())
    version = h.hexdigest()[:16]
    _version_cache = (id(df), df, version)
    return version


_orders: dict[str, OrderedDict] = {}


def cached_order(session_id: str, df: pd.DataFrame, key: tuple, compute) -> np.ndarray:
    """The order for (this frame, these parameters), at most CACHE_PER_SESSION per session."""
    cache = _orders.setdefault(session_id, OrderedDict())
    full = (results_version(df), key)
    if full in cache:
        cache.move_to_end(full)
        return cache[full]
    order = compute()
    cache[full] = order
    while len(cache) > CACHE_PER_SESSION:
        cache.popitem(last=False)
    return order

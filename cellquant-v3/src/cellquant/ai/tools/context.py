"""Read-only context tools: the screen, the experiment, settings, the knowledge
base, recent errors and results. None of them has a side effect; none writes
into a project (results are read from disk without touching the session).
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from cellquant.ai.kb import NUMERIC_TYPES, Param, load_kb
from cellquant.ai.tools import ToolContext, ToolError, ToolOutput, register
from cellquant.ai.tools.naming import name_tokens

MAX_CONDITIONS = 50
MAX_EXAMPLE_FILES = 12
MAX_SUFFIXES = 40
MAX_MARKERS = 20
MAX_LOG_LINES = 20
LOG_TAIL_BYTES = 2_000_000

Scope = Literal["experiment", "segmentation", "quantification", "video", "tracking", "training", "nellie"]
_SCOPE_PREFIXES = {
    "experiment": ("experiment.",),
    "segmentation": ("segmentation.",),
    "quantification": ("quantification.", "preprocessing."),
    "video": ("video.",),
    "tracking": ("tracking.",),
    "training": ("training.",),
    "nellie": ("nellie.",),
}
_OVERRIDE = "segmentation.override."


class _NoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ── Shared helpers ─────────────────────────────────────────────────


def conditions_of(session) -> dict:
    return getattr(session, "conditions", None) or {}


def suffixes_of(session) -> list[str]:
    seen: set[str] = set()
    for cond in conditions_of(session).values():
        seen.update(cond.get("channel_suffixes") or [])
        for channels in (cond.get("image_sets") or {}).values():
            seen.update(channels)
    return sorted(seen)


def plausible(p: Param, value) -> bool:
    """Whether a value the page reported has the parameter's type (range not checked:
    a value typed by hand outside the slider's range is still the current value)."""
    if value is None:
        return True
    if p.type == "bool":
        return isinstance(value, bool)
    if p.type in NUMERIC_TYPES:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if p.type in ("str", "path"):
        return isinstance(value, str)
    if p.type.startswith("list["):
        return isinstance(value, list) and all(isinstance(v, (str, int, float)) for v in value)
    return False


def ui_value(ctx: ToolContext, p: Param, condition: str | None = None) -> tuple[bool, object]:
    """``(found, value)`` for a parameter in the page snapshot."""
    ui = ctx.ui
    pid = p.id
    if pid.startswith(_OVERRIDE):
        section = (ui.condition_overrides or {}).get(condition or "") or {}
        key = pid[len(_OVERRIDE):]
    elif pid.startswith("quantification.qc."):
        section = (ui.quantification or {}).get("qc_filters") or {}
        key = pid[len("quantification.qc."):]
    elif pid.startswith("quantification.jc1."):
        section = (ui.quantification or {}).get("jc1") or {}
        key = pid[len("quantification.jc1."):]
    else:
        head, _, key = pid.partition(".")
        section = getattr(ui, head, None) if head in ("segmentation", "quantification", "video", "tracking",
                                                        "training", "nellie") else None
        section = section or {}
    if not isinstance(section, dict) or key not in section:
        return False, None
    value = section[key]
    return (True, value) if plausible(p, value) else (False, None)


def current_value(ctx: ToolContext, p: Param, condition: str | None = None):
    found, value = ui_value(ctx, p, condition)
    if found:
        return value
    return None if p.id.startswith(_OVERRIDE) else p.default


def _num(x) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return round(f, 4) if math.isfinite(f) else None


# ── get_current_screen ─────────────────────────────────────────────


@register("get_current_screen", "Which CellQuant screen and control the person is on, and whether an "
          "experiment is open and read-only.", _NoInput, "read")
async def get_current_screen(ctx: ToolContext, _: _NoInput) -> ToolOutput:
    s = ctx.session
    screen = ctx.app_state.screen
    return ToolOutput({
        "screen": screen,
        "route": ctx.kb.screens[screen].route if screen else None,
        "focused_control": ctx.app_state.focused_control,
        "has_experiment": s is not None,
        "read_only": bool(getattr(s, "read_only", False)) if s is not None else False,
    })


# ── get_experiment_summary ─────────────────────────────────────────


def _mask_count(session, condition: str) -> int:
    folder = Path(session.directory) / "masks" / condition
    try:
        return sum(1 for f in folder.glob("*_masks.npy")
                   if not f.name.endswith(("_nuclear_masks.npy", "_video_masks.npy")))
    except OSError:
        return 0


@register("get_experiment_summary", "The open experiment: folder name, conditions with image-set counts and "
          "data type, channel suffixes, example file names, and mask and results status.", _NoInput, "read")
async def get_experiment_summary(ctx: ToolContext, _: _NoInput) -> ToolOutput:
    s = ctx.session
    if s is None:
        return ToolOutput({"has_experiment": False})
    conds = conditions_of(s)
    names = sorted(conds)
    rows, examples = [], []
    for name in names[:MAX_CONDITIONS]:
        c = conds[name]
        image_sets = c.get("image_sets") or {}
        rows.append({
            "name": name,
            "image_sets": len(image_sets),
            "data_type": c.get("data_type", "image"),
            "frames": c.get("n_frames", 1),
            "masks": _mask_count(s, name),
        })
        for channels in image_sets.values():
            for path in channels.values():
                if len(examples) < MAX_EXAMPLE_FILES:
                    examples.append(Path(str(path)).name)
    suffixes = suffixes_of(s)
    exp = getattr(s, "experiment_path", None)
    all_names = [Path(str(p)).name for c in conds.values() for chs in (c.get("image_sets") or {}).values()
                 for p in chs.values()]
    return ToolOutput({
        "name_tokens": name_tokens(all_names),
        "channel_wavelengths_nm": await _wavelengths(s),
        "has_experiment": True,
        "folder": Path(str(exp)).name if exp else "",
        "read_only": bool(getattr(s, "read_only", False)),
        "n_conditions": len(names),
        "conditions": rows,
        "truncated": len(names) > MAX_CONDITIONS,
        "channel_suffixes": suffixes[:MAX_SUFFIXES],
        "channel_suffixes_truncated": len(suffixes) > MAX_SUFFIXES,
        "example_files": examples,
        "has_results": (Path(s.directory) / "results" / "ctcf_results.parquet").exists(),
    }, categories={"names"})


def _first_image_set(session) -> dict:
    """The first image set in scan order (sorted conditions, then image sets)."""
    for name in sorted(conditions_of(session)):
        image_sets = conditions_of(session)[name].get("image_sets") or {}
        for base in sorted(image_sets):
            return {"condition": name, "base_name": base, "channels": image_sets[base]}
    return {}


def _read_wavelength(path: Path, root: Path) -> float | None:
    """The emission wavelength in one TIFF's MetaMorph/ImageJ XML description (as
    the Experiment screen reads it), through a handle checked to lie inside ``root``."""
    import xml.etree.ElementTree as ET

    import tifffile

    from cellquant.ai.tools.imageread import open_inside

    with open_inside(path, root) as fh, tifffile.TiffFile(fh) as tif:
        desc = tif.pages[0].tags.get("ImageDescription")
        if not desc:
            return None
        for prop in ET.fromstring(desc.value).iter("prop"):
            if prop.get("id") == "wavelength":
                wl = float(prop.get("value", "0"))
                return wl if wl >= 0 else None
    return None


async def _wavelengths(session) -> dict:
    """Emission wavelengths from the TIFF metadata of the first image set, read off
    the event loop and only from files inside the experiment folder."""
    import anyio

    first = _first_image_set(session)
    root = getattr(session, "experiment_path", None)
    if not first or root is None:
        return {}

    def work() -> dict:
        out = {}
        for suffix, path in first["channels"].items():
            try:
                wl = _read_wavelength(Path(str(path)), Path(str(root)))
            except Exception:  # unreadable, outside the folder, or not XML: no wavelength
                continue
            if wl is not None:
                out[suffix] = wl
        return out

    return await anyio.to_thread.run_sync(work)


def preview_targets(session) -> dict[str, dict]:
    """For each channel, the image to look at first: the first image set that has it."""
    out: dict[str, dict] = {}
    for name in sorted(conditions_of(session)):
        for base, channels in sorted((conditions_of(session)[name].get("image_sets") or {}).items()):
            for suffix in channels:
                out.setdefault(suffix, {"condition": name, "base_name": base})
    return out


# ── get_channel_table ──────────────────────────────────────────────

_ROLE_FIELDS = ("suffix", "role", "name", "color", "useForSegmentation", "quantify", "isMitochondrial",
                "isNuclearQuant", "isCytoQuant", "excluded")


@register("get_channel_table", "The channel table: for each channel suffix found in the experiment, its role, "
          "name, colour and Seg / Quant / Mito / excluded flags as set on the Experiment screen.", _NoInput, "read")
async def get_channel_table(ctx: ToolContext, _: _NoInput) -> ToolOutput:
    roles = [r for r in (ctx.ui.channel_roles or []) if isinstance(r, dict)]
    by_suffix = {str(r.get("suffix")): r for r in roles if r.get("suffix") is not None}
    s = ctx.session
    suffixes = suffixes_of(s) if s is not None else sorted(by_suffix)
    targets = preview_targets(s) if s is not None else {}
    wavelengths = await _wavelengths(s) if s is not None else {}
    rows = []
    for suffix in suffixes[:MAX_SUFFIXES]:
        r = by_suffix.get(suffix, {})
        row = {"suffix": suffix}
        for key in _ROLE_FIELDS[1:]:
            v = r.get(key)
            if isinstance(v, (str, bool)) or v is None:
                row[key] = v
        if suffix in wavelengths:
            row["wavelength_nm"] = wavelengths[suffix]
        target = targets.get(suffix)
        if target is not None:
            row["preview"] = target  # what get_image_preview should be asked for
            row["intensity"] = await _stats_for(s, target, suffix)
        rows.append(row)
    return ToolOutput({"has_experiment": s is not None, "channels": rows,
                       "truncated": len(suffixes) > MAX_SUFFIXES}, categories={"names", "settings"})


async def _stats_for(session, target: dict, suffix: str) -> dict | None:
    import anyio

    from cellquant.ai.tools.imageread import ImageTooLarge, NotOnePlane, OutsideDataset
    from cellquant.ai.tools.stats import channel_intensity_stats

    path = (conditions_of(session)[target["condition"]].get("image_sets") or {})[target["base_name"]][suffix]
    root = getattr(session, "experiment_path", None)
    if root is None:
        return None
    try:
        return await anyio.to_thread.run_sync(channel_intensity_stats, Path(str(path)), Path(str(root)))
    except NotOnePlane as exc:  # fixed engine wording, no file name
        return {"available": False, "reason": f"not measured: the file is {exc}"}
    except ImageTooLarge:
        return {"available": False, "reason": "not measured: the image is too large to read within the limit"}
    except (OutsideDataset, OSError, ValueError):
        return None


# ── get_settings ───────────────────────────────────────────────────


class SettingsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope: Scope


def settings_row(ctx: ToolContext, p: Param) -> dict:
    value = current_value(ctx, p)
    return {
        "param_id": p.id,
        "value": value,
        "default": p.default,
        "range": list(p.range) if p.range else None,
        "unit": p.unit,
        "differs_from_default": value != p.default,
    }


@register("get_settings", "Current value, default, valid range and unit of every parameter in one area "
          "(scope) of CellQuant, from the settings on screen.", SettingsInput, "read")
async def get_settings(ctx: ToolContext, args: SettingsInput) -> ToolOutput:
    prefixes = _SCOPE_PREFIXES[args.scope]
    rows = [settings_row(ctx, p) for pid, p in ctx.kb.params.items()
            if pid.startswith(prefixes) and not pid.startswith((_OVERRIDE, "experiment.channel."))]
    for r in rows:
        if r["range"] is None:
            del r["range"]
    out: dict = {"scope": args.scope, "settings": rows}
    if args.scope == "segmentation":
        out["condition_overrides"] = _overrides(ctx)
    return ToolOutput(out, categories={"settings"})


def _overrides(ctx: ToolContext) -> dict:
    known = set(conditions_of(ctx.session)) if ctx.session is not None else None
    result = {}
    for cond, fields in sorted((ctx.ui.condition_overrides or {}).items()):
        if known is not None and cond not in known or not isinstance(fields, dict):
            continue
        row = {}
        for key, value in fields.items():
            p = ctx.kb.params.get(_OVERRIDE + str(key))
            if p is not None and value is not None and plausible(p, value):
                row[p.id] = value
        if row:
            result[cond] = row
        if len(result) >= MAX_CONDITIONS:
            break
    return result


# ── lookup_parameter / find_control ────────────────────────────────

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower().replace("_", " ")) if len(w) > 1}


def _rank(query: str, items: list[tuple[str, str]], limit: int = 5) -> list[str]:
    q = _tokens(query)
    scored = []
    for key, text in items:
        score = len(q & _tokens(text))
        if score:
            scored.append((-score, key))
    return [key for _, key in sorted(scored)[:limit]]


_PARAM_IDS = tuple(load_kb().params)


class LookupInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    param_id: Optional[Literal[_PARAM_IDS]] = None  # type: ignore[valid-type]
    query: Optional[str] = Field(default=None, max_length=100)


def _entry(p: Param) -> dict:
    e = {"param_id": p.id, "label": p.label, "screen": p.screen, "type": p.type, "default": p.default,
         "unit": p.unit, "shown_on_screen": bool(p.control), "plain": p.plain,
         "when_to_change": p.when_to_change}
    if p.range:
        e["range"] = list(p.range)
    if p.choices:
        e["choices"] = list(p.choices)
    for key, value in (("raise", p.raise_), ("lower", p.lower), ("pitfalls", p.pitfalls)):
        if value:
            e[key] = value
    if p.no_effect:
        e["no_effect_in_this_version"] = True
    if p.ineffective_values:
        e["treated_as_off_at"] = list(p.ineffective_values)
    return e


@register("lookup_parameter", "Plain-language notes on CellQuant parameters, by exact parameter id or by a "
          "short search query. Returns at most 5 entries.", LookupInput, "read")
async def lookup_parameter(ctx: ToolContext, args: LookupInput) -> ToolOutput:
    if args.param_id is None and not args.query:
        raise ToolError("give param_id or query")
    ids: list[str] = []
    if args.param_id is not None:
        ids.append(args.param_id)
    if args.query:
        items = [(p.id, f"{p.id} {p.label} {p.plain}") for p in ctx.kb.params.values()]
        ids += [i for i in _rank(args.query, items) if i not in ids]
    return ToolOutput({"entries": [_entry(ctx.kb.params[i]) for i in ids[:5]]})


class FindControlInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=100)


@register("find_control", "Where a control or feature is in CellQuant: up to 5 matching controls with their "
          "screen and how to reach them.", FindControlInput, "read")
async def find_control(ctx: ToolContext, args: FindControlInput) -> ToolOutput:
    kb = ctx.kb
    items = []
    for c in kb.controls.values():
        screen = kb.screens[c.screen]
        text = f"{c.id} {c.label} {screen.title}"
        if c.param_id:
            text += " " + kb.params[c.param_id].label
        items.append((c.id, text))
    rows = []
    for cid in _rank(args.query, items):
        c = kb.controls[cid]
        screen = kb.screens[c.screen]
        rows.append({"control_id": c.id, "screen": c.screen, "label": c.label,
                     "how_to_reach": f"Open {screen.title} ({screen.route}) and find {c.label}."})
    return ToolOutput({"matches": rows})


# ── get_recent_errors ──────────────────────────────────────────────


class ErrorsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    limit: int = Field(default=5, ge=1, le=10)


def _log_lines() -> list[str]:
    from cellquant import paths

    path = paths.logs_dir() / f"engine-{datetime.now().strftime('%Y%m%d')}.log"
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - LOG_TAIL_BYTES))
            data = f.read()
    except OSError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    picked = [ln for ln in lines if "ERROR" in ln or "Traceback" in ln]
    return picked[-MAX_LOG_LINES:]


@register("get_recent_errors", "Recent failures: failed tasks of the open experiment (message and the end of "
          "the traceback) and today's error lines from the engine log.", ErrorsInput, "read")
async def get_recent_errors(ctx: ToolContext, args: ErrorsInput) -> ToolOutput:
    tasks = []
    if ctx.session is not None and ctx.queue is not None:
        for t in ctx.queue.recent_failures(ctx.session.id, args.limit):
            tb = (t.error or "").strip()
            tasks.append({"task_type": t.task_type, "message": (t.message or "")[:1500],
                          "traceback": tb[-1500:]})
    return ToolOutput({"tasks": tasks, "log_lines": _log_lines()}, categories={"names", "log_text"})


# ── get_results_summary ────────────────────────────────────────────


class ResultsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    condition: Optional[str] = Field(default=None, max_length=300)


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


def _stats(series) -> dict:
    s = series.dropna()
    if len(s) == 0:
        return {"n": 0}
    return {"n": int(len(s)), "mean": _num(s.mean()), "median": _num(s.median()),
            "sd": _num(s.std()) if len(s) > 1 else None}


@register("get_results_summary", "Summary of the quantification results: cell totals, per-condition statistics "
          "of each marker's CTCF, outlier counts, background methods used and the JC-1 ratio if present.",
          ResultsInput, "read")
async def get_results_summary(ctx: ToolContext, args: ResultsInput) -> ToolOutput:
    s = ctx.session
    if s is None:
        return ToolOutput({"has_experiment": False})
    if args.condition is not None and args.condition not in conditions_of(s):
        raise ToolError("condition is not a condition of the open experiment")
    df = read_results(s)
    if df is None or len(df) == 0 or "Condition" not in df.columns:
        return ToolOutput({"has_results": False})
    if args.condition is not None:
        df = df[df["Condition"] == args.condition]
    markers = sorted(c for c in df.columns if str(c).endswith("_CTCF"))[:MAX_MARKERS]
    flags = sorted(c for c in df.columns if str(c).startswith("is_outlier_"))
    per_condition = []
    for cond, grp in sorted(df.groupby("Condition"), key=lambda kv: str(kv[0]))[:MAX_CONDITIONS]:
        row = {"condition": str(cond), "cells": int(len(grp)),
               "ctcf": {m[:-5]: _stats(grp[m]) for m in markers}}
        if "Area" in grp.columns:
            row["area"] = _stats(grp["Area"])
        if flags:
            row["outliers"] = {f[len("is_outlier_"):]: int(grp[f].fillna(False).astype(bool).sum()) for f in flags}
        if "JC1_Ratio" in grp.columns:
            row["jc1_ratio"] = _stats(grp["JC1_Ratio"])
        per_condition.append(row)
    out = {
        "has_results": True,
        "total_cells": int(len(df)),
        "n_conditions": int(df["Condition"].nunique()),
        "markers": [m[:-5] for m in markers],
        "per_condition": per_condition,
        "truncated": int(df["Condition"].nunique()) > MAX_CONDITIONS,
    }
    if "background_method" in df.columns:
        if "ImageSet" in df.columns:
            per_image = df.drop_duplicates(["Condition", "ImageSet"])["background_method"]
        else:
            per_image = df["background_method"]
        out["background_methods_per_image"] = {str(k): int(v) for k, v in per_image.value_counts().items()}
    return ToolOutput(out, categories={"results_numbers", "names"})

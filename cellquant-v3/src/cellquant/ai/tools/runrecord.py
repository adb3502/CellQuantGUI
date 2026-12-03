"""What the last analysis runs recorded, for methods paragraphs.

The analysis writes ``results/analysis_runs.json`` in the experiment's output
folder (from a release not yet merged here): an append-only list of
timestamped entries. A segmentation entry gives the model actually used per
segmented image (images it skipped say the model was not recorded by that
run); a quantification entry gives the QC filters applied (``null`` when QC
was off), the ``use_*`` boxes as sent, per-image counts (``n_segmented``,
``n_after_qc``, ``n_measured``, removals per filter), the background method,
markers, outlier threshold, negative control, manual background and JC-1
settings.

The reader is written against that description and tolerates anything
else: the file absent, too large, not JSON, partial, or of an unknown shape
gives ``{"available": False, "reason": ...}`` and the assistant falls back
to the knowledge base. Only bounded scalars are kept; every string in it is
dataset data and reaches the model only inside ``untrusted.wrap`` (cleaned,
capped). A path (the negative control) is reduced to its file name.
"""

from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath

RECORD = Path("results") / "analysis_runs.json"
MAX_RECORD_BYTES = 2_000_000
MAX_KEYS = 40
MAX_LIST = 40
MAX_MODELS = 10

_KIND_KEYS = ("kind", "type", "task", "step", "analysis")
_TIME_KEYS = ("at", "timestamp", "time", "started_at", "finished_at", "date")
_COUNT_KEYS = ("n_segmented", "n_after_qc", "n_measured")
_QUANT_KEYS = ("qc_filters", "background_method", "markers", "outlier_threshold", "negative_control",
               "manual_background", "manual_background_value", "jc1", "mito_correction")
_PARAM_KEYS = ("parameters", "params", "settings")


def _scalar(v):
    if v is None or isinstance(v, (bool, int, float)):
        return v
    if isinstance(v, str):
        return v[:300]
    return None


def _scalars(d, depth: int = 1) -> dict:
    """Scalars (and short lists of scalars, and with ``depth`` nested dicts) of ``d``."""
    out: dict = {}
    if not isinstance(d, dict):
        return out
    for k, v in list(d.items())[:MAX_KEYS]:
        k = str(k)[:120]
        if isinstance(v, list):
            out[k] = [_scalar(x) for x in v[:MAX_LIST] if not isinstance(x, (dict, list))]
        elif isinstance(v, dict):
            if depth > 0:
                out[k] = _scalars(v, depth - 1)
        else:
            out[k] = _scalar(v)
    return out


def _kind(entry: dict) -> str | None:
    for key in _KIND_KEYS:
        v = entry.get(key)
        if isinstance(v, str):
            v = v.lower()
            if "segment" in v:
                return "segmentation"
            if "quant" in v:
                return "quantification"
    return None


def _when(entry: dict):
    for key in _TIME_KEYS:
        if isinstance(entry.get(key), (str, int, float)):
            return _scalar(entry[key])
    return None


def _images(entry: dict) -> list[dict]:
    """Per-image items, whether a list of objects or {condition: {base: item}}."""
    imgs = entry.get("images") or entry.get("per_image") or entry.get("image_sets")
    out: list[dict] = []
    if isinstance(imgs, list):
        out = [i if isinstance(i, dict) else {"value": i} for i in imgs]
    elif isinstance(imgs, dict):
        for cond, bases in imgs.items():
            if isinstance(bases, dict):
                for base, item in bases.items():
                    out.append({"condition": cond, "base_name": base,
                                **(item if isinstance(item, dict) else {"value": item})})
    return out


def _segmentation(entry: dict) -> dict:
    models: dict[str, int] = {}
    images = _images(entry)
    for item in images:
        model = item.get("model", item.get("model_used", item.get("value")))
        if model is None and isinstance(item.get("status"), str):
            model = item["status"]
        key = str(model)[:120] if model is not None else "not stated"
        models[key] = models.get(key, 0) + 1
    if not models and isinstance(entry.get("model"), str):
        models[entry["model"][:120]] = len(images) or 1
    top = dict(sorted(models.items(), key=lambda kv: -kv[1])[:MAX_MODELS])
    out = {"at": _when(entry), "images": len(images), "models_used": top,
           "models_truncated": len(models) > MAX_MODELS}
    for key in _PARAM_KEYS:
        if isinstance(entry.get(key), dict):
            out["parameters"] = _scalars(entry[key], depth=0)
            break
    return out


def _quantification(entry: dict) -> dict:
    out: dict = {"at": _when(entry)}
    for key in _QUANT_KEYS:
        if key not in entry:
            continue
        v = entry[key]
        if key == "negative_control" and isinstance(v, str):
            v = PureWindowsPath(v).name  # a path: only its file name
        out[key] = _scalars(v) if isinstance(v, dict) else (
            [_scalar(x) for x in v[:MAX_LIST]] if isinstance(v, list) else _scalar(v))
    out["use_boxes"] = {k: _scalar(v) for k, v in entry.items()
                        if isinstance(k, str) and k.startswith("use_")}
    totals: dict = {}
    removed: dict[str, int] = {}
    for item in _images(entry):
        for key in _COUNT_KEYS:
            if isinstance(item.get(key), int) and not isinstance(item.get(key), bool):
                totals[key] = totals.get(key, 0) + item[key]
        rem = item.get("removed") or item.get("removed_by_filter") or item.get("qc_removed")
        if isinstance(rem, dict):
            for f, n in rem.items():
                if isinstance(n, int) and not isinstance(n, bool):
                    removed[str(f)[:120]] = removed.get(str(f)[:120], 0) + n
    out["images"] = len(_images(entry))
    out["totals"] = totals
    out["removed_by_filter"] = dict(list(removed.items())[:MAX_KEYS])
    return out


def unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason}


def read_run_record(output_dir: Path) -> dict:
    """The newest segmentation and quantification entries, summarised; or why there are none."""
    from cellquant.ai.tools.imageread import OutsideDataset, open_inside

    path = Path(output_dir) / RECORD
    try:
        if not path.is_file():
            return unavailable("no run record (results/analysis_runs.json) in the output folder")
        if path.stat().st_size > MAX_RECORD_BYTES:
            return unavailable("the run record is too large to read")
        with open_inside(path, Path(output_dir)) as fh:
            data = json.loads(fh.read().decode("utf-8"))
    except (OSError, OutsideDataset, ValueError):
        return unavailable("the run record could not be read")
    entries = data.get("runs") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        return unavailable("the run record has an unknown format")
    newest: dict[str, dict] = {}
    for entry in entries:  # append-only: the last one of each kind is the newest
        if isinstance(entry, dict) and _kind(entry):
            newest[_kind(entry)] = entry
    if not newest:
        return unavailable("the run record has no segmentation or quantification entry")
    try:
        return {"available": True,
                "segmentation": _segmentation(newest["segmentation"]) if "segmentation" in newest else None,
                "quantification": _quantification(newest["quantification"]) if "quantification" in newest else None}
    except Exception:  # a shape not foreseen: never break the summary over it
        return unavailable("the run record has an unknown format")

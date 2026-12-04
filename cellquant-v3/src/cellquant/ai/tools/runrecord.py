"""What the last analysis runs recorded, for methods paragraphs.

The analysis writes ``results/analysis_runs.json`` in the experiment's output
folder (``cellquant.tasks.run_record.append_run``, entries built in
``cellquant.tasks.worker``): ``{"runs": [entry, ...]}``, appended, oldest
first. Each entry has ``kind`` ``segmentation`` or ``quantification`` and an
``images`` dict keyed ``"<condition>/<base>"``.

- Segmentation: ``started_at``/``finished_at``; ``model`` is the
  ``model_actually_used`` record of the run's model (``requested``, ``used``,
  ``label``, ``substituted``, ``reason``); each image item gives ``model``
  (the label of the model that ran on it, or why none ran: an existing or
  edited mask), with ``requested``/``used`` when it was segmented;
  ``nucleus_preview`` is the nuclei model, or ``None``.
- Quantification: ``at``; ``settings`` (background method, markers, outlier
  threshold, negative control, manual background, JC-1); ``qc_filters`` (the
  filters applied, ``None`` when QC was off); ``qc_request`` (the ``use_*``
  boxes as sent); ``qc_removed`` (``{"<cond>/<base>": {filter: n, "total_rejected": n,
  "total_kept": n}}``, plus ``area_iqr_skipped_cells`` when the Area filter
  had too few cells to run);
  ``mitochondrial_markers``; ``nuclei_for_mito_correction``; each image item
  gives ``quantified``, ``n_segmented``, ``n_after_qc``, ``n_measured``. A
  later writer adds ``cancelled``, ``partial``, ``reused`` and ``no_rows``.

Every read is bounded on the opened handle (``MAX_RECORD_BYTES``, whatever
the file did between the existence check and the read: it lives in a shared
dataset folder), nesting is checked before parsing (``MAX_DEPTH``), only the
last ``MAX_ENTRIES`` entries and ``MAX_IMAGES`` images per entry are looked
at, every string is capped, and the summary itself is capped at
``MAX_SUMMARY_CHARS`` (above it: ``run record too large``).

The reader is pinned to that writer by a test that builds the record with
``append_run`` itself, and tolerates anything else: the file absent, too large, not JSON, partial, or of an unknown shape
gives ``{"available": False, "reason": ...}`` and the assistant falls back
to the knowledge base. Only bounded scalars are kept; every string in it is
dataset data and reaches the model only inside ``untrusted.wrap`` (cleaned,
capped). A path (the negative control) is reduced to its file name.
"""

from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath

RECORD = Path("results") / "analysis_runs.json"
# The writer appends a few KB per run (more for large runs) and itself refuses
# records over 256 MB; 16 MB keeps months of runs readable while bounding the
# memory one parse can take.
MAX_RECORD_BYTES = 16 * 1024 * 1024
MAX_KEYS = 40
MAX_LIST = 40
MAX_MODELS = 10
MAX_DEPTH = 32
MAX_ENTRIES = 1000
MAX_IMAGES = 10_000
MAX_SUMMARY_CHARS = 4000

_KIND_KEYS = ("kind",)
_TIME_KEYS = ("at", "started_at", "finished_at")
_COUNT_KEYS = ("n_segmented", "n_after_qc", "n_measured")
# ``settings`` keys of a quantification entry (``cellquant.tasks.worker``).
_SETTING_KEYS = ("background_method", "marker_suffixes", "marker_names", "outlier_threshold",
                 "negative_control_path", "manual_background_value", "jc1")
_FLAG_KEYS = ("cancelled", "partial", "no_rows")
# ``qc_removed`` keys that are not a filter: totals, and the Area filter's
# "skipped: too few cells" count (``apply_qc_filters`` rej_counts).
_NOT_A_FILTER = ("total_kept", "total_rejected", "area_iqr_skipped_cells")


def _scalar(v):
    if v is None or isinstance(v, (bool, int, float)):
        return v
    if isinstance(v, str):
        return v[:200]
    return None


def _count(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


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
    v = entry.get("kind")
    return v if v in ("segmentation", "quantification") else None


def _when(entry: dict):
    for key in _TIME_KEYS:
        if isinstance(entry.get(key), str):
            return _scalar(entry[key])
    return None


def _images(entry: dict) -> list[tuple[str, dict]]:
    """``images`` as the writer stores it: a flat ``{"<condition>/<base>": item}``."""
    imgs = entry.get("images")
    if not isinstance(imgs, dict):
        return []
    return [(str(key)[:240], item if isinstance(item, dict) else {})
            for key, item in list(imgs.items())[:MAX_IMAGES]]


def _model(info) -> dict | None:
    """A ``model_actually_used`` record: what was asked for, what ran, and why they differ."""
    if not isinstance(info, dict):
        return None
    out = {"ran": _scalar(info.get("label")), "requested": _scalar(info.get("requested")),
           "substituted": bool(info.get("substituted"))}
    if out["substituted"] and isinstance(info.get("reason"), str):
        out["reason"] = _scalar(info["reason"])
    if isinstance(info.get("applied_to"), str):
        out["applied_to"] = _scalar(info["applied_to"])
    return out


def _segmentation(entry: dict) -> dict:
    models: dict[str, int] = {}
    substituted: dict[str, int] = {}
    images = _images(entry)
    for _key, item in images:
        model = item.get("model")  # the label of the model that ran (or why none ran)
        key = model[:120] if isinstance(model, str) else "not stated"
        models[key] = models.get(key, 0) + 1
        requested, used = item.get("requested"), item.get("used")
        if isinstance(requested, str) and isinstance(used, str) and requested != used:
            pair = f"requested {requested[:60]}, ran {key}"
            substituted[pair] = substituted.get(pair, 0) + 1
    top = dict(sorted(models.items(), key=lambda kv: -kv[1])[:MAX_MODELS])
    out = {"at": _when(entry), "images": len(images), "models_used": top,
           "models_truncated": len(models) > MAX_MODELS,
           "run_model": _model(entry.get("model")),
           "nucleus_preview": _model(entry.get("nucleus_preview"))}
    if substituted:
        out["substitutions"] = dict(sorted(substituted.items(), key=lambda kv: -kv[1])[:MAX_MODELS])
    if entry.get("cancelled") is True:
        out["cancelled"] = True
    return out


def _quantification(entry: dict) -> dict:
    out: dict = {"at": _when(entry)}
    settings = entry.get("settings") if isinstance(entry.get("settings"), dict) else {}
    for key in _SETTING_KEYS:
        if key not in settings:
            continue
        v = settings[key]
        if key == "negative_control_path" and isinstance(v, str):
            v = PureWindowsPath(v).name  # a path: only its file name
        out[key] = _scalars(v) if isinstance(v, dict) else (
            [_scalar(x) for x in v[:MAX_LIST] if not isinstance(x, (dict, list))]
            if isinstance(v, list) else _scalar(v))
    qc = entry.get("qc_filters")
    out["qc_filters"] = _scalars(qc, depth=0) if isinstance(qc, dict) else "off"
    request = entry.get("qc_request")
    out["use_boxes"] = ({k: _scalar(v) for k, v in list(request.items())[:MAX_KEYS]
                         if isinstance(k, str) and k.startswith("use_")}
                        if isinstance(request, dict) else {})
    removed: dict[str, int] = {}
    removed_total = 0
    area_filter_skipped = 0
    qc_removed = entry.get("qc_removed")
    if isinstance(qc_removed, dict):
        for per_image in list(qc_removed.values())[:MAX_IMAGES]:
            if not isinstance(per_image, dict):
                continue
            if _count(per_image.get("total_rejected")) is not None:
                removed_total += per_image["total_rejected"]
            if _count(per_image.get("area_iqr_skipped_cells")) is not None:
                area_filter_skipped += 1
            for f, n in list(per_image.items())[:MAX_KEYS]:
                if _count(n) is not None and n and f not in _NOT_A_FILTER:
                    removed[str(f)[:120]] = removed.get(str(f)[:120], 0) + n
    totals: dict = {}
    not_measured = 0
    images = _images(entry)
    for _key, item in images:
        for key in _COUNT_KEYS:
            if _count(item.get(key)) is not None:
                totals[key] = totals.get(key, 0) + item[key]
        if item.get("quantified") is False:
            not_measured += 1
    out["images"] = len(images)
    out["images_not_measured"] = not_measured
    out["totals"] = totals
    out["removed_by_filter"] = dict(list(removed.items())[:MAX_KEYS])
    out["removed_total"] = removed_total
    if area_filter_skipped:
        out["images_area_filter_skipped"] = area_filter_skipped  # too few cells for the Area filter
    markers = entry.get("mitochondrial_markers")
    out["mitochondrial_markers"] = ([_scalar(x) for x in markers[:MAX_LIST] if isinstance(x, str)]
                                    if isinstance(markers, list) else [])
    out["nuclei_for_mito_correction"] = _model(entry.get("nuclei_for_mito_correction"))
    for key in _FLAG_KEYS:
        if entry.get(key) is True:
            out[key] = True
    if isinstance(entry.get("reused"), list):
        out["images_reused_from_earlier_run"] = len(entry["reused"])
    return out


def unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason}


def _too_deep(data: bytes) -> bool:
    """Whether brackets nest deeper than ``MAX_DEPTH`` (checked before parsing, so a
    deeply nested file never reaches the recursive parser). Brackets inside
    strings are skipped."""
    depth, in_string, escaped = 0, False, False
    for b in data:
        if in_string:
            if escaped:
                escaped = False
            elif b == 0x5C:  # backslash
                escaped = True
            elif b == 0x22:
                in_string = False
        elif b == 0x22:
            in_string = True
        elif b in (0x5B, 0x7B):
            depth += 1
            if depth > MAX_DEPTH:
                return True
        elif b in (0x5D, 0x7D):
            depth -= 1
    return False


def read_run_record(output_dir: Path) -> dict:
    """The newest segmentation and quantification entries, summarised; or why there are none."""
    from cellquant.ai.tools.imageread import OutsideDataset, open_inside

    path = Path(output_dir) / RECORD
    try:
        if not path.is_file():
            return unavailable("no run record (results/analysis_runs.json) in the output folder")
        with open_inside(path, Path(output_dir)) as fh:
            # Bounded on the opened handle: the file may have changed since it was found.
            raw = fh.read(MAX_RECORD_BYTES + 1)
        if len(raw) > MAX_RECORD_BYTES:
            return unavailable("the run record is too large to read")
        if _too_deep(raw):
            return unavailable("the run record is nested too deeply to read")
        data = json.loads(raw.decode("utf-8"))
    except (OSError, OutsideDataset, ValueError, RecursionError):
        return unavailable("the run record could not be read")
    entries = data.get("runs") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return unavailable("the run record has an unknown format")
    newest: dict[str, dict] = {}
    for entry in entries[-MAX_ENTRIES:]:  # append-only: the last one of each kind is the newest
        if isinstance(entry, dict) and _kind(entry):
            newest[_kind(entry)] = entry
    if not newest:
        return unavailable("the run record has no segmentation or quantification entry")
    try:
        summary = {"available": True,
                   "segmentation": _segmentation(newest["segmentation"]) if "segmentation" in newest else None,
                   "quantification": (_quantification(newest["quantification"])
                                      if "quantification" in newest else None)}
    except Exception:  # a shape not foreseen: never break the summary over it
        return unavailable("the run record has an unknown format")
    if len(json.dumps(summary, ensure_ascii=False)) > MAX_SUMMARY_CHARS:
        return unavailable("run record too large")
    return summary

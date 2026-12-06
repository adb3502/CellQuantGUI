"""Which results are out of date after mask edits, and which masks a
re-segmentation must not overwrite.

Facts used, in this order of trust (never a file's age alone):

* ``editor/state.json`` (``editor.state``): ``edited`` / ``stale`` marks the
  editor's commit writes, including the ``pending`` mark written before the
  replace (counted as edited).
* the edit journals ``<mask dir>/.edits/<mask file>.<login tag>.cqj``: a
  journal means unsaved or unresolved edits of that mask by some login.
* ``results/per_image/manifest.json`` (``tasks.frames``): the fingerprint
  (size, mtime) of every mask each image's results were computed from. A mask
  whose fingerprint no longer matches was rewritten since: by the editor, a
  re-segmentation, or anything else.
* ``results/analysis_runs.json`` (``tasks.run_record``): which runs
  quantified or segmented each image, in order. For results made before the
  manifest existed, a segmentation entry after the quantification that
  covered the image means the image was re-segmented since.

Anything that cannot be read is taken the safe way: as edited (the guard
skips it) and as stale (results are reported out of date). So is everything
while a corrupt state file was set aside and not yet checked
(``state.edits_unknown``): every image that has a mask then counts as edited
and its results as stale.
"""
from __future__ import annotations

import os
import re
import stat
from pathlib import Path
from typing import Iterable, Optional

from cellquant.editor import state
from cellquant.tasks import frames, run_record

JOURNAL_DIR = ".edits"
# A login tag (journal.rs ``login_tag``): escaped login, or, when that is
# longer than 64 characters, an escaped prefix + "~" + 16 lower-case hex digits.
_LOGIN_TAG = re.compile(r"[A-Za-z0-9_%-]+(?:~[0-9a-f]{16})?")
CTCF_KINDS = ("cell", "nuclear")

EDITED_KEPT = "edited in the editor — kept"


def mask_path_of(session, kind: str, condition: str, base_name: str) -> Path:
    if kind == "nuclear":
        return session.get_nuclear_mask_path(condition, base_name)
    if kind == "video":
        return session.get_video_mask_path(condition, base_name)
    return session.get_mask_path(condition, base_name)


def _is_link(st) -> bool:
    reparse = getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    return stat.S_ISLNK(st.st_mode) or bool(reparse)


def journals_for(mask: Path) -> Optional[list[Path]]:
    """Every login's journal of ``mask``: ``.edits/<mask name>.<tag>.cqj``
    (and the tag-less ``<mask name>.cqj``). ``None`` when it cannot be told:
    ``.edits`` is a link or junction (never followed) or cannot be listed."""
    folder = mask.parent / JOURNAL_DIR
    try:
        st = os.lstat(folder)
    except FileNotFoundError:
        return []
    except OSError:
        return None
    if _is_link(st) or not stat.S_ISDIR(st.st_mode):
        return None
    try:
        names = os.listdir(folder)
    except OSError:
        return None
    prefix = mask.name + "."
    out = []
    for name in names:
        if name == mask.name + ".cqj":
            out.append(folder / name)
        elif name.startswith(prefix) and name.endswith(".cqj"):
            # The tag never contains a dot, so another mask's journal
            # ("<this name>.<more>.<tag>.cqj") never matches.
            if _LOGIN_TAG.fullmatch(name[len(prefix):-len(".cqj")]):
                out.append(folder / name)
    return sorted(out)


def remove_journals(mask: Path) -> None:
    """Delete every login's journal of ``mask``. A name that is a link is
    removed as a name (its target is never touched); a folder is left."""
    for path in journals_for(mask) or []:
        try:
            st = os.lstat(path)
            if stat.S_ISDIR(st.st_mode) and not _is_link(st):
                continue
            if stat.S_ISDIR(st.st_mode):
                os.rmdir(path)  # a directory junction: removes the link only
            else:
                os.unlink(path)
        except OSError:
            pass


def _marked(section: dict, kinds: Iterable[str], cond: str, base: str) -> bool:
    for kind in kinds:
        if kind not in section:
            continue
        conds = section[kind]
        if not isinstance(conds, dict):
            return True
        if cond not in conds:
            continue
        bases = conds[cond]
        if not isinstance(bases, dict) or base in bases:
            return True
    return False


def has_journal(session, kinds: Iterable[str], cond: str, base: str) -> bool:
    for kind in kinds:
        found = journals_for(mask_path_of(session, kind, cond, base))
        if found is None or found:
            return True
    return False


def has_mask(session, kinds: Iterable[str], cond: str, base: str) -> bool:
    return any(os.path.lexists(mask_path_of(session, k, cond, base)) for k in kinds)


def edited_images(session, targets: Iterable[tuple[str, str]],
                  kinds: Iterable[str] = CTCF_KINDS) -> list[tuple[str, str]]:
    """The targets whose mask of any of ``kinds`` was edited in the editor:
    an ``edited`` mark (settled or pending) or a journal. When the state file
    is not certainly readable, every target counts as edited; while which
    masks were edited is unknown (``state.edits_unknown``), every target
    that has a mask of ``kinds`` does."""
    targets = list(targets)
    kinds = tuple(kinds)
    try:
        st = state.load_state(session, strict=True)
    except state.StateUnreadable:
        return targets
    unknown = state.edits_unknown(session) is not None
    return [(c, b) for c, b in targets
            if (unknown and has_mask(session, kinds, c, b))
            or _marked(st.edited, kinds, c, b) or has_journal(session, kinds, c, b)]


def is_edited(session, kinds: Iterable[str], cond: str, base: str) -> bool:
    return bool(edited_images(session, [(cond, base)], kinds))


# ── staleness ────────────────────────────────────────────────


def _pending(section: dict, kinds, cond, base) -> bool:
    for kind in kinds:
        conds = section.get(kind)
        bases = conds.get(cond) if isinstance(conds, dict) else None
        entry = bases.get(base) if isinstance(bases, dict) else None
        if isinstance(entry, dict) and entry.get("pending"):
            return True
    return False


def _latest(runs: list, kind: str) -> Optional[dict]:
    for run in reversed(runs):
        # A cancelled run changed nothing: the results are the last finished run's.
        if run.get("kind") == kind and not run.get("cancelled"):
            return run
    return None


def _resegmented_after_quantified(runs: Optional[list], cond: str, base: str) -> bool:
    """A segmentation run that wrote this image's mask comes after the last
    quantification run that covered it (the record's order is the order runs
    finished)."""
    if not runs:
        return False
    key = f"{cond}/{base}"
    for run in reversed(runs):
        images = run.get("images")
        if not isinstance(images, dict) or key not in images:
            continue
        if run.get("kind") == "quantification":
            return False
        if run.get("kind") == "segmentation":
            img = images[key]
            model = img.get("model") if isinstance(img, dict) else None
            if model not in (run_record.EXISTING_MASK, EDITED_KEPT):
                return True
    return False


def _quantified(session, runs, cond, base) -> tuple[bool, int]:
    rec = run_record.was_quantified(session.directory, cond, base) if runs is not None else None
    if rec is not None:
        return rec["quantified"], rec["n_measured"]
    df = getattr(session, "results_df", None)
    if df is None:
        try:
            df = session.load_results()
        except Exception:  # noqa: BLE001 - unreadable results: nothing quantified that we can see
            df = None
    if df is None or not {"Condition", "ImageSet"}.issubset(df.columns):
        return False, 0
    n = int(((df["Condition"] == cond) & (df["ImageSet"] == base)).sum())
    return n > 0, n


def _changed_kinds(session, manifest, cond, base) -> list[str]:
    entry = frames.entry_of(manifest, cond, base)
    if entry is None:
        return []
    out = []
    if entry.get("mask_fp") != frames.file_fp(mask_path_of(session, "cell", cond, base)):
        out.append("cell")
    if entry.get("nuclear_fp") is not None and \
            entry.get("nuclear_fp") != frames.file_fp(mask_path_of(session, "nuclear", cond, base)):
        out.append("nuclear")
    return out


def image_status(session, condition: str, base_name: str) -> dict:
    """``{"quantified": bool, "n_measured": int, "stale": bool, "reason": str | None}``
    for one image's CTCF results (the contract Task 9's cell flags use).

    * ``quantified``: the latest quantification that covered the image took
      it through QC and measurement (run record); for results made before
      the record, the results table has rows for it.
    * ``n_measured``: its rows in the results table of that run (0 when not
      quantified, or when no cell passed QC).
    * ``stale``: only for a quantified image: its results no longer describe
      its masks.
    * ``reason``: why stale, or None: ``"edit_pending"`` (an editor save was
      started and may have replaced the mask), ``"edited"`` (saved in the
      editor since), ``"mask_changed"`` (the mask file is not the one
      measured), ``"resegmented"`` (re-segmented since, by the run record),
      ``"state_unreadable"`` (the editor's state file cannot be read: taken
      as stale), ``"state_recovered"`` (a corrupt state file was set aside
      and not yet checked: which masks were edited is unknown, so every
      quantified image is taken as stale).

    Never raises for unreadable files; reads only."""
    runs = run_record.read_runs(session.directory)
    quantified, n = _quantified(session, runs, condition, base_name)
    out = {"quantified": quantified, "n_measured": n if quantified else 0, "stale": False, "reason": None}
    if not quantified:
        return out
    try:
        st = state.load_state(session, strict=True)
    except state.StateUnreadable:
        return {**out, "stale": True, "reason": "state_unreadable"}
    if state.edits_unknown(session) is not None:
        reason = "state_recovered"
    elif _pending(st.edited, CTCF_KINDS, condition, base_name):
        reason = "edit_pending"
    elif _marked(st.stale, CTCF_KINDS, condition, base_name):
        reason = "edited"
    elif _changed_kinds(session, frames.FrameStore(session.directory, frames.QUANT_SUBDIR).read_manifest(),
                        condition, base_name):
        reason = "mask_changed"
    elif _resegmented_after_quantified(runs, condition, base_name):
        reason = "resegmented"
    else:
        reason = None
    return {**out, "stale": reason is not None, "reason": reason}


def _image_sets(session):
    for cond, data in (session.conditions or {}).items():
        for base in (data or {}).get("image_sets", {}):
            yield cond, base


def stale_ctcf(session) -> list[dict]:
    """``[{"condition", "base_name", "kinds"}]``: every image whose CTCF
    results are out of date (a ``stale`` or pending mark of a cell or
    nuclear mask, or a mask rewritten since it was measured). Raises
    :class:`state.StateUnreadable` when the state file cannot be read."""
    st = state.load_state(session, strict=True)
    unknown = state.edits_unknown(session) is not None
    manifest = frames.FrameStore(session.directory, frames.QUANT_SUBDIR).read_manifest()
    runs = run_record.read_runs(session.directory)
    out = []
    for cond, base in _image_sets(session):
        kinds = [k for k in CTCF_KINDS
                 if (unknown and has_mask(session, [k], cond, base))
                 or _marked(st.stale, [k], cond, base) or _pending(st.edited, [k], cond, base)]
        for k in _changed_kinds(session, manifest, cond, base):
            if k not in kinds:
                kinds.append(k)
        if not kinds and manifest is None and _resegmented_after_quantified(runs, cond, base):
            kinds = ["cell"]
        if kinds:
            out.append({"condition": cond, "base_name": base,
                        "kinds": [k for k in CTCF_KINDS if k in kinds]})
    return out


def stale_video(session) -> list[dict]:
    """``[{"condition", "base_name"}]``: videos whose traces are out of date
    (a ``stale`` or pending mark of the video ROIs, or ROIs rewritten since
    the traces were computed)."""
    st = state.load_state(session, strict=True)
    unknown = state.edits_unknown(session) is not None
    manifest = frames.FrameStore(session.directory, frames.VIDEO_SUBDIR).read_manifest()
    out = []
    for cond, base in _image_sets(session):
        marked = (unknown and has_mask(session, ["video"], cond, base)) \
            or _marked(st.stale, ["video"], cond, base) or _pending(st.edited, ["video"], cond, base)
        entry = frames.entry_of(manifest, cond, base)
        changed = entry is not None and entry.get("mask_fp") is not None and \
            entry.get("mask_fp") != frames.file_fp(mask_path_of(session, "video", cond, base))
        if marked or changed:
            out.append({"condition": cond, "base_name": base})
    return out


# ── what an update can do ────────────────────────────────────

UNRECORDED = ("Run quantification once from the Quantification page; later edits can then be "
              "updated here.")


def last_run(session, kind: str) -> Optional[dict]:
    runs = run_record.read_runs(session.directory)
    return _latest(runs, kind) if runs else None


def update_mode(session, kind: str = "quantification") -> tuple[str, Optional[dict]]:
    """``(mode, params)`` for an update of ``kind`` ("quantification" or "video").

    The settings come from the latest run of that kind in the run record,
    which records every setting since this version. ``"partial"``: the
    per-image frames of that run are there, so only stale images are
    recomputed. ``"full"``: the settings are recorded but the frames are not
    (or are not that run's), so every image is recomputed with them.
    ``"unavailable"``: no run of that kind recorded its settings (none ran,
    or it ran before CellQuant recorded them): nothing is guessed. Also
    ``"unavailable"`` when the stored frames come from a run the record does
    not know: the record is best effort, so the latest run's entry may be
    lost, and its results must not be replaced with an older run's settings."""
    runs = run_record.read_runs(session.directory) or []
    run = _latest(runs, kind) if runs else None
    params = run.get("params") if run else None
    if not isinstance(params, dict) or not isinstance(run.get("params_sha"), str):
        return "unavailable", None
    sub = frames.QUANT_SUBDIR if kind == "quantification" else frames.VIDEO_SUBDIR
    manifest = frames.FrameStore(session.directory, sub).read_manifest()
    if manifest is not None and manifest.get("params_sha") == run["params_sha"]:
        return "partial", params
    if manifest is not None and manifest.get("params_sha") not in {
            r.get("params_sha") for r in runs if isinstance(r, dict) and r.get("kind") == kind}:
        return "unavailable", None
    return "full", params


def flags_status(session, condition: str, base_name: str) -> dict:
    """Exactly ``{"quantified", "stale", "n_measured", "reason"}`` for the
    editor's cell flags (``flags.image_flags``): the one place that decides
    whether an image's results describe its masks. ``quantified`` is True
    also when every cell was rejected by QC (``n_measured == 0``); ``stale``
    is only ever True for a quantified image (then ``qc_rejected`` must not
    be inferred). An unreadable state is ``reason == "state_unreadable"``
    (stale), never an exception. Reads only."""
    st = image_status(session, condition, base_name)
    return {"quantified": bool(st["quantified"]), "stale": bool(st["stale"]),
            "n_measured": int(st["n_measured"]), "reason": st["reason"]}

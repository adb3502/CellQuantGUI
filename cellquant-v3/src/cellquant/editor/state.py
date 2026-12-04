"""``<output>/editor/state.json``: which masks were edited in the editor, and
which edited masks have quantification results that are out of date.

This module is the only writer of the file. The format is::

    {"version": 1,
     "edited": {kind: {condition: {base_name: {"by": login, "at": iso}}}},
     "stale":  {kind: {condition: {base_name: {"by": login, "at": iso}}}}}

Writes are atomic (a temp file, then ``os.replace``) and serialised by a
module lock. A read-only session never writes it. ``clear_stale`` (after a
quantification or video update) and ``clear_edited`` (after a confirmed
re-segmentation overwrote the edits) remove entries; they read strictly and
change nothing when the file is not certainly ours.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import stat
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

VERSION = 1
_lock = threading.Lock()

Entries = dict[str, dict[str, dict[str, dict[str, str]]]]


@dataclass
class EditorState:
    edited: Entries = field(default_factory=dict)
    stale: Entries = field(default_factory=dict)
    # Set when this file was started afresh after a corrupt one was moved
    # aside: which masks were edited before is then unknown (``edits_unknown``).
    recovered_from_corrupt: dict | None = None


def state_path(session) -> Path:
    return Path(session.directory) / "editor" / "state.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# Test seam: called as ``hook(dst, refused)`` after each refused attempt
# (``refused`` counts them from 1), before the wait and the next ``before()``.
# Tests use it to act at an exact point of the retry window instead of racing
# a thread against sleeps. Always None in the app.
_after_refused_attempt = None


def replace_retrying(src: Path, dst: Path, timeout: float, before=None) -> None:
    """``os.replace(src, dst)``, retried for up to ``timeout`` seconds while
    Windows refuses it because a handle is open on ``dst`` (PermissionError).
    ``before()`` runs right before every attempt and may raise to stop (for
    example, ``dst`` changed meanwhile). The last PermissionError is raised
    when time runs out; ``dst`` is then exactly as it was."""
    deadline = time.monotonic() + timeout
    refused = 0
    while True:
        if before is not None:
            before()
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            refused += 1
            hook = _after_refused_attempt
            if hook is not None:
                hook(dst, refused)
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


# How long a read waits out a sharing violation (antivirus, a sync client).
SHARE_RETRY_SECONDS = 1.0


class StateUnreadable(Exception):
    """``state.json`` exists but cannot be read: it must not be overwritten."""


# The state file is small (a few entries per edited image). One far larger is
# not ours: it is refused rather than read into memory.
MAX_STATE_BYTES = 64 * 1024 * 1024


def _read(path: Path, repair: bool = False, strict: bool = False) -> EditorState:
    """The state on disk. Missing is empty. A file that cannot be opened
    raises :class:`StateUnreadable` (after waiting out a sharing violation),
    so no write replaces entries it could not see. A file that is not valid
    JSON is empty to a reader; a writer (``repair``) first moves it aside as
    ``state.json.corrupt-<time>`` and logs it, keeping its bytes.

    ``strict`` (the re-segmentation guard, staleness, and the writers that
    clear marks): anything that is not a state this version wrote (invalid
    JSON, a link, an unknown version, sections that are not objects, a file
    too large) raises :class:`StateUnreadable`, so it is never read as "no
    image was edited"."""
    if strict:
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return EditorState()
        except OSError as exc:
            raise StateUnreadable(f"{path} cannot be read: {exc}") from exc
        reparse = getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        if stat.S_ISLNK(st.st_mode) or reparse or not stat.S_ISREG(st.st_mode):
            raise StateUnreadable(f"{path} is a link or not a file")
        if st.st_size > MAX_STATE_BYTES:
            raise StateUnreadable(f"{path} is too large to be the editor's state")
    deadline = time.monotonic() + SHARE_RETRY_SECONDS
    while True:
        try:
            data = path.read_bytes()
            break
        except FileNotFoundError:
            return EditorState()
        except PermissionError as exc:
            if time.monotonic() >= deadline:
                raise StateUnreadable(f"{path} cannot be read: {exc}") from exc
            time.sleep(0.05)
        except OSError as exc:
            raise StateUnreadable(f"{path} cannot be read: {exc}") from exc
    try:
        # Not UTF-8 (a torn or foreign write) is as corrupt as invalid JSON:
        # UnicodeDecodeError is a ValueError.
        raw = json.loads(data.decode("utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("not a JSON object")
    except ValueError as exc:
        if strict:
            raise StateUnreadable(f"{path} is not valid JSON: {exc}") from exc
        if not repair:
            logger.warning("editor state %s is not valid JSON (%s); reading it as empty", path, exc)
            return EditorState()
        aside = path.with_name(f"{path.name}.corrupt-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}")
        replace_retrying(path, aside, timeout=SHARE_RETRY_SECONDS)
        logger.error("editor state %s was not valid JSON (%s); moved aside to %s", path, exc, aside)
        return EditorState(recovered_from_corrupt={"at": now_iso(), "set_aside": aside.name})
    edited, stale = raw.get("edited"), raw.get("stale")
    if strict and (raw.get("version", VERSION) != VERSION
                   or not isinstance(edited if edited is not None else {}, dict)
                   or not isinstance(stale if stale is not None else {}, dict)):
        raise StateUnreadable(f"{path} is not a state this version of CellQuant wrote")
    marker = raw.get("recovered_from_corrupt")
    return EditorState(
        edited=edited if isinstance(edited, dict) else {},
        stale=stale if isinstance(stale, dict) else {},
        recovered_from_corrupt=marker if isinstance(marker, dict) else ({"at": None} if marker else None),
    )


def load_state(session, strict: bool = False) -> EditorState:
    """The state on disk; ``strict`` raises :class:`StateUnreadable` for
    anything not certainly a state this version wrote (see :func:`_read`)."""
    with _lock:
        return _read(state_path(session), strict=strict)


def _write(path: Path, state: EditorState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A new file under an unpredictable name, created exclusively: nothing
    # planted in the (shared) output folder is opened or written through.
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{secrets.token_hex(8)}")
    data = {"version": VERSION, "edited": state.edited, "stale": state.stale}
    if state.recovered_from_corrupt is not None:
        data["recovered_from_corrupt"] = state.recovered_from_corrupt
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    try:
        replace_retrying(tmp, path, timeout=1.0)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def mark_saved(session, kind: str, condition: str, base_name: str, login: str) -> None:
    """Record that ``login`` saved this mask from the editor just now: it is
    edited, and its quantification results are stale."""
    _set(session, kind, condition, base_name, {"edited": {"by": login, "at": now_iso()},
                                               "stale": {"by": login, "at": now_iso()}})


def _set(session, kind: str, condition: str, base_name: str, entries: dict):
    """Set (or, for ``None``, remove) this mask's entry in each named section;
    returns the entries that were there. Read-only sessions write nothing."""
    if getattr(session, "read_only", False):
        return None
    path = state_path(session)
    with _lock:
        state = _read(path, repair=True)
        previous = {}
        for name, entry in entries.items():
            section = getattr(state, name)
            images = section.setdefault(kind, {}).setdefault(condition, {})
            previous[name] = images.get(base_name)
            if entry is None:
                images.pop(base_name, None)
            else:
                images[base_name] = dict(entry)
        _write(path, state)
        return previous


def begin_save(session, kind: str, condition: str, base_name: str, login: str):
    """Before a mask is replaced: mark it edited (``"pending": true``) and
    stale, so no crash after the replace leaves an edited mask unmarked.
    Returns what was there, for :func:`abandon_save`. Raises if the state
    cannot be written (then the mask must not be replaced)."""
    at = now_iso()
    return _set(session, kind, condition, base_name, {"edited": {"by": login, "at": at, "pending": True},
                                                      "stale": {"by": login, "at": at}})


def settle_save(session, kind: str, condition: str, base_name: str, login: str) -> None:
    """The replace happened: the mark is final."""
    mark_saved(session, kind, condition, base_name, login)


def abandon_save(session, kind: str, condition: str, base_name: str, previous) -> None:
    """The replace did not happen: put back what :func:`begin_save` replaced."""
    if previous is not None:
        _set(session, kind, condition, base_name, previous)


def _when(entry) -> datetime | None:
    """The ``at`` of an entry as an aware datetime, or None when it has none
    that parses (such an entry is never taken as older than anything)."""
    try:
        at = datetime.fromisoformat(str(entry["at"]))
    except (TypeError, KeyError, ValueError):
        return None
    return at if at.tzinfo is not None else at.replace(tzinfo=timezone.utc)


def clear_stale(session, kinds: set[str], items: list[tuple[str, str]] | None, before: datetime) -> None:
    """Remove the ``stale`` entries of ``kinds`` for ``items`` (``None``: every
    item) that were saved before ``before``: their results are now up to date.
    An entry saved at or after ``before`` (an edit committed while the update
    ran) stays. ``edited`` is left alone. Raises :class:`StateUnreadable` and
    changes nothing when the file is not certainly ours."""
    if getattr(session, "read_only", False):
        return
    if before.tzinfo is None:
        before = before.replace(tzinfo=timezone.utc)
    wanted = None if items is None else {(c, b) for c, b in items}
    path = state_path(session)
    with _lock:
        st = _read(path, strict=True)
        changed = False
        for kind in kinds:
            conds = st.stale.get(kind)
            if not isinstance(conds, dict):
                continue
            for cond, bases in list(conds.items()):
                if not isinstance(bases, dict):
                    continue
                for base, entry in list(bases.items()):
                    if wanted is not None and (cond, base) not in wanted:
                        continue
                    at = _when(entry)
                    if at is not None and at < before:
                        del bases[base]
                        changed = True
        if changed:
            _write(path, st)


def edited_items(session, kinds: set[str]) -> list[tuple[str, str]]:
    """The (condition, base_name) pairs with an ``edited`` entry (pending or
    settled) for any of ``kinds``, sorted. A section that is not the expected
    shape counts every image set it could cover as edited. Raises
    :class:`StateUnreadable` when the file is not certainly ours."""
    st = load_state(session, strict=True)
    conditions = getattr(session, "conditions", {}) or {}
    out: set[tuple[str, str]] = set()

    def all_of(cond):
        return {(cond, b) for b in (conditions.get(cond) or {}).get("image_sets", {})}

    for kind in kinds:
        if kind not in st.edited:
            continue
        conds = st.edited[kind]
        if not isinstance(conds, dict):
            for cond in conditions:
                out |= all_of(cond)
            continue
        for cond, bases in conds.items():
            if not isinstance(bases, dict):
                out |= all_of(cond)
            else:
                out |= {(str(cond), str(b)) for b in bases}
    return sorted(out)


def clear_edited(session, kinds: set[str], items: list[tuple[str, str]]) -> None:
    """Forget that these masks were edited: remove their ``edited`` entries of
    ``kinds`` and delete every login's journal of each item's mask of those
    kinds (``<mask dir>/.edits/<mask file>.<login tag>.cqj``). ``stale``
    entries are left alone. Used only after a confirmed overwrite replaced
    the edited masks. Raises :class:`StateUnreadable` when the file is not
    certainly ours (then nothing is removed)."""
    if getattr(session, "read_only", False) or not items:
        return
    from cellquant.editor import stale as stale_mod

    path = state_path(session)
    with _lock:
        st = _read(path, strict=True)
        changed = False
        for kind in kinds:
            conds = st.edited.get(kind)
            if not isinstance(conds, dict):
                continue
            for cond, base in items:
                bases = conds.get(cond)
                if isinstance(bases, dict) and base in bases:
                    del bases[base]
                    changed = True
        if changed:
            _write(path, st)
    for cond, base in items:
        for kind in kinds:
            stale_mod.remove_journals(stale_mod.mask_path_of(session, kind, cond, base))


# ── a corrupt state file was set aside ───────────────────────

CORRUPT_INFIX = ".corrupt-"
RESOLVED_INFIX = ".resolved-"


def _set_aside_names(path: Path) -> list[str] | None:
    """Names of the corrupt state files moved aside beside ``path``; None
    when the folder cannot be listed (then it cannot be told)."""
    try:
        names = os.listdir(path.parent)
    except FileNotFoundError:
        return []
    except OSError:
        return None
    return sorted(n for n in names if n.startswith(path.name + CORRUPT_INFIX))


def edits_unknown(session) -> dict | None:
    """Why it is not known which masks were edited in the editor, or None.

    A corrupt ``state.json`` is moved aside (``state.json.corrupt-*``) and
    a fresh one started, so saves keep working; the marks it held are lost.
    While such a file is there, or the fresh state carries the
    ``recovered_from_corrupt`` marker, the re-segmentation guard and
    staleness treat every image that has a mask as edited. ``{"since":
    iso | None, "set_aside": [names]}``. Reads only; a state file that
    cannot be read is reported by the strict readers, not here."""
    path = state_path(session)
    names = _set_aside_names(path)
    try:
        marker = load_state(session, strict=True).recovered_from_corrupt
    except StateUnreadable:
        marker = None
    if names == [] and marker is None:
        return None
    return {"since": (marker or {}).get("at"), "set_aside": names or []}


def resolve_edits_unknown(session) -> list[str]:
    """Someone checked the masks: rename every ``state.json.corrupt-*`` to
    ``state.json.resolved-*`` (their bytes are kept) and drop the
    ``recovered_from_corrupt`` marker. Returns the new names. Raises
    :class:`StateUnreadable` (nothing changed) when the state file is not
    certainly ours or the folder cannot be listed. Read-only: nothing."""
    if getattr(session, "read_only", False):
        return []
    path = state_path(session)
    renamed = []
    with _lock:
        st = _read(path, strict=True)
        names = _set_aside_names(path)
        if names is None:
            raise StateUnreadable(f"{path.parent} cannot be listed")
        for name in names:
            new = name.replace(CORRUPT_INFIX, RESOLVED_INFIX, 1)
            os.rename(path.parent / name, path.parent / new)  # never replaces an existing file
            renamed.append(new)
        if st.recovered_from_corrupt is not None:
            st.recovered_from_corrupt = None
            _write(path, st)
    return renamed

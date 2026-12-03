"""``<output>/editor/state.json``: which masks were edited in the editor, and
which edited masks have quantification results that are out of date.

This module is the only writer of the file. The format is::

    {"version": 1,
     "edited": {kind: {condition: {base_name: {"by": login, "at": iso}}}},
     "stale":  {kind: {condition: {base_name: {"by": login, "at": iso}}}}}

Writes are atomic (a temp file, then ``os.replace``) and serialised by a
module lock. A read-only session never writes it. Task 10 adds the functions
that clear ``stale``.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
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


def _read(path: Path, repair: bool = False) -> EditorState:
    """The state on disk. Missing is empty. A file that cannot be opened
    raises :class:`StateUnreadable` (after waiting out a sharing violation),
    so no write replaces entries it could not see. A file that is not valid
    JSON is empty to a reader; a writer (``repair``) first moves it aside as
    ``state.json.corrupt-<time>`` and logs it, keeping its bytes."""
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
        if not repair:
            logger.warning("editor state %s is not valid JSON (%s); reading it as empty", path, exc)
            return EditorState()
        aside = path.with_name(f"{path.name}.corrupt-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}")
        replace_retrying(path, aside, timeout=SHARE_RETRY_SECONDS)
        logger.error("editor state %s was not valid JSON (%s); moved aside to %s", path, exc, aside)
        return EditorState()
    edited, stale = raw.get("edited"), raw.get("stale")
    return EditorState(
        edited=edited if isinstance(edited, dict) else {},
        stale=stale if isinstance(stale, dict) else {},
    )


def load_state(session) -> EditorState:
    with _lock:
        return _read(state_path(session))


def _write(path: Path, state: EditorState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A new file under an unpredictable name, created exclusively: nothing
    # planted in the (shared) output folder is opened or written through.
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{secrets.token_hex(8)}")
    data = {"version": VERSION, "edited": state.edited, "stale": state.stale}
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

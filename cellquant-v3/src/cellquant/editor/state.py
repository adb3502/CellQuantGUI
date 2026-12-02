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


def replace_retrying(src: Path, dst: Path, timeout: float) -> None:
    """``os.replace(src, dst)``, retried for up to ``timeout`` seconds while
    Windows refuses it because a handle is open on ``dst`` (PermissionError).
    The last PermissionError is raised when time runs out; ``dst`` is then
    exactly as it was."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def _read(path: Path) -> EditorState:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return EditorState()
    except (OSError, ValueError) as exc:
        logger.warning("ignoring unreadable editor state %s: %s", path, exc)
        return EditorState()
    if not isinstance(raw, dict):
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
    if getattr(session, "read_only", False):
        return
    entry = {"by": login, "at": now_iso()}
    path = state_path(session)
    with _lock:
        state = _read(path)
        for section in (state.edited, state.stale):
            section.setdefault(kind, {}).setdefault(condition, {})[base_name] = dict(entry)
        _write(path, state)

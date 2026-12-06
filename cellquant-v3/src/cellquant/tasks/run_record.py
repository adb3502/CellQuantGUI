"""The run record: <output>/results/analysis_runs.json.

One entry per segmentation or quantification run, appended, never rewritten,
so an output folder says how each of its results was made: which model
segmented which image, which nucleus model the mitochondrial correction used,
and (for quantification) which settings were applied and, for every image it
processed, how many cells it measured. This file is the only addition to the
output folder layout.

Writes are atomic and safe with two engine processes sharing a folder: an
exclusive lock file serialises writers, and the new content goes to an
exclusively created temp file that replaces the record in one step, so a
reader never sees a partly written file. Windows sharing violations (a lock
name still "delete pending", a reader or a scanner holding the record) are
waited out, not taken as failures: under load they used to drop entries.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

RUN_RECORD_FILE = "analysis_runs.json"
EXISTING_MASK = "existing mask — model not recorded by this run"

_LOCK_TIMEOUT_S = 30.0
_STALE_LOCK_S = 60.0  # a lock older than this was left by a process that died


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def record_path(directory) -> Path:
    return Path(directory) / "results" / RUN_RECORD_FILE


_SHARING_RETRY_S = 10.0  # how long a Windows sharing violation is waited out


def _acquire(lock: Path) -> bool:
    deadline = time.monotonic() + _LOCK_TIMEOUT_S
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > _STALE_LOCK_S:
                    lock.unlink()
                    continue
            except OSError:
                pass
        except PermissionError:
            # Windows: the previous holder has just deleted the lock and a handle on it is still open
            # (its own, or a scanner's): the name is "delete pending" and creating it is refused
            # (access denied) for a moment. That is a held lock, not an error.
            pass
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)


def _retrying(action):
    """Run ``action()``, waiting out Windows sharing violations (another process, a reader of the
    record or a virus scanner, holding the file for a moment) for up to _SHARING_RETRY_S."""
    deadline = time.monotonic() + _SHARING_RETRY_S
    while True:
        try:
            return action()
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.02)


def _replace(tmp: str, path: Path) -> None:
    # On Windows a reader holding the file open makes os.replace fail briefly.
    _retrying(lambda: os.replace(tmp, path))


def _release(lock: Path) -> None:
    try:
        _retrying(lock.unlink)
    except FileNotFoundError:
        pass


def append_run(directory, entry: dict) -> None:
    """Append ``entry`` to the run record. Best-effort: never fails an analysis."""
    tmp = None
    lock = None
    try:
        path = record_path(directory)
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = path.with_name(path.name + ".lock")
        if not _acquire(lock):
            lock = None
            raise TimeoutError(f"{path.name} is locked by another process")
        raw = _retrying(lambda: path.read_bytes() if path.exists() else b"")
        try:
            data = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            data = {"unreadable_earlier_content": raw.decode("utf-8", errors="replace")}
        if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
            data = {"runs": [], **({"unreadable_earlier_content": data} if data else {})}
        data["runs"].append(entry)
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        _replace(tmp, path)
        tmp = None
    except Exception as exc:
        print(f"[CellQuant] Warning: could not update the run record: {exc}")
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        if lock is not None:
            try:
                _release(lock)
            except OSError as exc:  # left behind: the next writer takes it over once stale
                print(f"[CellQuant] Warning: could not remove {lock.name}: {exc}")


# The record grows by a few KB per run; one far larger is not ours and is not
# read into memory.
MAX_RECORD_BYTES = 256 * 1024 * 1024


def read_runs(directory) -> Optional[list]:
    """The record's runs, oldest first, or ``None`` when there is no record or
    it cannot be read as one (missing, a link, too large, invalid JSON, not
    the expected shape). Never raises. Entries that are not objects are
    dropped."""
    import stat as _stat
    try:
        path = record_path(directory)
        st = os.lstat(path)
        reparse = getattr(st, "st_file_attributes", 0) & _stat.FILE_ATTRIBUTE_REPARSE_POINT
        if _stat.S_ISLNK(st.st_mode) or reparse or not _stat.S_ISREG(st.st_mode):
            return None
        if st.st_size > MAX_RECORD_BYTES:
            return None
        data = json.loads(path.read_bytes().decode("utf-8"))
        runs = data.get("runs") if isinstance(data, dict) else None
        if not isinstance(runs, list):
            return None
        return [r for r in runs if isinstance(r, dict)]
    except Exception:
        return None


def was_quantified(session_or_dir, condition: str, base_name: str) -> Optional[dict]:
    """Whether the latest quantification run that covered this image quantified it.

    Returns ``{"quantified": bool, "n_measured": int, "run_timestamp": str}``
    from the most recent quantification entry listing the image, or ``None``
    when no run has covered it, or the record is missing, unreadable or
    malformed. Never raises.

    ``quantified`` is True when the run took the image through QC and
    measurement, even if no cell passed QC (``n_measured`` 0); False when the
    run reached the image but could not measure it (no marker image found).
    """
    try:
        directory = getattr(session_or_dir, "directory", session_or_dir)
        data = json.loads(record_path(directory).read_text(encoding="utf-8"))
        key = f"{condition}/{base_name}"
        for run in reversed(data["runs"]):
            if not isinstance(run, dict) or run.get("kind") != "quantification":
                continue
            images = run.get("images")
            if not isinstance(images, dict) or key not in images:
                continue
            img = images[key]
            return {
                "quantified": bool(img["quantified"]),
                "n_measured": int(img["n_measured"]),
                "run_timestamp": str(run["at"]),
            }
        return None
    except Exception:
        return None

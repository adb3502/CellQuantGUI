"""One GPU job at a time on this machine, across every engine process.

Each signed-in Windows session runs its own engine, and they all share one
GPU that cannot fit two Cellpose models at once. A GPU job therefore holds an
OS file lock on ``gpu.lock`` in the shared data dir. The OS drops the lock
when the holder's process dies, so a killed engine never strands the queue.

``gpu.holder.json`` says who holds the lock so a waiting person can see it.
It is only a label: a note whose lock is free is stale and is ignored.
"""

from __future__ import annotations

import gc
import getpass
import json
import logging
import os
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Callable, Iterator, Optional

from filelock import FileLock, Timeout

from cellquant import paths

log = logging.getLogger(__name__)

# The OS lock is per open handle, so two threads of one engine would each
# hold their own handle and contend like separate processes. This guard makes
# them queue in-process first, so at most one thread touches the file lock.
_thread_guard = threading.Lock()


class GpuWaitCancelled(Exception):
    """The job was cancelled while it waited for the GPU."""


def _windows_user() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return os.environ.get("USERNAME", "unknown")


def _new_lock() -> FileLock:
    # A fresh object each time: separate FileLock objects on one path hold
    # separate OS handles, so a probe never "re-enters" a lock this process
    # holds; it sees the lock as taken, exactly like another process would.
    return FileLock(str(paths.gpu_lock_path()))


def _write_holder(note: dict) -> None:
    """Publish the holder note, replacing any note left by a dead process.

    Written to a temp file and moved into place so readers never see half a
    note. On Windows the move fails while a reader has the old note open, so
    retry briefly, then fall back to overwriting in place.
    """
    path = paths.gpu_holder_path()
    data = json.dumps(note)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(data, encoding="utf-8")
        for _ in range(50):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.01)
        tmp.unlink(missing_ok=True)
        path.write_text(data, encoding="utf-8")
    except OSError as exc:
        # The note is only a label; the lock itself is what protects the GPU.
        log.warning("Could not write GPU holder note %s: %s", path, exc)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _clear_holder() -> None:
    path = paths.gpu_holder_path()
    for _ in range(50):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:  # a reader has it open right now
            time.sleep(0.01)
        except OSError:
            break
    # Left behind, it is stale (the lock is about to be free) and ignored.


def _lock_is_free() -> bool:
    """True if nobody holds the GPU lock. Takes it for an instant at most."""
    probe = _new_lock()
    try:
        probe.acquire(timeout=0)
    except Timeout:
        return False
    probe.release()
    return True


def read_holder() -> Optional[dict]:
    """Who holds the GPU, or None if it is free or the note is unreadable."""
    path = paths.gpu_holder_path()
    try:
        note = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(note, dict):
        return None
    if _lock_is_free():
        return None  # a note left by a process that died or is just leaving
    return note


def release_gpu_memory() -> None:
    """Hand cached GPU memory back to the driver so the next job can use it.

    Libraries are only touched if this process already imported them.
    """
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception as exc:
            log.warning("Could not release torch GPU memory: %s", exc)
    cupy = sys.modules.get("cupy")
    if cupy is not None:  # nellie runs on CuPy
        try:
            cupy.get_default_memory_pool().free_all_blocks()
            cupy.get_default_pinned_memory_pool().free_all_blocks()
        except Exception as exc:
            log.warning("Could not release CuPy GPU memory: %s", exc)


@contextmanager
def gpu_slot(
    login: str,
    task_type: str,
    *,
    on_wait: Optional[Callable[[Optional[dict]], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
    poll: float = 0.5,
) -> Iterator[None]:
    """Hold the machine's GPU for the duration of the block.

    Polls every ``poll`` seconds. While waiting, ``on_wait`` receives the
    current holder note (None if it cannot be read). Raises
    ``GpuWaitCancelled`` as soon as ``is_cancelled()`` turns true.
    """
    lock = _new_lock()
    have_guard = False
    try:
        while True:
            if is_cancelled is not None and is_cancelled():
                raise GpuWaitCancelled()
            if have_guard or _thread_guard.acquire(blocking=False):
                have_guard = True
                try:
                    lock.acquire(timeout=0)
                    break
                except Timeout:
                    pass
            if on_wait is not None:
                on_wait(read_holder())
            time.sleep(poll)
    except BaseException:
        if have_guard:
            _thread_guard.release()
        raise

    try:
        _write_holder({
            "login": login,
            "windows_user": _windows_user(),
            "pid": os.getpid(),
            "task_type": task_type,
            "since": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        yield
    finally:
        # Clear the note before unlocking: once unlocked, the next holder may
        # already have written its own note, which must not be deleted.
        _clear_holder()
        lock.release()
        _thread_guard.release()

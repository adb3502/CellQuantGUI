"""Facts about this machine for the status bar. Never imports torch (it takes seconds)."""
from __future__ import annotations

import shutil
import subprocess
import sys
import threading

_UNSET = object()
_cached: object = _UNSET
_lock = threading.Lock()

TIMEOUT_S = 2.0


def _query() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    out: list[str] = []

    def run() -> None:
        try:
            done = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                  text=True, timeout=TIMEOUT_S + 5, creationflags=flags)
            if done.returncode == 0:
                out.append(done.stdout)
        except (OSError, subprocess.SubprocessError):
            pass

    # A thread, not run(timeout=): a hung nvidia-smi (or a batch file's child) can keep the
    # pipes open after the kill, and the status call must answer within the timeout anyway.
    worker = threading.Thread(target=run, name="gpu-name", daemon=True)
    worker.start()
    worker.join(TIMEOUT_S)
    if not out:
        return None
    first = out[0].strip().splitlines()
    return first[0].strip() if first and first[0].strip() else None


def gpu_name() -> str | None:
    """The first GPU's name from nvidia-smi, read once per process (None is cached too)."""
    global _cached
    with _lock:
        if _cached is _UNSET:
            _cached = _query()
        return _cached  # type: ignore[return-value]


def reset_cache_for_test() -> None:
    global _cached
    with _lock:
        _cached = _UNSET

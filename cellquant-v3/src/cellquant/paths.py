"""Locations of the files shared by every engine process on this machine.

All engine processes (one per logged-in Windows session) share one data
directory: the SQLite database, the JWT secret, the GPU lock files, models
and logs. Nothing here is cached, so the environment is honoured at call time.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def data_dir() -> Path:
    """Shared data directory, created if missing.

    ``CELLQUANT_DATA_DIR`` wins; otherwise ``%ProgramData%/CellQuant`` on
    Windows and ``~/.cellquant`` elsewhere.
    """
    override = os.environ.get("CELLQUANT_DATA_DIR")
    if override:
        path = Path(override)
    elif sys.platform == "win32":
        path = Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "CellQuant"
    else:
        path = Path.home() / ".cellquant"
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path() -> Path:
    override = os.environ.get("CELLQUANT_DB")
    if not override:
        return data_dir() / "cellquant.db"
    path = Path(override)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def jwt_secret_path() -> Path:
    return data_dir() / "jwt.secret"


def ai_key_path() -> Path:
    """The Anthropic API key the administrator set, shared by every account."""
    return data_dir() / "anthropic.key"


def gpu_lock_path() -> Path:
    return data_dir() / "gpu.lock"


def gpu_holder_path() -> Path:
    return data_dir() / "gpu.holder.json"


def models_dir() -> Path:
    """Cellpose model folder, created if missing.

    ``CELLPOSE_LOCAL_MODELS_PATH`` wins (the desktop app points it at the
    install folder); otherwise ``<data_dir>/models``.
    """
    override = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH")
    path = Path(override) if override else data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir() -> Path:
    """This Windows account's engine logs, created if missing.

    Per user, not shared: other accounts must not read them (request URLs,
    paths). ``CELLQUANT_LOG_DIR`` wins; otherwise
    ``%LOCALAPPDATA%/CellQuant/logs`` on Windows and ``~/.cellquant/logs``
    elsewhere.
    """
    override = os.environ.get("CELLQUANT_LOG_DIR")
    if override:
        path = Path(override)
    elif sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        path = Path(local) / "CellQuant" / "logs"
    else:
        path = Path.home() / ".cellquant" / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir() -> Path:
    """This Windows account's own cache, for files derived from a project.

    Not shared between accounts: a read-only window keeps its previews here
    instead of writing into the project's output folder. ``CELLQUANT_CACHE_DIR``
    wins; otherwise ``%LOCALAPPDATA%/CellQuant/cache`` on Windows and
    ``~/.cache/cellquant`` elsewhere. Not created here.
    """
    override = os.environ.get("CELLQUANT_CACHE_DIR")
    if override:
        return Path(override)
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(local) / "CellQuant" / "cache"
    return Path.home() / ".cache" / "cellquant"


def _cache_subdir(name: str) -> Path:
    path = cache_dir() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def pyramid_cache_dir() -> Path:
    """Tiled image pyramids for the ROI editor, created if missing."""
    return _cache_subdir("pyramids")


def staged_dir() -> Path:
    """Edited masks waiting to be written to a project, created if missing."""
    return _cache_subdir("editor-staged")


def tracked_cache_dir() -> Path:
    """Tracked time-lapse masks written out for the editor, created if missing."""
    return _cache_subdir("tracked")


def ai_cache_dir() -> Path:
    """The assistant's own files (prompt files for the test provider), created if missing."""
    return _cache_subdir("ai")

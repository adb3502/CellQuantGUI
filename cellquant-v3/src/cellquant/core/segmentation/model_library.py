"""Which weights file a segmentation request's model name stands for.

The lab's fine-tuned models live in the model library
(``finetune.MODEL_LIBRARY``: one folder per model, with ``metadata.json``
naming the model and its weights file, as ``run_finetune`` writes them). The
Segmentation page lists them (``GET /training/models``) and sends the name
(``model_type``) and the listed ``custom_model_path``.

A request is never trusted with a path: the name is looked up in the library
here, on the engine, and the weights file it names must be a plain file
inside that model's own folder. A path sent with the request must be that
file. A built-in Cellpose name takes no path.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Optional

from cellquant.core.segmentation import model_names

MAX_METADATA_BYTES = 1024 * 1024


class ModelRefused(ValueError):
    """The request names a model this engine will not load."""


def _is_link(st) -> bool:
    reparse = getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    return stat.S_ISLNK(st.st_mode) or bool(reparse)


def _key(path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _weights_of(folder: Path) -> Optional[tuple[str, Path]]:
    """``(name, weights file)`` of one library folder, or None when it is not
    a usable model (no readable metadata, or weights outside the folder, a
    link, or not a file)."""
    try:
        if _is_link(os.lstat(folder)):
            return None
        meta_path = folder / "metadata.json"
        st = os.lstat(meta_path)
        if _is_link(st) or not stat.S_ISREG(st.st_mode) or st.st_size > MAX_METADATA_BYTES:
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        name, file = meta.get("name"), meta.get("path")
        if not isinstance(name, str) or not isinstance(file, str) or not name or not file:
            return None
        weights = Path(file)
        if not weights.is_absolute():
            weights = folder / weights
        wst = os.lstat(weights)
        if _is_link(wst) or not stat.S_ISREG(wst.st_mode):
            return None
        inside = os.path.commonpath([_key(weights), _key(folder)]) == _key(folder)
        return (name, weights) if inside else None
    except (OSError, ValueError):
        return None


def find(name: str) -> Optional[Path]:
    """The weights file of the library model called ``name``, or None."""
    from cellquant.core.segmentation import finetune

    lib = Path(finetune.MODEL_LIBRARY)
    try:
        folders = sorted(p for p in lib.iterdir())
    except OSError:
        return None
    for folder in folders:
        found = _weights_of(folder)
        if found is not None and found[0] == name:
            return found[1]
    return None


def is_built_in(name: str) -> bool:
    """A Cellpose model name (whatever the installed Cellpose loads for it)."""
    return name in model_names._LABELS or name == model_names.CELLPOSE_SAM


def resolve(model_type: str, custom_model_path: Optional[str] = None) -> Optional[str]:
    """The weights file to load for this request, or None for a built-in
    Cellpose name. Raises :class:`ModelRefused` for a name that is neither,
    or a path that is not exactly that model's library file."""
    if is_built_in(model_type):
        if custom_model_path:
            raise ModelRefused(f"'{model_type}' is a built-in Cellpose model: no model file may be sent with it.")
        return None
    weights = find(model_type)
    if weights is None:
        raise ModelRefused(f"There is no fine-tuned model called '{model_type}' in the model library.")
    if custom_model_path and _key(custom_model_path) != _key(weights):
        raise ModelRefused(f"The model file sent is not the one of the fine-tuned model '{model_type}'.")
    return str(weights)


def weights_record(name: str, file: str) -> dict:
    """``{"name", "file", "sha256"}`` of the weights about to be loaded."""
    h = hashlib.sha256()
    with open(file, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"name": name, "file": file, "sha256": h.hexdigest()}

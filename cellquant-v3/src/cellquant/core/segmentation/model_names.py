"""Which Cellpose model a model name really loads with the installed Cellpose.

Cellpose 4 has one built-in model, Cellpose-SAM ("cpsam"). Given any other
name that is neither an existing model file nor listed in Cellpose's own model
folder, it loads Cellpose-SAM instead (it only logs a warning). CellposeEngine
hands names to Cellpose unchanged, so a run asked for "cyto3" or "nuclei" was
really a Cellpose-SAM run. This module names the model that was used, so the
run log and the results metadata say so; it does not change what is loaded.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

CELLPOSE_SAM = "cpsam"

_LABELS = {
    "cpsam": "Cellpose-SAM",
    "cyto": "Cyto",
    "cyto2": "Cyto2",
    "cyto3": "Cyto3",
    "nuclei": "Nuclei",
    "tissuenet_cp3": "TissueNet",
    "livecell": "LiveCell",
    "livecell_cp3": "LiveCell",
}

MODELS_USED_FILE = "models_used.json"


def _installed_names() -> list:
    """Model names the installed Cellpose resolves to a model of that name."""
    try:
        from cellpose import models
    except Exception:  # no Cellpose: nothing will load at all
        return [CELLPOSE_SAM]
    names = list(getattr(models, "MODEL_NAMES", [CELLPOSE_SAM]))
    try:
        names.extend(models.get_user_models())
    except Exception:
        pass
    return names


def label(name: str) -> str:
    return _LABELS.get(name, name)


def model_actually_used(model_type: str, custom_model_path: Optional[str] = None) -> dict:
    """What CellposeEngine(model_type, custom_model_path=...) really loads.

    Returns ``requested`` (the name asked for), ``used`` (the model loaded),
    ``label`` (how to show it) and ``substituted`` (True when Cellpose loads
    Cellpose-SAM in place of what was asked for).
    """
    asked = custom_model_path or model_type
    if custom_model_path and os.path.exists(custom_model_path):
        return {"requested": model_type, "used": custom_model_path,
                "label": f"{model_type or Path(custom_model_path).name} (fine-tuned)", "substituted": False}
    if not custom_model_path and model_type and os.path.exists(model_type):
        return {"requested": model_type, "used": model_type,
                "label": f"{Path(model_type).name} (fine-tuned)", "substituted": False}
    if not custom_model_path and model_type in _installed_names():
        return {"requested": model_type, "used": model_type, "label": label(model_type), "substituted": False}
    why = "model file not found" if custom_model_path else "not in the installed Cellpose"
    return {"requested": asked, "used": CELLPOSE_SAM,
            "label": f"Cellpose-SAM (was: {label(model_type)})", "substituted": True, "reason": why}


def describe(info: dict) -> str:
    """One log line for the model a run used."""
    if not info["substituted"]:
        return f"model: {info['label']}"
    return (f"model: {info['label']} - '{info['requested']}' is {info['reason']}, "
            "so Cellpose loads Cellpose-SAM in its place (as it did in every earlier run with this setting)")


def record_models_used(directory: Path, section: str, entry: dict) -> None:
    """Merge ``entry`` under ``section`` of <output>/results/models_used.json.

    Best-effort: metadata must never fail an analysis that already succeeded.
    """
    try:
        path = Path(directory) / "results" / MODELS_USED_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        data[section] = entry
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"[CellQuant] Warning: could not record the models used: {exc}")

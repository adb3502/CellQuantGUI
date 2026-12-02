"""The run record: <output>/results/analysis_runs.json.

One entry per segmentation or quantification run, appended, never rewritten,
so an output folder says how each of its results was made: which model
segmented which image, which nucleus model the mitochondrial correction used,
and (for quantification) which settings were applied. This file is the only
addition to the output folder layout.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

RUN_RECORD_FILE = "analysis_runs.json"
EXISTING_MASK = "existing mask — model not recorded by this run"


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def append_run(directory, entry: dict) -> None:
    """Append ``entry`` to the run record. Best-effort: never fails an analysis."""
    try:
        path = Path(directory) / "results" / RUN_RECORD_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
            data = {"runs": [], **({"unreadable_earlier_content": data} if data else {})}
        data["runs"].append(entry)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    except Exception as exc:
        print(f"[CellQuant] Warning: could not update the run record: {exc}")

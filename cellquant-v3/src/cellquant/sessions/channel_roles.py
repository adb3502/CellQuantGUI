"""The channel table saved beside an experiment folder (``.cellquant_channel_config.json``).

Format 2 (from 2026-12): ``{"version": 2, "nuc_cyto_defaults_reset": true,
"roles": [...]}``. Earlier versions saved the bare list of roles, with
``isNuclearQuant`` ticked on the nuclear stain and ``isCytoQuant`` on the
whole-cell channel by default; nothing ever measured them. When such a list
is read, both are reset to off (they were defaults, not choices); the next
save writes format 2, whose marker records that the reset happened, so the
person's later choices are kept.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

ROLES_FILE = ".cellquant_channel_config.json"
FORMAT = 2
RESET_MARKER = "nuc_cyto_defaults_reset"
REGION_FIELDS = ("isNuclearQuant", "isCytoQuant")


def read_roles(path: Path) -> Optional[list]:
    """The saved roles, or None when there are none that can be read. Reads only."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and isinstance(data.get("roles"), list):
        roles = data["roles"]
        return roles if data.get(RESET_MARKER) is True else _reset(roles)
    if isinstance(data, list):
        return _reset(data)
    return None


def write_roles(path: Path, roles: list) -> None:
    payload = {"version": FORMAT, RESET_MARKER: True, "roles": roles}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _reset(roles: list) -> list:
    return [{**r, **{f: False for f in REGION_FIELDS}} if isinstance(r, dict) else r for r in roles]

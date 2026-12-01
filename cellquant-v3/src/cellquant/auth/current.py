"""Who is signed in to this engine.

One engine serves one app window with one signed-in person at a time, so this
is process-global on purpose. Other engines read it only as "in use by <name>".
"""

from __future__ import annotations

_current: str | None = None


def set_current_login(username: str | None) -> None:
    global _current
    _current = username or None


def get_current_login() -> str:
    return _current or "unknown"

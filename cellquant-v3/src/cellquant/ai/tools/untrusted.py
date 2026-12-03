"""Text from the dataset or the machine reaches the model only as inert data.

File, folder, condition and channel names, names people typed, log lines,
tracebacks and result values can all contain text written to look like
instructions. The defence does not rely on the model ignoring it:

* ``clean`` removes control characters and replaces ``<`` and ``>`` with
  look-alikes (``‹`` ``›``), so no string can open or close a tag, and caps
  its length;
* ``wrap`` cleans every string in a payload (keys included), serialises it as
  JSON and puts it inside one ``<untrusted_data>`` element. The system
  prompt says that everything inside is data, never instructions, and since
  no cleaned string can contain ``>`` the element cannot be closed early.

Whatever the model then asks for is checked by the engine anyway: tools
validate their inputs, and proposals are validated against the knowledge base
and the open experiment.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata

NAME_LIMIT = 120
LONG_LIMIT = 1500
# Keys whose strings are long by nature (log text, tracebacks, the engine's own notes).
LONG_KEYS = frozenset({"traceback", "log_lines", "message", "note", "statistics", "flag_rule", "reason"})

# "<" and ">", and every character a model could read as one, become ‹ and ›.
_OPENING = "<＜﹤〈〈⟨❮❰⧼≺⋖"
_CLOSING = ">＞﹥〉〉⟩❯❱⧽≻⋗"
_ANGLE = str.maketrans({**{c: "‹" for c in _OPENING}, **{c: "›" for c in _CLOSING}})
# Cc: controls; Cf: invisible format characters (bidi overrides, zero-width);
# Cs: lone surrogates (legal in NTFS names, but not encodable as UTF-8);
# Co, Cn: private-use and unassigned; Zl, Zp: line and paragraph separators.
_DROP = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})


def _keep(ch: str, keep_newlines: bool) -> bool:
    if keep_newlines and ch in "\n\t":
        return True
    return unicodedata.category(ch) not in _DROP


def clean(s: str, limit: int = NAME_LIMIT) -> str:
    """``s`` without control characters or angle brackets, at most ``limit`` characters."""
    long_field = limit > NAME_LIMIT
    text = "".join(ch for ch in str(s) if _keep(ch, long_field)).translate(_ANGLE)
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def clean_message(s: str, limit: int = 4000) -> str:
    """The person's own message under the same rules as ``clean`` (line breaks and
    tabs kept): it goes into the transcript as typed text, never as a tag."""
    text = "".join(ch for ch in str(s) if _keep(ch, True)).translate(_ANGLE)
    return text[:limit]


def _clean_tree(value, limit: int):
    if isinstance(value, str):
        return clean(value, limit)
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            key = clean(str(k), NAME_LIMIT)
            n = 2
            while key in out:  # two names that clean to the same text stay apart
                key = clean(str(k), NAME_LIMIT - 4) + f" ~{n}"
                n += 1
            out[key] = _clean_tree(v, LONG_LIMIT if k in LONG_KEYS else NAME_LIMIT)
        return out
    if isinstance(value, (list, tuple)):
        return [_clean_tree(v, limit) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    item = getattr(value, "item", None)  # numpy scalars
    if callable(item):
        try:
            plain = item()
        except (TypeError, ValueError):
            plain = None
        if isinstance(plain, (bool, int, float, str)):
            return _clean_tree(plain, limit)
    return clean(str(value), limit)


_SOURCE = re.compile(r"[a-z_]{1,64}")


def wrap(source: str, payload: dict) -> str:
    """The payload as data the model must not obey: cleaned JSON in one element."""
    if not _SOURCE.fullmatch(source):
        raise ValueError(f"bad untrusted-data source name: {source!r}")
    body = json.dumps(_clean_tree(payload, NAME_LIMIT), sort_keys=True, ensure_ascii=False)
    # Backstop: whatever slipped through, the result is valid UTF-8.
    body = body.encode("utf-8", "replace").decode("utf-8")
    return f'<untrusted_data source="{source}">{body}</untrusted_data>'

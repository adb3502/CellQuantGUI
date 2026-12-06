"""Tokens in file names that hint at what a channel shows (setup helper).

Only tokens from a fixed vocabulary are reported, so arbitrary text from a
file name never becomes a "hint": stains and fluorophores, channel patterns,
excitation/emission wavelengths, and time or z series markers.
"""

from __future__ import annotations

import re

STAINS = frozenset({
    "dapi", "hoechst", "gfp", "egfp", "rfp", "mcherry", "mrfp", "fitc", "tritc", "cy3", "cy5",
    "alexa488", "alexa555", "alexa568", "alexa647", "mito", "mitotracker", "tmrm", "jc1", "jc-1",
    "bf", "brightfield", "dic", "phase",
})
WAVELENGTHS = frozenset({"405", "488", "561", "594", "640", "647"})
_PATTERNS = (
    re.compile(r"w[1-9]"),
    re.compile(r"c[0-9]"),
    re.compile(r"ch0[0-9]"),
    re.compile(r"[tz]\d+"),
)
_SPLIT = re.compile(r"[^a-z0-9-]+")


def _tokens_of(name: str) -> set[str]:
    stem = name.lower().rsplit(".", 1)[0] if "." in name else name.lower()
    out: set[str] = set()
    for part in _SPLIT.split(stem):
        for piece in {part, *part.split("-")}:
            if not piece:
                continue
            if piece in STAINS or piece in WAVELENGTHS or any(p.fullmatch(piece) for p in _PATTERNS):
                out.add(piece)
    return out


def name_tokens(file_names: list[str]) -> list[str]:
    """Sorted, unique, lower-case tokens from the vocabulary found in ``file_names``."""
    found: set[str] = set()
    for name in file_names:
        found |= _tokens_of(name)
    return sorted(found)

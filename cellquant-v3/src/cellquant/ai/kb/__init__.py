"""The assistant's knowledge base: parameters, concepts, screens and controls.

Built from four files in this folder:

* ``params.generated.json``: every parameter, its type, default and choices,
  generated from the code by ``scripts/make_ai_kb.py`` (never edit by hand);
* ``params.toml``: the hand-written, plain-language notes for each parameter,
  its label, screen, unit and valid range;
* ``concepts.toml`` and ``screens.toml``: background concepts, and the
  screens with their purpose, steps and non-parameter controls.

``controls.generated.json`` (also generated) joins the parameters shown on a
screen with the screens' own controls. ``tests/ai/test_kb.py`` fails whenever
the code and the notes disagree.

The knowledge base needs no provider, consent or network: the Explain
buttons read it directly.
"""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

# Read through importlib.resources, so the files are found wherever the package
# is installed (a wheel, the desktop engine's site-packages, even a zip).
KB_DIR = resources.files(__name__)

# The files whose content defines the knowledge base, in hashing order.
VERSIONED_FILES = ("params.toml", "concepts.toml", "screens.toml", "params.generated.json")
CONTROLS_FILE = "controls.generated.json"

NUMERIC_TYPES = ("int", "float")
FILE_TYPES = ("path", "list[path]")


class KbValueError(ValueError):
    """A value that does not fit a parameter; the message is one plain sentence."""


@dataclass(frozen=True)
class Param:
    id: str
    label: str
    screen: str
    control: str  # "" when no control on any screen shows it
    type: str  # bool | int | float | str | path | list[str] | list[path]
    default: Any
    choices: list[str] | None
    range: tuple[float, float] | None
    unit: str
    plain: str
    when_to_change: str
    raise_: str
    lower: str
    pitfalls: str
    source: str
    nullable: bool = False
    range_note: str = ""
    no_effect: bool = False  # the code ignores this setting in this version
    ineffective_values: tuple = ()  # values the code treats as "off"


@dataclass(frozen=True)
class Concept:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Screen:
    id: str
    route: str
    title: str
    purpose: str
    steps: tuple[str, ...]


@dataclass(frozen=True)
class Control:
    id: str
    screen: str
    label: str
    anchor: str
    param_id: str | None


@dataclass(frozen=True)
class KnowledgeBase:
    params: dict[str, Param]
    concepts: dict[str, Concept]
    screens: dict[str, Screen]
    controls: dict[str, Control]
    version: str


def _read_text(name: str) -> str:
    # A Windows checkout may have CRLF line endings; the content is the same.
    return (KB_DIR / name).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def _version() -> str:
    digest = hashlib.sha256()
    for name in VERSIONED_FILES:
        data = _read_text(name).encode("utf-8")
        digest.update(name.encode("ascii") + b"\0" + str(len(data)).encode("ascii") + b"\0" + data)
    return digest.hexdigest()[:12]


@lru_cache(maxsize=1)
def load_kb() -> KnowledgeBase:
    """The knowledge base. Parameters are those present in both the generated
    list and the notes; the drift tests make sure that is all of them."""
    generated = {row["id"]: row for row in json.loads(_read_text("params.generated.json"))}
    notes = tomllib.loads(_read_text("params.toml"))
    params = {}
    for pid in sorted(generated.keys() & notes.keys()):
        row, note = generated[pid], notes[pid]
        rng = note.get("range")
        params[pid] = Param(
            id=pid,
            label=note["label"],
            screen=note["screen"],
            control=note.get("control", ""),
            type=row["type"],
            default=row["default"],
            choices=row["choices"] if row["choices"] is not None else note.get("choices"),
            range=(rng[0], rng[1]) if rng is not None else None,
            unit=note.get("unit", ""),
            plain=note["plain"],
            when_to_change=note["when_to_change"],
            raise_=note.get("raise", ""),
            lower=note.get("lower", ""),
            pitfalls=note.get("pitfalls", ""),
            source=row["source"],
            nullable=bool(row.get("nullable", False)),
            range_note=note.get("range_note", ""),
            no_effect=bool(note.get("no_effect", False)),
            ineffective_values=tuple(note.get("ineffective_values", ())),
        )
    concepts = {cid: Concept(cid, c["title"], c["text"]) for cid, c in sorted(
        tomllib.loads(_read_text("concepts.toml")).items())}
    screens_doc = tomllib.loads(_read_text("screens.toml"))
    screens = {sid: Screen(sid, s["route"], s["title"], s["purpose"], tuple(s["steps"]))
               for sid, s in sorted(screens_doc["screens"].items())}
    controls = {row["id"]: Control(row["id"], row["screen"], row["label"], row["anchor"], row["param_id"])
                for row in json.loads(_read_text(CONTROLS_FILE))}
    return KnowledgeBase(params, concepts, screens, dict(sorted(controls.items())), _version())


# ── Validation ─────────────────────────────────────────────────────


def _fmt(x: float) -> str:
    return f"{x:g}"


def _number(p: Param, value) -> float | int:
    name = p.id.rsplit(".", 1)[1]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise KbValueError(f"{name} must be a number")
    if p.type == "int":
        if value != int(value):
            raise KbValueError(f"{name} must be a whole number")
        value = int(value)
    else:
        value = float(value)
    lo, hi = p.range
    if not lo <= value <= hi:
        raise KbValueError(f"{name} must be between {_fmt(lo)} and {_fmt(hi)}")
    return value


def _text(p: Param, value) -> str:
    name = p.id.rsplit(".", 1)[1]
    if not isinstance(value, str):
        raise KbValueError(f"{name} must be text")
    if p.choices is not None and value not in p.choices:
        raise KbValueError(f"{name} must be one of: {', '.join(p.choices)}")
    return value


def validate_value(kb: KnowledgeBase, param_id: str, value: object) -> object:
    """``value`` coerced to the parameter's type, or ``KbValueError`` saying why not."""
    p = kb.params.get(param_id)
    if p is None:
        raise KbValueError(f"{param_id} is an unknown parameter")
    name = param_id.rsplit(".", 1)[1]
    if p.type in FILE_TYPES:
        raise KbValueError(f"{name} is a file the person chooses; it cannot be suggested")
    if p.no_effect:
        raise KbValueError(f"{name} has no effect in this version of CellQuant; suggest something else")
    if value is None:
        if p.nullable:
            return None
        raise KbValueError(f"{name} cannot be empty")
    if p.type in NUMERIC_TYPES:
        number = _number(p, value)
        if number in p.ineffective_values:
            raise KbValueError(f"{name} of exactly {_fmt(number)} is treated as off; use a slightly different value")
        return number
    if p.type == "bool":
        if not isinstance(value, bool):
            raise KbValueError(f"{name} must be true or false")
        return value
    if p.type == "str":
        return _text(p, value)
    if p.type == "list[str]":
        if not isinstance(value, list):
            raise KbValueError(f"{name} must be a list")
        return [_text(p, v) for v in value]
    raise KbValueError(f"{name} cannot be suggested")


# ── Rendering for the model ────────────────────────────────────────


def _value(v) -> str:
    if v is None:
        return "empty"
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return _fmt(v)
    if isinstance(v, list):
        return "[" + ", ".join(str(x) for x in v) + "]"
    return str(v)


def render_kb(kb: KnowledgeBase) -> str:
    """The knowledge base as text for the cached system prompt.

    Deterministic: everything sorted, no timestamps, so the prompt prefix is
    byte-identical for one app version.
    """
    out = [f"# CellQuant knowledge base (version {kb.version})", "", "## Screens", ""]
    controls_by_screen: dict[str, list[Control]] = {}
    for c in kb.controls.values():
        controls_by_screen.setdefault(c.screen, []).append(c)
    for s in kb.screens.values():
        out.append(f"### screen {s.id}: {s.title} ({s.route})")
        out.append(s.purpose)
        out.extend(f"{i}. {step}" for i, step in enumerate(s.steps, 1))
        own = controls_by_screen.get(s.id, [])
        if own:
            out.append("Controls: " + "; ".join(f"{c.id} ({c.label})" for c in own))
        out.append("")
    out += ["## Parameters", ""]
    for p in kb.params.values():
        facts = [f"screen {p.screen}", f"type {p.type}", f"default {_value(p.default)}"]
        if p.nullable:
            facts.append("may be empty")
        if p.range is not None:
            facts.append(f"range {_fmt(p.range[0])} to {_fmt(p.range[1])}")
        if p.unit:
            facts.append(f"unit {p.unit}")
        if p.choices:
            facts.append("choices " + ", ".join(p.choices))
        facts.append(f"control {p.control}" if p.control else "not shown on any screen")
        if p.no_effect:
            facts.append("no effect in this version")
        if p.ineffective_values:
            facts.append("treated as off at exactly " + ", ".join(_fmt(v) for v in p.ineffective_values))
        out.append(f"### {p.id}: {p.label}")
        out.append("; ".join(facts))
        out.append(f"What it does: {p.plain}")
        out.append(f"When to change: {p.when_to_change}")
        if p.raise_:
            out.append(f"Raise when: {p.raise_}")
        if p.lower:
            out.append(f"Lower when: {p.lower}")
        if p.pitfalls:
            out.append(f"Pitfalls: {p.pitfalls}")
        if p.range_note:
            out.append(f"Range note: {p.range_note}")
        out.append("")
    out += ["## Concepts", ""]
    for c in kb.concepts.values():
        out.append(f"### concept {c.id}: {c.title}")
        out.append(c.text)
        out.append("")
    return "\n".join(out)

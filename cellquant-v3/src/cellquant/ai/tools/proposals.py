"""Proposal tools: they never act. Each validates what the model suggests and
returns a ``Proposal`` card; the person applies or dismisses it.

Rules for settings proposals (``propose_settings``):

* every value passes ``kb.validate_value`` (type, range, choices; settings
  with no effect and values the code treats as "off" are refused);
* only parameters that a screen shows can be proposed, because applying goes
  through that screen's own controls; per-channel fields of the channel
  table cannot be proposed here;
* per-condition settings need a condition of the open experiment, and other
  settings must not name one;
* all changes are on one screen, at most 12, no parameter twice, and none
  equal to the value already set;
* each change carries its label, unit, current value and new value.
"""

from __future__ import annotations

import uuid
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from cellquant.ai.kb import KbValueError, load_kb, validate_value
from cellquant.ai.tools import ToolContext, ToolError, ToolOutput, register
from cellquant.ai.tools.context import conditions_of, current_value
from cellquant.ai.tools.untrusted import clean
from cellquant.api.schemas.ai import Change, NavTarget, Proposal, RoleChange

MAX_CHANGES = 12
_OVERRIDE = "segmentation.override."

_KB = load_kb()
_TARGETS = tuple(sorted(set(_KB.screens) | set(_KB.controls)))
_PARAM_IDS = tuple(_KB.params)


class NavigationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Literal[_TARGETS]  # type: ignore[valid-type]
    reason: str = Field(min_length=1, max_length=200)


@register("propose_navigation", "Offer the person a 'Take me there' button for a screen or a control. "
          "Nothing happens until they click it.", NavigationInput, "proposal")
async def propose_navigation(ctx: ToolContext, args: NavigationInput) -> ToolOutput:
    kb = ctx.kb
    if args.target in kb.screens:
        screen, control = args.target, None
    else:
        control = args.target
        screen = kb.controls[control].screen
    title = f"Go to {kb.screens[screen].title}"
    if control:
        title += f" › {kb.controls[control].label}"
    return ToolOutput({}, proposal=Proposal(
        id=uuid.uuid4().hex, kind="navigate", title=title, reason=args.reason,
        session_id=getattr(ctx.session, "id", None),
        navigate=NavTarget(screen=screen, control=control, route=kb.screens[screen].route),
    ))


class RoleRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    suffix: str = Field(min_length=1, max_length=120)
    role: Literal["nuclear", "whole_cell", "marker"]
    name: str = Field(min_length=1, max_length=40)
    use_for_segmentation: bool
    quantify: bool
    is_mitochondrial: bool = False


class ChannelRolesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[RoleRow] = Field(min_length=1, max_length=40)
    reason: str = Field(min_length=1, max_length=300)


# Proposal row field -> (channel-table key in the page, knowledge-base parameter)
ROLE_FIELDS = {
    "role": ("role", "experiment.channel.role"),
    "name": ("name", "experiment.channel.name"),
    "use_for_segmentation": ("useForSegmentation", "experiment.channel.useForSegmentation"),
    "quantify": ("quantify", "experiment.channel.quantify"),
    "is_mitochondrial": ("isMitochondrial", "experiment.channel.isMitochondrial"),
}


def build_role_rows(ctx: ToolContext, rows: list[dict]) -> list[dict]:
    """Validated channel-role rows with the page's current values (shared with the apply check)."""
    from cellquant.ai.tools.context import suffixes_of

    if ctx.session is None:
        raise ToolError("no experiment is open")
    detected = suffixes_of(ctx.session)
    seen: set[str] = set()
    current = {str(r.get("suffix")): r for r in (ctx.ui.channel_roles or []) if isinstance(r, dict)}
    out = []
    for row in rows:
        suffix = row["suffix"]
        if suffix not in detected:
            raise ToolError("suffix is not a channel of the open experiment")
        if suffix in seen:
            raise ToolError("a channel appears twice")
        seen.add(suffix)
        if row.get("is_mitochondrial") and row["role"] != "marker":
            raise ToolError("only Marker channels can be marked as mitochondrial")
        to, before = {}, {}
        for field, (key, pid) in ROLE_FIELDS.items():
            value = clean(row[field], 40) if field == "name" else row[field]
            try:
                to[key] = validate_value(ctx.kb, pid, value)
            except KbValueError as exc:
                raise ToolError(str(exc)) from None
            cur = current.get(suffix, {}).get(key)
            before[key] = cur if isinstance(cur, (str, bool)) else None
        if not to["name"].strip():
            raise ToolError("name must not be empty")
        if to["name"].lstrip()[:1] in ("=", "+", "-", "@"):
            # The name becomes a column header in exported tables: no spreadsheet formula.
            raise ToolError("name must not start with =, +, - or @")
        out.append({"suffix": suffix, "from": before, "to": to})
    missing = sorted(set(detected) - seen)
    if missing:
        raise ToolError(f"give a row for every channel; missing {len(missing)}")
    if sum(1 for r in out if r["to"]["role"] == "nuclear") > 1:
        raise ToolError("at most one channel can have the Nuclear role")
    return out


@register("propose_channel_roles", "Suggest the channel table: for every detected channel suffix, its role "
          "(nuclear, whole_cell or marker), a short name, and whether it is used to find cells, measured, and "
          "a mitochondrial stain. The person sees the exact change and applies or dismisses it.",
          ChannelRolesInput, "proposal")
async def propose_channel_roles(ctx: ToolContext, args: ChannelRolesInput) -> ToolOutput:
    rows = build_role_rows(ctx, [r.model_dump() for r in args.rows])
    screen = ctx.kb.screens["experiment"]
    return ToolOutput({}, categories={"settings", "names"}, proposal=Proposal(
        id=uuid.uuid4().hex, kind="channel_roles", title=f"{screen.title}: channel table ({len(rows)} channels)",
        reason=args.reason, session_id=ctx.session.id, channel_roles=tuple(RoleChange.model_validate(r) for r in rows),
        navigate=NavTarget(screen="experiment", control="experiment.channel_table", route=screen.route),
    ))


class ChangeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    param_id: Literal[_PARAM_IDS]  # type: ignore[valid-type]
    value: Any = None


class SettingsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    changes: list[ChangeInput] = Field(min_length=1, max_length=MAX_CHANGES)
    condition: Optional[str] = Field(default=None, max_length=300)
    reason: str = Field(min_length=1, max_length=300)


def _fmt(v) -> str:
    if v is None:
        return "empty"
    if isinstance(v, bool):
        return "on" if v else "off"
    return str(v)


def build_changes(ctx: ToolContext, changes: list[tuple[str, object]], condition: str | None) -> list[Change]:
    """Validated changes, or ``ToolError`` saying what is wrong (shared with the apply check)."""
    kb = ctx.kb
    if condition is not None:
        if ctx.session is None:
            raise ToolError("no experiment is open, so there are no conditions")
        if condition not in conditions_of(ctx.session):
            raise ToolError("condition is not a condition of the open experiment")
    seen: set[str] = set()
    screens: set[str] = set()
    out: list[Change] = []
    for pid, raw in changes:
        p = kb.params[pid]
        if pid in seen:
            raise ToolError(f"{pid} appears twice")
        seen.add(pid)
        if not p.control:
            raise ToolError(f"{pid} is not shown on any screen, so it cannot be suggested")
        if pid.startswith("experiment.channel."):
            raise ToolError(f"{pid} is set per channel in the channel table and cannot be suggested here")
        if pid.startswith(_OVERRIDE) and condition is None:
            raise ToolError(f"{pid} is a per-condition setting: give the condition")
        if not pid.startswith(_OVERRIDE) and condition is not None:
            raise ToolError(f"{pid} is not a per-condition setting: leave out the condition")
        try:
            value = validate_value(kb, pid, raw)
        except KbValueError as exc:
            raise ToolError(str(exc)) from None
        before = current_value(ctx, p, condition)
        if before == value:
            raise ToolError(f"{pid} is already {_fmt(value)}")
        screens.add(p.screen)
        out.append(Change(param_id=pid, label=p.label, unit=p.unit, condition=condition,
                          from_value=before, to_value=value))
    if len(screens) > 1:
        raise ToolError("suggest changes for one screen at a time")
    return out


@register("propose_settings", "Suggest new values for settings. The person sees each exact change and applies "
          "or dismisses it; nothing changes until they click Apply. Values must be valid for each parameter.",
          SettingsInput, "proposal")
async def propose_settings(ctx: ToolContext, args: SettingsInput) -> ToolOutput:
    changes = build_changes(ctx, [(c.param_id, c.value) for c in args.changes], args.condition)
    first = ctx.kb.params[changes[0].param_id]
    screen = ctx.kb.screens[first.screen]
    # The condition name comes from the dataset: shown cleaned (no bidi tricks, no tags).
    where = f" for {clean(args.condition)}" if args.condition else ""
    title = f"{screen.title}{where}: " + "; ".join(
        f"{c.label}: {_fmt(c.from_value)} → {_fmt(c.to_value)}" for c in changes)
    return ToolOutput({}, categories={"settings"}, proposal=Proposal(
        id=uuid.uuid4().hex, kind="settings", title=title, reason=args.reason,
        session_id=getattr(ctx.session, "id", None), changes=tuple(changes),
        navigate=NavTarget(screen=screen.id, control=first.control, route=screen.route),
    ))

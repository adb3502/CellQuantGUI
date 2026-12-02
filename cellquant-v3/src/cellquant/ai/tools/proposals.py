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

Run and export proposals (``propose_run``, ``propose_export``) start
nothing: the card's button does what the page's own Run or Export button does,
after ``/apply`` has re-checked the proposal with ``check_run`` /
``check_export`` against the experiment as it is then. Both refuse a
read-only project. A segmentation run is refused when **any** image set
already has masks (on disk or in memory), so the assistant can never start a
run over masks, edited by hand or not; there is no "start fresh" option, no
choice of images and no file path in either input.
"""

from __future__ import annotations

import uuid
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from cellquant.ai.kb import KbValueError, load_kb, validate_value
from cellquant.ai.tools import ToolContext, ToolError, ToolOutput, register
from cellquant.ai.tools.context import conditions_of, current_value
from cellquant.ai.tools.untrusted import clean
from cellquant.api.schemas.ai import Change, ExportSpec, NavTarget, Proposal, RoleChange, RunSpec

MAX_CHANGES = 12
_OVERRIDE = "segmentation.override."

_KB = load_kb()
_TARGETS = tuple(sorted(set(_KB.screens) | set(_KB.controls)))
_PARAM_IDS = tuple(_KB.params)


class NavigationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Literal[_TARGETS]  # type: ignore[valid-type]
    # Only with target "editor": open the Mask Editor at this image set (both checked).
    condition: Optional[str] = Field(default=None, max_length=300)
    base_name: Optional[str] = Field(default=None, max_length=300)
    reason: str = Field(min_length=1, max_length=200)


def _editor_route(ctx: ToolContext, condition: str | None, base_name: str | None) -> str:
    from urllib.parse import quote, urlencode

    if condition is None or base_name is None:
        raise ToolError("give both condition and base_name to open the editor at an image set")
    if ctx.session is None:
        raise ToolError("no experiment is open")
    cond = conditions_of(ctx.session).get(condition)
    if cond is None:
        raise ToolError("condition is not a condition of the open experiment")
    if base_name not in (cond.get("image_sets") or {}):
        raise ToolError("base_name is not an image set of that condition")
    return "/editor?" + urlencode({"condition": condition, "base": base_name}, quote_via=quote)


@register("propose_navigation", "Offer the person a 'Take me there' button for a screen or a control. With "
          "target 'editor' and a condition and base_name, the button opens the Mask Editor at that image set. "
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
    route, condition, base_name = kb.screens[screen].route, None, None
    if args.condition is not None or args.base_name is not None:
        if args.target != "editor":
            raise ToolError("condition and base_name are only for the editor target")
        route = _editor_route(ctx, args.condition, args.base_name)
        condition, base_name = args.condition, args.base_name
        # Names from the dataset: shown cleaned in the title, matched raw for the route.
        title += f" › {clean(condition)} / {clean(base_name)}"
    return ToolOutput({}, proposal=Proposal(
        id=uuid.uuid4().hex, kind="navigate", title=title, reason=args.reason,
        session_id=getattr(ctx.session, "id", None),
        navigate=NavTarget(screen=screen, control=control, route=route, condition=condition, base_name=base_name),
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


# ── Runs and exports ───────────────────────────────────────────────

READ_ONLY = "This project is open read-only, so nothing can be run from here."
EXPORT_READ_ONLY = "This project is open read-only, so nothing can be exported from here."
MASKS_EXIST = ("Masks already exist for these images. Re-running segmentation would replace them, so the "
               "assistant can't start it. Use the Segmentation screen if you want to re-run.")
NO_MASKS = "There are no masks yet. Run segmentation first."
REPLACES_RESULTS = "This replaces the current results table."
NO_RESULTS = "There are no results to export yet."
NO_ROI_MASKS = "There are no masks to export as ROIs yet."
BUSY = "CellQuant is already working on this experiment. Wait for it to finish, then ask again."


def image_sets_of(session) -> list[tuple[str, str]]:
    return [(c, b) for c, cond in sorted(conditions_of(session).items())
            for b in sorted(cond.get("image_sets") or {})]


def masked_image_sets(session) -> set[tuple[str, str]]:
    """Image sets with masks, in memory or saved. Looked up without creating any folder
    (``Session.get_mask_path`` would create one)."""
    from pathlib import Path

    found = {(c, b) for c, by_base in (getattr(session, "masks", None) or {}).items() for b in by_base or {}}
    root = Path(session.directory) / "masks"
    for c, b in image_sets_of(session):
        if (root / c / f"{b}_masks.npy").is_file():
            found.add((c, b))
    return found


def has_results(session) -> bool:
    from pathlib import Path

    df = getattr(session, "results_df", None)
    if df is not None:
        return len(df) > 0
    return (Path(session.directory) / "results" / "ctcf_results.parquet").is_file()


def check_run(session, action: str, queue) -> RunSpec:
    """What a run would do now, or ``ToolError`` saying why it must not be offered."""
    if session is None:
        raise ToolError("no experiment is open")
    if getattr(session, "read_only", False):
        raise ToolError(READ_ONLY)
    busy = getattr(queue, "session_busy", None)
    if callable(busy) and busy(session.id):
        raise ToolError(BUSY)
    sets = image_sets_of(session)
    masked = masked_image_sets(session)
    if action == "segmentation":
        if masked:
            raise ToolError(MASKS_EXIST)
        return RunSpec(action="segmentation", image_sets=len(sets))
    if not masked:
        raise ToolError(NO_MASKS)
    notes = (REPLACES_RESULTS,) if has_results(session) else ()
    return RunSpec(action="quantification", image_sets=len(masked & set(sets)), notes=notes)


def check_export(session, fmt: str) -> ExportSpec:
    if session is None:
        raise ToolError("no experiment is open")
    if getattr(session, "read_only", False):
        raise ToolError(EXPORT_READ_ONLY)  # exporting writes into the project's output folder
    if fmt == "rois":
        if not has_results(session):
            raise ToolError(NO_RESULTS)
        if not masked_image_sets(session):
            raise ToolError(NO_ROI_MASKS)
    elif not has_results(session):
        raise ToolError(NO_RESULTS)
    return ExportSpec(format=fmt)


class RunInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["segmentation", "quantification"]
    reason: str = Field(min_length=1, max_length=300)


@register("propose_run", "Offer the person a button that runs segmentation (finding cells) or quantification "
          "(measuring them) on the open experiment, exactly as the screen's own Run button does. Nothing runs "
          "until they click. Refused while any image set already has masks (segmentation), when there are no "
          "masks (quantification), or when the project is read-only.", RunInput, "proposal")
async def propose_run(ctx: ToolContext, args: RunInput) -> ToolOutput:
    import anyio

    spec = await anyio.to_thread.run_sync(check_run, ctx.session, args.action, ctx.queue)
    screen = ctx.kb.screens[args.action if args.action == "quantification" else "segmentation"]
    what = "Find cells (segmentation)" if args.action == "segmentation" else "Measure cells (quantification)"
    return ToolOutput({}, categories={"settings"}, proposal=Proposal(
        id=uuid.uuid4().hex, kind="run", title=f"{what} on {spec.image_sets} image sets", reason=args.reason,
        session_id=ctx.session.id, run=spec,
        navigate=NavTarget(screen=screen.id, control=f"{screen.id}.run", route=screen.route),
    ))


class ExportInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["csv", "excel", "rois"]
    reason: str = Field(min_length=1, max_length=300)


@register("propose_export", "Offer the person a button that exports the results as CSV or Excel, or the cell "
          "outlines as ImageJ ROIs, exactly as the Results screen's own buttons do (the file goes where those "
          "buttons put it). Nothing is exported until they click.", ExportInput, "proposal")
async def propose_export(ctx: ToolContext, args: ExportInput) -> ToolOutput:
    import anyio

    spec = await anyio.to_thread.run_sync(check_export, ctx.session, args.format)
    screen = ctx.kb.screens["results"]
    label = {"csv": "CSV", "excel": "Excel", "rois": "ImageJ ROIs"}[args.format]
    return ToolOutput({}, categories={"settings"}, proposal=Proposal(
        id=uuid.uuid4().hex, kind="export", title=f"Export {label}", reason=args.reason,
        session_id=ctx.session.id, export=spec,
        navigate=NavTarget(screen="results", control=f"results.export_{args.format}", route=screen.route),
    ))

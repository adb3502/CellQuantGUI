"""The fixed list of tools the assistant may call.

Read tools look at the open experiment, the current settings, the knowledge
base and recent errors; they have no side effects and never write into a
project. Proposal tools never act: they validate what the model suggests and
turn it into a ``Proposal`` card that the person applies or dismisses.

There is no tool that deletes anything, writes or overwrites masks, starts a
run, or takes a file path. Every input is validated by a pydantic model with
``extra="forbid"`` before a tool runs; every result reaches the model only as
``untrusted.wrap(...)``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Literal

from pydantic import BaseModel, ValidationError

from cellquant.ai.config import AiSettings
from cellquant.ai.kb import KnowledgeBase
from cellquant.ai.providers.base import ImagePart, ProviderCaps, ToolCall, ToolResult, ToolSpec
from cellquant.ai.tools.untrusted import wrap
from cellquant.ai.types import DataCategory
from cellquant.api.schemas.ai import AppState, Proposal, UiSnapshot

logger = logging.getLogger(__name__)

PROPOSAL_ACK = {"status": "shown to the person; they decide"}


class ToolError(Exception):
    """A request the tool refuses; the message goes back to the model as an error result."""


@dataclass
class ToolContext:
    session: object | None  # cellquant.sessions.models.Session
    ui: UiSnapshot
    app_state: AppState
    settings: AiSettings
    caps: ProviderCaps
    kb: KnowledgeBase
    queue: object | None  # cellquant.tasks.queue.TaskQueue
    # Whether this login accepted a notice that mentioned image previews.
    previews_consented: bool = False
    # Previews sent in this turn (a ToolContext lives for one turn).
    previews_sent: int = 0


@dataclass
class ToolOutput:
    payload: dict
    images: list[ImagePart] = field(default_factory=list)
    proposal: Proposal | None = None
    categories: set[DataCategory] = field(default_factory=set)


@dataclass(frozen=True)
class ToolDef:
    name: str
    description: str
    input_model: type[BaseModel]
    kind: Literal["read", "proposal"]
    run: Callable[[ToolContext, BaseModel], Awaitable[ToolOutput]]


TOOLS: dict[str, ToolDef] = {}


def register(name: str, description: str, input_model: type[BaseModel], kind: Literal["read", "proposal"]):
    def deco(fn):
        if name in TOOLS:
            raise RuntimeError(f"tool {name} registered twice")
        if input_model.model_config.get("extra") != "forbid":
            raise RuntimeError(f"tool {name}: its input model must forbid extra fields")
        TOOLS[name] = ToolDef(name, description, input_model, kind, fn)
        return fn

    return deco


def tool_specs() -> list[ToolSpec]:
    """Every tool, sorted by name, with deterministic schemas (the cached prefix depends on it)."""
    specs = []
    for name in sorted(TOOLS):
        t = TOOLS[name]
        schema = json.loads(json.dumps(t.input_model.model_json_schema(), sort_keys=True))
        specs.append(ToolSpec(name, t.description, schema))
    return specs


def _validation_summary(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors(include_url=False, include_input=False)[:5]:
        loc = ".".join(str(p) for p in err.get("loc", ())) or "input"
        parts.append(f"{loc}: {err.get('msg', 'invalid')}")
    return "; ".join(parts)


def _error(call: ToolCall, message: str) -> ToolResult:
    return ToolResult(call.id, wrap("error", {"message": message}), is_error=True)


async def execute(ctx: ToolContext, call: ToolCall) -> tuple[ToolResult, Proposal | None, set[DataCategory]]:
    """Run one tool call. Invalid calls come back as error results the model can correct."""
    tool = TOOLS.get(call.name)
    if tool is None:
        return _error(call, f"unknown tool {call.name!r}"), None, set()
    if call.invalid_json is not None:
        # Not one valid JSON object (eager input streaming leaves this to us): never run,
        # sent back so the model can retry (claude-api skill, "Eager input streaming").
        return ToolResult(call.id, wrap("error", {"INVALID_JSON": call.invalid_json[:2000]}),
                          is_error=True), None, set()
    try:
        args = tool.input_model.model_validate(call.input if isinstance(call.input, dict) else {})
    except ValidationError as exc:
        return _error(call, f"invalid input: {_validation_summary(exc)}"), None, set()
    try:
        out = await tool.run(ctx, args)
    except ToolError as exc:
        return _error(call, str(exc)), None, set()
    except Exception:
        logger.exception("AI tool %s failed", call.name)
        return _error(call, "the tool failed; try something else"), None, set()
    if tool.kind == "proposal":
        return ToolResult(call.id, wrap(call.name, PROPOSAL_ACK)), out.proposal, set(out.categories)
    try:
        content = wrap(call.name, out.payload)
    except Exception:
        # Never leave a result the provider cannot send: that would break every later step.
        logger.exception("AI tool %s returned data that could not be serialised", call.name)
        return _error(call, "the tool's result could not be read; try something else"), None, set()
    return ToolResult(call.id, content, images=list(out.images)), None, set(out.categories)


# Tool modules register themselves on import.
from cellquant.ai.tools import context, preview, proposals, qc, results  # noqa: E402,F401

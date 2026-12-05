"""The system prompt and the shape of each user turn.

The system prompt is two blocks, both identical for one app version: the core
rules (``prompts/core.md``) and the knowledge base, which carries the cache
mark. Nothing per request (date, login, session, settings) appears in it, so
the cached prefix holds; dynamic context arrives only in user turns and tool
results.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

from cellquant.ai.kb import KnowledgeBase, render_kb
from cellquant.ai.providers.base import SystemBlock
from cellquant.ai.types import Feature
from cellquant.api.schemas.ai import AppState


@lru_cache(maxsize=1)
def core_rules() -> str:
    data = resources.files("cellquant.ai").joinpath("prompts", "core.md").read_bytes()
    return data.replace(b"\r\n", b"\n").decode("utf-8").strip() + "\n"


def system_blocks(kb: KnowledgeBase) -> list[SystemBlock]:
    return [SystemBlock(core_rules()), SystemBlock(render_kb(kb), cache_ttl="1h")]


def user_turn_text(app_state: AppState, feature: Feature, message: str) -> str:
    """One line of ids (validated against the knowledge base), then the person's text."""
    screen = app_state.screen or "none"
    control = app_state.focused_control or "none"
    return f'<app_state screen="{screen}" control="{control}" feature="{feature}"/>\n' + message

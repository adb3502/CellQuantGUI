"""The first-use notice (spec §11.1): what is sent to Anthropic, shown once per login.

This module is the only source of the notice text. Bump ``NOTICE_VERSION``
whenever the text changes in substance, so every login is asked again.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cellquant.ai.types import DataCategory

NOTICE_VERSION = 1

TITLE = "Before you use the assistant"

_RECIPIENT = "Anthropic, the company that makes Claude"
# Spec §11.1 says "to Anthropic" gains this clause under the test provider; it
# follows the apposition so the sentence still names who Anthropic is.
_RECIPIENT_CLI = (
    "Anthropic, the company that makes Claude, through the Claude account signed in to "
    "Claude Code on this Windows account"
)
_ITEMS = (
    "your questions",
    "the names of your experiment's folders, files, conditions and channels",
    "the settings on screen",
    "summary numbers from your results",
    "recent error messages from CellQuant",
)
_PREVIEW_ITEM = (
    "when the assistant looks at an image, a reduced-size preview of it "
    "(never the full-resolution file)"
)
_CLOSING = (
    "Nothing is sent until you ask something. "
    "Don't use the assistant for data that must not leave the lab."
)


@dataclass(frozen=True)
class Notice:
    title: str
    body: str
    categories: list[DataCategory] = field(default_factory=list)


def notice_text(previews_enabled: bool, provider_id: str | None) -> Notice:
    """The notice for the current admin settings and provider."""
    categories: list[DataCategory] = ["questions", "names", "settings", "results_numbers", "log_text"]
    if previews_enabled:
        listed = "; ".join(_ITEMS) + "; and, " + _PREVIEW_ITEM
        categories.append("image_previews")
    else:
        listed = "; ".join(_ITEMS[:-1]) + "; and " + _ITEMS[-1]
    recipient = _RECIPIENT_CLI if provider_id == "claude-cli" else _RECIPIENT
    body = f"To answer you, CellQuant sends the following to {recipient}: {listed}. {_CLOSING}"
    return Notice(title=TITLE, body=body, categories=categories)

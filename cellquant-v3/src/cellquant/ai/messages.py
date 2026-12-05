"""Every message the assistant shows a person, verbatim from spec §10.2.

This module is the only source of these strings; the webview shows the
engine's text as is. ``budget`` and ``rate_limited`` are format strings.
"""

from __future__ import annotations

MESSAGES: dict[str, str] = {
    "no_provider": (
        "The assistant is not set up on this computer. An administrator can add an "
        "Anthropic API key in Administration → AI assistant."
    ),
    "disabled": "An administrator has turned the assistant off.",
    "cli_missing": "Test connection (Claude subscription): the claude command was not found.",
    "cli_not_signed_in": (
        "Test connection (Claude subscription): Claude Code is not signed in on this Windows account."
    ),
    "budget": (
        "You have used today's AI allowance ({used} of {budget}). It resets at midnight. "
        "An administrator can raise it."
    ),
    "unavailable": (
        "Can't reach the assistant right now. Check the internet connection. "
        "Everything else in CellQuant still works."
    ),
    "auth": "The assistant's API key was rejected. Ask an administrator to check it.",
    "rate_limited": "The assistant is busy. Try again in {n} seconds.",
    "overloaded": "The assistant service is having problems. Try again in a minute.",
    "timeout": "The assistant took too long to answer and was stopped.",
    "bad_request": (
        "The assistant could not handle this request. Try rephrasing it; if it keeps happening, "
        "ask an administrator to check the assistant settings."
    ),
    "internal": "Something went wrong in the assistant. Everything else in CellQuant still works.",
    "refusal": (
        "Claude declined to answer this. Try asking in a different way. Questions about "
        "CellQuant settings and your results are always fine."
    ),
    "cut_short": "(answer cut short)",
    "step_limit": "I stopped after several steps without finishing. Try a narrower question.",
    "conversation_full": "This conversation is long. Start a new conversation to continue.",
    "stale": "These settings changed after the suggestion. Apply anyway?",
    "other_experiment": "This suggestion was for a different experiment and can no longer be applied.",
    "restarted": "CellQuant's engine restarted, so this conversation was cleared.",
}

# The message shown for each provider error code. "cancelled" has none: the
# person asked for it, and the turn simply ends.
ERROR_MESSAGE_KEYS: dict[str, str] = {
    "unavailable": "unavailable",
    "auth": "auth",
    "not_signed_in": "cli_not_signed_in",
    "rate_limited": "rate_limited",
    "overloaded": "overloaded",
    "bad_request": "bad_request",
    "timeout": "timeout",
}
SILENT_ERROR_CODES = frozenset({"cancelled"})

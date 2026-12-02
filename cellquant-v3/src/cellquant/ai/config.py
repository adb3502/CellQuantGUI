"""Admin settings for the assistant, the allowed values, and provider selection."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

ALLOWED_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2")
ALLOWED_EFFORTS = ("low", "medium", "high")
BUDGET_MIN = 10_000
BUDGET_MAX = 10_000_000

PROVIDER_ENV = "CELLQUANT_AI_PROVIDER"
CLI_PATH_ENV = "CELLQUANT_AI_CLAUDE_CLI"

ProviderId = Literal["claude-cli", "anthropic"]


@dataclass(frozen=True)
class AiSettings:
    """What an administrator chose; shared by every engine through the database."""

    enabled: bool = True
    previews_enabled: bool = True
    daily_budget: int = 300_000
    model: str = "claude-opus-5-5"
    effort: str = "medium"


@dataclass(frozen=True)
class AiLimits:
    """Fixed limits that keep parallel work, and so the budget overshoot, bounded.

    * One running turn per login per engine (a second request gets 409 on the
      same conversation, 429 otherwise).
    * ``max_conversations_per_login``: older idle conversations are dropped.
    * ``max_tool_calls_per_step``: further calls in one step get an error result.
    * ``max_previews_per_turn``: further previews are refused as data.
    * Every model step first reserves ``step_reservation_units`` in the shared
      ledger, in one database transaction that also checks the budget, and
      settles the real usage afterwards. A step starts only while
      ``spent + reserved < budget``, so across every engine the overshoot is at
      most the cost of the steps already running: one step per running turn.
      A reservation an engine never settled (it crashed) stops counting after
      ``reservation_ttl_s``.
    """

    max_conversations_per_login: int = 5
    max_tool_calls_per_step: int = 8
    max_previews_per_turn: int = 3
    step_reservation_units: int = 20_000
    reservation_ttl_s: int = 600


LIMITS = AiLimits()

_warned_values: set[str] = set()


def selected_provider_id() -> ProviderId | None:
    """Which provider this engine would use (spec §7.1), evaluated at call time.

    ``CELLQUANT_AI_PROVIDER=claude-cli`` selects the dev-only test provider.
    Otherwise an available API key selects the Anthropic provider. Any other
    value of the variable is ignored, with one warning per value per process.
    """
    from cellquant.ai.secrets import read_api_key

    requested = os.environ.get(PROVIDER_ENV, "").strip()
    if requested == "claude-cli":
        return "claude-cli"
    if requested and requested not in _warned_values:
        _warned_values.add(requested)
        logger.warning("%s=%r is not a known provider and is ignored", PROVIDER_ENV, requested)
    if read_api_key() is not None:
        return "anthropic"
    return None

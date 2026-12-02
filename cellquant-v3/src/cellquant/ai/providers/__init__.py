"""Which model provider this engine uses, and whether it is usable now.

Provider modules that need optional packages (``anthropic``) are imported
lazily, only when that provider is selected.
"""

from __future__ import annotations

from dataclasses import dataclass

from cellquant.ai.config import selected_provider_id
from cellquant.ai.messages import MESSAGES

LABELS = {
    "anthropic": "Anthropic API",
    "claude-cli": "Test connection (Claude subscription)",
}


@dataclass(frozen=True)
class ProviderHealth:
    id: str | None
    label: str | None
    reason: str | None  # None means usable; otherwise a MESSAGES text


async def provider_health() -> ProviderHealth:
    """The selected provider and why it cannot be used, if it cannot."""
    pid = selected_provider_id()
    if pid is None:
        return ProviderHealth(None, None, MESSAGES["no_provider"])
    if pid == "anthropic":
        # A key is configured; the provider itself arrives with plan Task 12.
        return ProviderHealth(pid, LABELS[pid], None)
    # The test provider is selected but not built into this engine yet (plan Task 6).
    return ProviderHealth(pid, LABELS[pid], MESSAGES["no_provider"])

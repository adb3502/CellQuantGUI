"""Which model provider this engine uses, and whether it is usable now.

Provider modules that need optional packages (``anthropic``) are imported
lazily, only when that provider is selected.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from cellquant.ai.config import selected_provider_id
from cellquant.ai.messages import MESSAGES
from cellquant.ai.providers.base import Provider

logger = logging.getLogger(__name__)

LABELS = {
    "anthropic": "Anthropic API",
    "claude-cli": "Test connection (Claude subscription)",
}


@dataclass(frozen=True)
class ProviderHealth:
    id: str | None
    label: str | None
    reason: str | None  # None means usable; otherwise a MESSAGES text


# Built providers, one per provider id, kept for the life of the process.
# Selection itself is re-evaluated on every call, so a key an administrator
# adds (or removes) takes effect without a restart.
_built: dict[str, Provider] = {}
# Providers that could not be built (package missing or broken): not retried,
# so a status poll does not re-import and re-log every few seconds.
_failed: set[str] = set()
_override: Provider | None = None


def _build(pid: str) -> Provider | None:
    if pid == "claude-cli":
        import os
        import shutil

        from cellquant.ai.config import CLI_PATH_ENV
        from cellquant.ai.providers.claude_cli import ClaudeCliProvider, load_probe

        exe = os.environ.get(CLI_PATH_ENV) or shutil.which("claude") or "claude"
        return ClaudeCliProvider([exe], load_probe())
    if pid == "anthropic":
        try:  # imported only now: the engine starts and runs without the package
            from cellquant.ai.providers.anthropic_api import AnthropicApiProvider

            return AnthropicApiProvider()  # holds no key: it reads the key at every call
        except ImportError:
            logger.warning("the anthropic package is not installed; the assistant is unavailable")
        except Exception:  # an installed but broken package must not break /ai/status
            logger.exception("the anthropic package could not be loaded; the assistant is unavailable")
        _failed.add(pid)
        return None
    return None


def get_provider() -> Provider | None:
    """The provider to use now, or ``None`` when AI is unavailable."""
    if _override is not None:
        return _override
    pid = selected_provider_id()
    if pid is None or pid in _failed:
        return None
    if pid not in _built:
        provider = _build(pid)
        if provider is None:
            return None
        _built[pid] = provider
    return _built[pid]


def set_provider_for_test(p: Provider | None) -> None:
    """Use ``p`` whatever is selected; ``None`` restores normal selection (and
    forgets built providers, so a changed environment is picked up)."""
    global _override
    _override = p
    if p is None:
        _built.clear()
        _failed.clear()


async def provider_health() -> ProviderHealth:
    """The provider in use and why it cannot be used, if it cannot."""
    provider = get_provider()
    if provider is not None:
        return ProviderHealth(provider.id, provider.label, await provider.health())
    pid = selected_provider_id()
    if pid is None:
        return ProviderHealth(None, None, MESSAGES["no_provider"])
    # Selected but no provider object could be built (for example the package is missing).
    return ProviderHealth(pid, LABELS[pid], MESSAGES["no_provider"])

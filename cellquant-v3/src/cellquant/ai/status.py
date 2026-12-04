"""What the assistant panel needs to know before the person types anything."""

from __future__ import annotations

from cellquant.ai.kb import load_kb
from cellquant.ai.messages import MESSAGES
from cellquant.ai.notice import NOTICE_VERSION, notice_text
from cellquant.ai.providers import provider_health
from cellquant.ai.store import has_consent, load_settings, units_today
from cellquant.api.schemas.ai import AiStatusResponse, NoticeOut
from cellquant.auth.middleware import CurrentUser


async def compute_status(user: CurrentUser) -> AiStatusResponse:
    settings = await load_settings()
    health = await provider_health()
    if not settings.enabled:
        reason = MESSAGES["disabled"]
    else:
        reason = health.reason
    notice = notice_text(settings.previews_enabled, health.id)
    return AiStatusResponse(
        available=reason is None,
        enabled=settings.enabled,
        provider=health.id,
        provider_label=health.label,
        reason=reason,
        # A notice accepted while previews were off does not cover previews.
        consent_required=not await has_consent(user.id, NOTICE_VERSION, needs_previews=settings.previews_enabled),
        notice_version=NOTICE_VERSION,
        notice=NoticeOut(title=notice.title, body=notice.body, categories=list(notice.categories)),
        previews_enabled=settings.previews_enabled,
        used_today=await units_today(user.id),
        daily_budget=settings.daily_budget,
        kb_version=load_kb().version,
    )

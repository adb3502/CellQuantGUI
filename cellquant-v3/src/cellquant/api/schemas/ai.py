"""Request and response models for the AI assistant endpoints."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from cellquant.ai.config import ALLOWED_EFFORTS, ALLOWED_MODELS, BUDGET_MAX, BUDGET_MIN

# Subscripting with the tuple spreads it: Literal["claude-opus-5-5", ...].
ModelId = Literal[ALLOWED_MODELS]
Effort = Literal[ALLOWED_EFFORTS]


class NoticeOut(BaseModel):
    title: str
    body: str
    categories: list[str]


class AiStatusResponse(BaseModel):
    available: bool
    enabled: bool
    provider: Optional[str]
    provider_label: Optional[str]
    reason: Optional[str]
    consent_required: bool
    notice_version: int
    notice: NoticeOut
    previews_enabled: bool
    used_today: int
    daily_budget: int
    kb_version: Optional[str] = None


class ConsentRequest(BaseModel):
    notice_version: int


class AiAdminSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    previews_enabled: bool
    daily_budget: int = Field(ge=BUDGET_MIN, le=BUDGET_MAX)
    model: ModelId
    effort: Effort


class AiAdminState(BaseModel):
    settings: AiAdminSettings
    key_configured: bool
    key_source: Optional[Literal["env", "file"]]
    provider: Optional[str]
    provider_label: Optional[str]
    reason: Optional[str]


class ApiKeyRequest(BaseModel):
    """Parsed by hand in the route, so a validation error never echoes the key."""

    model_config = ConfigDict(extra="forbid")

    api_key: str


class UsageRowOut(BaseModel):
    username: str
    units: int
    requests: int


class KbParamOut(BaseModel):
    """What an Explain popover shows; the assistant gets the full notes."""

    id: str
    label: str
    screen: str
    control: str
    type: str
    default: Any
    choices: Optional[list[str]]
    range: Optional[list[float]]
    unit: str
    plain: str
    when_to_change: str


class KbParametersResponse(BaseModel):
    version: str
    params: list[KbParamOut]


class KbScreenOut(BaseModel):
    id: str
    route: str
    title: str
    purpose: str
    steps: list[str]


class KbControlOut(BaseModel):
    id: str
    screen: str
    label: str
    anchor: str
    param_id: Optional[str]


class KbScreensResponse(BaseModel):
    version: str
    screens: list[KbScreenOut]
    controls: list[KbControlOut]

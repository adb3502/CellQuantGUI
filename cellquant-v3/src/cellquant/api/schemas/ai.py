"""Request and response models for the AI assistant endpoints."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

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

    api_key: SecretStr  # masked in any repr


class UsageRowOut(BaseModel):
    username: str
    units: int
    requests: int
    data_categories: dict[str, int] = {}  # category -> turns that sent it


# ── Chat context, proposals ───────────────────────────────────────


class AppState(BaseModel):
    """Where the person is. Only knowledge-base ids survive; anything else is dropped."""

    model_config = ConfigDict(extra="ignore")

    route: str = Field(default="", max_length=200)
    screen: Optional[str] = None
    focused_control: Optional[str] = None

    @field_validator("screen", mode="before")
    @classmethod
    def _known_screen(cls, v):
        from cellquant.ai.kb import load_kb

        return v if isinstance(v, str) and v in load_kb().screens else None

    @field_validator("focused_control", mode="before")
    @classmethod
    def _known_control(cls, v):
        from cellquant.ai.kb import load_kb

        return v if isinstance(v, str) and v in load_kb().controls else None


class UiSnapshot(BaseModel):
    """Current settings as the pages hold them. Untrusted: tools re-check every value."""

    model_config = ConfigDict(extra="ignore")

    segmentation: Optional[dict] = None
    condition_overrides: Optional[dict[str, dict]] = None
    quantification: Optional[dict] = None
    channel_roles: Optional[list[dict]] = None
    video: Optional[dict] = None
    tracking: Optional[dict] = None
    training: Optional[dict] = None
    nellie: Optional[dict] = None


class Change(BaseModel):
    param_id: str
    label: str
    unit: str
    condition: Optional[str] = None
    from_value: Any = None
    to_value: Any = None


class Proposal(BaseModel):
    id: str
    kind: Literal["navigate", "settings", "channel_roles", "run", "export"]
    title: str
    reason: str
    session_id: Optional[str] = None
    navigate: Optional[dict] = None  # {screen, control, route}
    changes: Optional[list[Change]] = None
    channel_roles: Optional[list[dict]] = None
    run: Optional[dict] = None
    export: Optional[dict] = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: Optional[str] = Field(default=None, max_length=64)
    session_id: Optional[str] = Field(default=None, max_length=64)
    feature: Literal["chat", "explain", "setup", "navigate", "results", "qc"] = "chat"
    message: str = Field(min_length=1, max_length=4000)
    app_state: AppState = Field(default_factory=AppState)
    ui: UiSnapshot = Field(default_factory=UiSnapshot)


class ProposalOutcomeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: Literal["applied", "dismissed", "stale", "failed"]


class CurrentValue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    param_id: str = Field(max_length=120)
    condition: Optional[str] = Field(default=None, max_length=300)
    value: Any = None


class ProposalApplyRequest(BaseModel):
    """The page's current values just before it applies a proposal."""

    model_config = ConfigDict(extra="forbid")
    session_id: Optional[str] = Field(default=None, max_length=64)
    current: list[CurrentValue] = Field(default_factory=list, max_length=12)
    # For a channel-role proposal: the channel table as the page holds it now.
    current_roles: Optional[list[dict]] = Field(default=None, max_length=40)
    force: bool = False  # the person confirmed "Apply anyway?"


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

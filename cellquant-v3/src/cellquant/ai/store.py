"""The assistant's tables in the shared database: settings, consent and usage.

They live beside ``users`` and ``activity_log`` so admin settings, consent and
each login's daily budget apply to every engine and every Windows account.
None of them ever holds message text, file names or the API key.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, fields
from datetime import date, datetime, timezone

from cellquant.ai.config import ALLOWED_EFFORTS, ALLOWED_MODELS, BUDGET_MAX, BUDGET_MIN, AiSettings
from cellquant.ai.types import Usage
from cellquant.auth import database

AI_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ai_settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ai_consent (
    user_id        INTEGER NOT NULL,
    notice_version INTEGER NOT NULL,
    accepted_at    TEXT NOT NULL,
    -- whether the notice this login accepted said image previews are sent
    includes_previews INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, notice_version)
);

-- Which kinds of data each login's requests sent, per day (spec §11.3 categories).
CREATE TABLE IF NOT EXISTS ai_data_use (
    user_id  INTEGER NOT NULL,
    username TEXT NOT NULL,
    day      TEXT NOT NULL,
    category TEXT NOT NULL,
    turns    INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day, category)
);

CREATE TABLE IF NOT EXISTS ai_usage (
    user_id       INTEGER NOT NULL,
    username      TEXT NOT NULL,
    day           TEXT NOT NULL,
    units         INTEGER NOT NULL DEFAULT 0,
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read    INTEGER NOT NULL DEFAULT 0,
    cache_write   INTEGER NOT NULL DEFAULT 0,
    requests      INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day)
);
"""

# Database files whose AI tables this process has already created.
_schema_ready: set[str] = set()


@dataclass(frozen=True)
class UsageRow:
    username: str
    units: int
    requests: int
    data_categories: dict = field(default_factory=dict)  # category -> turns that sent it


def today() -> str:
    """Today's local date, ISO formatted: the budget resets at local midnight."""
    return date.today().isoformat()


async def init_ai_db() -> None:
    """Create the AI tables (engine start-up, after ``init_db``)."""
    _schema_ready.discard(database.get_db_path())
    async with _connect():
        pass


@asynccontextmanager
async def _connect():
    """``database.connect()``, creating the AI tables on first use per file.

    So every function here also works on a database the lifespan has not
    prepared (a test calling the store directly, a file another engine made).
    """
    async with database.connect() as db:
        path = database.get_db_path()
        if path not in _schema_ready:
            await db.executescript(AI_SCHEMA_SQL)
            await db.commit()
            _schema_ready.add(path)
        yield db


# ── Settings ───────────────────────────────────────────────────────


def _valid(name: str, value) -> bool:
    if name in ("enabled", "previews_enabled"):
        return isinstance(value, bool)
    if name == "daily_budget":
        return isinstance(value, int) and not isinstance(value, bool) and BUDGET_MIN <= value <= BUDGET_MAX
    if name == "model":
        return value in ALLOWED_MODELS
    if name == "effort":
        return value in ALLOWED_EFFORTS
    return False


async def load_settings() -> AiSettings:
    """The stored settings; anything missing or no longer allowed takes its default."""
    async with _connect() as db:
        cursor = await db.execute("SELECT key, value FROM ai_settings")
        rows = await cursor.fetchall()
    stored = {}
    for key, raw in rows:
        try:
            value = json.loads(raw)
        except ValueError:
            continue
        if _valid(key, value):
            stored[key] = value
    return AiSettings(**stored)


async def save_settings(s: AiSettings) -> None:
    async with _connect() as db:
        for f in fields(AiSettings):
            await db.execute(
                "INSERT INTO ai_settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (f.name, json.dumps(getattr(s, f.name))),
            )
        await db.commit()


# ── Consent ────────────────────────────────────────────────────────


async def has_consent(user_id: int, version: int, needs_previews: bool = False) -> bool:
    """Whether this login accepted notice ``version``; with ``needs_previews``,
    a notice that also said image previews are sent."""
    async with _connect() as db:
        cursor = await db.execute(
            "SELECT includes_previews FROM ai_consent WHERE user_id = ? AND notice_version = ?", (user_id, version)
        )
        row = await cursor.fetchone()
    return row is not None and (bool(row[0]) or not needs_previews)


async def record_consent(user_id: int, version: int, includes_previews: bool = False) -> None:
    """Record acceptance; once a login accepted the previews wording it stays accepted."""
    async with _connect() as db:
        await db.execute(
            "INSERT INTO ai_consent (user_id, notice_version, accepted_at, includes_previews) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(user_id, notice_version) DO UPDATE SET "
            "includes_previews = MAX(includes_previews, excluded.includes_previews)",
            (user_id, version, datetime.now(timezone.utc).isoformat(), int(includes_previews)),
        )
        await db.commit()


# ── Data categories ────────────────────────────────────────────────


async def add_data_use(user_id: int, username: str, categories, day: str | None = None) -> None:
    """Count one turn against each category of data it sent."""
    day = day or today()
    async with _connect() as db:
        for category in sorted(set(categories)):
            await db.execute(
                "INSERT INTO ai_data_use (user_id, username, day, category, turns) VALUES (?, ?, ?, ?, 1) "
                "ON CONFLICT(user_id, day, category) DO UPDATE SET turns = turns + 1, "
                "username = excluded.username",
                (user_id, username, day, category),
            )
        await db.commit()


# ── Usage ──────────────────────────────────────────────────────────


async def add_usage(
    user_id: int, username: str, usage: Usage, requests: int = 1, day: str | None = None
) -> int:
    """Add ``usage`` to this login's row for ``day`` (today); the day's units afterwards.

    One upsert, so engines adding at the same moment cannot lose an update.
    """
    day = day or today()
    async with _connect() as db:
        cursor = await db.execute(
            "INSERT INTO ai_usage (user_id, username, day, units, input_tokens, output_tokens, "
            "cache_read, cache_write, requests) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(user_id, day) DO UPDATE SET "
            "username = excluded.username, "
            "units = units + excluded.units, "
            "input_tokens = input_tokens + excluded.input_tokens, "
            "output_tokens = output_tokens + excluded.output_tokens, "
            "cache_read = cache_read + excluded.cache_read, "
            "cache_write = cache_write + excluded.cache_write, "
            "requests = requests + excluded.requests "
            "RETURNING units",
            (user_id, username, day, usage.units(), usage.input_tokens, usage.output_tokens,
             usage.cache_read, usage.cache_write, requests),
        )
        (units,) = await cursor.fetchone()
        await db.commit()
    return units


async def units_today(user_id: int) -> int:
    async with _connect() as db:
        cursor = await db.execute("SELECT units FROM ai_usage WHERE user_id = ? AND day = ?", (user_id, today()))
        row = await cursor.fetchone()
    return row[0] if row else 0


async def usage_for_day(day: str) -> list[UsageRow]:
    """Every login's usage on ``day``, the heaviest first, with the data categories sent."""
    async with _connect() as db:
        cursor = await db.execute(
            "SELECT user_id, username, units, requests FROM ai_usage WHERE day = ? ORDER BY units DESC, username",
            (day,),
        )
        rows = await cursor.fetchall()
        cursor = await db.execute("SELECT user_id, category, turns FROM ai_data_use WHERE day = ?", (day,))
        uses = await cursor.fetchall()
    by_user: dict[int, dict[str, int]] = {}
    for uid, category, turns in uses:
        by_user.setdefault(uid, {})[category] = turns
    return [UsageRow(username, units, requests, dict(sorted(by_user.get(uid, {}).items())))
            for uid, username, units, requests in rows]

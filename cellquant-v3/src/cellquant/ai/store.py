"""The assistant's tables in the shared database: settings, consent and usage.

They live beside ``users`` and ``activity_log`` so admin settings, consent and
each login's daily budget apply to every engine and every Windows account.
None of them ever holds message text, file names or the API key.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, fields
from datetime import date, datetime, timezone

from cellquant.ai.config import ALLOWED_EFFORTS, ALLOWED_MODELS, BUDGET_MAX, BUDGET_MIN, LIMITS, AiSettings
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

-- Budget held by model steps that are running now, in any engine (see AiLimits).
CREATE TABLE IF NOT EXISTS ai_reservations (
    id         TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL,
    day        TEXT NOT NULL,
    units      INTEGER NOT NULL,
    created_at REAL NOT NULL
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
            await _migrate(db)
            _schema_ready.add(path)
        yield db


async def _migrate(db) -> None:
    """Bring tables an older engine created up to date. Idempotent, and safe
    when several engines start at once (a column another engine has just
    added is not an error)."""
    cursor = await db.execute("PRAGMA table_info(ai_consent)")
    columns = {row[1] for row in await cursor.fetchall()}
    if "includes_previews" not in columns:
        try:
            await db.execute("ALTER TABLE ai_consent ADD COLUMN includes_previews INTEGER NOT NULL DEFAULT 0")
            await db.commit()
        except sqlite3.OperationalError as exc:
            if "duplicate column" not in str(exc).lower():
                raise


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
        units = await _add_usage(db, user_id, username, usage, requests, day)
        await db.commit()
    return units


async def _add_usage(db, user_id: int, username: str, usage: Usage, requests: int, day: str) -> int:
    """One upsert (the caller commits); the day's units afterwards."""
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
    return units


async def _scalar(db, sql: str, params) -> int:
    cursor = await db.execute(sql, params)
    row = await cursor.fetchone()
    return int(row[0]) if row and row[0] is not None else 0


async def _spent_and_held(db, user_id: int, day: str) -> tuple[int, int]:
    spent = await _scalar(db, "SELECT units FROM ai_usage WHERE user_id = ? AND day = ?", (user_id, day))
    held = await _scalar(db, "SELECT SUM(units) FROM ai_reservations WHERE user_id = ? AND day = ? "
                             "AND created_at >= ?", (user_id, day, time.time() - LIMITS.reservation_ttl_s))
    return spent, held


async def spent_and_held(user_id: int) -> tuple[int, int]:
    """Today's spent units and the units held by steps running now (any engine)."""
    async with _connect() as db:
        return await _spent_and_held(db, user_id, today())


async def reserve(user_id: int, budget: int, units: int | None = None) -> str | None:
    """Hold ``units`` of today's budget for one model step, or None if the
    budget is used up (spent plus held by running steps). Check and hold are
    one write transaction, so engines cannot both pass on the same value."""
    units = LIMITS.step_reservation_units if units is None else units
    day = today()
    async with _connect() as db:
        await db.execute("BEGIN IMMEDIATE")
        try:
            await db.execute("DELETE FROM ai_reservations WHERE created_at < ?",
                             (time.time() - LIMITS.reservation_ttl_s,))
            spent, held = await _spent_and_held(db, user_id, day)
            if spent + held >= budget:
                await db.commit()
                return None
            rid = uuid.uuid4().hex
            await db.execute("INSERT INTO ai_reservations (id, user_id, day, units, created_at) VALUES (?, ?, ?, ?, ?)",
                             (rid, user_id, day, units, time.time()))
            await db.commit()
            return rid
        except BaseException:
            await db.rollback()
            raise


async def settle(reservation_id: str | None, user_id: int, username: str, usage: Usage | None,
                 requests: int = 1) -> int:
    """Release a step's hold and add what it really used, in one transaction;
    today's spent units afterwards."""
    async with _connect() as db:
        await db.execute("BEGIN IMMEDIATE")
        try:
            if reservation_id is not None:
                await db.execute("DELETE FROM ai_reservations WHERE id = ?", (reservation_id,))
            if usage is not None and usage != Usage():
                units = await _add_usage(db, user_id, username, usage, requests, today())
            else:
                units = await _scalar(db, "SELECT units FROM ai_usage WHERE user_id = ? AND day = ?",
                                      (user_id, today()))
            await db.commit()
            return units
        except BaseException:
            await db.rollback()
            raise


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

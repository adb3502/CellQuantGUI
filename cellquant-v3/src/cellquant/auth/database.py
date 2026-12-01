"""Async SQLite database layer for auth + project management."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Optional

import aiosqlite

from cellquant import paths
from cellquant.auth.models import SCHEMA_SQL, ActivityLog, Project, User

_WAL_ENABLED: set[str] = set()


def get_db_path() -> str:
    return str(paths.db_path())


@asynccontextmanager
async def connect():
    """Open the shared database safely for several processes.

    Waits up to 10 s on a locked database, and switches the file to WAL (once
    per process) so readers and a writer from other engine processes coexist.
    """
    path = get_db_path()
    async with aiosqlite.connect(path, timeout=10) as db:
        await db.execute("PRAGMA busy_timeout=10000")
        if path not in _WAL_ENABLED:
            if await _enable_wal(db):
                _WAL_ENABLED.add(path)
        yield db


async def _enable_wal(db: aiosqlite.Connection) -> bool:
    """Switch the file to WAL, retrying while other processes hold it.

    Changing the journal mode of a brand-new file needs an exclusive lock, and
    SQLite reports "database is locked" immediately (the busy timeout is not
    honoured) when another connection is mid-switch or mid-create. Engines
    starting at the same moment hit exactly that, so wait and retry.
    """
    deadline = time.monotonic() + 10
    while True:
        try:
            cursor = await db.execute("PRAGMA journal_mode=WAL")
            (mode,) = await cursor.fetchone()
            return str(mode).lower() == "wal"
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if ("locked" not in message and "busy" not in message) or time.monotonic() > deadline:
                raise
            await asyncio.sleep(0.05)


async def init_db() -> None:
    """Create tables and seed the admin user from the environment if the DB is fresh."""
    async with connect() as db:
        await db.executescript(SCHEMA_SQL)
        await db.commit()
        admin_user = os.environ.get("CELLQUANT_ADMIN_USER")
        admin_pass = os.environ.get("CELLQUANT_ADMIN_PASS")
        if not (admin_user and admin_pass):
            return
        from cellquant.auth.auth import hash_password

        # One conditional statement: engines starting together cannot both seed.
        cursor = await db.execute(
            "INSERT INTO users (username, email, hashed_password, role, created_at, is_active) "
            "SELECT ?, ?, ?, 'admin', ?, 1 WHERE NOT EXISTS (SELECT 1 FROM users)",
            (admin_user, f"{admin_user}@localhost", hash_password(admin_pass), _now()),
        )
        await db.commit()
        if cursor.rowcount == 1:
            print(f"[CellQuant] Admin user '{admin_user}' created")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── User CRUD ──────────────────────────────────────────────────────


async def get_user_by_username(username: str) -> Optional[User]:
    async with connect() as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute("SELECT * FROM users WHERE username = ?", (username,))
        row = await cursor.fetchone()
        return _row_to_user(row) if row else None


async def get_user_by_id(user_id: int) -> Optional[User]:
    async with connect() as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        row = await cursor.fetchone()
        return _row_to_user(row) if row else None


async def list_users() -> List[User]:
    async with connect() as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute("SELECT * FROM users ORDER BY created_at DESC")
        rows = await cursor.fetchall()
        return [_row_to_user(r) for r in rows]


async def create_user(
    username: str, email: str, hashed_password: str, role: str = "user"
) -> User:
    now = _now()
    async with connect() as db:
        cursor = await db.execute(
            "INSERT INTO users (username, email, hashed_password, role, created_at, is_active) "
            "VALUES (?, ?, ?, ?, ?, 1)",
            (username, email, hashed_password, role, now),
        )
        await db.commit()
        user_id = cursor.lastrowid
    return await get_user_by_id(user_id)


async def update_user(user_id: int, **fields) -> None:
    allowed = {"email", "hashed_password", "role", "is_active", "last_login"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    values = list(updates.values()) + [user_id]
    async with connect() as db:
        await db.execute(f"UPDATE users SET {set_clause} WHERE id = ?", values)
        await db.commit()


async def delete_user(user_id: int) -> None:
    async with connect() as db:
        await db.execute("DELETE FROM users WHERE id = ?", (user_id,))
        await db.commit()


def _row_to_user(row: aiosqlite.Row) -> User:
    return User(
        id=row["id"],
        username=row["username"],
        email=row["email"],
        hashed_password=row["hashed_password"],
        role=row["role"],
        created_at=datetime.fromisoformat(row["created_at"]),
        last_login=datetime.fromisoformat(row["last_login"]) if row["last_login"] else None,
        is_active=bool(row["is_active"]),
    )


# ── Project CRUD ───────────────────────────────────────────────────


async def list_projects(user_id: int) -> List[Project]:
    async with connect() as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM projects WHERE user_id = ? ORDER BY updated_at DESC",
            (user_id,),
        )
        rows = await cursor.fetchall()
        return [_row_to_project(r) for r in rows]


async def get_project(project_id: int, user_id: int) -> Optional[Project]:
    async with connect() as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM projects WHERE id = ? AND user_id = ?",
            (project_id, user_id),
        )
        row = await cursor.fetchone()
        return _row_to_project(row) if row else None


async def create_project(
    user_id: int,
    name: str,
    description: str = "",
    folder_path: str = "",
    settings: dict | None = None,
) -> Project:
    now = _now()
    settings_json = json.dumps(settings or {})
    async with connect() as db:
        cursor = await db.execute(
            "INSERT INTO projects (user_id, name, description, folder_path, settings_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, name, description, folder_path, settings_json, now, now),
        )
        await db.commit()
        project_id = cursor.lastrowid
    return await get_project(project_id, user_id)


async def update_project(project_id: int, user_id: int, **fields) -> None:
    allowed = {"name", "description", "folder_path", "settings_json"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    updates["updated_at"] = _now()
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    values = list(updates.values()) + [project_id, user_id]
    async with connect() as db:
        await db.execute(
            f"UPDATE projects SET {set_clause} WHERE id = ? AND user_id = ?", values
        )
        await db.commit()


async def delete_project(project_id: int, user_id: int) -> None:
    async with connect() as db:
        await db.execute(
            "DELETE FROM projects WHERE id = ? AND user_id = ?", (project_id, user_id)
        )
        await db.commit()


def _row_to_project(row: aiosqlite.Row) -> Project:
    return Project(
        id=row["id"],
        user_id=row["user_id"],
        name=row["name"],
        description=row["description"],
        folder_path=row["folder_path"],
        settings_json=row["settings_json"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


# ── Activity log ───────────────────────────────────────────────────


async def log_activity(
    user_id: int,
    username: str,
    action: str,
    resource: str = "",
    detail: dict | None = None,
    ip_address: str = "",
) -> None:
    async with connect() as db:
        await db.execute(
            "INSERT INTO activity_log (user_id, username, action, resource, detail_json, ip_address, timestamp) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                user_id,
                username,
                action,
                resource,
                json.dumps(detail or {}),
                ip_address,
                _now(),
            ),
        )
        await db.commit()


async def list_activity(
    user_id: int | None = None,
    action: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> List[ActivityLog]:
    conditions = []
    params: list = []
    if user_id is not None:
        conditions.append("user_id = ?")
        params.append(user_id)
    if action is not None:
        conditions.append("action = ?")
        params.append(action)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    params += [limit, offset]
    async with connect() as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            f"SELECT * FROM activity_log {where} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
            params,
        )
        rows = await cursor.fetchall()
        return [_row_to_activity(r) for r in rows]


async def count_activity(user_id: int | None = None, action: str | None = None) -> int:
    conditions = []
    params: list = []
    if user_id is not None:
        conditions.append("user_id = ?")
        params.append(user_id)
    if action is not None:
        conditions.append("action = ?")
        params.append(action)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    async with connect() as db:
        cursor = await db.execute(f"SELECT COUNT(*) FROM activity_log {where}", params)
        (count,) = await cursor.fetchone()
        return count


def _row_to_activity(row: aiosqlite.Row) -> ActivityLog:
    return ActivityLog(
        id=row["id"],
        user_id=row["user_id"],
        username=row["username"],
        action=row["action"],
        resource=row["resource"],
        detail_json=row["detail_json"],
        ip_address=row["ip_address"],
        timestamp=datetime.fromisoformat(row["timestamp"]),
    )


# ── First-run setup and import ─────────────────────────────────────


# Fixed texts returned over HTTP: never the path, filesystem or driver messages.
_CANNOT_OPEN = "That file could not be opened."
_NOT_CELLQUANT = "That file is not a CellQuant database."
_NO_USERS = "That database has no user accounts."


class FirstRunError(Exception):
    """A first-run operation was refused; ``status`` is the HTTP status to use."""

    def __init__(self, status: int, message: str, public: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message  # may include paths / driver text: CLI only
        self.public = public or message  # fixed text, safe to return over HTTP


async def count_users() -> int:
    async with connect() as db:
        cursor = await db.execute("SELECT COUNT(*) FROM users")
        (count,) = await cursor.fetchone()
        return count


async def create_first_admin(username: str, email: str, hashed_password: str) -> Optional[User]:
    """Create the first admin, or return None if any user already exists.

    "Only when there are no users" is enforced by the database itself (one
    conditional INSERT), so two engines calling this together cannot both win.
    """
    async with connect() as db:
        cursor = await db.execute(
            "INSERT INTO users (username, email, hashed_password, role, created_at, is_active) "
            "SELECT ?, ?, ?, 'admin', ?, 1 WHERE NOT EXISTS (SELECT 1 FROM users)",
            (username, email, hashed_password, _now()),
        )
        await db.commit()
        if cursor.rowcount != 1:
            return None
        user_id = cursor.lastrowid
    return await get_user_by_id(user_id)


def _read_import_source(source: str) -> dict[str, list[dict]]:
    """Read users/projects/activity_log from an old database, read-only.

    Columns missing from an older schema are left out so the live table's
    defaults apply; a missing ``users`` table or no users is an error.
    """
    from pathlib import Path

    src = Path(source)
    if not src.is_file():
        raise FirstRunError(400, f"No database file at {source}", _CANNOT_OPEN)
    try:
        con = sqlite3.connect(f"{src.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise FirstRunError(400, f"Cannot open {source} as a SQLite database: {exc}", _CANNOT_OPEN)
    con.row_factory = sqlite3.Row
    try:
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        except sqlite3.DatabaseError:
            raise FirstRunError(400, f"{source} is not a SQLite database", _NOT_CELLQUANT)
        if "users" not in tables:
            raise FirstRunError(400, "The database has no users table", _NOT_CELLQUANT)
        data: dict[str, list[dict]] = {}
        for table in ("users", "projects", "activity_log"):
            data[table] = (
                [dict(r) for r in con.execute(f'SELECT * FROM "{table}"')] if table in tables else []
            )
    except sqlite3.DatabaseError as exc:
        raise FirstRunError(400, f"Cannot read {source}: {exc}", _NOT_CELLQUANT)
    finally:
        con.close()
    if not data["users"]:
        raise FirstRunError(400, "The database contains no users", _NO_USERS)
    return data


# Columns copied per table; the live schema's DEFAULTs fill any the source lacks.
_IMPORT_COLUMNS = {
    "users": ("id", "username", "email", "hashed_password", "role", "created_at", "last_login", "is_active"),
    "projects": ("id", "user_id", "name", "description", "folder_path", "settings_json", "created_at", "updated_at"),
    "activity_log": ("id", "user_id", "username", "action", "resource", "detail_json", "ip_address", "timestamp"),
}


async def import_users_db(source: str) -> dict[str, int]:
    """Copy users, projects and activity from an old database into the live one.

    Allowed only while the live database has no users. Ids and password hashes
    are kept, so existing passwords work and ``projects.user_id`` /
    ``activity_log.user_id`` still point at the right people. Everything happens
    in one transaction holding the write lock, so a concurrent import or setup
    either sees all of it or none of it. The source is opened read-only and
    the live file is never replaced.
    """
    if await count_users() > 0:
        raise FirstRunError(409, "Accounts already exist; import is only allowed on a fresh install")
    data = _read_import_source(source)
    now = _now()
    for row in data["users"]:
        if not row.get("username") or not row.get("hashed_password"):
            raise FirstRunError(400, "A user row has no username or password hash", _NOT_CELLQUANT)
        row["email"] = row.get("email") or f"{row['username']}@localhost"
        row["created_at"] = row.get("created_at") or now
    for row in data["projects"]:
        row["created_at"] = row.get("created_at") or now
        row["updated_at"] = row.get("updated_at") or row["created_at"]
    for row in data["activity_log"]:
        row["timestamp"] = row.get("timestamp") or now

    async with connect() as db:
        await db.execute("BEGIN IMMEDIATE")
        try:
            cursor = await db.execute("SELECT COUNT(*) FROM users")
            (existing,) = await cursor.fetchone()
            if existing:
                raise FirstRunError(409, "Accounts already exist; import is only allowed on a fresh install")
            for table, columns in _IMPORT_COLUMNS.items():
                for row in data[table]:
                    present = [c for c in columns if c in row and row[c] is not None]
                    await db.execute(
                        f"INSERT INTO {table} ({', '.join(present)}) "
                        f"VALUES ({', '.join('?' * len(present))})",
                        [row[c] for c in present],
                    )
            await db.commit()
        except sqlite3.IntegrityError as exc:
            await db.rollback()
            raise FirstRunError(400, f"The database could not be imported: {exc}", _NOT_CELLQUANT)
        except BaseException:
            await db.rollback()
            raise
    return {
        "users": len(data["users"]),
        "projects": len(data["projects"]),
        "activity": len(data["activity_log"]),
    }

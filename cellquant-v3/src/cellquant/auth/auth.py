"""Password hashing and JWT token management."""

from __future__ import annotations

import os
import re
import secrets
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt as _bcrypt_lib
from jose import JWTError, jwt

from cellquant import paths

_SECRET_RE = re.compile(r"[0-9a-f]{64}")
_ALGORITHM = "HS256"
_ACCESS_TOKEN_EXPIRE_MINUTES = int(os.environ.get("JWT_EXPIRE_MINUTES", "480"))  # 8 hours
REMEMBER_TOKEN_EXPIRE_MINUTES = 30 * 24 * 60  # "remember me": 30 days


# ── Secret ─────────────────────────────────────────────────────────


def _read_valid_secret(path) -> Optional[str]:
    try:
        value = path.read_text(encoding="ascii").strip()
    except (FileNotFoundError, UnicodeDecodeError):
        return None
    return value if _SECRET_RE.fullmatch(value) else None


def get_secret_key() -> str:
    """JWT signing key: env ``JWT_SECRET``, else the shared file, created on first use.

    The file is published atomically (temp file, fsync, then an exclusive
    ``os.link``), so readers see either no file or the complete 64-hex secret
    and exactly one of several concurrently starting engines wins. A present
    but invalid file (empty, truncated) is stale and is replaced.
    """
    env = os.environ.get("JWT_SECRET")
    if env:
        return env
    path = paths.jwt_secret_path()
    existing = _read_valid_secret(path)
    if existing:
        return existing

    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix="jwt.secret.", suffix=".tmp")
    tmp = type(path)(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(secrets.token_hex(32))
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            if _read_valid_secret(path) is None:
                os.replace(tmp, path)  # stale/corrupt file: replace it
    finally:
        tmp.unlink(missing_ok=True)
    secret = _read_valid_secret(path)
    if secret is None:
        raise RuntimeError(f"could not establish a JWT secret at {path}")
    return secret


# ── Password ───────────────────────────────────────────────────────


def hash_password(plain: str) -> str:
    return _bcrypt_lib.hashpw(plain.encode(), _bcrypt_lib.gensalt()).decode()


def verify_password(plain: str, hashed: str) -> bool:
    return _bcrypt_lib.checkpw(plain.encode(), hashed.encode())


# ── JWT ────────────────────────────────────────────────────────────


def create_access_token(user_id: int, username: str, role: str, remember: bool = False) -> str:
    minutes = REMEMBER_TOKEN_EXPIRE_MINUTES if remember else _ACCESS_TOKEN_EXPIRE_MINUTES
    expire = datetime.now(timezone.utc) + timedelta(minutes=minutes)
    payload = {
        "sub": str(user_id),
        "username": username,
        "role": role,
        "exp": expire,
    }
    return jwt.encode(payload, get_secret_key(), algorithm=_ALGORITHM)


def decode_access_token(token: str) -> Optional[dict]:
    """Return payload dict or None if invalid/expired."""
    try:
        return jwt.decode(token, get_secret_key(), algorithms=[_ALGORITHM])
    except JWTError:
        return None

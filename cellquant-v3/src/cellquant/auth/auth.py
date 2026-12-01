"""Password hashing and JWT token management."""

from __future__ import annotations

import os
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt as _bcrypt_lib
from jose import JWTError, jwt

from cellquant import paths

_ALGORITHM = "HS256"
_ACCESS_TOKEN_EXPIRE_MINUTES = int(os.environ.get("JWT_EXPIRE_MINUTES", "480"))  # 8 hours


# ── Secret ─────────────────────────────────────────────────────────


def get_secret_key() -> str:
    """JWT signing key: env ``JWT_SECRET``, else the shared file, created on first use.

    Several engine processes may start at once; the file is created exclusively
    so exactly one wins and the rest read the winner's value.
    """
    env = os.environ.get("JWT_SECRET")
    if env:
        return env
    path = paths.jwt_secret_path()
    try:
        with open(path, "x", encoding="ascii") as f:
            secret = secrets.token_hex(32)
            f.write(secret)
        return secret
    except FileExistsError:
        pass
    # The winner may not have written yet; wait for non-empty content.
    deadline = time.monotonic() + 5
    while True:
        secret = path.read_text(encoding="ascii").strip()
        if secret or time.monotonic() > deadline:
            if not secret:
                raise RuntimeError(f"JWT secret file is empty: {path}")
            return secret
        time.sleep(0.05)


# ── Password ───────────────────────────────────────────────────────


def hash_password(plain: str) -> str:
    return _bcrypt_lib.hashpw(plain.encode(), _bcrypt_lib.gensalt()).decode()


def verify_password(plain: str, hashed: str) -> bool:
    return _bcrypt_lib.checkpw(plain.encode(), hashed.encode())


# ── JWT ────────────────────────────────────────────────────────────


def create_access_token(user_id: int, username: str, role: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=_ACCESS_TOKEN_EXPIRE_MINUTES)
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

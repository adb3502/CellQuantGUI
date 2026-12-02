"""The Anthropic API key: read from the environment or the shared key file.

The key is money-bearing. It is never returned by an endpoint, never written
to the activity log, and once loaded it is replaced by ``***`` in every log
record this process creates. The file lives in the shared data folder
(``paths.ai_key_path()``) and, like ``jwt.secret``, is readable by every local
account (spec §11.4, accepted risk).
"""

from __future__ import annotations

import logging
import os
import re
import secrets as _random
import threading
import time
from dataclasses import dataclass, field
from typing import Literal

from cellquant import paths

ENV_KEY = "ANTHROPIC_API_KEY"
KEY_RE = r"sk-ant-[A-Za-z0-9_\-]{20,}"
_KEY_PATTERN = re.compile(KEY_RE)


@dataclass(frozen=True)
class ApiKey:
    value: str = field(repr=False)
    source: Literal["env", "file"]

    def __repr__(self) -> str:
        return "ApiKey(<redacted>)"

    __str__ = __repr__


def is_valid_key(value: str) -> bool:
    return bool(_KEY_PATTERN.fullmatch(value))


def read_api_key() -> ApiKey | None:
    """The key to use now: ``ANTHROPIC_API_KEY`` wins, else the key file.

    Read at every call, so a key the admin replaces works without a restart.
    A file that is missing, unreadable or not a key counts as no key.
    """
    env = os.environ.get(ENV_KEY, "").strip()
    if env:
        install_key_redaction(env)
        return ApiKey(env, "env")
    try:
        value = paths.ai_key_path().read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not is_valid_key(value):
        return None
    install_key_redaction(value)
    return ApiKey(value, "file")


def write_api_key(value: str) -> None:
    """Store ``value`` as the key file, atomically.

    The bytes go to a new file with an unpredictable name, created exclusively
    (so nothing planted in the shared folder is opened or written through),
    are fsynced, and the file then replaces the key file in one step. Readers
    see the old key or the new one, never a partial file. ``ValueError`` (whose
    text never contains the value) on a bad format.
    """
    value = value.strip()
    if not is_valid_key(value):
        raise ValueError("an Anthropic API key starts with sk-ant- followed by at least 20 letters, digits, - or _")
    install_key_redaction(value)
    target = paths.ai_key_path()
    tmp = target.with_name(f"{target.name}.tmp-{os.getpid()}-{_random.token_hex(8)}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(value.encode("ascii"))
            f.flush()
            os.fsync(f.fileno())
        _replace_retrying(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _replace_retrying(src, dst, timeout: float = 1.0) -> None:
    """``os.replace``, retried briefly while Windows refuses it because another
    engine is reading the key file at that moment."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def remove_api_key() -> bool:
    """Delete the key file; whether there was one. An environment key is untouched."""
    try:
        paths.ai_key_path().unlink()
    except FileNotFoundError:
        return False
    return True


# ── Log redaction ──────────────────────────────────────────────────

_redacted: set[str] = set()
_redaction_lock = threading.Lock()
_factory_installed = False


def _redact(text: str) -> str:
    for value in _redacted:
        text = text.replace(value, "***")
    return text


def _contains_secret(text: str) -> bool:
    return any(value in text for value in _redacted)


def _scrub(record: logging.LogRecord) -> None:
    """Remove every loaded key from ``record``, keeping it intact otherwise.

    Only a record that would show a key is changed, so formatters that read
    ``record.args`` (uvicorn's access log) still work for every other record.
    """
    if isinstance(record.msg, str) and _contains_secret(record.msg):
        record.msg = _redact(record.msg)
    if isinstance(record.args, tuple) and any(isinstance(a, str) and _contains_secret(a) for a in record.args):
        record.args = tuple(_redact(a) if isinstance(a, str) else a for a in record.args)
    try:
        message = record.getMessage()
    except Exception:  # a malformed record is the logging module's problem, not ours
        message = ""
    if _contains_secret(message):  # the key hides in a non-string argument
        record.msg, record.args = _redact(message), ()
    if record.exc_info and record.exc_info[0] is not None:
        text = logging.Formatter().formatException(record.exc_info)
        if _contains_secret(text):
            record.exc_text = _redact(text)
    if record.stack_info and _contains_secret(record.stack_info):
        record.stack_info = _redact(record.stack_info)


def install_key_redaction(value: str) -> None:
    """Replace ``value`` with ``***`` in every log record created from now on.

    Works through the log-record factory rather than a filter on the root
    logger: a logger's filters do not see records propagated from child
    loggers, and the key could be logged from any of them. Idempotent.
    """
    global _factory_installed
    if not value:
        return
    with _redaction_lock:
        _redacted.add(value)
        if _factory_installed:
            return
        previous = logging.getLogRecordFactory()

        def factory(*args, **kwargs):
            record = previous(*args, **kwargs)
            if _redacted:
                _scrub(record)
            return record

        logging.setLogRecordFactory(factory)
        _factory_installed = True

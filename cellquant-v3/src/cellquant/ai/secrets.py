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
    value = _read_key_file()
    if value is None:
        return None
    if not is_valid_key(value):
        return None
    install_key_redaction(value)
    return ApiKey(value, "file")


def _read_key_file(timeout: float = 1.0) -> str | None:
    """The key file's text. On Windows a read that meets another engine's
    replace fails with a sharing violation for a moment: wait that out
    rather than report "no key"."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return paths.ai_key_path().read_text(encoding="ascii").strip()
        except PermissionError:
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.02)
        except (OSError, UnicodeDecodeError):
            return None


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
        _retrying(lambda: os.replace(tmp, target))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _sweep_stale_temp_files(target, keep=tmp)


def _retrying(action, timeout: float = 1.0) -> None:
    """``action()``, retried briefly while Windows refuses it because another
    engine has the key file open at that moment."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            action()
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


STALE_TEMP_SECONDS = 60.0


def _sweep_stale_temp_files(target, keep) -> None:
    """Delete temp key files a crashed write left behind (they hold a key in plain text).

    Only files older than a minute: a younger one may be another engine's write
    in progress, which must still be able to replace the key file.
    """
    now = time.time()
    for stale in target.parent.glob(f"{target.name}.tmp-*"):
        if stale == keep:
            continue
        try:
            if now - stale.stat().st_mtime >= STALE_TEMP_SECONDS:
                stale.unlink()
        except OSError:
            pass  # gone already, or in use: the next write sweeps it


def remove_api_key() -> bool:
    """Delete the key file; whether there was one. An environment key is untouched."""
    target = paths.ai_key_path()
    try:
        _retrying(target.unlink)
    except FileNotFoundError:
        return False
    return True


# ── Log redaction ──────────────────────────────────────────────────
#
# Covers what goes through the logging module: the message, its arguments,
# exception text and stack info. It does not see ``extra=`` fields (set after
# the factory runs), ``print()`` output or other writers; nothing passes the
# key to those.

WITHHELD = "[log record withheld]"
# Replaced as a whole under the lock; readers take one consistent snapshot.
_redacted: frozenset[str] = frozenset()
_redaction_lock = threading.Lock()
_factory_installed = False


def _redact(text: str, values: frozenset[str]) -> str:
    for value in values:
        text = text.replace(value, "***")
    return text


def _contains(text: str, values: frozenset[str]) -> bool:
    return any(value in text for value in values)


def _scrub(record: logging.LogRecord, values: frozenset[str]) -> None:
    """Remove every loaded key from ``record``, keeping it intact otherwise.

    Only a record that would show a key is changed, so formatters that read
    ``record.args`` (uvicorn's access log) still work for every other record.
    """
    if isinstance(record.msg, str) and _contains(record.msg, values):
        record.msg = _redact(record.msg, values)
    if isinstance(record.args, tuple) and any(isinstance(a, str) and _contains(a, values) for a in record.args):
        record.args = tuple(_redact(a, values) if isinstance(a, str) else a for a in record.args)
    try:
        message = record.getMessage()
    except Exception:  # a malformed record: show its raw parts, redacted
        message = f"{record.msg} {record.args!r}"
        record.msg, record.args = _redact(message, values), ()
    if _contains(message, values):  # the key hides in a non-string argument
        record.msg, record.args = _redact(message, values), ()
    if record.exc_info and record.exc_info[0] is not None:
        text = logging.Formatter().formatException(record.exc_info)
        if _contains(text, values):
            record.exc_text = _redact(text, values)
    if record.stack_info and _contains(record.stack_info, values):
        record.stack_info = _redact(record.stack_info, values)


def _withhold(record: logging.LogRecord) -> None:
    """Fail closed: when scrubbing fails, the record says nothing at all."""
    record.msg, record.args = WITHHELD, ()
    record.exc_info, record.exc_text, record.stack_info = None, None, None


def install_key_redaction(value: str) -> None:
    """Replace ``value`` with ``***`` in every log record created from now on.

    Works through the log-record factory rather than a filter on the root
    logger: a logger's filters do not see records propagated from child
    loggers, and the key could be logged from any of them. Idempotent, safe
    to call while other threads log, and the hook never raises.
    """
    global _factory_installed, _redacted
    if not value:
        return
    with _redaction_lock:
        if value not in _redacted:
            _redacted = _redacted | {value}
        if _factory_installed:
            return
        previous = logging.getLogRecordFactory()

        def factory(*args, **kwargs):
            record = previous(*args, **kwargs)
            values = _redacted  # one snapshot for the whole record
            if values:
                try:
                    _scrub(record, values)
                except Exception:
                    _withhold(record)
            return record

        logging.setLogRecordFactory(factory)
        _factory_installed = True


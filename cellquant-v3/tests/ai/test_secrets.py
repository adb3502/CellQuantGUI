"""Fix round 1 (I3 and minors): the key-redaction hook can never raise or leak,
and the key file is removed and swept safely."""
from __future__ import annotations

import logging
import os
import threading

import pytest

from cellquant import paths
from cellquant.ai import secrets as ai_secrets
from cellquant.ai.secrets import install_key_redaction, remove_api_key, write_api_key
from cellquant.api.schemas.ai import ApiKeyRequest

KEY = "sk-ant-" + "k" * 40


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(self.format(record))


def test_redaction_set_is_an_immutable_snapshot():
    install_key_redaction(KEY)
    assert isinstance(ai_secrets._redacted, frozenset) and KEY in ai_secrets._redacted


def test_logging_while_keys_are_installed_never_raises():
    """Worker threads log while the event loop installs new keys."""
    log = logging.getLogger("stress")
    log.propagate = False
    handler = _Collect()
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    errors: list[BaseException] = []
    stop = threading.Event()

    def logger_thread():
        try:
            while not stop.is_set():
                log.info("value %s", "x" * 20)
        except BaseException as exc:  # pragma: no cover - the failure being tested for
            errors.append(exc)

    threads = [threading.Thread(target=logger_thread) for _ in range(4)]
    for t in threads:
        t.start()
    try:
        for i in range(3000):
            install_key_redaction(f"sk-ant-{i:06d}" + "s" * 30)
    finally:
        stop.set()
        for t in threads:
            t.join()
        log.removeHandler(handler)
    assert errors == []
    assert handler.lines and all(line == "value " + "x" * 20 for line in handler.lines)


def test_hook_fails_closed(monkeypatch):
    install_key_redaction(KEY)

    def boom(text, values):
        raise RuntimeError("internal failure")

    monkeypatch.setattr(ai_secrets, "_redact", boom)
    log = logging.getLogger("closed")
    log.propagate = False
    handler = _Collect()
    log.addHandler(handler)
    try:
        log.error("the key is %s", KEY)
        try:
            raise ValueError(KEY)
        except ValueError:
            log.exception("failed")
    finally:
        log.removeHandler(handler)
    assert handler.lines and all(KEY not in line for line in handler.lines)
    assert all(line.startswith("[log record withheld]") for line in handler.lines)


def test_bad_format_string_still_cannot_raise_out_of_the_hook():
    install_key_redaction(KEY)
    record = logging.getLogRecordFactory()("x", logging.INFO, __file__, 1, "%d %d", ("a",), None)
    assert isinstance(record, logging.LogRecord)


def test_remove_retries_while_another_engine_reads(ai_env, monkeypatch):
    write_api_key(KEY)
    calls = {"n": 0}
    real_unlink = type(paths.ai_key_path()).unlink

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("in use")
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(type(paths.ai_key_path()), "unlink", flaky)
    assert remove_api_key() is True and calls["n"] == 3


def test_write_sweeps_stale_temp_files(ai_env):
    stale = paths.ai_key_path().with_name("anthropic.key.tmp-999-deadbeefdeadbeef")
    stale.write_text("sk-ant-" + "old" * 10, encoding="ascii")
    young = paths.ai_key_path().with_name("anthropic.key.tmp-998-0123456789abcdef")
    young.write_text("another engine writing now", encoding="ascii")
    old = os.path.getmtime(stale) - 3600
    os.utime(stale, (old, old))
    write_api_key(KEY)
    assert not stale.exists() and young.exists()  # a write in progress is left alone
    young.unlink()
    assert [p.name for p in paths.data_dir().iterdir() if p.name.startswith("anthropic")] == ["anthropic.key"]


def test_key_request_masks_repr():
    body = ApiKeyRequest(api_key=KEY)
    assert KEY not in repr(body) and KEY not in str(body)
    assert body.api_key.get_secret_value() == KEY


def test_remove_missing_file_is_false(ai_env):
    assert remove_api_key() is False

"""The smoke harness must not leak the app when its own startup fails (no exe is launched)."""
import subprocess
import sys

import pytest

smoke = pytest.importorskip("tests.desktop.test_desktop_smoke")
psutil = pytest.importorskip("psutil")


def test_a_failed_startup_kills_what_was_launched(tmp_path, monkeypatch):
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    monkeypatch.setattr(smoke.subprocess, "Popen", lambda *a, **k: sleeper)

    def no_page(self, timeout=60):
        raise AssertionError("the webview never offered a debugging page")

    monkeypatch.setattr(smoke.App, "_page_url", no_page)
    try:
        with pytest.raises(AssertionError, match="never offered"):
            smoke.App(tmp_path)
        assert sleeper.wait(timeout=10) is not None  # killed, not left running
    finally:
        if sleeper.poll() is None:
            sleeper.kill()

"""End-to-end smoke test of the desktop app: the real Tauri shell, its Python engine, the real UI.

Slow (`pytest -m slow tests/desktop/test_desktop_smoke.py`). It launches the *debug build* of the shell,
so build that first (this embeds the frontend, which a plain `cargo build` does not):

    cd desktop && npm run tauri build -- --debug --no-bundle      # -> src-tauri\\target\\debug\\CellQuant.exe

and it needs no other CellQuant window open (the app is single-instance).

Everything the app writes goes to a temp directory: the shell is pointed at it through CELLQUANT_DATA_DIR,
CELLQUANT_LOG_DIR and CELLQUANT_CACHE_DIR, the WebView2 profile through WEBVIEW2_USER_DATA_FOLDER, and the
engine is the development interpreter (CELLQUANT_DEV_PYTHON / CELLQUANT_DEV_SRC), so nothing under
%ProgramData%\\CellQuant or %LOCALAPPDATA%\\CellQuant is touched. The UI is driven over the Chrome DevTools
Protocol that WebView2 exposes with --remote-debugging-port (a minimal client on `websockets`, no Playwright).
The datasets the tests analyse are always copies in the temp directory.
"""
import ctypes
import importlib.util
import itertools
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from ctypes import wintypes
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]
EXE = PROJECT / "desktop" / "src-tauri" / "target" / "debug" / "CellQuant.exe"
MODELS = PROJECT / "dist" / "models"
BUILD = r"cd desktop && npm run tauri build -- --debug --no-bundle  (builds the frontend and src-tauri\target\debug\CellQuant.exe)"

try:
    import psutil
    from websockets.sync.client import connect as ws_connect
except ImportError as missing:  # the reference venv has both
    psutil = ws_connect = None
    DRIVER_MISSING = f"needs {missing.name} (pip install psutil websockets)"
else:
    DRIVER_MISSING = None


def _stale() -> str | None:
    """Why the debug exe is older than what it is built from (every shell source, its manifest and
    config, and the frontend build it embeds), or None."""
    tauri = PROJECT / "desktop" / "src-tauri"
    inputs = [*(tauri / "src").rglob("*.rs"), tauri / "Cargo.toml", tauri / "tauri.conf.json", tauri / "build.rs",
              *(PROJECT / "frontend" / "build").rglob("*")]
    newest = max(p.stat().st_mtime for p in inputs if p.is_file())
    return f"{EXE.name} is older than the shell sources: rebuild: {BUILD}" if EXE.stat().st_mtime < newest else None


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(sys.platform != "win32", reason="the desktop app is Windows-only"),
    pytest.mark.skipif(DRIVER_MISSING is not None, reason=DRIVER_MISSING or ""),
    pytest.mark.skipif(not EXE.exists(), reason=f"build the debug app first: {BUILD}"),
]

ADMIN = {"username": "smoke-admin", "email": "smoke@example.com", "password": "smoke-pass-123"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _window_titles(pid: int) -> list[str]:
    """Titles of the visible top-level windows of a process."""
    user32 = ctypes.windll.user32
    titles = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, buf, 256)
            titles.append(buf.value)
        return True

    user32.EnumWindows(visit, 0)
    return titles


class Page:
    """A page in the app's webview, driven over the DevTools protocol."""

    def __init__(self, ws_url: str):
        # max_queue=None: the client must keep reading while a test does other work for minutes (the
        # baseline capture). With the default bound (16 messages) it stops reading once the app's own
        # traffic (the status poll, ~1 CDP event a second) fills the queue, so it never sees the
        # keepalive pong and drops the connection ("keepalive ping timeout") under the next test.
        self.ws = ws_connect(ws_url, max_size=None, max_queue=None)
        self._ids = itertools.count(1)
        self.events: list[dict] = []
        for domain in ("Runtime.enable", "Page.enable", "Log.enable", "Network.enable"):
            self.call(domain)

    def call(self, method: str, **params):
        ident = next(self._ids)
        self.ws.send(json.dumps({"id": ident, "method": method, "params": params}))
        while True:
            message = json.loads(self.ws.recv(timeout=60))
            if message.get("id") == ident:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message["result"]
            self.events.append(message)

    def pump(self, seconds: float):
        """Collect events for a while."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                self.events.append(json.loads(self.ws.recv(timeout=max(0.05, end - time.monotonic()))))
            except TimeoutError:
                return

    def eval(self, expression: str):
        # Not Python's eval(): sends a JS expression, written in this test file, to the app's own
        # webview (Runtime.evaluate) to read or drive the UI under test.
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in result:
            raise RuntimeError(f"{expression[:80]}: {result['exceptionDetails'].get('exception', {}).get('description')}")
        return result["result"].get("value")

    def wait_for(self, expression: str, what: str, timeout: float = 60):
        """Poll a JS expression until it is truthy; returns its value."""
        end = time.monotonic() + timeout
        value = None
        while time.monotonic() < end:
            try:
                value = self.eval(expression)
            except RuntimeError:
                value = None  # the page is between documents
            if value:
                return value
            time.sleep(0.25)
        raise AssertionError(f"timed out after {timeout:.0f} s waiting for {what}; page text: {self.text()[:300]!r}")

    def text(self) -> str:
        try:
            return self.eval("document.body ? document.body.innerText : ''") or ""
        except RuntimeError:
            return ""

    def fill(self, selector: str, value: str):
        """Type into an input the way Svelte's bind:value hears it."""
        self.eval(
            "(() => { const el = document.querySelector(%s); if (!el) throw new Error('no ' + %s);"
            " Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, %s);"
            " el.dispatchEvent(new Event('input', {bubbles: true})); })()"
            % (json.dumps(selector), json.dumps(selector), json.dumps(value))
        )

    def click_text(self, selector: str, text: str):
        """Click the first enabled element matching `selector` whose text starts with `text`."""
        self.eval(
            "(() => { const el = [...document.querySelectorAll(%s)].find(e => e.innerText.trim().startsWith(%s) && !e.disabled);"
            " if (!el) throw new Error('no enabled ' + %s + ' with ' + %s); el.click(); })()"
            % tuple(json.dumps(x) for x in (selector, text, selector, text))
        )

    def responses(self, pattern: str) -> list[tuple[int, str]]:
        """(status, url) of every response seen so far whose URL matches the regular expression."""
        return [(e["params"]["response"]["status"], e["params"]["response"]["url"])
                for e in self.events
                if e.get("method") == "Network.responseReceived" and re.search(pattern, e["params"]["response"]["url"])]

    def wait_for_responses(self, pattern: str, what: str, timeout: float = 60) -> list[tuple[int, str]]:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.pump(0.5)
            found = self.responses(pattern)
            if found:
                return found
            if time.monotonic() > end:
                break
        raise AssertionError(f"no engine response for {what} (/{pattern}/) within {timeout:.0f} s")

    def console_errors(self) -> list[str]:
        """console.error calls, uncaught exceptions and error-level log entries seen so far."""
        errors = []
        for event in self.events:
            kind, params = event.get("method"), event.get("params", {})
            if kind == "Runtime.consoleAPICalled" and params.get("type") == "error":
                errors.append(" ".join(str(a.get("value", a.get("description", ""))) for a in params["args"]))
            elif kind == "Runtime.exceptionThrown":
                errors.append(params["exceptionDetails"].get("exception", {}).get("description", "exception"))
            elif kind == "Log.entryAdded" and params["entry"].get("level") == "error":
                errors.append(f"{params['entry'].get('url', '')}: {params['entry'].get('text', '')}")
        return errors


class App:
    """A launched debug CellQuant with everything it writes under `root`."""

    def __init__(self, root: Path):
        self.root = root
        self.data, self.logs, self.cache = root / "data", root / "logs", root / "cache"
        self.port = _free_port()
        env = dict(
            os.environ,
            CELLQUANT_DATA_DIR=str(self.data),
            CELLQUANT_LOG_DIR=str(self.logs),
            CELLQUANT_CACHE_DIR=str(self.cache),
            CELLQUANT_DEV_PYTHON=sys.executable,
            CELLQUANT_DEV_SRC=str(PROJECT / "src"),
            WEBVIEW2_USER_DATA_FOLDER=str(root / "webview profile"),
            WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=f"--remote-debugging-port={self.port}",
            CELLQUANT_TEST_SAVE_DIR=str(root / "saved files"),  # debug builds only: no Save as dialog
        )
        for inherited in ("CELLQUANT_ADMIN_USER", "CELLQUANT_ADMIN_PASS", "CELLQUANT_LAUNCH_TOKEN", "JWT_SECRET"):
            env.pop(inherited, None)
        # No inherited pipes: the webview's helper processes outlive the app for a moment and would
        # keep a pytest-capturing parent's pipes open.
        self.proc = subprocess.Popen([str(EXE)], env=env, cwd=root, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._seen: dict[int, "psutil.Process"] = {}
        try:
            self.root_proc = psutil.Process(self.proc.pid)
            self.page = Page(self._page_url())
        except BaseException:
            # The fixture never receives an App whose constructor failed, so nothing else would
            # kill the shell and its engine and webview processes (and the next run would skip).
            self.close()
            raise

    def _page_url(self, timeout: float = 60) -> str:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                raise AssertionError(f"CellQuant.exe exited with {self.proc.returncode} while starting")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json", timeout=1) as resp:
                    pages = [t for t in json.load(resp) if t["type"] == "page"]
            except OSError:
                pages = []
            if pages:
                return pages[0]["webSocketDebuggerUrl"]
            time.sleep(0.3)
        raise AssertionError("the webview never offered a debugging page")

    def engine_processes(self) -> list:
        """Everything the app started other than itself (the engine, and its own children)."""
        try:
            children = self.root_proc.children(recursive=True)
        except psutil.NoSuchProcess:
            return []
        self._seen.update((c.pid, c) for c in children)
        return children

    def close(self):
        """Kill the whole tree, whatever state it is in."""
        root_proc = getattr(self, "root_proc", None)
        if root_proc is None:  # failed before psutil saw the process
            try:
                root_proc = psutil.Process(self.proc.pid)
            except psutil.Error:
                root_proc = None
        if root_proc is not None:
            self.root_proc = root_proc
            self.engine_processes()
        victims = list(self._seen.values()) + ([root_proc] if root_proc is not None else [])
        for proc in victims:
            try:
                proc.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(victims, timeout=10)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    if _stale():
        pytest.skip(_stale())
    # tasklist, not psutil.process_iter: enumerating every process through psutil can take minutes on a busy machine
    listing = subprocess.run(["tasklist", "/FI", "IMAGENAME eq CellQuant.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=30).stdout
    running = re.findall(r'"CellQuant\.exe","(\d+)"', listing, re.IGNORECASE)
    if running:
        pytest.skip(f"CellQuant.exe is already running (pid {running}); the app is single-instance")
    root = tmp_path_factory.mktemp("cq smoke")  # a path with a space, as on real machines
    models = root / "data" / "models"
    launched = None
    try:
        if (MODELS / "cpsam").exists():
            # The dev engine looks for model weights in <data dir>\models; a junction shares the built ones
            # without copying 1.2 GB. Removed with os.rmdir, which unlinks a junction and never recurses.
            models.parent.mkdir(parents=True)
            subprocess.run(["cmd", "/c", "mklink", "/J", str(models), str(MODELS)], check=True, capture_output=True)
        launched = App(root)  # cleans up after itself if it fails
        yield launched
    finally:
        if launched is not None:
            launched.close()
        if models.exists():
            os.rmdir(models)


# ── first run ──────────────────────────────────────────────────────


def test_window_is_titled_cellquant(app):
    app.page.wait_for("document.readyState === 'complete' && location.protocol !== 'about:'", "the app page")
    # The window stays hidden until the shell has painted (window_ready, or the 3 s fallback in
    # window.rs), which can be after readyState is complete: wait for it to be shown.
    end = time.monotonic() + 10
    while "CellQuant" not in _window_titles(app.proc.pid) and time.monotonic() < end:
        time.sleep(0.1)
    assert "CellQuant" in _window_titles(app.proc.pid)
    assert app.page.eval("document.title").startswith("CellQuant")
    assert app.page.eval("location.origin") == "http://tauri.localhost"  # the embedded frontend, not a dev server


def _window_visible(pid: int) -> bool:
    """Whether a top-level window of the process is visible (the window is hidden until painted)."""
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd) and user32.GetWindowTextLengthW(hwnd):
            found.append(hwnd)
        return True

    user32.EnumWindows(visit, 0)
    return bool(found)


def test_custom_title_bar_controls(app):
    page = app.page
    page.wait_for("!!document.querySelector('header.cq-titlebar [data-testid=window-controls]')", "the title bar")
    labels = page.eval("[...document.querySelectorAll('[data-testid=window-controls] button')]"
                       ".map(b => b.getAttribute('aria-label'))")
    assert labels in (["Minimize", "Maximize", "Close"], ["Minimize", "Restore", "Close"]), labels
    end = time.monotonic() + 10
    while not _window_visible(app.proc.pid) and time.monotonic() < end:
        time.sleep(0.1)
    assert _window_visible(app.proc.pid), "the window never became visible"


def test_first_frame_is_dark(app):
    # The window is shown by window_ready after the shell painted; whatever is on screen then is dark.
    import base64
    import io

    import numpy as np
    from PIL import Image

    page = app.page
    page.wait_for("!!document.querySelector('header.cq-titlebar')", "the title bar")
    shot = page.call("Page.captureScreenshot", format="png")
    rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(shot["data"]))).convert("RGB"), dtype=float) / 255
    luminance = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).mean()
    assert luminance < 0.25, luminance


def test_first_run_offers_admin_setup(app):
    app.page.wait_for("document.querySelector('h2.form-title')?.innerText.includes('Create the administrator account')",
                      "the admin-setup form (needs the engine to come up)", timeout=90)
    for field in ("username", "email", "password", "confirm"):
        assert app.page.eval(f"!!document.querySelector('input#{field}')"), field


def test_no_external_requests(app):
    # After the login page has loaded: fonts, styles and scripts all come from the app itself (spec §4).
    # Read in the page, not from CDP events: Resource Timing lists every request since navigation,
    # including ones made before the debugger attached and ones that failed (an offline console
    # never gets a response from fonts.googleapis.com, so a response-based check would pass).
    page = app.page
    page.wait_for("document.readyState === 'complete' && !!document.querySelector('h2.form-title')", "the login page")
    page.wait_for("document.fonts.status === 'loaded'", "the fonts to settle")
    assert page.eval("document.fonts.check(\"12px 'Source Sans 3 Variable'\")"), "the bundled Source Sans 3 font did not load"
    entries = json.loads(page.eval(
        "JSON.stringify([...performance.getEntriesByType('navigation'), ...performance.getEntriesByType('resource')]"
        ".map(e => e.name))"))
    assert entries, "no navigation or resource entries: the check would pass on nothing"
    assert any("source-sans-3" in url.lower() and url.endswith(".woff2") for url in entries), entries  # fonts are in the list
    app_origin = page.eval("location.origin")
    foreign = [url for url in entries
               if not (url.startswith(app_origin + "/") or re.match(r"^https?://127\.0\.0\.1(:\d+)?/", url)
                       or url.startswith("http://ipc.localhost/")  # Tauri's in-process IPC, not the network
                       or url.startswith(("data:", "blob:")))]
    assert foreign == [], foreign


def _dismiss_tour(page, wait: float = 4.0):
    """The first-run tour opens once per login after sign-in; close it (Esc) so the test drives the app."""
    end = time.monotonic() + wait
    while time.monotonic() < end:
        if page.eval("!!document.querySelector('[data-testid=tour]')"):
            page.eval("document.querySelector('[data-testid=tour]').dispatchEvent("
                      "new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))")
            page.wait_for("!document.querySelector('[data-testid=tour]')", "the tour to close")
            return
        time.sleep(0.2)


def _create_admin(page):
    """Fill in and submit the first-run administrator form."""
    page.fill("input#username", ADMIN["username"])
    page.fill("input#email", ADMIN["email"])
    page.fill("input#password", ADMIN["password"])
    page.fill("input#confirm", ADMIN["password"])
    page.wait_for("!document.querySelector('button.login-btn[type=submit]').disabled", "the submit button")
    page.click_text("button.login-btn[type=submit]", "Create account")
    page.wait_for("location.pathname !== '/login'", "leaving the login page", timeout=30)
    _dismiss_tour(page)


def test_creating_the_admin_lands_in_the_app(app):
    page = app.page
    _create_admin(page)
    shell = page.wait_for("document.querySelector('nav.cq-workspaces') ? location.pathname : ''", "the app shell")
    assert shell.startswith("/experiment")
    assert ADMIN["username"] in page.text()
    assert page.console_errors() == []


def test_engine_log_is_written_under_the_log_dir(app):
    logs = sorted(app.logs.glob("engine-*.log"))
    assert logs, f"no engine log in {app.logs}: {list(app.logs.glob('*'))}"
    assert re.fullmatch(r"engine-\d{8}\.log", logs[-1].name)
    assert logs[-1].stat().st_size > 0
    assert (app.data / "cellquant.db").is_file()  # the engine used the temp data dir, not %ProgramData%


# ── a real project: analysis, mask editor, export ─────────────────
# These run the engine's Cellpose on the GPU for a minute or two, on a *copy* of two images of a test dataset.
# The dataset is CELLQUANT_TEST_DATASET (a folder of condition subfolders of TIFFs), else `<repo>/test dataset`
# if it exists, else a synthetic one written into the test's temp dir (tests/desktop/synthetic_dataset.py).
# They need the built models (dist/models) and CUDA, and skip otherwise.
#
# Exports use a native Save as dialog (Rust owns the path). A debug build launched with CELLQUANT_TEST_SAVE_DIR
# skips the dialog and saves there (App passes <root>/saved files), so the test never writes to Downloads.

CHANNEL_SUFFIX = re.compile(r"_w\d+(?=\.tiff?$)", re.IGNORECASE)


def _real_dataset() -> Path | None:
    configured = os.environ.get("CELLQUANT_TEST_DATASET")
    for candidate in ([Path(configured)] if configured else []) + [PROJECT.parent / "test dataset"]:
        if candidate.is_dir() and any(d.is_dir() and any(d.glob("*.tif*")) for d in candidate.iterdir()):
            return candidate
    return None


@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> Path:
    """The dataset the live tests copy from (never used in place)."""
    real = _real_dataset()
    if real is not None:
        return real
    from tests.desktop.synthetic_dataset import write_synthetic_dataset

    return write_synthetic_dataset(tmp_path_factory.mktemp("cq synthetic dataset"))


def _live_skip_reason() -> str | None:
    if not (MODELS / "cpsam").exists():
        return "the Cellpose model weights are not built (dist/models; scripts/build-engine.ps1)"
    probe = subprocess.run([sys.executable, "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)"],
                           capture_output=True, timeout=120)
    return None if probe.returncode == 0 else "the analysis needs a CUDA GPU"


def copy_subset(source: Path, destination: Path, conditions: int = 2) -> int:
    """Copy one image set (all its channels) of each of the first `conditions` condition folders."""
    copied = 0
    for folder in sorted(d for d in source.iterdir() if d.is_dir() and any(d.glob("*.tif*")))[:conditions]:
        files = sorted(folder.glob("*.tif*"))
        first = CHANNEL_SUFFIX.sub("", files[0].name)
        (destination / folder.name).mkdir(parents=True)
        for f in files:
            if CHANNEL_SUFFIX.sub("", f.name) == first:
                shutil.copy2(f, destination / folder.name / f.name)
        copied += 1
    return copied


class Project:
    def __init__(self, folder: Path):
        self.folder = folder
        self.output = folder.parent / f"{folder.name}_output"  # where the app puts a scan's output by default

    def exported_csvs(self) -> list[Path]:
        return sorted((self.output / "exports").glob("ctcf_results_*.csv"))


@pytest.fixture(scope="module")
def project(app, dataset):
    """Two images copied to the temp dir, scanned and analysed through the UI."""
    reason = _live_skip_reason()
    if reason:
        pytest.skip(reason)
    page = app.page
    # Run on its own (-k), nothing has signed in yet: do the first-run setup here.
    page.wait_for("document.querySelector('a[href=\"/experiment\"]')"
                  " || document.querySelector('h2.form-title')?.innerText.includes('Create the administrator account')",
                  "the app or its first-run setup", timeout=90)
    if not page.eval("!!document.querySelector('a[href=\"/experiment\"]')"):
        _create_admin(page)
    folder = app.root / "my data" / "test dataset"  # a copy, in a path with spaces
    assert copy_subset(dataset, folder) == 2

    page.eval("document.querySelector('a[href=\"/experiment\"]').click()")
    box = "input[placeholder^='Select experiment folder']"
    page.wait_for(f"document.querySelector({json.dumps(box)})", "the experiment page")
    page.fill(box, str(folder))
    page.eval(f"document.querySelector({json.dumps(box)}).dispatchEvent(new KeyboardEvent('keydown', {{key: 'Enter', bubbles: true}}))")
    page.wait_for("/Total\\s+2\\/2/.test(document.body.innerText)", "the scan of 2 image sets", timeout=90)

    page.eval("document.querySelector('a[href=\"/segmentation\"]').click()")
    page.wait_for("[...document.querySelectorAll('button')].some(b => b.innerText.trim().startsWith('Run analysis') && !b.disabled)",
                  "the Run analysis button")
    page.click_text("button", "Run analysis")
    page.wait_for("[...document.querySelectorAll('[role=alertdialog] button')].some(b => b.innerText.trim() === 'Run analysis')",
                  "the confirmation dialog")
    page.click_text("[role=alertdialog] button", "Run analysis")  # the dialog is portalled to the end of the body
    page.wait_for("/\\d+ outliers flagged/.test(document.body.innerText)", "segmentation and quantification to finish",
                  timeout=600)
    return Project(folder)


def test_analysis_runs_on_a_copy_of_the_dataset(app, project):
    assert not re.search(r"failed|traceback", app.page.text(), re.IGNORECASE)
    masks = [m for m in (project.output / "masks").glob("*/*_masks.npy") if not m.name.endswith("_nuclear_masks.npy")]
    assert len(masks) == 2  # one per image set (the nuclear masks beside them are a preview by-product)
    assert (project.output / "results" / "ctcf_results.parquet").is_file()
    assert app.page.console_errors() == []


def _press(page, key: str, code: str, alt: bool = False):
    """A key press as the editor hears it (its shortcuts listen on the window)."""
    page.eval("window.dispatchEvent(new KeyboardEvent('keydown', {key: %s, code: %s, altKey: %s, bubbles: true}))"
              % (json.dumps(key), json.dumps(code), "true" if alt else "false"))


def _capture(page):
    """The canvas as drawn (window.__cqEditor.capture(): RGBA, row 0 at the top) -> (h, w, 4) uint8."""
    import base64

    import numpy as np

    raw = json.loads(page.eval(
        "(() => { const c = window.__cqEditor.capture(); const b = c.rgba; let s = '';"
        " for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode.apply(null, b.subarray(i, i + 0x8000));"
        " return JSON.stringify({w: c.width, h: c.height, data: btoa(s)}); })()"))
    return np.frombuffer(base64.b64decode(raw["data"]), np.uint8).reshape(raw["h"], raw["w"], 4)


def _image_crop(page, capture):
    """The part of a capture inside the image rectangle, one device pixel in from each edge, and the image
    column and row under each of its pixel centres."""
    import math

    import numpy as np

    view = page.eval("window.__cqEditor.viewport()")
    info = page.eval("window.__cqEditor.info()")
    to_x = lambda x: (x - view["cx"]) * view["zoom"] + view["width"] / 2
    to_y = lambda y: (y - view["cy"]) * view["zoom"] + view["height"] / 2
    x0, x1 = math.ceil(to_x(0)) + 1, math.floor(to_x(info["width"])) - 1
    y0, y1 = math.ceil(to_y(0)) + 1, math.floor(to_y(info["height"])) - 1
    assert 0 <= x0 < x1 <= capture.shape[1] and 0 <= y0 < y1 <= capture.shape[0], (view, info, capture.shape)
    cols = np.floor(view["cx"] + (np.arange(x0, x1) + 0.5 - view["width"] / 2) / view["zoom"]).astype(int)
    rows = np.floor(view["cy"] + (np.arange(y0, y1) + 0.5 - view["height"] / 2) / view["zoom"]).astype(int)
    return capture[y0:y1, x0:x1, :3].astype(float), cols, rows


def _visible_channels(page) -> list:
    return page.eval("[...document.querySelectorAll('.channel-panel input[type=checkbox]')].map(c => c.checked)")


def _set_display(page, masks: bool, mode: str | None, channels: list):
    """Bring the editor's display to this state through its own keys (H, O, Alt+N)."""
    if page.eval("document.querySelector('[data-masks]').dataset.masks") != ("on" if masks else "off"):
        _press(page, "h", "KeyH")
    if mode is not None:
        for _ in range(3):
            if page.eval("document.querySelector('[data-mask-mode]').dataset.maskMode") == mode:
                break
            _press(page, "o", "KeyO")
    for i, (now, wanted) in enumerate(zip(_visible_channels(page), channels)):
        if now != wanted:
            _press(page, str(i + 1), f"Digit{i + 1}", alt=True)
    assert page.eval("document.querySelector('[data-masks]').dataset.masks") == ("on" if masks else "off")
    assert mode is None or page.eval("document.querySelector('[data-mask-mode]').dataset.maskMode") == mode
    assert _visible_channels(page) == channels


def _open_first_image(page) -> tuple[str, str]:
    """The editor with the first image of the first condition open at fit, its tiles drawn and its cells
    indexed (opened once; later calls reuse it). Returns (condition, base name)."""
    if not page.eval("!!(window.__cqEditor && window.__cqEditor.info())"):
        page.eval("localStorage.setItem('cq.perf', '1')")
        # A reopen (after another page) must wait for its own tiles, not an earlier open's mark.
        page.eval("window.__cqPerf && (window.__cqPerf.marks.length = 0)")
        page.eval("document.querySelector('a[href=\"/editor\"]').click()")
        page.wait_for("document.querySelector('select.sidebar-select')", "the editor page")
        page.eval("(() => { const s = document.querySelector('select.sidebar-select'); s.value = s.options[1].value;"
                  " s.dispatchEvent(new Event('change', {bubbles: true})); })()")
        page.wait_for("document.querySelector('button.thumb-card')", "the image thumbnails")
        page.click_text("button.thumb-card", "")
        page.wait_for("window.__cqPerf && window.__cqPerf.marks.some(m => m.name === 'tiles-complete')",
                      "every visible tile at fit", timeout=120)
    page.wait_for("/\\d+ cells/.test(document.querySelector('.editor-toolbar').innerText)", "the cell scan")
    condition = page.eval("document.querySelector('select.sidebar-select').value")
    base = page.eval("document.querySelector('button.thumb-card.selected .thumb-label').innerText.trim()")
    return condition, base


def _check_upright(page, project, condition: str, base: str) -> dict:
    """Capture the canvas and compare it with the image and mask files: upright, not flipped, not shuffled,
    and an exact pick. Returns the measures."""
    import numpy as np
    import tifffile
    from scipy import ndimage as ndi
    from skimage.transform import resize

    info = page.eval("window.__cqEditor.info()")
    renderer = page.eval("window.__cqEditor.rendererName()")
    channel = info["channels"][0]["name"]
    sources = sorted((project.folder / condition).glob(f"{base}*{channel}*.tif*"))
    assert len(sources) == 1, (condition, base, channel, sources)
    image = tifffile.imread(sources[0]).astype(float)
    labels = np.load(project.output / "masks" / condition / f"{base}_masks.npy")
    assert image.shape == labels.shape == (info["height"], info["width"])
    assert labels.max() > 0, "the analysis found no cells to draw"
    n = len(info["channels"])

    # Image: masks hidden, channel 0 only.
    _set_display(page, masks=False, mode=None, channels=[True] + [False] * (n - 1))
    crop, _, _ = _image_crop(page, _capture(page))
    lum = crop.mean(axis=2)
    small = resize(image, lum.shape, anti_aliasing=True, preserve_range=True)
    r = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    r_up, r_v, r_h = r(lum, small), r(lum, small[::-1]), r(lum, small[:, ::-1])
    assert r_up > 0.5 and r_up - max(r_v, r_h) > 0.3, (r_up, r_v, r_h, renderer)

    # Labels: masks filled, every channel hidden.
    _set_display(page, masks=True, mode="fill", channels=[False] * n)
    crop, cols, rows = _image_crop(page, _capture(page))
    filled = crop.max(axis=2) > 20
    cells = labels > 0
    at_view = lambda a: a[np.ix_(rows, cols)]  # the label image as the view maps it, pixel by pixel
    iou = lambda a, b: float((a & b).sum() / max(1, (a | b).sum()))
    iou_up = iou(filled, at_view(cells))
    iou_flipped = max(iou(filled, at_view(cells[::-1])), iou(filled, at_view(cells[:, ::-1])))
    assert iou_up >= 0.9 and iou_up >= iou_flipped + 0.2, (iou_up, iou_flipped, renderer)

    # Picking: the innermost pixel of the largest cell, through the canvas, is that cell's id.
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    target = int(ids[counts.argmax()])
    y, x = (int(v) for v in np.unravel_index(ndi.distance_transform_edt(labels == target).argmax(), labels.shape))
    view = page.eval("window.__cqEditor.viewport()")
    sx = (x + 0.5 - view["cx"]) * view["zoom"] + view["width"] / 2
    sy = (y + 0.5 - view["cy"]) * view["zoom"] + view["height"] / 2
    assert page.eval(f"window.__cqEditor.pick({sx}, {sy})") == int(labels[y, x]) == target
    return {"r_up": r_up, "r_flipV": r_v, "r_flipH": r_h, "iou_up": iou_up, "iou_flipped": iou_flipped,
            "renderer": renderer}


def test_editor_canvas_is_upright(app, project):
    """The WebGL canvas draws the image and its labels the right way up (not flipped, not shuffled), picks
    the label under a point exactly, and the scan of the cells finishes."""
    page = app.page
    page.events.clear()
    condition, base = _open_first_image(page)
    _check_upright(page, project, condition, base)
    assert page.console_errors() == []


def test_editor_canvas_is_upright_after_losing_its_webgl_context(app, project):
    """A lost WebGL context (GPU reset, driver update, remote desktop) stops drawing, and once the browser
    restores it the canvas rebuilds itself from the tiles it holds and draws upright again."""
    page = app.page
    page.events.clear()
    condition, base = _open_first_image(page)
    page.eval("(() => { const c = document.querySelector('.editor-canvas canvas');"
              " window.__cqLose = c.getContext('webgl2').getExtension('WEBGL_lose_context');"
              " window.__cqLost = window.__cqRestored = false;"
              " c.addEventListener('webglcontextlost', () => { window.__cqLost = true; }, {once: true});"
              " c.addEventListener('webglcontextrestored', () => { window.__cqRestored = true; }, {once: true});"
              " window.__cqLose.loseContext(); })()")
    page.wait_for("window.__cqLost", "the context to be lost")
    assert page.eval("window.__cqEditor.capture().width") == 0  # nothing can be drawn now
    frames = page.eval("window.__cqPerf.frames.length")
    page.eval("window.__cqLose.restoreContext()")
    page.wait_for("window.__cqRestored", "the context to be restored")
    page.wait_for(f"window.__cqPerf.frames.length > {frames}", "a frame after the restore")
    _check_upright(page, project, condition, base)
    assert page.console_errors() == []


def _key(page, key: str, code: str, ctrl: bool = False, shift: bool = False):
    """A key press with Ctrl / Shift, as the editor hears it (on the window)."""
    page.eval("window.dispatchEvent(new KeyboardEvent('keydown', {key: %s, code: %s, ctrlKey: %s, shiftKey: %s,"
              " bubbles: true}))" % (json.dumps(key), json.dumps(code), json.dumps(ctrl), json.dumps(shift)))


def _screen_point(page, x: int, y: int) -> tuple[float, float]:
    """The canvas device pixel at the centre of image pixel (x = column, y = row)."""
    view = page.eval("window.__cqEditor.viewport()")
    return ((x + 0.5 - view["cx"]) * view["zoom"] + view["width"] / 2,
            (y + 0.5 - view["cy"]) * view["zoom"] + view["height"] / 2)


def _click_image(page, x: int, y: int, shift: bool = False):
    """A real left click (CDP mouse input) on image pixel (x, y), then the mouse leaves the canvas."""
    sx, sy = _screen_point(page, x, y)
    cx, cy = page.eval("(() => { const c = document.querySelector('.editor-canvas canvas'); const r = c.getBoundingClientRect();"
                       f" return [r.left + {sx} * r.width / c.width, r.top + {sy} * r.height / c.height]; }})()")
    modifiers = 8 if shift else 0
    for kind in ("mousePressed", "mouseReleased"):
        page.call("Input.dispatchMouseEvent", type=kind, x=cx, y=cy, button="left", clickCount=1, modifiers=modifiers)
    page.call("Input.dispatchMouseEvent", type="mouseMoved", x=2, y=2)  # off the canvas: no hover highlight


def _rust_pick(page, x: int, y: int) -> int:
    """The label Rust holds at (x, y), asked directly (not the webview's tile copy)."""
    return page.eval("window.__TAURI_INTERNALS__.invoke('editor_pick',"
                     f" {{handle: window.__cqEditor.info().handle, x: {x}, y: {y}}})")


def _undo_everything(page) -> int:
    """Undo every edit of the open image in Rust (straight through IPC); returns how many there were."""
    return page.eval(
        "(async () => { const h = window.__cqEditor.info().handle;"
        " for (let n = 0; n < 1000; n++) {"
        "  const r = await window.__TAURI_INTERNALS__.invoke('editor_undo', {handle: h});"
        "  const b = r instanceof ArrayBuffer ? new Uint8Array(r) : Uint8Array.from(r);"
        "  const len = new DataView(b.buffer, b.byteOffset).getUint32(0, true);"
        "  if (JSON.parse(new TextDecoder().decode(b.subarray(4, 4 + len))).edit_id === 0) return n; }"
        " return -1; })()")


def test_editor_deletes_and_merges_cells_and_undo_restores_them(app, project):
    """Select, Del, M, Ctrl+Z and Ctrl+Y on the live canvas: Rust's labels, the webview's exact pick and the
    drawn pixels all follow each edit, and undo / redo restore them exactly."""
    import numpy as np
    from scipy import ndimage as ndi

    page = app.page
    page.events.clear()
    condition, base = _open_first_image(page)
    labels = np.load(project.output / "masks" / condition / f"{base}_masks.npy")
    n = len(page.eval("window.__cqEditor.info()")["channels"])
    _set_display(page, masks=True, mode="fill", channels=[False] * n)

    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    a, b = (int(v) for v in ids[np.argsort(counts)[-2:]])  # the two largest cells
    inner = lambda cell: tuple(int(v) for v in np.unravel_index(ndi.distance_transform_edt(labels == cell).argmax(), labels.shape))
    (ay, ax), (by, bx) = inner(a), inner(b)
    pick = lambda x, y: page.eval("window.__cqEditor.pick(%f, %f)" % _screen_point(page, x, y))

    def pixel(x, y):
        sx, sy = _screen_point(page, x, y)
        return tuple(int(v) for v in _capture(page)[int(sy), int(sx), :3])

    def wait_ids(want_a, want_b, what):
        """The webview's exact pick at a's and b's inner pixels says these ids; then so does Rust."""
        p = ("(x, y) => { const v = window.__cqEditor.viewport(); return window.__cqEditor.pick("
             "(x + 0.5 - v.cx) * v.zoom + v.width / 2, (y + 0.5 - v.cy) * v.zoom + v.height / 2); }")
        page.wait_for(f"(async () => {{ const p = {p}; return (await p({ax}, {ay})) === {want_a}"
                      f" && (await p({bx}, {by})) === {want_b}; }})()", what, timeout=30)
        assert (_rust_pick(page, ax, ay), _rust_pick(page, bx, by)) == (want_a, want_b), what

    try:
        _edit_and_undo(page, a, b, (ax, ay), (bx, by), pick, pixel, wait_ids)
    except BaseException:
        # Leave the shared app usable for the tests after this one: no edits in Rust, and the editor
        # left, so the next test opens the image afresh from Rust's labels. The original failure is
        # what is reported, whatever happens here.
        try:
            _undo_everything(page)
            page.eval("document.querySelector('a[href=\"/experiment\"]').click()")
            page.wait_for("!window.__cqEditor", "the editor to close", timeout=20)
        except Exception as cleanup:  # noqa: BLE001
            print(f"cleanup after the failed edit test: {cleanup}")
        raise
    assert _undo_everything(page) == 0, "the test leaves the image unedited"
    assert page.console_errors() == []


def _edit_and_undo(page, a, b, a_at, b_at, pick, pixel, wait_ids):
    """The edits of `test_editor_deletes_and_merges_cells_and_undo_restores_them`."""
    (ax, ay), (bx, by) = a_at, b_at
    assert (pick(ax, ay), pick(bx, by)) == (a, b)
    filled = lambda rgb: max(rgb) > 20
    color_a, color_b = pixel(ax, ay), pixel(bx, by)
    assert filled(color_a) and filled(color_b) and color_a != color_b, (color_a, color_b)

    # Delete a: gone from Rust, from the webview's tiles and from the screen.
    _click_image(page, ax, ay)
    page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "a selected")
    _key(page, "Delete", "Delete")
    wait_ids(0, b, "a deleted")
    page.wait_for("!/selected/.test(document.querySelector('.editor-toolbar').innerText)", "the selection to clear")
    assert not filled(pixel(ax, ay)) and pixel(bx, by) == color_b

    _key(page, "z", "KeyZ", ctrl=True)
    wait_ids(a, b, "the delete undone")
    assert pixel(ax, ay) == color_a
    _key(page, "y", "KeyY", ctrl=True)
    wait_ids(0, b, "the delete redone")
    assert not filled(pixel(ax, ay))
    _key(page, "z", "KeyZ", ctrl=True)
    wait_ids(a, b, "the delete undone again")

    # Merge a and b: both become the smaller id and draw in its colour.
    _click_image(page, ax, ay)
    _click_image(page, bx, by, shift=True)
    page.wait_for("/2 selected/.test(document.querySelector('.editor-toolbar').innerText)", "a and b selected")
    _key(page, "m", "KeyM")
    merged = min(a, b)
    wait_ids(merged, merged, "a and b merged")
    page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "the merged cell selected")
    assert pixel(ax, ay) == pixel(bx, by)

    _key(page, "z", "KeyZ", ctrl=True)  # Ctrl+Z, not Ctrl+Shift+Z
    wait_ids(a, b, "the merge undone")
    _key(page, "Escape", "Escape")
    page.wait_for("!/selected/.test(document.querySelector('.editor-toolbar').innerText)", "the selection to clear")
    assert (pixel(ax, ay), pixel(bx, by)) == (color_a, color_b)
    _key(page, "Z", "KeyZ", ctrl=True, shift=True)  # redo the merge, then undo it: the image ends unedited
    wait_ids(merged, merged, "the merge redone")
    _key(page, "z", "KeyZ", ctrl=True)
    wait_ids(a, b, "the merge undone again")


SAVE_STATE = "document.querySelector('.save-indicator')?.dataset.state"
CONFLICT_TEXT = "This mask was changed outside the editor (for example re-segmented) since you opened it."


def _leave_and_reopen(page):
    """Leave the editor (its store closes) and open the same image again."""
    page.eval("document.querySelector('a[href=\"/experiment\"]').click()")
    page.wait_for("!window.__cqEditor", "the editor to close", timeout=20)
    return _open_first_image(page)


def test_editor_saves_a_deleted_cell_to_the_mask_file(app, project):
    """Delete a cell: the indicator goes to Saved, the mask file on disk (the temp copy) no longer has the
    cell and keeps its dtype, and the image opened again shows it gone."""
    import numpy as np
    from scipy import ndimage as ndi

    page = app.page
    page.events.clear()
    condition, base = _open_first_image(page)
    mask_file = project.output / "masks" / condition / f"{base}_masks.npy"
    # Nothing left to save from the edits of the test before.
    page.wait_for(f"['saved', 'clean', undefined].includes({SAVE_STATE})", "earlier edits to be saved", timeout=30)
    before = np.load(mask_file)
    ids, counts = np.unique(before[before > 0], return_counts=True)
    cell = int(ids[counts.argmax()])
    y, x = (int(v) for v in np.unravel_index(ndi.distance_transform_edt(before == cell).argmax(), before.shape))

    _click_image(page, x, y)
    page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "the cell selected")
    _key(page, "Delete", "Delete")
    page.wait_for(f"{SAVE_STATE} === 'dirty' || {SAVE_STATE} === 'saving'", "Unsaved changes", timeout=10)
    page.wait_for(f"{SAVE_STATE} === 'saved'", "the autosave", timeout=30)
    assert page.eval("document.querySelector('.save-indicator').innerText.trim()") == "Saved"

    after = np.load(mask_file)
    assert after.dtype == before.dtype and after.shape == before.shape
    assert cell not in np.unique(after)
    assert np.array_equal(after, np.where(before == cell, 0, before)), "only that cell changed"
    assert not list(mask_file.parent.glob(".*.cq-*.tmp")), "no temp file left behind"
    state = json.loads((project.output / "editor" / "state.json").read_text(encoding="utf-8"))
    assert base in state["edited"]["cell"][condition] and base in state["stale"]["cell"][condition]

    _leave_and_reopen(page)
    assert _rust_pick(page, x, y) == 0
    assert page.eval("window.__cqEditor.pick(%f, %f)" % _screen_point(page, x, y)) == 0
    assert page.eval(f"{SAVE_STATE} ?? 'clean'") in ("saved", "clean")
    assert page.console_errors() == []


def test_editor_conflict_when_the_mask_changes_on_disk_and_discard_reloads_it(app, project):
    """The mask is replaced underneath the open editor (as a re-segmentation would): the next save does
    not overwrite it, the person is asked, and Discard loads the file on disk."""
    import numpy as np
    from scipy import ndimage as ndi

    page = app.page
    page.events.clear()
    condition, base = _open_first_image(page)
    mask_file = project.output / "masks" / condition / f"{base}_masks.npy"
    page.wait_for(f"['saved', 'clean', undefined].includes({SAVE_STATE})", "nothing left to save", timeout=30)
    labels = np.load(mask_file)
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    mine, theirs = (int(v) for v in ids[np.argsort(counts)[-2:]])
    inner = lambda c: tuple(int(v) for v in np.unravel_index(ndi.distance_transform_edt(labels == c).argmax(), labels.shape))
    (my, mx), (ty, tx) = inner(mine), inner(theirs)

    # My edit, made and undone before the file changes, so the tiles it needs are in memory (the editor
    # cannot read anything new from a mask that changed underneath it).
    _click_image(page, mx, my)
    page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "my cell selected")
    _key(page, "Delete", "Delete")
    page.wait_for(f"(async () => (await window.__TAURI_INTERNALS__.invoke('editor_pick', {{handle: window.__cqEditor.info().handle, x: {mx}, y: {my}}})) === 0)()",
                  "my cell deleted", timeout=30)
    _key(page, "z", "KeyZ", ctrl=True)
    page.wait_for(f"['saved', 'clean'].includes({SAVE_STATE})", "the delete undone", timeout=30)
    assert np.array_equal(np.load(mask_file), labels)

    # Someone else rewrites the mask: "theirs" is gone in their version.
    replaced = np.where(labels == theirs, 0, labels).astype(labels.dtype)
    time.sleep(0.05)
    np.save(mask_file, replaced)

    _key(page, "y", "KeyY", ctrl=True)  # my delete again: now the save must not go through
    page.wait_for(f"{SAVE_STATE} === 'conflict'", "the conflict", timeout=30)
    page.wait_for(f"document.body.innerText.includes({json.dumps(CONFLICT_TEXT)})", "the conflict dialog")
    assert np.array_equal(np.load(mask_file), replaced), "their file is not overwritten"
    assert not list(mask_file.parent.glob(".*.cq-*.tmp"))

    page.click_text("button", "Discard my edits")
    page.wait_for(f"{SAVE_STATE} === 'clean'", "the mask to be reloaded", timeout=30)
    page.wait_for("/\\d+ cells/.test(document.querySelector('.editor-toolbar').innerText)", "the cells indexed again")
    assert not page.eval(f"document.body.innerText.includes({json.dumps(CONFLICT_TEXT)})")
    assert (_rust_pick(page, mx, my), _rust_pick(page, tx, ty)) == (mine, 0), "the file on disk, not my edit"
    page.wait_for("(async () => (await window.__cqEditor.pick(%f, %f)) === %d)()" % (*_screen_point(page, mx, my), mine),
                  "the webview's labels reloaded", timeout=30)
    assert np.array_equal(np.load(mask_file), replaced)
    assert page.console_errors() == []


def test_results_export_saves_to_the_chosen_file(app, project):
    """CSV... asks where to save (the debug build's test folder stands in for the dialog), writes the
    engine's export byte for byte there, and says so with Show in folder. Nothing lands in Downloads."""
    page = app.page
    saved_dir = app.root / "saved files"
    page.eval("document.querySelector('a[href=\"/results\"]').click()")
    page.wait_for("document.querySelector('[data-testid=results-table] [role=row][aria-selected]:not([aria-busy])')", "the results table's first row")
    page.events.clear()
    page.click_text("button", "CSV")
    target = saved_dir / f"{project.folder.name}_results.csv"
    end = time.monotonic() + 30
    while time.monotonic() < end and not (target.is_file() and target.stat().st_size):
        page.pump(0.5)
    assert target.is_file(), f"saved: {[f.name for f in saved_dir.glob('*')] if saved_dir.exists() else 'nothing'}"
    assert not list(saved_dir.glob("*.cq-part"))
    exported = project.exported_csvs()
    assert exported, "the engine wrote no export"
    assert target.read_bytes() == exported[-1].read_bytes()  # the saved file is the engine's file, untouched
    header = target.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"Condition", "ImageSet", "CellID", "Area"} <= set(header)
    page.wait_for(f"document.body.innerText.includes({json.dumps('Saved ' + target.name)})", "the Saved toast")
    assert page.eval("[...document.querySelectorAll('button')].some(b => b.innerText.trim() === 'Show in folder')")
    assert page.console_errors() == []


def test_baseline_capture_runs_against_the_desktop_engine(app, project, dataset, tmp_path, capsys):
    """scripts/baseline.py talks to a real, token-gated engine, and its capture passes its own identity check.

    This only exercises the tooling; a capture from this engine is not the Docker reference.
    """
    spec = importlib.util.spec_from_file_location("baseline_tool", PROJECT / "scripts" / "baseline.py")
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    engine = json.loads(app.page.eval("window.__TAURI_INTERNALS__.invoke('engine_info').then(JSON.stringify)"))
    assert engine["state"] == "Ready"
    folder, out = tmp_path / "capture data" / "subset", tmp_path / "capture"
    assert copy_subset(dataset, folder) == 2
    assert baseline.main(["capture", "--url", engine["base_url"], "--launch-token", engine["token"],
                          "--user", ADMIN["username"], "--password", ADMIN["password"],
                          "--folder", str(folder), "--out", str(out)]) == 0
    assert len(list(out.glob("masks/*/*.npy"))) == 2 and (out / "results.parquet").is_file()
    assert json.loads((out / "params.json").read_text(encoding="utf-8"))["engine_version"]
    capsys.readouterr()
    assert baseline.main(["compare", "--baseline", str(out), "--images", str(folder), "--check", "identity"]) == 0
    assert json.loads(capsys.readouterr().out)["identity"]["passed"] is True


def _sign_in(page):
    """Sign the admin in on a freshly launched app (the first-run setup is done). The shell can show for a
    moment before the app redirects to the sign-in page, so only a signed-in page that stays is taken."""
    signed_in = ("!!document.querySelector('a[href=\"/experiment\"]') && location.pathname !== '/login'"
                 " && !document.querySelector('button.login-btn[type=submit]')")
    end = time.monotonic() + 120
    while time.monotonic() < end:
        if page.eval("!!document.querySelector('button.login-btn[type=submit]')") and page.eval(
                "!document.querySelector('button.login-btn[type=submit]').disabled"):
            page.fill("input#username", ADMIN["username"])
            page.fill("input#password", ADMIN["password"])
            page.click_text("button.login-btn[type=submit]", "Sign in")
            page.wait_for(signed_in, "the app after signing in", timeout=60)
        if page.eval(signed_in):
            time.sleep(1.5)
            if page.eval(signed_in):
                _dismiss_tour(page)
                return
        time.sleep(0.25)
    raise AssertionError(f"never signed in; page text: {page.text()[:300]!r}")


def _open_experiment(page, folder: Path):
    # Polled: a page that has just signed in may still be between documents.
    page.wait_for("(() => { const a = document.querySelector('a[href=\"/experiment\"]'); a?.click(); return !!a; })()",
                  "the experiment link")
    box = "input[placeholder^='Select experiment folder']"
    page.wait_for(f"document.querySelector({json.dumps(box)})", "the experiment page")
    page.fill(box, str(folder))
    page.eval(f"document.querySelector({json.dumps(box)}).dispatchEvent(new KeyboardEvent('keydown', {{key: 'Enter', bubbles: true}}))")
    page.wait_for("/Total\\s+2\\/2/.test(document.body.innerText)", "the scan of 2 image sets", timeout=90)


def _journal_records(path: Path) -> int:
    """How many bytes of records follow a journal's header (0: an empty journal)."""
    raw = path.read_bytes()
    assert raw[:4] == b"CQJ1"
    header_len = int.from_bytes(raw[4:8], "little")
    json.loads(raw[8:8 + header_len])
    return len(raw) - 8 - header_len


def test_editor_recovers_unsaved_edits_after_the_app_is_killed(app, project):
    """Delete a cell while the mask cannot be replaced (a handle holds it, so every save fails), kill the
    whole app, launch it again, open the image: the edit is recovered from the journal, said so, shown,
    and then saved."""
    import numpy as np
    from scipy import ndimage as ndi

    page = app.page
    # The baseline capture before this test signs in again and replaces the window's session: open the
    # project again (as the person would) before the editor.
    _open_experiment(page, project.folder)
    page.events.clear()
    condition, base = _open_first_image(page)
    mask_file = project.output / "masks" / condition / f"{base}_masks.npy"
    page.wait_for(f"['saved', 'clean', undefined].includes({SAVE_STATE})", "nothing left to save", timeout=30)
    before = np.load(mask_file)
    ids, counts = np.unique(before[before > 0], return_counts=True)
    cell = int(ids[counts.argmax()])
    y, x = (int(v) for v in np.unravel_index(ndi.distance_transform_edt(before == cell).argmax(), before.shape))
    journal = mask_file.parent / ".edits" / f"{mask_file.name}.{ADMIN['username']}.cqj"

    # Python's open() shares read and write but not delete: the engine's replace of the mask fails.
    holder = open(mask_file, "rb")  # noqa: SIM115 (held across the kill on purpose)
    try:
        _click_image(page, x, y)
        page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "the cell selected")
        _key(page, "Delete", "Delete")
        page.wait_for(f"{SAVE_STATE} === 'error'", "the save to fail while the mask is held", timeout=30)
        assert _rust_pick(page, x, y) == 0
        assert journal.is_file() and _journal_records(journal) > 0, "the edit is in the journal"
        assert np.array_equal(np.load(mask_file), before), "nothing saved"
        app.close()  # kill the whole process tree: shell, engine, webview
    finally:
        holder.close()
    assert np.array_equal(np.load(mask_file), before)
    assert journal.is_file()

    App.__init__(app, app.root)  # the same data, cache and webview profile; the fixture still tears it down
    page = app.page
    _sign_in(page)
    _open_experiment(page, project.folder)
    page.eval("localStorage.setItem('cq.perf', '1')")
    page.eval("document.querySelector('a[href=\"/editor\"]').click()")
    page.wait_for("document.querySelector('select.sidebar-select')", "the editor page")
    page.eval("(() => { const s = document.querySelector('select.sidebar-select');"
              f" s.value = {json.dumps(condition)}; s.dispatchEvent(new Event('change', {{bubbles: true}})); }})()")
    page.wait_for("document.querySelector('button.thumb-card')", "the image thumbnails")
    page.click_text("button.thumb-card", "")  # the first image, as before the kill
    toast = f"Recovered 1 unsaved edit(s) on {condition}/{base}"
    page.wait_for(f"document.body.innerText.includes({json.dumps(toast)})", "the recovery toast", timeout=60)
    page.wait_for("/\\d+ cells/.test(document.querySelector('.editor-toolbar').innerText)", "the cell scan")
    assert not page.eval("!!document.querySelector('[data-testid=\"journal-notice\"]')"), "nothing else to tell"
    assert _rust_pick(page, x, y) == 0, "the deleted cell is still deleted"
    page.wait_for("(async () => (await window.__cqEditor.pick(%f, %f)) === 0)()" % _screen_point(page, x, y),
                  "the webview to show the recovered edit", timeout=30)
    # The recovered edit saves like any other.
    page.wait_for(f"{SAVE_STATE} === 'saved'", "the recovered edit to be saved", timeout=30)
    after = np.load(mask_file)
    assert after.dtype == before.dtype and np.array_equal(after, np.where(before == cell, 0, before))
    assert _journal_records(journal) == 0, "the journal is emptied by the save"
    assert page.console_errors() == []


def test_killing_the_app_takes_the_engine_with_it(app):
    engine = [p for p in app.engine_processes() if p.name().lower().startswith("python")]
    assert engine, f"no engine process under CellQuant.exe: {app.engine_processes()}"
    app.root_proc.kill()  # only the shell: the engine must follow by itself
    gone, alive = psutil.wait_procs(engine, timeout=3)
    assert not alive, f"engine still running 3 s after the app was killed: {alive}"
    assert len(gone) == len(engine)

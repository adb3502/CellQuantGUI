"""The live-app harness: launch CellQuant.exe with everything it writes in a temp dir, and drive its webview
over the Chrome DevTools Protocol (a minimal client on `websockets`, no Playwright).

Used by the end-to-end smoke tests (`test_desktop_smoke.py`) and the editor performance tests
(`test_editor_perf.py`); their fixtures are in `conftest.py`.

Which exe: `CELLQUANT_APP_EXE` if set (e.g. the release build, `src-tauri\\target\\release\\CellQuant.exe`,
for performance runs), else the debug build. Either must embed the frontend:

    cd desktop && npm run tauri build -- --debug --no-bundle      # -> src-tauri\\target\\debug\\CellQuant.exe
    cd desktop && npm run tauri build -- --no-bundle              # -> src-tauri\\target\\release\\CellQuant.exe

Everything the app writes goes to a temp directory: the shell is pointed at it through CELLQUANT_DATA_DIR,
CELLQUANT_LOG_DIR and CELLQUANT_CACHE_DIR, the WebView2 profile through WEBVIEW2_USER_DATA_FOLDER, and the
engine is the development interpreter (CELLQUANT_DEV_PYTHON / CELLQUANT_DEV_SRC), so nothing under
%ProgramData%\\CellQuant or %LOCALAPPDATA%\\CellQuant is touched.
"""
import ctypes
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
from urllib.parse import urlencode

PROJECT = Path(__file__).resolve().parents[2]
DEBUG_EXE = PROJECT / "desktop" / "src-tauri" / "target" / "debug" / "CellQuant.exe"
EXE = Path(os.environ["CELLQUANT_APP_EXE"]) if os.environ.get("CELLQUANT_APP_EXE") else DEBUG_EXE
MODELS = PROJECT / "dist" / "models"
_MAIN_WINDOW = json.loads((PROJECT / "desktop" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))["app"]["windows"][0]
WINDOW_SIZE = (_MAIN_WINDOW["width"], _MAIN_WINDOW["height"])
BUILD = (r"cd desktop && npm run tauri build -- --debug --no-bundle  (builds the frontend and src-tauri\target\debug\CellQuant.exe;"
         r" without --debug: target\release, then set CELLQUANT_APP_EXE to it)")

try:
    import psutil
    from websockets.sync.client import connect as ws_connect
except ImportError as missing:  # the reference venv has both
    psutil = ws_connect = None
    DRIVER_MISSING = f"needs {missing.name} (pip install psutil websockets)"
else:
    DRIVER_MISSING = None

ADMIN = {"username": "smoke-admin", "email": "smoke@example.com", "password": "smoke-pass-123"}


def _stale() -> str | None:
    """Why the exe is older than what it is built from (every shell source, its manifest and
    config, and the frontend build it embeds), or None."""
    tauri = PROJECT / "desktop" / "src-tauri"
    inputs = [*(tauri / "src").rglob("*.rs"), tauri / "Cargo.toml", tauri / "tauri.conf.json", tauri / "build.rs",
              *(PROJECT / "frontend" / "build").rglob("*")]
    newest = max(p.stat().st_mtime for p in inputs if p.is_file())
    return f"{EXE.name} is older than the shell sources: rebuild: {BUILD}" if EXE.stat().st_mtime < newest else None


def running_instances() -> list[str]:
    """Pids of every CellQuant.exe on the machine (tasklist, not psutil.process_iter: enumerating every
    process through psutil can take minutes on a busy machine). tasklist itself has taken over 30 s on a
    loaded machine: it gets 180 s."""
    listing = subprocess.run(["tasklist", "/FI", "IMAGENAME eq CellQuant.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=180).stdout
    return re.findall(r'"CellQuant\.exe","(\d+)"', listing, re.IGNORECASE)


def wait_for_the_slot() -> list[str]:
    """The app is single-instance and other people (or agents) run it too: wait up to
    CELLQUANT_WAIT_FOR_SLOT seconds (default 0) for no CellQuant.exe to be running. Returns the pids
    still running (empty: the slot is free)."""
    end = time.monotonic() + float(os.environ.get("CELLQUANT_WAIT_FOR_SLOT", "0"))
    running = running_instances()
    while running and time.monotonic() < end:
        time.sleep(5)
        running = running_instances()
    return running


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
        """(status, url) of every response seen so far whose URL matches the regular expression. CORS
        preflights (OPTIONS, 200) are not the request's answer: they come and go with the browser's
        preflight cache, so they are left out."""
        return [(e["params"]["response"]["status"], e["params"]["response"]["url"])
                for e in self.events
                if e.get("method") == "Network.responseReceived" and e["params"].get("type") != "Preflight"
                and re.search(pattern, e["params"]["response"]["url"])]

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

    def goto(self, href: str):
        """Client-side navigation inside the app (a link click the router handles, no page reload)."""
        self.eval("(() => { const a = document.createElement('a'); a.href = %s; document.body.appendChild(a);"
                  " a.click(); a.remove(); })()" % json.dumps(href))

    def open_project(self, path: Path, timeout: float = 120) -> int:
        """Scan `path` on the experiment page (as a person types it and presses Enter) and wait until every
        image set it finds is loaded; returns how many there are."""
        self.wait_for("(() => { const a = document.querySelector('a[href=\"/experiment\"]'); a?.click(); return !!a; })()",
                      "the experiment link")
        box = "input[placeholder^='Select experiment folder']"
        self.wait_for(f"document.querySelector({json.dumps(box)})", "the experiment page")
        self.fill(box, str(path))
        seen = len(self.events)
        self.eval(f"document.querySelector({json.dumps(box)}).dispatchEvent(new KeyboardEvent('keydown', {{key: 'Enter', bubbles: true}}))")
        # The page may still show an earlier scan ("Total 2/2"): wait for this scan's own answer.
        end = time.monotonic() + timeout
        while not any(e.get("method") == "Network.responseReceived" and e["params"].get("type") != "Preflight"
                      and re.search(r"/experiments/scan$", e["params"]["response"]["url"]) for e in self.events[seen:]):
            assert time.monotonic() < end, f"no answer to the scan of {path} within {timeout:.0f} s"
            self.pump(0.25)
        total = self.wait_for("(() => { const m = /Total\\s+(\\d+)\\/(\\d+)/.exec(document.body.innerText);"
                              " return m && m[1] === m[2] && Number(m[1]) > 0 ? Number(m[1]) : 0; })()",
                              f"the scan of {path}", timeout=timeout)
        return int(total)

    def open_editor(self, condition: str, base: str, kind: str = "cell", timeout: float = 120) -> dict:
        """Open the editor on one image through its deep link (/editor?condition=&base=&kind=), with the perf
        hooks on, and wait for `__cqEditor.info()` of exactly that image. Returns the info. The perf marks
        are cleared first, so `tiles-complete` afterwards is this image's."""
        self.eval("localStorage.setItem('cq.perf', '1')")
        self.eval("window.__cqPerf && (window.__cqPerf.marks.length = 0)")
        self.goto("/editor?" + urlencode({"condition": condition, "base": base, "kind": kind}))
        self.wait_for("location.pathname === '/editor'", "the editor page")
        self.wait_for(f"(() => {{ const i = window.__cqEditor && window.__cqEditor.info();"
                      f" return !!i && i.kind === {json.dumps(kind)} && !i.preview"
                      f" && document.querySelector('select.sidebar-select')?.value === {json.dumps(condition)}"
                      f" && document.querySelector('button.thumb-card.selected .thumb-label')?.innerText.trim() === {json.dumps(base)}; }})()",
                      f"the editor on {condition}/{base} ({kind})", timeout=timeout)
        return self.eval("window.__cqEditor.info()")


class App:
    """A launched CellQuant (EXE) with everything it writes under `root`. `browser_args` go to WebView2
    after the debugging port (e.g. ["--disable-gpu"] for software rendering)."""

    def __init__(self, root: Path, browser_args: list[str] = []):  # noqa: B006 (never mutated)
        self.root = root
        self.browser_args = list(browser_args)
        self.data, self.logs, self.cache = root / "data", root / "logs", root / "cache"
        self.port = _free_port()
        env = dict(
            os.environ,
            CELLQUANT_DATA_DIR=str(self.data),
            CELLQUANT_LOG_DIR=str(self.logs),
            CELLQUANT_CACHE_DIR=str(self.cache),
            # Per-user desktop settings (the chosen Fiji) and where Fiji is looked for: never the real ones.
            CELLQUANT_SETTINGS_DIR=str(root / "settings"),
            CELLQUANT_FIJI_SEARCH_ROOTS=str(root / "no fiji here"),
            CELLQUANT_DEV_PYTHON=sys.executable,
            CELLQUANT_DEV_SRC=str(PROJECT / "src"),
            WEBVIEW2_USER_DATA_FOLDER=str(root / "webview profile"),
            WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=" ".join([f"--remote-debugging-port={self.port}", *self.browser_args]),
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
            self._lay_out_at_the_window_size()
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

    def _lay_out_at_the_window_size(self):
        """Lay the page out at the window size tauri.conf.json asks for (1440x900) when the screen is too
        small for it. Windows shrinks the window to the screen (a disconnected session's virtual display is
        1024x768), and below 1100 px the docks collapse by design (spec §8.1), hiding the panels the tests
        read, such as Setup's Detection. Mouse input goes through CDP, so it follows the emulated layout."""
        width = self.page.eval("window.innerWidth")
        if isinstance(width, (int, float)) and width < WINDOW_SIZE[0]:
            self.page.call("Emulation.setDeviceMetricsOverride", width=WINDOW_SIZE[0], height=WINDOW_SIZE[1],
                           deviceScaleFactor=0, mobile=False)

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
        self.killed_at = time.monotonic()  # every process is told to die; the wait below can take seconds
        psutil.wait_procs(victims, timeout=10)

    def kill(self):
        """A hard kill of the whole tree (a crash, as far as the app can tell): no save, no cleanup.
        ``killed_at`` is the monotonic time the kills were sent, before waiting for the processes to go."""
        self.close()

    def relaunch(self, browser_args: list[str] | None = None):
        """Kill this instance and launch the app again on the same data, cache and webview profile."""
        self.close()
        App.__init__(self, self.root, self.browser_args if browser_args is None else browser_args)

    def rss(self) -> dict:
        """Resident memory (bytes) of the shell (the Rust core) and of its engine (python) processes."""
        out = {"shell": 0, "engine": 0}
        try:
            out["shell"] = self.root_proc.memory_info().rss
        except psutil.Error:
            pass
        for p in self.engine_processes():
            try:
                if p.name().lower().startswith("python"):
                    out["engine"] += p.memory_info().rss
            except psutil.Error:
                pass
        return out



# ── projects and datasets ─────────────────────────────────────────

CHANNEL_SUFFIX = re.compile(r"_w\d+(?=\.tiff?$)", re.IGNORECASE)


def _real_dataset() -> Path | None:
    configured = os.environ.get("CELLQUANT_TEST_DATASET")
    for candidate in ([Path(configured)] if configured else []) + [PROJECT.parent / "test dataset"]:
        if candidate.is_dir() and any(d.is_dir() and any(d.glob("*.tif*")) for d in candidate.iterdir()):
            return candidate
    return None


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


# ── signing in ────────────────────────────────────────────────────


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


def _sign_in(page):
    """Sign the admin in on a freshly launched app (the first-run setup is done). The shell can show for a
    moment before the app redirects to the sign-in page, so only a signed-in page that stays is taken."""
    signed_in = ("!!document.querySelector('a[href=\"/experiment\"]') && location.pathname !== '/login'"
                 " && !document.querySelector('button.login-btn[type=submit]')")
    end = time.monotonic() + 120
    while time.monotonic() < end:
        if page.eval("[...document.querySelectorAll('button.login-btn[type=submit]')]"
                     ".some(b => b.innerText.trim().startsWith('Sign in') && !b.disabled)"):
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


def sign_in_or_set_up(page, timeout: float = 180):
    """Whatever a launched app shows first, end signed in. The sign-in form can show before the engine is up
    and then turn into the first-run setup, so the form is used only once it has stayed for 2 s."""
    setup = "!!document.querySelector('h2.form-title')?.innerText.includes('Create the administrator account')"
    shell = ("!!document.querySelector('a[href=\"/experiment\"]') && location.pathname !== '/login'"
             " && !document.querySelector('button.login-btn[type=submit]')")
    form = ("[...document.querySelectorAll('button.login-btn[type=submit]')]"
            ".some(b => b.innerText.trim().startsWith('Sign in') && !b.disabled)")
    end = time.monotonic() + timeout
    form_since = None
    while time.monotonic() < end:
        try:
            if page.eval(setup):
                _create_admin(page)
                form_since = None
                continue
            if page.eval(shell):
                time.sleep(1.5)
                if page.eval(shell):
                    _dismiss_tour(page)
                    return
                continue
            if page.eval(form):
                form_since = form_since or time.monotonic()
                if time.monotonic() - form_since >= 2:
                    _sign_in(page)
                    return
            else:
                form_since = None
        except RuntimeError:
            pass  # between documents
        time.sleep(0.25)
    raise AssertionError(f"never signed in; page text: {page.text()[:300]!r}")


# ── input, as the editor hears it ─────────────────────────────────

SAVE_STATE = "document.querySelector('.save-indicator')?.dataset.state"


def _press(page, key: str, code: str, alt: bool = False):
    """A key press as the editor hears it (its shortcuts listen on the window)."""
    page.eval("window.dispatchEvent(new KeyboardEvent('keydown', {key: %s, code: %s, altKey: %s, bubbles: true}))"
              % (json.dumps(key), json.dumps(code), "true" if alt else "false"))


def _key(page, key: str, code: str, ctrl: bool = False, shift: bool = False):
    """A key press with Ctrl / Shift, as the editor hears it (on the window)."""
    page.eval("window.dispatchEvent(new KeyboardEvent('keydown', {key: %s, code: %s, ctrlKey: %s, shiftKey: %s,"
              " bubbles: true}))" % (json.dumps(key), json.dumps(code), json.dumps(ctrl), json.dumps(shift)))


def _screen_point(page, x: int, y: int) -> tuple[float, float]:
    """The canvas device pixel at the centre of image pixel (x = column, y = row)."""
    view = page.eval("window.__cqEditor.viewport()")
    return ((x + 0.5 - view["cx"]) * view["zoom"] + view["width"] / 2,
            (y + 0.5 - view["cy"]) * view["zoom"] + view["height"] / 2)


def _client_point(page, x: float, y: float) -> tuple[float, float]:
    """The CSS (client) point over image pixel (x, y)."""
    sx, sy = _screen_point(page, x, y)
    return tuple(page.eval("(() => { const c = document.querySelector('.editor-canvas canvas'); const r = c.getBoundingClientRect();"
                           f" return [r.left + {sx} * r.width / c.width, r.top + {sy} * r.height / c.height]; }})()"))


def _click_image(page, x: int, y: int, shift: bool = False):
    """A real left click (CDP mouse input) on image pixel (x, y), then the mouse leaves the canvas."""
    cx, cy = _client_point(page, x, y)
    modifiers = 8 if shift else 0
    for kind in ("mousePressed", "mouseReleased"):
        page.call("Input.dispatchMouseEvent", type=kind, x=cx, y=cy, button="left", clickCount=1, modifiers=modifiers)
    page.call("Input.dispatchMouseEvent", type="mouseMoved", x=2, y=2)  # off the canvas: no hover highlight


def _drag_image(page, points: list[tuple[int, int]], alt: bool = False):
    """A real left-button drag (CDP mouse input) through image pixels `points`, then the mouse leaves."""
    modifiers = 1 if alt else 0
    cx, cy = _client_point(page, *points[0])
    # A drag that starts on something over the image (a menu left open) never reaches the tool: say so here.
    over = page.eval("(() => { const e = document.elementFromPoint(%f, %f); return e && e.tagName === 'CANVAS' &&"
                     " e.closest('.editor-canvas') ? null : (e ? e.outerHTML.slice(0, 160) : 'nothing'); })()" % (cx, cy))
    assert over is None, f"the drag at image {points[0]} starts on {over}, not the image"
    page.call("Input.dispatchMouseEvent", type="mousePressed", x=cx, y=cy, button="left", buttons=1, clickCount=1,
              modifiers=modifiers)
    for x, y in points[1:]:
        cx, cy = _client_point(page, x, y)
        page.call("Input.dispatchMouseEvent", type="mouseMoved", x=cx, y=cy, button="left", buttons=1, modifiers=modifiers)
    page.call("Input.dispatchMouseEvent", type="mouseReleased", x=cx, y=cy, button="left", buttons=0, clickCount=1,
              modifiers=modifiers)
    page.call("Input.dispatchMouseEvent", type="mouseMoved", x=2, y=2)


def _rust_pick(page, x: int, y: int) -> int:
    """The label Rust holds at (x, y), asked directly (not the webview's tile copy)."""
    return page.eval("window.__TAURI_INTERNALS__.invoke('editor_pick',"
                     f" {{handle: window.__cqEditor.info().handle, x: {x}, y: {y}}})")


def _capture(page):
    """The canvas as drawn (window.__cqEditor.capture(): RGBA, row 0 at the top) -> (h, w, 4) uint8."""
    import base64

    import numpy as np

    raw = json.loads(page.eval(
        "(() => { const c = window.__cqEditor.capture(); const b = c.rgba; let s = '';"
        " for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode.apply(null, b.subarray(i, i + 0x8000));"
        " return JSON.stringify({w: c.width, h: c.height, data: btoa(s)}); })()"))
    return np.frombuffer(base64.b64decode(raw["data"]), np.uint8).reshape(raw["h"], raw["w"], 4)


def mem_stats(page) -> dict:
    """Rust's label-store memory: label_bytes, dirty_bytes, cap_bytes, open_stores."""
    return page.eval("window.__TAURI_INTERNALS__.invoke('editor_mem_stats', {})")

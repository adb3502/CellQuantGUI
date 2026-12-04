"""OPT-IN live smoke of the assistant in the real desktop app, through the test connection
(the `claude` CLI under the signed-in Windows user's Claude subscription).

Never part of the default suite: it is marked `slow` and `ai_live` (both deselected) and skips unless
CELLQUANT_AI_LIVE_CLI=1. It spends real subscription usage, so it is capped at MAX_TURNS chat turns.

    set CELLQUANT_AI_LIVE_CLI=1 && pytest -m "slow and ai_live" tests/desktop/test_ai_live_cli.py

It launches the debug CellQuant.exe (build: see test_desktop_smoke.py) with CELLQUANT_AI_PROVIDER=claude-cli
and every folder in a temp dir, creates the admin, opens a SYNTHETIC experiment (tiny generated images,
made-up names, in a path with a space), accepts the notice, and asks the assistant through the panel:

  a. an explanation (grounded: the real default, no invented parameter, only the formatter's elements);
  b. where a control is (a navigation card: "Take me there" opens the right screen and focuses the control);
  c. a set-up on Setup (a channel-role card with exact from -> to values; Apply changes the channel table);
  g. a settings change on Segment (a settings card; Apply changes the Flow field through the page);
  d. Stop mid-reply (the turn ends as cancelled);
  e. the usage line moves and every turn has an `ai_request` activity row with no message text;
  f. with image previews turned off by the administrator, a preview is refused as designed.

Every answer is checked for table and heading markup (the panel cannot show them).
While turns run it samples the command lines of the app's claude.exe processes: no prompt text may appear
in argv. At the end it checks the engine log and the webview console for errors and for prompt text.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("cq_smoke", HERE / "test_desktop_smoke.py")
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)

CLI = Path(os.environ.get("USERPROFILE", "")) / ".local" / "bin" / "claude.exe"
MAX_TURNS = 8
TURNS: list[str] = []  # every message sent, to bound the spend and to search logs for

pytestmark = [
    pytest.mark.slow,
    pytest.mark.ai_live,
    pytest.mark.skipif(os.environ.get("CELLQUANT_AI_LIVE_CLI") != "1",
                       reason="live: set CELLQUANT_AI_LIVE_CLI=1 (uses the Claude subscription)"),
    pytest.mark.skipif(sys.platform != "win32", reason="the desktop app is Windows-only"),
    pytest.mark.skipif(smoke.DRIVER_MISSING is not None, reason=smoke.DRIVER_MISSING or ""),
    pytest.mark.skipif(not smoke.EXE.exists(), reason=f"build the debug app first: {smoke.BUILD}"),
    pytest.mark.skipif(not CLI.exists(), reason=f"no claude CLI at {CLI}"),
]

FORMATTER_TAGS = {"DIV", "P", "UL", "OL", "LI", "CODE", "STRONG", "EM", "BR"}


def _logged_in() -> bool:
    out = subprocess.run([str(CLI), "auth", "status", "--json"], capture_output=True, text=True, timeout=60).stdout
    try:
        return bool(json.loads(out).get("loggedIn"))  # only this field is read; the e-mail is never printed
    except ValueError:
        return False


def _wait_for_no_cellquant(limit_s: float = 1200) -> None:
    """Only one CellQuant.exe may run; other agents run live tests too. Wait for the machine to be free."""
    end = time.monotonic() + limit_s
    while True:
        listing = subprocess.run(["tasklist", "/FI", "IMAGENAME eq CellQuant.exe", "/FO", "CSV", "/NH"],
                                 capture_output=True, text=True, timeout=30).stdout
        if "CellQuant.exe" not in listing:
            return
        if time.monotonic() > end:
            pytest.skip("another CellQuant.exe kept running for 20 minutes")
        time.sleep(15)


def write_synthetic_experiment(folder: Path) -> Path:
    """Two conditions, two image sets, two channels; 128x128 u16 with round 'cells'. Made-up names."""
    import tifffile

    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:128, 0:128]
    cells = np.zeros((128, 128), bool)
    for cy in range(16, 128, 32):
        for cx in range(16, 128, 32):
            cells |= (yy - cy) ** 2 + (xx - cx) ** 2 <= 100
    for cond in ("alpha", "beta"):
        (folder / cond).mkdir(parents=True)
        for s in ("s1", "s2"):
            for ch, gain in (("DAPI", 1800), ("GFP", 900)):
                img = rng.normal(200, 15, (128, 128)) + cells * gain
                tifffile.imwrite(folder / cond / f"{s}_{ch}.tif", np.clip(img, 0, 65535).astype(np.uint16))
    return folder


class ArgvWatch:
    """Samples, every 0.2 s, the command lines of the claude.exe processes below `root_proc` (the app:
    shell -> engine -> claude.exe). A system-wide WMI query took ~6 s per sample (the first live run saw
    none of the short CLI steps); walking the app's own process tree with psutil takes milliseconds."""

    def __init__(self, root_proc, name: str = "claude.exe"):
        self.root_proc = root_proc
        self.name = name.lower()
        self.lines: list[str] = []
        self.failures: list[str] = []
        self.samples = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        import psutil

        seen: set[int] = set()
        while not self._stop.is_set():
            self.samples += 1
            try:
                for child in self.root_proc.children(recursive=True):
                    if child.pid in seen:
                        continue
                    try:
                        if child.name().lower() == self.name:
                            seen.add(child.pid)
                            self.lines.append(subprocess.list2cmdline(child.cmdline()))
                    except psutil.Error:
                        continue
            except Exception as exc:  # noqa: BLE001 - recorded, so a silent watcher cannot pass
                self.failures.append(repr(exc))
            self._stop.wait(0.2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=10)


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    if not _logged_in():
        pytest.skip("claude auth status: not logged in")
    _wait_for_no_cellquant()
    root = tmp_path_factory.mktemp("cq ai live")
    os.environ["CELLQUANT_AI_PROVIDER"] = "claude-cli"
    os.environ["CELLQUANT_AI_CLAUDE_CLI"] = str(CLI)
    app = None
    try:
        app = smoke.App(root)
        page = app.page
        page.wait_for("document.querySelector('a[href=\"/experiment\"]')"
                      " || document.querySelector('h2.form-title')?.innerText.includes('Create the administrator account')",
                      "the app or its first-run setup", timeout=120)
        if not page.eval("!!document.querySelector('a[href=\"/experiment\"]')"):
            smoke._create_admin(page)
        folder = write_synthetic_experiment(root / "synthetic data" / "exp one")
        page.wait_for("!!document.querySelector('a[href=\"/experiment\"]')", "the app shell", timeout=60)
        page.eval("document.querySelector('a[href=\"/experiment\"]').click()")
        box = "input[placeholder^='Select experiment folder']"
        page.wait_for(f"document.querySelector({json.dumps(box)})", "the experiment page")
        page.fill(box, str(folder))
        page.eval(f"document.querySelector({json.dumps(box)}).dispatchEvent(new KeyboardEvent('keydown', {{key: 'Enter', bubbles: true}}))")
        page.wait_for("/Total\\s+4\\/4/.test(document.body.innerText)", "the scan of 4 image sets", timeout=120)
        _admin_settings(page, budget=5_000_000)  # a day's default allowance is too small for a whole smoke
        yield app, root
    finally:
        if app is not None:
            app.close()
        for var in ("CELLQUANT_AI_PROVIDER", "CELLQUANT_AI_CLAUDE_CLI"):
            os.environ.pop(var, None)


def _go(page, route: str) -> None:
    """Open a workspace through its tab (secondary ones may be folded into More, so fall back to a link)."""
    page.eval("(() => { let a = document.querySelector('a[href=\"/%s\"]'); if (!a) { a = document.createElement('a');"
              " a.href = '/%s'; document.body.append(a); } a.click(); })()" % (route, route))
    page.wait_for(f"location.pathname === '/{route}'", f"the {route} workspace", timeout=20)


def _admin_settings(page, budget: int | None = None, previews: bool | None = None) -> None:
    """Change the AI settings in the Admin workspace's AI assistant panel, as an administrator would."""
    _go(page, "admin")
    page.wait_for("!!document.querySelector('[data-slot=\"admin-ai\"] .ai-admin input[type=number]')", "the AI settings form")
    if budget is not None:
        page.fill(".ai-admin input[type=number]", str(budget))
    if previews is not None:
        page.eval("(() => { const b = document.querySelectorAll('.ai-admin input[type=checkbox]')[1];"
                  f" if (b.checked !== {json.dumps(previews)}) b.click(); }})()")
    page.click_text("button", "Save settings")
    page.wait_for("document.querySelector('.ai-admin').innerText.includes('Saved.')", "the settings saved")


def _open_panel(page) -> None:
    if not page.eval("!!document.querySelector('[data-testid=assistant-slot]')"):
        page.eval("window.dispatchEvent(new KeyboardEvent('keydown', {key: 'A', ctrlKey: true, shiftKey: true}))")
    page.wait_for("!!document.querySelector('[data-testid=assistant-slot]')", "the assistant drawer")
    page.wait_for("!!document.querySelector('[data-testid=assistant-slot] textarea') || [...document.querySelectorAll('[data-testid=assistant-slot] button')]"
                  ".some(b => b.innerText.trim() === 'Continue')", "the panel ready or the notice")
    if page.eval("[...document.querySelectorAll('[data-testid=assistant-slot] button')].some(b => b.innerText.trim() === 'Continue')"):
        page.click_text("[data-testid=assistant-slot] button", "Continue")
        page.wait_for("!!document.querySelector('[data-testid=assistant-slot] textarea')", "the input after accepting the notice")


def _usage(page) -> str:
    return page.eval("document.querySelector('[data-testid=assistant-slot] .usage')?.innerText || ''")


TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)
HEADING_LINE = re.compile(r"^\s*#{1,6}\s", re.MULTILINE)


def _no_table_or_heading(reply: dict) -> None:
    """The panel cannot show tables or headings; the prompt rules them out (verified live here)."""
    assert not TABLE_LINE.search(reply["text"]), reply["text"]
    assert not HEADING_LINE.search(reply["text"]), reply["text"]
    assert set(reply["tags"]) <= FORMATTER_TAGS, reply["tags"]


def _apply_last_card(page, kind_js: str) -> str:
    """Press the primary button of the newest card matching `kind_js` (a predicate on the article) and
    return its outcome line once it is no longer 'Checking'."""
    page.eval("[...document.querySelectorAll('[data-testid=assistant-slot] article.proposal')].filter(%s)"
              ".pop().querySelector('button.primary').click()" % kind_js)
    return page.wait_for("(() => { const a = [...document.querySelectorAll('[data-testid=assistant-slot] article.proposal')]"
                         ".filter(%s).pop(); const t = a.querySelector('.status').innerText.trim();"
                         " return t && !t.startsWith('Checking') ? t : ''; })()" % kind_js, "the card's outcome", timeout=30)


def _ask(page, message: str, stop_after_s: float | None = None, timeout: float = 420) -> dict:
    """Send one message; wait for the turn to end; the last assistant message and its cards."""
    assert len(TURNS) < MAX_TURNS, "turn budget for this smoke exhausted"
    TURNS.append(message)
    _open_panel(page)
    before = page.eval("document.querySelectorAll('[data-testid=assistant-slot] .msg.assistant').length")
    page.eval("(() => { const t = document.querySelector('[data-testid=assistant-slot] textarea');"
              " Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(t, %s);"
              " t.dispatchEvent(new Event('input', {bubbles: true})); })()" % json.dumps(message))
    page.click_text("[data-testid=assistant-slot] button", "Send")
    page.wait_for(f"document.querySelectorAll('[data-testid=assistant-slot] .msg.assistant').length > {before}", "the turn to start")
    if stop_after_s is not None:
        page.wait_for("[...document.querySelectorAll('[data-testid=assistant-slot] button')].some(b => b.innerText.trim() === 'Stop')",
                      "the Stop button")
        time.sleep(stop_after_s)
        page.click_text("[data-testid=assistant-slot] button", "Stop")
    page.wait_for("[...document.querySelectorAll('[data-testid=assistant-slot] button')].some(b => b.innerText.trim() === 'Send')",
                  "the turn to end", timeout=timeout)
    return page.eval("""(() => {
        const ms = document.querySelectorAll('[data-testid=assistant-slot] .msg.assistant');
        const m = ms[ms.length - 1];
        return {
            text: m.querySelector('.safe-text')?.innerText || '',
            error: m.querySelector('.error')?.innerText || '',
            tags: [...m.querySelectorAll('.safe-text *')].map(e => e.tagName),
            cards: [...m.querySelectorAll('article.proposal')].map(a => ({
                title: a.querySelector('.title')?.innerText || '',
                text: a.innerText,
                roles: !!a.querySelector('table.roles'),
                buttons: [...a.querySelectorAll('button')].map(b => b.innerText.trim())
            }))
        };
    })()""")


def _activity(root: Path) -> list[dict]:
    db = root / "data" / "cellquant.db"
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        rows = con.execute("SELECT action, resource, detail_json FROM activity_log WHERE action LIKE 'ai_%' "
                           "ORDER BY id").fetchall()
    return [{"action": a, "resource": r, "detail": json.loads(d or "{}"), "raw": d or ""} for a, r, d in rows]


REPORT: dict = {}


def test_a_explanation_is_grounded(live):
    app, root = live
    page = app.page
    page.eval("document.querySelector('a[href=\"/segmentation\"]').click()")
    page.wait_for("location.pathname === '/segmentation'", "the segmentation page")
    with ArgvWatch(app.root_proc) as watch:
        reply = _ask(page, "What does flow threshold do?")
    REPORT["a"] = reply
    REPORT["argv_a"] = {"cli_processes": len(watch.lines), "samples": watch.samples, "failures": watch.failures,
                        "argv_head": [ln[:240] for ln in watch.lines[:2]]}
    assert not reply["error"], reply["error"]
    assert "0.4" in reply["text"], reply["text"]
    from cellquant.ai.evals.graders import CaseRun, no_unknown_params

    assert no_unknown_params({"expect": {"no_unknown_params": True}}, CaseRun(answer=reply["text"])).passed
    _no_table_or_heading(reply)
    assert watch.lines, "no claude.exe of this app was seen while the turn ran"
    for line in watch.lines:
        assert "flow threshold do" not in line.lower()


def test_b_navigation_card_opens_the_screen(live):
    app, _ = live
    page = app.page
    reply = _ask(page, "Where do I set the background method?")
    REPORT["b"] = reply
    cards = [c for c in reply["cards"] if "Take me there" in c["buttons"]]
    assert cards, reply
    _no_table_or_heading(reply)
    page.eval("[...document.querySelectorAll('[data-testid=assistant-slot] article.proposal')].pop()"
              ".querySelector('button.primary').click()")
    page.wait_for("location.pathname === '/quantification'", "the quantification screen", timeout=20)
    # "Take me there" lands on the control: focused (or its anchor highlighted) on that screen.
    landed = page.wait_for("(() => { const a = document.activeElement?.closest?.('[data-cq-control]');"
                           " const h = document.querySelector('.cq-ai-highlight');"
                           " const id = a?.dataset.cqControl || h?.closest('[data-cq-control]')?.dataset.cqControl || h?.dataset?.cqControl;"
                           " return id === 'quantification.background_method' ? id : ''; })()", "the control focused", timeout=10)
    REPORT["b_landed"] = landed


def test_c_setup_card_applies_to_the_channel_table(live):
    app, _ = live
    page = app.page
    _go(page, "experiment")
    page.wait_for("!!document.querySelector('[data-cq-control=\"experiment.channel.role\"] select')", "the channel table")
    before = page.eval("[...document.querySelectorAll('[data-cq-control=\"experiment.channel.role\"] select')].map(s => s.value)")
    reply = _ask(page, "Please suggest how to set up the channels of this experiment.")
    REPORT["c"] = reply
    _no_table_or_heading(reply)
    cards = [c for c in reply["cards"] if c["roles"]]
    assert cards, reply
    assert re.search(r"(DAPI|GFP)", cards[0]["text"]) and "→" in cards[0]["text"]
    msg = _apply_last_card(page, "a => a.querySelector('table.roles')")
    REPORT["c_apply"] = msg
    assert msg.startswith("Done"), msg
    # The table now holds what the card proposed: each row's role "from → to" read off the card,
    # compared with that channel's Role select (found by its label "Role of channel <suffix>").
    check = page.eval("""(() => {
        const card = [...document.querySelectorAll('[data-testid=assistant-slot] article.proposal')]
            .filter(a => a.querySelector('table.roles')).pop();
        const ROLE = {'Nuclear': 'nuclear', 'Whole cell': 'whole_cell', 'Marker': 'marker'};
        return [...card.querySelectorAll('table.roles tbody tr')].map(tr => {
            const td = tr.querySelectorAll('td');
            const suffix = td[0].innerText.trim();
            const to = td[1].innerText.split('→')[1].trim();
            const sel = document.querySelector(`select[aria-label="Role of channel ${suffix}"]`);
            return {suffix, proposed: to === 'empty' ? null : (ROLE[to] ?? to), table: sel ? sel.value : null};
        });
    })()""")
    REPORT["c_roles"] = {"before": before, "rows": check}
    assert check and all(r["proposed"] in (None, r["table"]) for r in check), check
    assert any(r["table"] == "nuclear" for r in check), check


def test_g_settings_card_applies_on_segment(live):
    app, _ = live
    page = app.page
    _go(page, "segmentation")
    field = "document.querySelector('[data-cq-control=\"segmentation.flow_threshold\"] input')"
    page.wait_for(f"!!{field}", "the Flow field")
    before = page.eval(f"{field}.value")
    reply = _ask(page, "On the Segmentation screen, please change the flow threshold to 0.6. "
                       "Make it a suggestion I can apply.")
    REPORT["g"] = reply
    _no_table_or_heading(reply)
    cards = [c for c in reply["cards"] if "Apply" in c["buttons"] and "0.6" in c["text"]]
    assert cards, reply
    msg = _apply_last_card(page, "a => !a.querySelector('table.roles') && a.innerText.includes('0.6')")
    REPORT["g_apply"] = msg
    assert msg.startswith("Done"), msg
    after = page.eval(f"{field}.value")
    REPORT["g_flow"] = {"before": before, "after": after}
    assert float(after) == 0.6, (before, after)


def test_d_stop_mid_reply(live):
    app, root = live
    page = app.page
    with ArgvWatch(app.root_proc) as watch:
        reply = _ask(page, "Explain every quantification setting in detail, one paragraph each.", stop_after_s=6)
    REPORT["d"] = reply
    REPORT["argv_d"] = {"cli_processes": len(watch.lines), "samples": watch.samples, "failures": watch.failures}
    for line in watch.lines:
        assert "quantification setting in detail" not in line.lower()
    rows = [r for r in _activity(root) if r["action"] == "ai_request"]
    assert rows and rows[-1]["detail"]["outcome"] == "cancelled", rows[-1:]
    # Nothing of ours may still be running after Stop.
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name='claude.exe'\" | ForEach-Object { $_.CommandLine }"],
                         capture_output=True, text=True, timeout=30).stdout
    assert str(root).lower() not in out.lower()


def test_e_usage_and_activity_rows(live):
    app, root = live
    page = app.page
    _open_panel(page)
    REPORT["usage_line"] = _usage(page)
    assert re.search(r"Today: \d+k? of 5000k", REPORT["usage_line"]), REPORT["usage_line"]
    assert not REPORT["usage_line"].startswith("Today: 0 of")
    rows = [r for r in _activity(root) if r["action"] == "ai_request"]
    REPORT["activity"] = [r["detail"] for r in rows]
    assert len(rows) == len(TURNS)
    for r in rows:
        assert r["detail"]["provider"] == "claude-cli"
        for message in TURNS:
            assert message.lower()[:30] not in r["raw"].lower()
    assert sum(r["detail"]["input_tokens"] for r in rows) > 0


def test_f_previews_off_is_refused(live):
    app, root = live
    page = app.page
    _admin_settings(page, previews=False)
    reply = _ask(page, "Look at a preview of image set s1 in condition alpha (DAPI channel) and tell me whether "
                       "the cells look round.")
    REPORT["f"] = reply
    _no_table_or_heading(reply)
    rows = [r for r in _activity(root) if r["action"] == "ai_request"]
    assert "image_previews" not in rows[-1]["detail"]["data_categories"]
    assert re.search(r"preview|image", reply["text"] + reply["error"], re.IGNORECASE)


def test_z_logs_and_console_are_clean(live):
    app, root = live
    page = app.page
    errors = page.console_errors()
    logs = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in (root / "logs").rglob("*.log"))
    REPORT["console_errors"] = errors
    REPORT["log_errors"] = [ln for ln in logs.splitlines() if " ERROR " in ln or "Traceback" in ln][:40]
    REPORT["turns"] = len(TURNS)
    out = Path(os.environ.get("CELLQUANT_AI_LIVE_REPORT", root / "ai live report.json"))
    out.write_text(json.dumps(REPORT, indent=2, ensure_ascii=False), encoding="utf-8")
    for message in TURNS:
        assert message[:30] not in logs, "prompt text in the engine log"
    assert errors == [], errors
    assert REPORT["log_errors"] == [], REPORT["log_errors"]

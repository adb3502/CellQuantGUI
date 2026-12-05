r"""Editor performance against the plan's budgets, measured in the real app (Task 14).

Opt-in and slow: it writes gigabytes of synthetic projects and runs for many minutes.

    cd desktop && npm run tauri build -- --no-bundle            # the RELEASE exe, frontend embedded
    set CELLQUANT_APP_EXE=<repo>\cellquant-v3\desktop\src-tauri\target\release\CellQuant.exe
    set CELLQUANT_PERF=1
    pytest tests/desktop/test_editor_perf.py -m slow -s

Run it at the console (not over remote desktop), with the app window visible. Measurements come from the
editor's own perf marks (`window.__cqPerf`: every drawn frame, and input -> next-frame marks), driven with
real CDP input. Every test prints its rows; at the end the whole table is printed as JSON and written to
`CELLQUANT_PERF_OUT` (default: `perf-results.json` in the app's temp dir). Rows with a budget are asserted
(the table in the plan's header); the others are reported only.

The projects come from `scripts/make_perf_dataset.py` into `CELLQUANT_PERF_DATA` (default: a temp dir
whose path has a space); each module copies the ones it opens, so edits never touch the generated
originals. `CELLQUANT_PERF_EXTRA` (default "4096,8192") adds sizes for the whole-image menu operation.
"""
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import pytest

from tests.desktop.harness import (
    BUILD, DRIVER_MISSING, EXE, PROJECT, SAVE_STATE, _click_image, _client_point, _drag_image, _screen_point, _key, _press, mem_stats,
    sign_in_or_set_up,
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.perf,
    pytest.mark.skipif(os.environ.get("CELLQUANT_PERF") != "1", reason="performance run: set CELLQUANT_PERF=1"),
    pytest.mark.skipif(sys.platform != "win32", reason="the desktop app is Windows-only"),
    pytest.mark.skipif(DRIVER_MISSING is not None, reason=DRIVER_MISSING or ""),
    pytest.mark.skipif(not EXE.exists(), reason=f"build the app first: {BUILD}"),
]

CONDITION = "plate A"
ROWS: list[dict] = []


# ── numbers ───────────────────────────────────────────────────────


def _q(values: list[float], q: float) -> float:
    """Nearest-rank quantile."""
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(q * len(s) + 0.5)) - 1))]


def row(metric: str, values: list[float], size: int, budget: str = "", limit: float | None = None,
        stat: str = "p95", extra_ok: bool = True, **extra) -> dict:
    """Record one measured metric (ms). `limit` with `stat` ("p95", "p50" or "max") is the asserted budget."""
    r = {"metric": metric, "size": f"{size}x{size}", "n": len(values), "budget": budget}
    if values:
        r.update(p50=round(_q(values, 0.5), 2), p95=round(_q(values, 0.95), 2), max=round(max(values), 2))
    if limit is not None:
        r["pass"] = bool(values) and r[stat] <= limit and extra_ok
    r.update(extra)
    ROWS.append(r)
    print(json.dumps(r), flush=True)
    return r


def assert_rows(rows: list[dict]):
    failed = [r for r in rows if r.get("pass") is False]
    assert not failed, "over budget: " + "; ".join(f"{r['metric']} ({r['size']}): {r.get('p50')}/{r.get('p95')}/{r.get('max')} ms vs {r['budget']}" for r in failed)


def intervals(frames: list[float]) -> list[float]:
    return [b - a for a, b in zip(frames, frames[1:])]


# ── fixtures ──────────────────────────────────────────────────────


def _generator():
    spec = importlib.util.spec_from_file_location("make_perf_dataset", PROJECT / "scripts" / "make_perf_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _generator()


@pytest.fixture(scope="module")
def generated(tmp_path_factory) -> Path:
    """The generated projects (kept between runs when CELLQUANT_PERF_DATA names a folder)."""
    configured = os.environ.get("CELLQUANT_PERF_DATA")
    out = Path(configured) if configured else tmp_path_factory.mktemp("cq perf data")
    assert GEN.main([str(out), "--sizes", "2048,16384", "--extra", os.environ.get("CELLQUANT_PERF_EXTRA", "4096,8192")]) == 0
    return out


@pytest.fixture(scope="module")
def perf(app, generated):
    """The signed-in app, and `project(size)`: that generated project copied into the app's temp dir
    (in a path with spaces), scanned and opened; the copy is made once per module."""
    sign_in_or_set_up(app.page)
    copies: dict[int, Path] = {}
    current: list[int] = []

    def project(size: int) -> Path:
        """Scanned once while it stays the open project: a new scan is a new session, and an image of the
        old one still saving would then never be committed (the engine no longer knows its session)."""
        if size not in copies:
            dest = app.root / "perf projects"
            dest.mkdir(exist_ok=True)
            for name in (f"perf-{size}", f"perf-{size}_output"):
                shutil.copytree(generated / name, dest / name)
            copies[size] = dest / f"perf-{size}"
        if current != [size]:
            if app.page.eval("!!window.__cqEditor"):
                saved(app.page, 900)
                leave_editor(app.page)
            app.page.open_project(copies[size], timeout=300)
            current[:] = [size]
        return copies[size]

    yield app, project
    out = Path(os.environ.get("CELLQUANT_PERF_OUT") or app.root / "perf-results.json")
    out.write_text(json.dumps(ROWS, indent=1), encoding="utf-8")
    print(f"\nperf table ({out}):\n" + json.dumps(ROWS, indent=1), flush=True)


# ── page helpers ──────────────────────────────────────────────────


def now(page) -> float:
    return page.eval("performance.now()")


def frames_in(page, t0: float, t1: float) -> list[float]:
    return page.eval(f"window.__cqPerf.frames.filter(f => f >= {t0} && f <= {t1})")


def marks(page, name: str) -> list[float]:
    return page.eval(f"window.__cqPerf.marks.filter(m => m.name === {json.dumps(name)}).map(m => m.ms)")


def start_ticks(page):
    """Record every requestAnimationFrame tick (the display's vsyncs) from now on, for {@link frames_late}."""
    page.eval("window.__cqTicks = []; window.__cqTicking = true;"
              " (function f() { if (!window.__cqTicking) return; window.__cqTicks.push(performance.now()); requestAnimationFrame(f); })()")


def frames_late(page, name: str) -> list[int]:
    """For each `name` mark: how many display frames went by between the input and the frame that showed it
    (0 = shown in the first frame after the input). A tick within 1 ms of the shown frame is that frame."""
    return page.eval(f"(() => {{ const T = window.__cqTicks || []; return window.__cqPerf.marks"
                     f".filter(m => m.name === {json.dumps(name)} && m.t !== undefined)"
                     f".map(m => T.filter(x => x > m.t && x < m.t + m.ms - 1).length); }})()")


def stop_ticks(page):
    page.eval("window.__cqTicking = false")


def clear_marks(page):
    page.eval("window.__cqPerf.marks.length = 0; window.__cqPerf.phases = []")


def phase_rows(page, names: list[str], size: int, label: str) -> list[dict]:
    """Where each edit's time went (perf mode's `__cqPerf.phases`), one reported row per step: waiting behind
    the edit before it (sent - input), the IPC call with Rust's op (answered - sent), patching tiles and
    stores in JS (applied - answered), waiting for the next frame (frame - applied), the frame's draw calls
    (drawn - frame), and the whole (frame - input)."""
    phases = page.eval("(window.__cqPerf.phases || []).splice(0)")
    out = []
    for name in names:
        ps = [p for p in phases if p["name"] == name]
        if not ps:
            continue
        for step, (a, b) in {"queue": ("input", "sent"), "ipc+rust": ("sent", "answered"), "apply (JS)": ("answered", "applied"),
                             "wait for frame": ("applied", "frame"), "draw calls": ("frame", "drawn"),
                             "total input->frame": ("input", "frame")}.items():
            each = {"each_ms": [round(p[b] - p[a], 1) for p in ps], "tile_batches_in_flight_at_send": [p.get("tiles", -1) for p in ps]}                 if step == "ipc+rust" else {}
            out.append(row(f"{label}: {name} {step}", [p[b] - p[a] for p in ps], size, **each))
    return out


def idle_raf(page) -> float:
    """The median requestAnimationFrame interval over 1 s with nothing happening: the display's frame time."""
    return page.eval("(async () => { const t = []; const end = performance.now() + 1000;"
                     " await new Promise(r => { const f = (ts) => { t.push(ts); if (ts < end) requestAnimationFrame(f); else r(); };"
                     " requestAnimationFrame(f); });"
                     " const d = t.slice(1).map((v, i) => v - t[i]).sort((a, b) => a - b); return d[Math.floor(d.length / 2)]; })()")


def wait_drawn(page, timeout: float = 120):
    page.wait_for("window.__cqPerf.marks.some(m => m.name === 'tiles-complete')", "every visible tile drawn", timeout=timeout)


def wait_cells(page, timeout: float = 300):
    page.wait_for("/\\d+ cells/.test(document.querySelector('.editor-toolbar').innerText)", "the cell index", timeout=timeout)


def open_image(page, base: str = "field1", timeout: float = 300) -> dict:
    """The editor on `base` of the open project, every visible tile drawn and its cells indexed (opened
    afresh: an open editor saves and closes first)."""
    if page.eval("!!window.__cqEditor"):
        saved(page, 900)
        leave_editor(page)
    info = page.open_editor(CONDITION, base, timeout=timeout)
    wait_drawn(page, timeout)
    wait_cells(page, timeout)
    return info


def leave_editor(page):
    page.goto("/experiment")
    page.wait_for("!window.__cqEditor", "the editor to close", timeout=60)


def settle_stores(page, timeout: float = 60):
    """Until the number of open label stores (the image and its preloaded neighbours) stays put for 1 s."""
    end = time.monotonic() + timeout
    last, since = None, time.monotonic()
    while time.monotonic() < end:
        n = mem_stats(page)["open_stores"]
        if n != last:
            last, since = n, time.monotonic()
        elif time.monotonic() - since > 1.0:
            return n
        time.sleep(0.1)
    return last


def saved(page, timeout: float = 600):
    try:
        page.wait_for(f"['saved', 'clean', undefined].includes({SAVE_STATE})", "nothing left to save", timeout=timeout)
    except AssertionError as e:
        state = page.eval(f"[{SAVE_STATE}, document.querySelector('.save-indicator')?.innerText,"
                          " document.querySelector('[data-testid=\"nav-notice\"]')?.innerText,"
                          " [...document.querySelectorAll('[role=dialog], .toast')].map(d => d.innerText).join(' | ')]")
        raise AssertionError(f"{e}; save state, indicator, notice, dialogs: {state}") from None


def memory(app) -> dict:
    m = mem_stats(app.page)
    r = app.rss()
    return {"shell_rss_mb": round(r["shell"] / 2**20), "engine_rss_mb": round(r["engine"] / 2**20),
            "label_mb": round(m["label_bytes"] / 2**20), "dirty_mb": round(m["dirty_bytes"] / 2**20),
            "cap_mb": round(m["cap_bytes"] / 2**20), "stores": m["open_stores"]}


def canvas_centre(page) -> tuple[float, float]:
    return tuple(page.eval("(() => { const r = document.querySelector('.editor-canvas canvas').getBoundingClientRect();"
                           " return [r.left + r.width / 2, r.top + r.height / 2]; })()"))


def labels_of(project: Path, base: str = "field1"):
    """The saved mask, read into memory (1 GB at 16k). Never a memory map: on Windows a live map of the
    mask blocks the engine's replace, so every save of that image would fail (503) while the test holds it."""
    import numpy as np

    return np.load(project.parent / f"{project.name}_output" / "masks" / CONDITION / f"{base}_masks.npy")


def cell_centres(labels, ids) -> dict[int, tuple[int, int]]:
    """(x, y) of each cell's bbox centre (the generated cells are convex ellipses: the centre is inside)."""
    import numpy as np
    from scipy import ndimage as ndi

    out = {}
    for cell in ids:
        # Each generated cell lies in its own grid slot: look in a window around a guess first.
        sl = ndi.find_objects((np.asarray(labels) == cell).astype(np.int32))[0]
        out[int(cell)] = ((sl[1].start + sl[1].stop) // 2, (sl[0].start + sl[0].stop) // 2)
    return out


# ── frame-time drives (row 1 of the budget table) ─────────────────


def drive_zoom(page, seconds: float = 2.0) -> tuple[list[float], list[float], float]:
    """Zooming in and out continuously at the canvas centre. Returns the frame intervals while driving, the
    zoom input->frame marks of real CDP wheel events, and the CDP wheel rate (events/s).

    CDP delivers mouseWheel events at only ~28/s on this machine (each waits for the compositor), which
    would measure the driver, not the editor. So the frame intervals come from a wheel event dispatched on
    the canvas on every animation frame (the editor's own wheel handler; the same path); the CDP wheel
    events give the input->frame latency."""
    x, y = canvas_centre(page)
    clear_marks(page)
    n, end = 0, time.monotonic() + 1.0
    while time.monotonic() < end:
        page.call("Input.dispatchMouseEvent", type="mouseWheel", x=x, y=y, deltaX=0, deltaY=25 if (n // 10) % 2 else -25)
        n += 1
    latency = marks(page, "zoom")
    page.eval("window.__cqZoomLong = []; window.__cqZoomObs?.disconnect(); window.__cqZoomObs = new PerformanceObserver(l => {"
              " for (const e of l.getEntries()) window.__cqZoomLong.push(Math.round(e.duration)); });"
              " window.__cqZoomObs.observe({entryTypes: ['longtask']})")
    gaps = page.eval(
        "(async () => { const c = document.querySelector('.editor-canvas canvas'); const r = c.getBoundingClientRect();"
        " const [x, y] = [r.left + r.width / 2, r.top + r.height / 2]; const t0 = performance.now(); let k = 0;"
        f" await new Promise(res => {{ const f = () => {{ if (performance.now() - t0 > {seconds * 1000}) return res();"
        "  c.dispatchEvent(new WheelEvent('wheel', {deltaY: (Math.floor(k++ / 20) % 2) ? 25 : -25, clientX: x, clientY: y,"
        "   bubbles: true, cancelable: true})); requestAnimationFrame(f); }; requestAnimationFrame(f); });"
        " const P = window.__cqPerf; const idx = P.frames.map((t, i) => i).filter(i => P.frames[i] >= t0 + 50);"
        " const fr = idx.map(i => P.frames[i]); window.__cqZoomDraw = idx.map(i => (P.drawMs || [])[i] ?? 0);"
        " window.__cqZoomUp = idx.map(i => ((P.uploadBytes || [])[i] ?? 0) / 1048576);"
        " return (window.__cqZoomGaps = fr.slice(1).map((v, i) => v - fr[i])); })()")
    return gaps, latency, n / 1.0


def drive_pan(page, seconds: float = 2.0) -> tuple[list[float], list[float], float]:
    """A middle-button drag in circles, as fast as CDP delivers the moves."""
    import math

    x, y = canvas_centre(page)
    clear_marks(page)
    page.call("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="middle", buttons=4, clickCount=1)
    t0, n, end = now(page), 0, time.monotonic() + seconds
    while time.monotonic() < end:
        a = n * 0.15
        page.call("Input.dispatchMouseEvent", type="mouseMoved", x=x + 120 * math.cos(a), y=y + 120 * math.sin(a),
                  button="middle", buttons=4)
        n += 1
    t1 = now(page)
    page.call("Input.dispatchMouseEvent", type="mouseReleased", x=x, y=y, button="middle", buttons=0, clickCount=1)
    return intervals(frames_in(page, t0, t1)), marks(page, "pan"), n / seconds


def drive_contrast(page, seconds: float = 2.0) -> list[float]:
    """The first channel's maximum changed on every animation frame (its number input), as fast as the
    display goes; the frame intervals while it changes."""
    return page.eval(
        "(async () => { const input = document.querySelectorAll('.channel-panel .limits input')[1];"
        " const base = Number(input.value) || 4000; const t0 = performance.now(); let k = 0;"
        f" await new Promise(r => {{ const f = () => {{ if (performance.now() - t0 > {seconds * 1000}) return r();"
        "  input.value = String(Math.round(base * (0.6 + 0.4 * ((k++ % 30) / 30)))); input.dispatchEvent(new Event('change', {bubbles: true}));"
        "  requestAnimationFrame(f); }; requestAnimationFrame(f); });"
        " input.value = String(base); input.dispatchEvent(new Event('change', {bubbles: true}));"
        " const fr = window.__cqPerf.frames.filter(t => t >= t0 + 50 && t <= performance.now());"
        " return fr.slice(1).map((v, i) => v - fr[i]); })()")


def frame_rows(page, size: int, idle: float, what: str) -> list[dict]:
    """Row 1 of the budget table for zoom, pan and contrast on the open image."""
    limit = 1.25 * idle
    budget = f"p95 interval <= 1.25 x idle rAF ({limit:.1f} ms), max <= 50 ms"
    rows = []
    gaps, zoom_ms, rate = drive_zoom(page)
    rows.append(row(f"{what}: zoom frame interval", gaps, size, budget, limit, extra_ok=bool(gaps) and max(gaps) <= 50,
                    input_rate_hz=round(rate), idle_raf_ms=round(idle, 2),
                    renderer=page.eval("window.__cqEditor.rendererName()")))
    row(f"{what}: zoom wheel -> frame", zoom_ms, size)
    # Where a slow zoom frame goes: the frame's own work (draw calls, tile uploads) vs the rest of the interval.
    row(f"{what}: zoom frame draw+upload time", page.eval("window.__cqZoomDraw || []"), size,
        upload_mb_per_frame_max=round(max(page.eval("window.__cqZoomUp || [0]")), 1),
        frames_with_uploads=sum(1 for b in page.eval("window.__cqZoomUp || []") if b > 0),
        # A frame interval longer than 1.5 x idle, and whether the frame that opened it uploaded tiles.
        slow_gaps_after_upload=page.eval("(() => { const u = window.__cqZoomUp || [], d = window.__cqZoomGaps || [];"
                                         f" return d.map((g, i) => [Math.round(g), u[i] > 0]).filter(([g]) => g > {1.5 * idle}); }})()"),
        long_tasks_ms=page.eval("window.__cqZoomLong || []")[:20])
    page.eval("window.__cqPerf.tileBatches = []")
    t_pan = now(page)
    gaps, pan_ms, rate = drive_pan(page)
    # Where a slow pan frame goes: the tile batches that landed meanwhile (IPC ms, JS ms, MB) and the slow gaps.
    batches = page.eval(f"(window.__cqPerf.tileBatches || []).filter(b => b.t >= {t_pan})")
    pan_frames = page.eval(f"(() => {{ const P = window.__cqPerf; const out = []; for (let i = 0; i < P.frames.length; i++)"
                           f" if (P.frames[i] >= {t_pan}) out.push([P.frames[i], (P.drawMs || [])[i] ?? 0, ((P.uploadBytes || [])[i] ?? 0) / 1048576]);"
                           " return out; })()")
    slow = [[round(b[0] - a[0]), round(a[1], 1), round(a[2], 1)] for a, b in zip(pan_frames, pan_frames[1:]) if b[0] - a[0] > 1.5 * idle]
    rows.append(row(f"{what}: pan frame interval", gaps, size, budget, limit, extra_ok=bool(gaps) and max(gaps) <= 50,
                    input_rate_hz=round(rate), tile_batches=len(batches),
                    batch_ipc_ms=[round(b["ms"]) for b in batches][:12], batch_js_ms=[round(b["handle"], 1) for b in batches][:12],
                    batch_mb=round(sum(b["mb"] for b in batches), 1),
                    slow_gaps_draw_upload=slow[:12]))
    row(f"{what}: pan move -> frame", pan_ms, size)
    gaps = drive_contrast(page)
    rows.append(row(f"{what}: contrast frame interval", gaps, size, budget, limit, extra_ok=bool(gaps) and max(gaps) <= 50))
    return rows


# ── the tests ─────────────────────────────────────────────────────


def test_pan_zoom_contrast_frame_times(perf):
    app, project = perf
    page = app.page
    project(2048)
    open_image(page)
    settle_stores(page)
    idle = idle_raf(page)
    rows = frame_rows(page, 2048, idle, "2048 4ch")
    # Alt+1: a channel toggle, input -> next frame (discrete: waits for the next display frame).
    clear_marks(page)
    for _ in range(20):
        _press(page, "1", "Digit1", alt=True)
        time.sleep(0.08)
    row("2048 4ch: channel toggle (Alt+1) -> frame", marks(page, "toggle-channel-1"), 2048, **memory(app))
    assert_rows(rows)


def test_hover_and_select_latency(perf):
    """At 1:1 over the middle of the image (its level-0 label tiles cached, as when a person looks at
    cells): hover highlight and click select, input -> the frame that shows it."""
    import numpy as np

    app, project = perf
    page = app.page
    folder = project(2048)
    open_image(page)
    labels = labels_of(folder)
    _key(page, "1", "Digit1")  # 1:1 at the centre
    page.wait_for("window.__cqPerf.marks.some(m => m.name === 'one-to-one')", "1:1")
    time.sleep(1.0)  # its tiles fetched
    view = page.eval("window.__cqEditor.viewport()")
    half_w, half_h = view["width"] / view["zoom"] / 2 - 20, view["height"] / view["zoom"] / 2 - 20
    ids = np.unique(labels[int(view["cy"] - half_h):int(view["cy"] + half_h), int(view["cx"] - half_w):int(view["cx"] + half_w)])
    ids = [i for i in ids if i][:30]
    centres = cell_centres(labels, ids)
    clear_marks(page)
    for cell in ids:  # hover: cell, background, next cell...
        x, y = centres[cell]
        for px, py in ((x, y), (x + 30, y + 30)):
            cx, cy = _client_point(page, px, py)
            page.call("Input.dispatchMouseEvent", type="mouseMoved", x=cx, y=cy)
            time.sleep(0.05)
    page.call("Input.dispatchMouseEvent", type="mouseMoved", x=2, y=2)
    hover = marks(page, "hover")
    clear_marks(page)
    start_ticks(page)
    for cell in ids:
        _click_image(page, *centres[cell])
        time.sleep(0.08)
    select = marks(page, "select")
    select_late = frames_late(page, "select")
    stop_ticks(page)
    _key(page, "Escape", "Escape")
    pick = page.eval("(async () => { const v = window.__cqEditor.viewport(); const out = [];"
                     " for (let i = 0; i < 30; i++) { const t = performance.now();"
                     "  await window.__TAURI_INTERNALS__.invoke('editor_pick', {handle: window.__cqEditor.info().handle,"
                     "  x: Math.floor(v.cx) + i * 7, y: Math.floor(v.cy) }); out.push(performance.now() - t); } return out; })()")
    rows = [row("2048: hover -> frame", hover, 2048, "p95 < 16 ms", 16),
            # Ruling (as for delete): a click is not aligned to frames, so "< 16 ms" at an 18 ms display
            # interval includes up to a whole frame of waiting; the budget held is "shown in the next frame".
            row("2048: click select -> frame", select, 2048, "p95 < 16 ms (spec)", spec_met=bool(select) and _q(select, 0.95) < 16),
            row("2048: click select -> frames late", select_late, 2048, "p95 0 frames late", 0)]
    row("2048: exact pick round trip (Rust, IPC)", pick, 2048, **memory(app))
    assert_rows(rows)


def _undo_all(page, n: int):
    """Ctrl+Z `n` times (the edits run in turn; extra presses with nothing left to undo do nothing)."""
    for _ in range(n):
        _key(page, "z", "KeyZ", ctrl=True)


def test_edit_latency_fast_ops(perf):
    """Delete, merge, undo and one long brush stroke: key or pointer -> the frame that shows the result."""
    import numpy as np

    app, project = perf
    page = app.page
    folder = project(2048)
    open_image(page)
    labels = labels_of(folder)
    ids = [int(i) for i in np.unique(labels) if i][:60]
    centres = cell_centres(labels, ids)
    clear_marks(page)
    start_ticks(page)
    edits = 0
    for cell in ids[:20]:
        _click_image(page, *centres[cell])
        page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "selected", timeout=10)
        _key(page, "Delete", "Delete")
        page.wait_for(f"{len(marks(page, 'delete'))} < window.__cqPerf.marks.filter(m => m.name === 'delete').length", "deleted", timeout=10)
        edits += 1
    canvas_top = "document.querySelector('.editor-canvas canvas').getBoundingClientRect().top"
    top = page.eval(canvas_top)
    for k in range(0, 20, 2):
        a, b = ids[20 + k], ids[21 + k]
        # The image never moves under the pointer when the selection or the save state changes
        # (the toolbar status once wrapped the toolbar: a click landed 20 px off its cell).
        assert page.eval(canvas_top) == top, "the image moved when the toolbar status changed"
        _click_image(page, *centres[a])
        _click_image(page, *centres[b], shift=True)
        try:
            page.wait_for("/2 selected/.test(document.querySelector('.editor-toolbar').innerText)", "two selected", timeout=10)
        except AssertionError:
            got = page.eval("document.querySelector('.editor-toolbar').innerText")
            toasts = page.eval("[...document.querySelectorAll('.toast-message')].map(e => e.textContent)")
            sel = page.eval("window.__cqEditor.selection()")
            picks = [page.eval("window.__cqEditor.pick(%f, %f)" % _screen_point(page, *centres[c]))
                     for c in (a, b)]
            selects = page.eval("(window.__cqPerf.presses || []).slice(-14).map(p => JSON.stringify(p))")
            raise AssertionError(f"merge pair {a}, {b}: selection {sel}, picks now {picks}, presses {selects}; "
                                 f"at {centres[a]}, {centres[b]}: toolbar says {got!r}; "
                                 f"labels there: {int(labels[centres[a][1], centres[a][0]])}, {int(labels[centres[b][1], centres[b][0]])}; "
                                 f"viewport {page.eval('window.__cqEditor.viewport()')}; toasts {toasts}") from None
        before = len(marks(page, "merge"))
        _key(page, "m", "KeyM")
        page.wait_for(f"window.__cqPerf.marks.filter(m => m.name === 'merge').length > {before}", "merged", timeout=10)
        _key(page, "Escape", "Escape")
        edits += 1
    for _ in range(10):
        before = len(marks(page, "undo"))
        _key(page, "z", "KeyZ", ctrl=True)
        page.wait_for(f"window.__cqPerf.marks.filter(m => m.name === 'undo').length > {before}", "undone", timeout=10)
        edits -= 1
    delete, merge, undo = marks(page, "delete"), marks(page, "merge"), marks(page, "undo")
    shown = marks(page, "delete-shown")
    late = {name: frames_late(page, name) for name in ("delete-shown", "delete", "merge", "undo")}
    phase_rows(page, ["delete", "merge", "undo"], 2048, "2048")

    # One long brush stroke over the background between cells: 300 moves.
    _key(page, "1", "Digit1")
    time.sleep(1.0)
    view = page.eval("window.__cqEditor.viewport()")
    pitch = 2048 / 23
    y = int((int(view["cy"] / pitch) + 1) * pitch) - 1  # a grid line: background only
    x0 = int(view["cx"] - view["width"] / view["zoom"] / 2 + 40)
    _key(page, "b", "KeyB")
    page.wait_for("document.querySelector('[data-tool=\"brush\"]')?.classList.contains('active')", "the brush")
    clear_marks(page)
    start_ticks(page)
    t0 = now(page)
    _drag_image(page, [(x0 + 2 * i, y + (i % 7) - 3) for i in range(300)])
    page.eval("new Promise(r => setTimeout(r, 500))")
    t1 = now(page)
    brush = marks(page, "brush")
    preview = marks(page, "brush-preview")
    late["brush-preview"] = frames_late(page, "brush-preview")
    late["brush"] = frames_late(page, "brush")
    stop_ticks(page)
    phase_rows(page, ["brush"], 2048, "2048")
    stroke_gaps = intervals(frames_in(page, t0, t1))
    _key(page, "b", "KeyB")
    idle = idle_raf(page)
    # The floor under every edit that waits for Rust: one IPC round trip of a command that does nothing.
    ipc = page.eval("(async () => { const out = []; for (let i = 0; i < 60; i++) { const t = performance.now();"
                    " await window.__TAURI_INTERNALS__.invoke('editor_mem_stats', {}); out.push(performance.now() - t); }"
                    " return out.slice(10); })()")
    row("2048: IPC round trip of a no-op command (editor_mem_stats)", ipc, 2048)
    # Ruling (round 2): a key or pointer event lands anywhere in a display frame, so input -> next frame is
    # spread over 0..1 frame (18 ms here): p95 < 16 ms cannot be met at 55 Hz by any code. The asserted
    # budget is "shown in the first frame after the input" (p95 0 frames late); the ms against 16 is reported.
    # An edit whose result only Rust knows (merge, undo) also waits one IPC round trip, whose tail on this
    # machine passes a frame now and then: asserted at most one frame late.
    spec = lambda v: bool(v) and _q(v, 0.95) < 16
    rows = [row("2048: delete key -> frame showing the cell gone", shown, 2048, "p95 < 16 ms (spec)",
                spec_met=spec(shown), idle_frame_ms=round(idle, 1)),
            row("2048: delete -> frames late (shown)", late["delete-shown"], 2048, "p95 0 frames late", 0),
            row("2048: delete key -> committed pixels (frame)", delete, 2048, "reported", spec_met=spec(delete)),
            row("2048: delete -> frames late (committed)", late["delete"], 2048, "reported"),
            row("2048: merge key -> frame", merge, 2048, "p95 < 16 ms (spec)", spec_met=spec(merge)),
            row("2048: merge -> frames late", late["merge"], 2048, "p95 <= 1 frame late (needs Rust's answer)", 1),
            row("2048: undo key -> frame", undo, 2048, "p95 < 16 ms (spec)", spec_met=spec(undo)),
            row("2048: undo -> frames late", late["undo"], 2048, "p95 <= 1 frame late (needs Rust's answer)", 1),
            row("2048: brush pointer -> frame showing the stroke (overlay)", preview, 2048, "p95 < 16 ms (spec)",
                spec_met=spec(preview)),
            row("2048: brush -> frames late (overlay)", late["brush-preview"], 2048, "p95 0 frames late", 0),
            row("2048: brush pointer -> committed pixels (frame)", brush, 2048, "reported", spec_met=spec(brush)),
            row("2048: brush -> frames late (committed)", late["brush"], 2048, "reported")]
    row("2048: frame interval during a 300-move brush stroke", stroke_gaps, 2048,
        f"(row 1) p95 <= {1.25 * idle:.1f} ms", 1.25 * idle, extra_ok=bool(stroke_gaps) and max(stroke_gaps) <= 50)
    _undo_all(page, edits + 1)
    saved(page)
    row("2048: memory after the fast edits", [], 2048, **memory(app))
    assert_rows(rows)


def test_edit_latency_slow_ops(perf):
    """Split, draw a new cell, grow / shrink and the wand: input -> the frame that shows the result."""
    import numpy as np

    app, project = perf
    page = app.page
    folder = project(2048)
    open_image(page)
    labels = labels_of(folder)
    _key(page, "1", "Digit1")
    time.sleep(1.0)
    view = page.eval("window.__cqEditor.viewport()")
    half_w, half_h = view["width"] / view["zoom"] / 2 - 60, view["height"] / view["zoom"] / 2 - 60
    window = labels[int(view["cy"] - half_h):int(view["cy"] + half_h), int(view["cx"] - half_w):int(view["cx"] + half_w)]
    ids = [int(i) for i in np.unique(window) if i][:12]
    centres = cell_centres(labels, ids)
    pitch = 2048 / 23
    n_edits = 0

    def wait_mark(name, before):
        page.wait_for(f"window.__cqPerf.marks.filter(m => m.name === {json.dumps(name)}).length > {before}", name, timeout=20)

    clear_marks(page)
    for cell in ids[:8]:  # grow then shrink
        _click_image(page, *centres[cell])
        for key, code, name in (("+", "Equal", "grow"), ("-", "Minus", "shrink")):
            before = len(marks(page, name))
            _key(page, key, code)
            wait_mark(name, before)
            n_edits += 1
        _key(page, "Escape", "Escape")
    _key(page, "s", "KeyS")  # split along a line through each cell
    for cell in ids[:8]:
        x, y = centres[cell]
        before = len(marks(page, "split"))
        _drag_image(page, [(x - 40 + 4 * i, y) for i in range(21)])
        wait_mark("split", before)
        n_edits += 1
    _key(page, "s", "KeyS")
    _key(page, "d", "KeyD")  # draw new cells in the background corners of grid slots
    for k in range(8):
        gx, gy = int(view["cx"] / pitch) - 2 + k % 4, int(view["cy"] / pitch) - 1 + k // 4
        cx, cy = gx * pitch + 2, gy * pitch + 2
        pts = [(cx + 6 * np.cos(a), cy + 6 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
        before = len(marks(page, "add_polygon"))
        for px, py in pts:
            ccx, ccy = _client_point(page, px + 8, py + 8)
            for kind in ("mousePressed", "mouseReleased"):
                page.call("Input.dispatchMouseEvent", type=kind, x=ccx, y=ccy, button="left", clickCount=1)
            time.sleep(0.55)  # not a double click
        _key(page, "Enter", "Enter")
        wait_mark("add_polygon", before)
        n_edits += 1
    _key(page, "d", "KeyD")
    # The wand on cells the mask misses (the generator leaves every ninth slot out of the mask).
    spec = GEN.layout(2048)
    _, cy, cx, *_ = GEN._cells(spec, 1)
    g = spec["grid"]
    missed = [(int(cx.flat[i - 1]), int(cy.flat[i - 1])) for i in range(1, g * g + 1)
              if i % spec["missed_every"] == 4 and abs(cx.flat[i - 1] - view["cx"]) < half_w and abs(cy.flat[i - 1] - view["cy"]) < half_h]
    assert missed, "no missed cell in view for the wand"
    _key(page, "w", "KeyW")
    for x, y in missed[:6]:
        assert labels[y, x] == 0
        before = len(marks(page, "flood_add"))
        _click_image(page, x, y)
        wait_mark("flood_add", before)
        n_edits += 1
    _key(page, "w", "KeyW")
    phase_rows(page, ["grow", "shrink", "split", "add_polygon", "flood_add"], 2048, "2048")
    rows = [row("2048: grow key -> frame", marks(page, "grow"), 2048, "p95 < 50 ms", 50),
            row("2048: shrink key -> frame", marks(page, "shrink"), 2048, "p95 < 50 ms", 50),
            row("2048: split pointer-up -> frame", marks(page, "split"), 2048, "p95 < 50 ms", 50),
            row("2048: draw cell (Enter) -> frame", marks(page, "add_polygon"), 2048, "p95 < 50 ms", 50),
            row("2048: wand click -> frame", marks(page, "flood_add"), 2048, "p95 < 50 ms", 50)]
    _undo_all(page, n_edits + 2)
    saved(page)
    row("2048: memory after the slow edits", [], 2048, **memory(app))
    assert_rows(rows)


def test_next_image_latency(perf):
    """`]` / `[` between images whose neighbours are preloaded: key -> every visible tile drawn."""
    app, project = perf
    page = app.page
    project(2048)
    open_image(page)
    lat = []
    for step, (key, code, want) in enumerate([("]", "BracketRight", "field2"), ("]", "BracketRight", "field3"),
                                               ("[", "BracketLeft", "field2"), ("[", "BracketLeft", "field1")] * 2):
        settle_stores(page)
        time.sleep(0.5)
        page.eval("window.__cqPerf.marks.length = 0; document.querySelector('.editor-canvas canvas').focus()")
        t0 = now(page)
        _key(page, key, code)
        page.wait_for(f"window.__cqPerf.marks.some(m => m.name === 'tiles-complete')"
                      f" && document.querySelector('button.thumb-card.selected .thumb-label')?.innerText.trim() === {json.dumps(want)}",
                      f"step {step} to {want}", timeout=60)
        lat.append(page.eval("window.__cqPerf.marks.find(m => m.name === 'tiles-complete').ms") - t0)
    rows = [row("2048 3 images: next/prev image (preloaded) key -> tiles-complete", lat, 2048, "p95 < 150 ms", 150,
                **memory(app))]
    assert_rows(rows)


def test_large_image_open_and_memory(perf):
    """16384² x 2 channels, 100 489 cells: first open (pyramid built), then open again from the cache."""
    app, project = perf
    page = app.page
    project(16384)
    if page.eval("!!window.__cqEditor"):
        saved(page, 900)
        leave_editor(page)
    # First open of a never-seen image: the editor opens on the pyramid's coarse levels while the
    # fine ones are built in the background (perf marks, page clock).
    page.eval("window.__cqPerf && (window.__cqPerf.marks.length = 0)")
    t0 = now(page)
    page.open_editor(CONDITION, "field1", timeout=900)
    page.wait_for("window.__cqPerf.marks.some(m => m.name === 'first-pixels')", "the first pixels", timeout=900)
    page.wait_for("window.__cqPerf.marks.some(m => m.name === 'full-quality')", "the whole pyramid", timeout=900)
    wait_drawn(page, 900)
    marks = dict(page.eval("window.__cqPerf.marks.filter(m => ['open-answered', 'first-pixels', 'tiles-complete', "
                           "'full-quality'].includes(m.name)).map(m => [m.name, m.ms])"))
    since = {k: v - t0 for k, v in marks.items()}
    t_cells = time.monotonic()
    wait_cells(page, 900)
    index_s = time.monotonic() - t_cells
    rows = [
        row("16k: first open (never seen) -> first pixels", [since["first-pixels"]], 16384, "<= 2000 ms", 2000, stat="max"),
        row("16k: first open (never seen) -> interactive (pan/zoom/select)", [since["open-answered"]], 16384, "<= 2000 ms",
            2000, stat="max"),
        row("16k: first open (never seen) -> full quality (whole pyramid)", [since["full-quality"]], 16384,
            view_sharp_ms=round(since["tiles-complete"]), cells_indexed_after_s=round(index_s, 1)),
    ]
    leave_editor(page)
    # The other images' pyramids are built in the background after the first open.
    t = time.monotonic()
    page.open_editor(CONDITION, "field1", timeout=900)
    wait_drawn(page, 900)
    row("16k: reopen while other images warm -> tiles-complete", [(time.monotonic() - t) * 1000], 16384)
    leave_editor(page)
    opens, mems = [], []
    for _ in range(3):
        page.eval("localStorage.setItem('cq.perf', '1')")
        page.eval("window.__cqPerf && (window.__cqPerf.marks.length = 0)")
        t0 = now(page)
        page.open_editor(CONDITION, "field1", timeout=300)
        wait_drawn(page, 300)
        opens.append(page.eval("window.__cqPerf.marks.find(m => m.name === 'tiles-complete').ms") - t0)
        wait_cells(page)
        mems.append(mem_stats(page))
        leave_editor(page)
    label_ok = all(m["label_bytes"] <= m["cap_bytes"] for m in mems)
    page.open_editor(CONDITION, "field1", timeout=300)
    wait_drawn(page, 300)
    rows.append(row("16k: open (pyramid cached) -> tiles-complete", opens, 16384, "p95 < 1000 ms; label bytes <= cap", 1000,
                    extra_ok=label_ok, **memory(app)))
    assert_rows(rows)


def test_large_image_frame_times(perf):
    app, project = perf
    page = app.page
    project(16384)
    open_image(page, timeout=900)
    idle = idle_raf(page)
    rows = frame_rows(page, 16384, idle, "16k 2ch at fit")
    _key(page, "1", "Digit1")
    time.sleep(2.0)
    rows += frame_rows(page, 16384, idle, "16k 2ch at 1:1")
    row("16k: memory after pan/zoom", [], 16384, **memory(app))
    assert_rows(rows)


def test_large_image_cell_list_and_edits(perf):
    """100 489 cells: the list's first render, scrolling it, an edit (the list re-sorts), Tab stepping,
    a delete at 16k, and the exact pick at fit (Rust)."""
    app, project = perf
    page = app.page
    folder = project(16384)
    if page.eval("!!window.__cqEditor"):
        saved(page, 900)
        leave_editor(page)
    page.eval("localStorage.setItem('cq.perf', '1')")
    t0 = time.monotonic()
    page.open_editor(CONDITION, "field1", timeout=900)
    page.wait_for("/^100489 cells/.test(document.querySelector('[data-testid=\"cell-list-count\"]')?.innerText.trim() ?? '')",
                  "the 100 489-cell list", timeout=900)
    first_list = (time.monotonic() - t0) * 1000
    row("16k: open -> cell list shows 100 489 cells", [first_list], 16384)
    wait_drawn(page, 300)
    # Long tasks (main-thread stalls) from here on.
    page.eval("window.__cqLong = []; new PerformanceObserver(l => { for (const e of l.getEntries()) window.__cqLong.push(e.duration); })"
              ".observe({entryTypes: ['longtask']})")
    scroll = page.eval(
        "(async () => { const s = document.querySelector('.cell-list .scroller'); const t = []; const end = performance.now() + 2000;"
        " await new Promise(r => { const f = (ts) => { t.push(ts); s.scrollTop += 400; if (ts < end) requestAnimationFrame(f); else r(); };"
        " requestAnimationFrame(f); }); return t.slice(1).map((v, i) => v - t[i]); })()")
    idle = idle_raf(page)
    rows = [row("16k: cell list scroll frame interval", scroll, 16384, f"(row 1) p95 <= {1.25 * idle:.1f} ms", 1.25 * idle,
                extra_ok=bool(scroll) and max(scroll) <= 50)]
    labels = labels_of(folder)
    # Cells near the middle (fit view): one grid slot per cell, pitch about 51.7 px.
    pitch = 16384 / 317
    mids = [(int((153 + k) * pitch + pitch / 2), int(158 * pitch + pitch / 2)) for k in range(12)]
    cells = [int(labels[y, x]) for x, y in mids]
    assert all(cells), cells
    _key(page, "1", "Digit1")
    time.sleep(1.5)
    page.eval("window.__cqLong.length = 0")
    clear_marks(page)
    start_ticks(page)
    deletes = []
    for (x, y), cell in zip(mids[:8], cells[:8]):
        _click_image(page, x, y)
        page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "selected", timeout=20)
        before = len(marks(page, "delete"))
        _key(page, "Delete", "Delete")
        page.wait_for(f"window.__cqPerf.marks.filter(m => m.name === 'delete').length > {before}", "deleted", timeout=30)
    deletes = marks(page, "delete")
    shown = marks(page, "delete-shown")
    late_shown, late_done = frames_late(page, "delete-shown"), frames_late(page, "delete")
    phase_rows(page, ["delete"], 16384, "16k 100k cells")
    longest = page.eval("window.__cqLong.length ? Math.max(...window.__cqLong) : 0")
    count_after = page.eval("document.querySelector('[data-testid=\"cell-list-count\"]').innerText")
    assert count_after.startswith("100481 cells"), count_after
    spec = lambda v: bool(v) and _q(v, 0.95) < 16
    rows.append(row("16k 100k cells: delete key -> frame showing the cell gone", shown, 16384, "p95 < 16 ms (spec)",
                    spec_met=spec(shown)))
    rows.append(row("16k 100k cells: delete -> frames late (shown)", late_shown, 16384, "p95 0 frames late", 0))
    rows.append(row("16k 100k cells: delete key -> committed pixels and list (frame)", deletes, 16384, "reported",
                    spec_met=spec(deletes), longest_main_thread_task_ms=round(longest, 1), list_count_after=count_after))
    rows.append(row("16k 100k cells: delete -> frames late (committed)", late_done, 16384, "reported"))
    # Tab stepping from a selected cell: key -> the frame centred on the next cell.
    _click_image(page, *mids[9])
    page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "selected", timeout=20)
    page.eval("document.querySelector('.editor-canvas canvas').focus()")
    tabs, tab_late = [], []
    for _ in range(15):
        n = len(marks(page, "centre-cell"))
        t = page.eval("(() => { const t = performance.now(); document.activeElement.dispatchEvent(new KeyboardEvent('keydown',"
                      " {key: 'Tab', code: 'Tab', bubbles: true, cancelable: true})); return t; })()")
        page.wait_for(f"window.__cqPerf.marks.filter(m => m.name === 'centre-cell').length > {n}", "the next cell", timeout=20)
        shown_at = page.eval(f"window.__cqPerf.frames.find(f => f > {t})")
        tabs.append(shown_at - t)
        tab_late.append(page.eval(f"(window.__cqTicks || []).filter(x => x > {t} && x < {shown_at} - 1).length"))
        time.sleep(0.1)
    stop_ticks(page)
    rows.append(row("16k 100k cells: Tab step key -> frame", tabs, 16384, "p95 < 16 ms (spec)", spec_met=spec(tabs)))
    rows.append(row("16k 100k cells: Tab step -> frames late", tab_late, 16384, "p95 0 frames late", 0))
    _key(page, "Escape", "Escape")
    _key(page, "Escape", "Escape")
    _key(page, "f", "KeyF")
    time.sleep(1.0)
    pick = page.eval("(async () => { const v = window.__cqEditor.viewport(); const out = [];"
                     " for (let i = 0; i < 30; i++) { const t = performance.now();"
                     "  await window.__cqEditor.pick(v.width / 2 + i * 3, v.height / 2); out.push(performance.now() - t); } return out; })()")
    row("16k at fit: exact pick (Rust, level 0) round trip", pick, 16384)
    row("16k: memory after the cell-list scenario", [], 16384, **memory(app))
    assert_rows(rows)


def test_large_image_save_and_base_copy(perf):
    """16k: an edit, then the autosave (temp file + engine commit) and the base copy the next edit starts;
    an edit made while the save runs, and how long it waits."""
    app, project = perf
    page = app.page
    folder = project(16384)
    open_image(page, timeout=900)
    saved(page)
    staged = app.cache / "editor-staged"
    labels = labels_of(folder)
    pitch = 16384 / 317
    spots = [(int((150 + k) * pitch + pitch / 2), int(150 * pitch + pitch / 2)) for k in range(6)]
    _key(page, "1", "Digit1")
    page.eval("window.__cqEditor.setViewport({cx: %f, cy: %f})" % spots[0])
    time.sleep(1.5)
    watch = ("window.__cqSave = []; (() => { let last = null; const f = () => { const s = %s;"
             " if (s !== last) { window.__cqSave.push([s, performance.now()]); last = s; } requestAnimationFrame(f); }; f(); })()" % SAVE_STATE)
    page.eval(watch)
    # What the indicator says while saving (a 16k save takes seconds: it shows how far it is).
    page.eval("window.__cqSaveText = new Set(); (() => { const f = () => { const t = document.querySelector('.save-indicator')"
              "?.textContent?.trim(); if (t) window.__cqSaveText.add(t); requestAnimationFrame(f); }; f(); })()")
    start_ticks(page)
    clear_marks(page)
    saves, base_copy, stalls = [], [], []
    for k, (x, y) in enumerate(spots[:3]):
        assert labels[y, x], (x, y)
        copies_before = {p.name for p in staged.glob("cq-base-*.npy")}
        _click_image(page, x, y)
        page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "selected", timeout=30)
        t_edit = time.monotonic()
        _key(page, "Delete", "Delete")
        # The base copy of this edit's base (a background thread): until its file is complete.
        end, done = time.monotonic() + 600, None
        while time.monotonic() < end and done is None:
            new = [p for p in staged.glob("cq-base-*.npy") if p.name not in copies_before]
            if new and new[0].stat().st_size >= (16384 * 16384 * 4):
                done = time.monotonic() - t_edit
            time.sleep(0.05)
        if done is not None:
            base_copy.append(done * 1000)
        page.wait_for(f"{SAVE_STATE} === 'saving'", "the autosave to start", timeout=60)
        # An edit while the save runs: how long until it is on screen.
        nx, ny = spots[3 + k]
        _click_image(page, nx, ny)
        before = len(marks(page, "delete"))
        if page.eval(f"{SAVE_STATE} === 'saving'"):
            _key(page, "Delete", "Delete")
            page.wait_for(f"window.__cqPerf.marks.filter(m => m.name === 'delete').length > {before}", "the edit during a save", timeout=600)
            stalls.append(marks(page, "delete-shown")[-1])
        page.wait_for(f"{SAVE_STATE} === 'saved'", "the save", timeout=900)
        log = page.eval("window.__cqSave")
        starts = [t for s, t in log if s == "saving"]
        ends = [t for s, t in log if s == "saved"]
        if starts and ends:
            saves.append(ends[-1] - starts[-1])
        page.eval("window.__cqSave.length = 0")
        time.sleep(3.5)  # the second edit's own autosave
        saved(page, 900)
    rows = [row("16k: autosave (temp file + engine commit), saving -> saved", saves, 16384),
            row("16k: base copy after the first edit of a base (background), edit -> copy complete", base_copy, 16384,
                bytes_per_copy_mb=1024),
            row("16k: delete made while a save runs, key -> frame showing it", stalls, 16384, "p95 < 16 ms (spec)",
                spec_met=bool(stalls) and _q(stalls, 0.95) < 16, **memory(app)),
            row("16k: delete made while a save runs -> frames late", frames_late(page, "delete-shown"), 16384,
                "p95 0 frames late", 0)]
    stop_ticks(page)
    texts = page.eval("[...window.__cqSaveText]")
    progress = sorted(t for t in texts if re.fullmatch(r"Saving… \d+%", t))
    row("16k: save progress shown", [], 16384, texts_seen=progress[:3] + progress[-2:], finishing="Saving… finishing" in texts)
    assert progress, texts
    assert_rows(rows)


@pytest.mark.parametrize("size", [4096, 8192, 16384])
def test_whole_image_menu_op(perf, size):
    """Mask > Dilate (all cells) end to end: the engine's operation on the saved mask, the staged result
    diffed and applied by Rust as one edit, the canvas refreshed. No budget in the plan: reported."""
    app, project = perf
    page = app.page
    extra = [int(s) for s in os.environ.get("CELLQUANT_PERF_EXTRA", "4096,8192").split(",") if s.strip()]
    if size not in extra + [16384]:
        pytest.skip(f"{size} is not in CELLQUANT_PERF_EXTRA")
    project(size)
    open_image(page, timeout=900)
    saved(page)
    clear_marks(page)
    rss_before = memory(app)
    t = time.monotonic()
    page.eval("document.querySelector('.mask-menu button[aria-haspopup]').click()")
    page.wait_for("!!document.getElementById('mask-menu-panel')", "the Mask menu")
    page.eval("[...document.querySelectorAll('#mask-menu-panel .row .run')].find((b) => b.textContent.trim() === 'Dilate').click()")
    peak = {"engine": 0, "shell": 0}
    end = time.monotonic() + 1800
    refused = None
    while time.monotonic() < end:
        r = app.rss()
        peak = {k: max(peak[k], r[k]) for k in peak}
        if page.eval("window.__cqPerf.marks.some(m => m.name === 'mask-op')"):
            break
        refused = page.eval("[...document.querySelectorAll('.toast-message')].map(e => e.textContent)"
                            ".find(t => t.includes('than the editor can hold unsaved')) ?? null")
        if refused:
            break
        time.sleep(0.25)
    total = (time.monotonic() - t) * 1000
    after = memory(app)
    row(f"{size}: Mask > Dilate all, click -> frame (engine + Rust apply)", [total], size,
        op_mark_ms=round(marks(page, "mask-op")[0]) if marks(page, "mask-op") else None,
        refused=refused, peak_shell_rss_mb=round(peak["shell"] / 2**20), peak_engine_rss_mb=round(peak["engine"] / 2**20),
        before=rss_before, **after)
    # Never past the label memory cap: the result is applied within it, or refused whole and nothing changed.
    assert after["label_mb"] <= after["cap_mb"], after
    if refused:
        assert after["dirty_mb"] == 0, after
        assert page.eval("window.__cqEditor.info() !== null")
    else:
        # Back to the generated labels (one undo), saved, so the next size starts clean.
        _key(page, "z", "KeyZ", ctrl=True)
    saved(page, 1800)
    leave_editor(page)

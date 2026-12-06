r"""End-to-end smoke test of the desktop app: the real Tauri shell, its Python engine, the real UI.

Slow (`pytest -m slow tests/desktop/test_desktop_smoke.py`). It launches the *debug build* of the shell
(or CELLQUANT_APP_EXE), so build that first (this embeds the frontend, which a plain `cargo build` does not):

    cd desktop && npm run tauri build -- --debug --no-bundle      # -> src-tauri\target\debug\CellQuant.exe

and it needs no other CellQuant window open (the app is single-instance; CELLQUANT_WAIT_FOR_SLOT=<seconds>
waits for one to close).

The harness (launching, the DevTools client, input helpers) is `harness.py`; the fixtures (`app`,
`project`, `dataset`, `fresh_app`) are in `conftest.py`. Everything the app writes goes to a temp
directory, and the datasets the tests analyse are always copies in the temp directory.
"""
import ctypes
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import pytest

from tests.desktop.harness import (
    ADMIN, BUILD, CHANNEL_SUFFIX, DRIVER_MISSING, EXE, PROJECT, SAVE_STATE, App, _capture, _click_image, _create_admin,
    _client_point, _dismiss_tour, _drag_image, _key, _press, _rust_pick, _screen_point, _sign_in, _window_titles, copy_subset, psutil,
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(sys.platform != "win32", reason="the desktop app is Windows-only"),
    pytest.mark.skipif(DRIVER_MISSING is not None, reason=DRIVER_MISSING or ""),
    pytest.mark.skipif(not EXE.exists(), reason=f"build the app first: {BUILD}"),
]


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


def test_analysis_runs_on_a_copy_of_the_dataset(app, project):
    assert not re.search(r"failed|traceback", app.page.text(), re.IGNORECASE)
    masks = [m for m in (project.output / "masks").glob("*/*_masks.npy") if not m.name.endswith("_nuclear_masks.npy")]
    assert len(masks) == 2  # one per image set (the nuclear masks beside them are a preview by-product)
    assert (project.output / "results" / "ctcf_results.parquet").is_file()
    assert app.page.console_errors() == []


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
    # The engine's base name has the file name's spaces as underscores ("24 WELL DCFDA_A04…" -> "24_WELL_DCFDA_A04…").
    sources = sorted(p for p in (project.folder / condition).glob(f"*{channel}*.tif*")
                     if p.name.replace(" ", "_").startswith(base))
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

    def wait_ids(want_a, want_b, what, drawn=None):
        """The webview's exact pick at a's and b's inner pixels says these ids; then so does Rust; then
        (`drawn` = (action, frames before)) a frame has been drawn after the webview applied that edit.

        The pick alone does not say the webview has the edit: at fit on a large image no level-0 label
        tile is cached, so the pick asks Rust, which has the edit before the webview has fetched the
        refreshed coarse tiles and applied the result. The canvas marks `__cqPerf.marks[action]` on the
        first frame drawn after it applied the result: the signal to wait for before reading pixels."""
        p = ("(x, y) => { const v = window.__cqEditor.viewport(); return window.__cqEditor.pick("
             "(x + 0.5 - v.cx) * v.zoom + v.width / 2, (y + 0.5 - v.cy) * v.zoom + v.height / 2); }")
        page.wait_for(f"(async () => {{ const p = {p}; return (await p({ax}, {ay})) === {want_a}"
                      f" && (await p({bx}, {by})) === {want_b}; }})()", what, timeout=30)
        assert (_rust_pick(page, ax, ay), _rust_pick(page, bx, by)) == (want_a, want_b), what
        if drawn is not None:
            action, before = drawn
            page.wait_for(f"{_marks_js(action)} > {before}", f"the frame drawn after {what}", timeout=30)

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


def _marks_js(action: str) -> str:
    """JS: how many frames carried the input mark of `action` (one per applied edit result)."""
    return f"window.__cqPerf.marks.filter(m => m.name === {json.dumps(action)}).length"


def _edit_and_undo(page, a, b, a_at, b_at, pick, pixel, wait_ids):
    """The edits of `test_editor_deletes_and_merges_cells_and_undo_restores_them`."""
    (ax, ay), (bx, by) = a_at, b_at
    assert (pick(ax, ay), pick(bx, by)) == (a, b)
    filled = lambda rgb: max(rgb) > 20

    def edit(action, key, code, **mods):
        """Press the edit's key; returns (action, frames marked so far) for wait_ids(drawn=...)."""
        before = page.eval(_marks_js(action))
        _key(page, key, code, **mods)
        return action, before

    # The reference colours with nothing hovered or selected: a pointer left over the canvas (by an
    # earlier test, or the real mouse over the window) would tint the cell under it.
    page.call("Input.dispatchMouseEvent", type="mouseMoved", x=2, y=2)
    page.wait_for("!/selected/.test(document.querySelector('.editor-toolbar').innerText)", "no selection")
    color_a, color_b = pixel(ax, ay), pixel(bx, by)
    assert filled(color_a) and filled(color_b) and color_a != color_b, (color_a, color_b)

    # Delete a: gone from Rust, from the webview's tiles and from the screen.
    _click_image(page, ax, ay)
    page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "a selected")
    wait_ids(0, b, "a deleted", drawn=edit("delete", "Delete", "Delete"))
    page.wait_for("!/selected/.test(document.querySelector('.editor-toolbar').innerText)", "the selection to clear")
    assert not filled(pixel(ax, ay)) and pixel(bx, by) == color_b

    wait_ids(a, b, "the delete undone", drawn=edit("undo", "z", "KeyZ", ctrl=True))
    assert pixel(ax, ay) == color_a
    wait_ids(0, b, "the delete redone", drawn=edit("redo", "y", "KeyY", ctrl=True))
    assert not filled(pixel(ax, ay))
    wait_ids(a, b, "the delete undone again", drawn=edit("undo", "z", "KeyZ", ctrl=True))
    assert pixel(ax, ay) == color_a

    # Merge a and b: both become the smaller id and draw in its colour.
    _click_image(page, ax, ay)
    _click_image(page, bx, by, shift=True)
    page.wait_for("/2 selected/.test(document.querySelector('.editor-toolbar').innerText)", "a and b selected")
    merged = min(a, b)
    wait_ids(merged, merged, "a and b merged", drawn=edit("merge", "m", "KeyM"))
    page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "the merged cell selected")
    assert pixel(ax, ay) == pixel(bx, by)

    wait_ids(a, b, "the merge undone", drawn=edit("undo", "z", "KeyZ", ctrl=True))  # Ctrl+Z, not Ctrl+Shift+Z
    _key(page, "Escape", "Escape")
    page.wait_for("!/selected/.test(document.querySelector('.editor-toolbar').innerText)", "the selection to clear")
    assert (pixel(ax, ay), pixel(bx, by)) == (color_a, color_b)
    # Redo the merge, then undo it: the image ends unedited.
    wait_ids(merged, merged, "the merge redone", drawn=edit("redo", "Z", "KeyZ", ctrl=True, shift=True))
    wait_ids(a, b, "the merge undone again", drawn=edit("undo", "z", "KeyZ", ctrl=True))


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
    # The project was quantified: the editor itself says the results are out of date (Task 10's banner).
    text = page.wait_for("document.querySelector('.editor-main [data-testid=\"stale-banner\"]')?.innerText",
                         "the editor's stale-results banner", timeout=30)
    assert "edited since the last quantification" in text, text
    assert page.eval("!!document.querySelector('.editor-main button.stale-update')")

    _leave_and_reopen(page)
    assert _rust_pick(page, x, y) == 0
    assert page.eval("window.__cqEditor.pick(%f, %f)" % _screen_point(page, x, y)) == 0
    assert page.eval(f"{SAVE_STATE} ?? 'clean'") in ("saved", "clean")
    assert page.console_errors() == []


def _mask_menu_run(page, label: str, value: str | None = None):
    """Open the toolbar's Mask menu, optionally type the operation's parameter, and press its button."""
    if not page.eval("!!document.getElementById('mask-menu-panel')"):
        state = page.eval("(() => { const b = document.querySelector('.mask-menu button[aria-haspopup]');"
                          " return b ? {disabled: b.disabled, expanded: b.getAttribute('aria-expanded')} : null; })()")
        toolbar = page.eval("document.querySelector('.editor-toolbar').innerText")
        assert state and not state["disabled"], f"the Mask button: {state}; toolbar: {toolbar!r}"
        page.eval("document.querySelector('.mask-menu button[aria-haspopup]').click()")
        page.wait_for("!!document.getElementById('mask-menu-panel')", "the Mask menu")
    if value is not None:
        page.eval("((label, value) => { const row = [...document.querySelectorAll('#mask-menu-panel .row')]"
                  ".find((r) => r.querySelector('.run').textContent.trim() === label);"
                  " const input = row.querySelector('input'); input.value = value;"
                  " input.dispatchEvent(new Event('input', {bubbles: true})); })(%s, %s)" % (json.dumps(label), json.dumps(value)))
    page.eval("((label) => [...document.querySelectorAll('#mask-menu-panel .row .run')]"
              ".find((b) => b.textContent.trim() === label).click())(%s)" % json.dumps(label))


def _wait_for_mask(page, mask_file: Path, expected, what: str, timeout: float = 60):
    """Wait until the mask file holds exactly `expected`, then the indicator says Saved; returns the file's
    labels. The indicator alone is no signal here: it already says Saved (from the save before) when Rust
    has the next edit and the webview has not yet heard that the image is dirty again."""
    import numpy as np

    end = time.monotonic() + timeout
    now = None
    while time.monotonic() < end:
        try:
            now = np.load(mask_file)
        except (OSError, ValueError):  # caught between the replace's steps
            now = None
        if now is not None and np.array_equal(now, expected):
            page.wait_for(f"{SAVE_STATE} === 'saved'", f"{what}: the indicator", timeout=30)
            return now
        time.sleep(0.2)
    differ = "unreadable" if now is None else f"{int((now != expected).sum())} px differ"
    raise AssertionError(f"{what}: the mask file never held the expected labels within {timeout:.0f} s ({differ})")


def test_editor_mask_menu_dilates_the_whole_image_as_one_undoable_edit_that_saves(app, project):
    """Mask > Dilate through the real engine: Working... shows and the other edits are off meanwhile, the
    result lands in Rust and in the webview's tiles as ONE edit, the autosave writes exactly what the
    engine's dilate gives, and one undo takes it all back (and saves that too)."""
    import numpy as np
    from cellquant.editor.ops import apply_op

    page = app.page
    page.events.clear()
    condition, base = _open_first_image(page)
    mask_file = project.output / "masks" / condition / f"{base}_masks.npy"
    page.wait_for(f"['saved', 'clean', undefined].includes({SAVE_STATE})", "earlier edits to be saved", timeout=30)
    before = np.load(mask_file)
    expected = apply_op(before, "dilate", [], iterations=2)
    assert not np.array_equal(expected, before), "the dilate must change something for this test to mean anything"
    y, x = (int(v) for v in np.argwhere(expected != before)[0])  # a background pixel the dilate gives to a cell
    assert _rust_pick(page, x, y) == int(before[y, x]) == 0

    try:
        _mask_menu_run(page, "Dilate", "2")
        page.wait_for(f"{SAVE_STATE} === 'dirty' || {SAVE_STATE} === 'saving' || {SAVE_STATE} === 'saved'",
                      "the operation's edit", timeout=120)
        page.wait_for("!document.querySelector('.mask-menu [role=status]')", "Working... to end", timeout=120)
        assert _rust_pick(page, x, y) == int(expected[y, x]) != 0
        sx, sy = _screen_point(page, x, y)
        assert page.eval("window.__cqEditor.pick(%f, %f)" % (sx, sy)) == int(expected[y, x])

        after = _wait_for_mask(page, mask_file, expected, "the autosave of the operation")
        assert after.dtype == before.dtype, "the file is exactly the engine's dilate"
        assert not list(mask_file.parent.glob(".*.cq-*.tmp")), "no temp file left behind"
        staged = app.cache / "editor-staged"
        assert not [p for p in staged.glob("*.npy") if not p.name.startswith("cq-base-")], "the staged result was deleted"

        _key(page, "z", "KeyZ", ctrl=True)  # one undo takes back the whole operation
        page.wait_for(f"window.__TAURI_INTERNALS__.invoke('editor_pick', {{handle: window.__cqEditor.info().handle, x: {x}, y: {y}}})"
                      ".then((v) => v === 0)", "the dilate undone", timeout=30)
        # One undo took back the whole operation, and that is saved too.
        _wait_for_mask(page, mask_file, before, "the autosave of the undo")
    finally:
        # A failure part-way must not leave the dilate in the image for the tests after this one.
        try:
            if _rust_pick(page, x, y) != 0:
                page.eval("window.__TAURI_INTERNALS__.invoke('editor_undo', {handle: window.__cqEditor.info().handle}).then(() => 0)")
        except Exception as cleanup:  # noqa: BLE001
            print(f"cleanup after the mask menu test: {cleanup}")
    assert page.console_errors() == []


def _imagej_menu(page, label: str):
    """Open the toolbar's ImageJ menu (if it is not open) and press one of its buttons."""
    if not page.eval("!!document.getElementById('imagej-menu-panel')"):
        page.eval("document.querySelector('.imagej-menu button[aria-haspopup]').click()")
        page.wait_for("!!document.getElementById('imagej-menu-panel')", "the ImageJ menu")
    page.wait_for("[...document.querySelectorAll('#imagej-menu-panel .run')].some((b) => b.textContent.trim() === %s && !b.disabled)"
                  % json.dumps(label), f"the {label} button")
    page.eval("((label) => [...document.querySelectorAll('#imagej-menu-panel .run')]"
              ".find((b) => b.textContent.trim() === label).click())(%s)" % json.dumps(label))


def _answer_file_dialogs_with(page, path):
    """Native file dialogs cannot be driven over CDP (and Tauri's `invoke` cannot be replaced): with the test
    hooks on (`cq.perf`, set by `_open_first_image`), the editor's ImageJ menu asks `window.__cqPickFile`
    instead. `path` None: cancelled."""
    page.eval("((path) => { window.__cqPickFile = () => path; })(%s)" % json.dumps(path))


def _real_file_dialogs(page):
    page.eval("delete window.__cqPickFile")


def test_editor_roiset_beside_the_mask_reads_in_roifile_and_imports_back(app, project):
    """ImageJ: leaving an image writes <image>_RoiSet.zip beside its mask, which roifile (an independent
    reader of the ImageJ format) reads with one traced ROI per cell named Cell_<id>; Write RoiSet on a
    current RoiSet writes nothing; Import ROIs... with a RoiSet written by roifile adds its square as one
    undoable edit that saves and reports the line it skipped; Open in Fiji takes no program from the webview,
    refuses a kept Fiji that lies in the dataset folder, offers Choose Fiji... and launches nothing."""
    import numpy as np
    import roifile
    from cellquant.core.io.roi_export import load_roiset
    from cellquant.editor.roi_import import rasterize_rois

    page = app.page
    page.events.clear()
    condition, base = _open_first_image(page)
    mask_file = project.output / "masks" / condition / f"{base}_masks.npy"
    roiset = mask_file.with_name(f"{base}_RoiSet.zip")
    index = roiset.with_name(roiset.name + ".index.json")
    page.wait_for(f"['saved', 'clean', undefined].includes({SAVE_STATE})", "earlier edits to be saved", timeout=30)

    # 1. Leaving the image writes its RoiSet, after its save settled.
    roiset.unlink(missing_ok=True)
    index.unlink(missing_ok=True)
    _leave_and_reopen(page)
    deadline = time.time() + 60
    while not (roiset.is_file() and index.is_file()) and time.time() < deadline:
        time.sleep(0.25)
    assert roiset.is_file(), "leaving the image wrote its RoiSet"
    mask = np.load(mask_file)
    rois = roifile.roiread(roiset)
    assert sorted(int(r.name.split("_")[1]) for r in rois) == sorted(int(v) for v in np.unique(mask[mask > 0]))
    assert {r.roitype for r in rois} == {roifile.ROI_TYPE.TRACED}
    cells = json.loads(index.read_text(encoding="utf-8"))["cells"]
    exact = [int(k) for k, v in cells.items() if v["exact"]]
    labels, empty = rasterize_rois(load_roiset(roiset), mask.shape)
    assert empty == []
    for cid in exact[:300]:
        top, left, bottom, right = cells[str(cid)]["bbox"]
        assert np.array_equal(labels[top:bottom, left:right] == cid, mask[top:bottom, left:right] == cid), cid

    # 2. Write RoiSet on a current RoiSet: reported, nothing rewritten.
    stamp = roiset.stat().st_mtime_ns
    _imagej_menu(page, "Write RoiSet")
    page.wait_for(f"document.body.innerText.includes({json.dumps(f'RoiSet of {condition}/{base} written')})", "the RoiSet toast",
                  timeout=60)
    assert roiset.stat().st_mtime_ns == stamp, "current: not rewritten"

    # 3. Import a square and a line written by roifile, as Add, through the menu.
    h, w = mask.shape
    spot = next((y, x) for y in range(8, h - 30, 8) for x in range(8, w - 30, 8) if not mask[y - 2:y + 22, x - 2:x + 22].any())
    y0, x0 = spot
    square = roifile.ImagejRoi.frompoints(np.array([[x0, y0], [x0 + 20, y0], [x0 + 20, y0 + 20], [x0, y0 + 20]]),
                                          name="square from fiji")
    line = roifile.ImagejRoi(roitype=roifile.ROI_TYPE.LINE, version=228, name="a line", x1=1.0, y1=1.0, x2=9.0, y2=9.0)
    roi_path = app.root / "fiji out" / "my rois.zip"
    roi_path.parent.mkdir(exist_ok=True)
    roifile.roiwrite(roi_path, [square, line])
    new_id = int(mask.max()) + 1
    assert _rust_pick(page, x0 + 10, y0 + 10) == 0
    _answer_file_dialogs_with(page, str(roi_path))
    try:
        _imagej_menu(page, "Import ROIs…")
        _imagej_menu(page, "Add to the cells")
        # First what it would do, before anything is applied.
        page.wait_for("!!document.querySelector('#imagej-menu-panel .summary')", "the import's summary", timeout=120)
        summary = page.eval("document.querySelector('#imagej-menu-panel .summary').innerText")
        assert "1 ROIs become new cells (square from fiji)" in summary, summary
        assert "a line: a straight line, not an area" in summary, summary
        assert _rust_pick(page, x0 + 10, y0 + 10) == 0, "nothing applied before Import"
        _imagej_menu(page, "Import")
        message = "Imported. 1 ROIs become new cells (square from fiji)"
        page.wait_for(f"document.body.innerText.includes({json.dumps(message)})", "the import's message", timeout=120)
        assert _rust_pick(page, x0 + 10, y0 + 10) == new_id
        page.wait_for(f"{SAVE_STATE} === 'saved'", "the autosave", timeout=60)
        expected = mask.copy()
        expected[y0:y0 + 20, x0:x0 + 20] = new_id
        after = np.load(mask_file)
        assert after.dtype == mask.dtype and np.array_equal(after, expected), "the file holds exactly the square, id above the largest"
        staged = app.cache / "editor-staged"
        assert not [p for p in staged.glob("*.npy") if not p.name.startswith("cq-base-")], "the staged result was deleted"

        _key(page, "z", "KeyZ", ctrl=True)  # one undo takes back the whole import
        page.wait_for(f"window.__TAURI_INTERNALS__.invoke('editor_pick', {{handle: window.__cqEditor.info().handle,"
                      f" x: {x0 + 10}, y: {y0 + 10}}}).then((v) => v === 0)", "the import undone", timeout=30)
        page.wait_for(f"{SAVE_STATE} === 'dirty' || {SAVE_STATE} === 'saving' || {SAVE_STATE} === 'saved'", "the undo's save")
        page.wait_for(f"{SAVE_STATE} === 'saved'", "the autosave of the undo", timeout=60)
        assert np.array_equal(np.load(mask_file), mask)
    finally:
        _real_file_dialogs(page)
        try:
            if _rust_pick(page, x0 + 10, y0 + 10) != 0:
                page.eval("window.__TAURI_INTERNALS__.invoke('editor_undo', {handle: window.__cqEditor.info().handle}).then(() => 0)")
        except Exception as cleanup:  # noqa: BLE001
            print(f"cleanup after the ImageJ test: {cleanup}")

    # 4. Open in Fiji. Nothing chosen or found: the menu says so and offers Choose Fiji... (a native dialog
    # opened by Rust, which nothing here drives). A program path sent by the webview is ignored.
    settings = app.root / "settings" / "fiji.json"
    assert not settings.exists()
    _imagej_menu(page, "Open in Fiji")
    page.wait_for("(document.querySelector('#imagej-menu-panel [role=alert]')?.textContent ?? '').includes('Fiji was not found')",
                  "Fiji not found", timeout=60)
    assert "No Fiji chosen yet" in page.text()
    page.wait_for("[...document.querySelectorAll('#imagej-menu-panel .run')].some((b) => b.textContent.trim() === 'Choose Fiji\u2026')",
                  "the Choose Fiji button")
    planted = project.folder / "fiji-windows-x64.exe"
    planted.write_bytes(b"MZ not a program")
    sent = page.eval("window.__TAURI_INTERNALS__.invoke('editor_open_in_fiji', {handle: window.__cqEditor.info().handle, fijiExe: %s,"
                     " fiji_exe: %s}).then(() => 'started', (e) => `${e.kind}: ${e.message}`)" % (json.dumps(str(planted)), json.dumps(str(planted))))
    assert sent.startswith("NotFound: Fiji was not found"), sent
    # A kept choice that lies in the dataset folder (as if put there): refused at launch, nothing started.
    import hashlib
    data = planted.read_bytes()
    st = planted.stat()
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"version": 1, "exe": str(planted), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                    "sha256": hashlib.sha256(data).hexdigest(), "how": "chosen"}), encoding="utf-8")
    status = page.eval("window.__TAURI_INTERNALS__.invoke('editor_fiji_status', {}).then((s) => s.path)")
    assert status == str(planted), status
    try:
        page.eval("document.querySelector('.imagej-menu button[aria-haspopup]').click()")  # close, then reopen
        _imagej_menu(page, "Open in Fiji")
        page.wait_for("(document.querySelector('#imagej-menu-panel [role=alert]')?.textContent ?? '').includes('cannot be used as Fiji')",
                      "the refusal", timeout=60)
        assert "never started from" in page.text()
        assert "CellQuant will start the program you chose" in page.text()
    finally:
        planted.unlink(missing_ok=True)
        settings.unlink(missing_ok=True)
    assert page.eval("localStorage.getItem('cq.fijiPath')") is None, "no program path in the webview"
    listing = subprocess.run(["tasklist", "/FI", "IMAGENAME eq fiji-windows-x64.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=180).stdout
    assert "fiji-windows-x64.exe" not in listing.lower(), "nothing was launched"
    # The menu closed again: its panel lies over the image and would take the next test's drag.
    page.eval("document.getElementById('imagej-menu-panel') && document.querySelector('.imagej-menu button[aria-haspopup]').click()")
    page.wait_for("!document.getElementById('imagej-menu-panel')", "the ImageJ menu closed")
    assert page.console_errors() == []


def test_editor_brushes_a_new_cell_across_a_tile_seam_and_saves_it(app, project):
    """B, then a real drag over the background across the x = 511 / 512 tile seam: one new cell (max id + 1)
    on both sides in Rust and in the webview's tiles, one undo entry, and the saved mask file holds it."""
    import numpy as np

    page = app.page
    page.events.clear()
    condition, base = _open_first_image(page)
    mask_file = project.output / "masks" / condition / f"{base}_masks.npy"
    page.wait_for(f"['saved', 'clean', undefined].includes({SAVE_STATE})", "earlier edits to be saved", timeout=30)
    before = np.load(mask_file)
    h, w = before.shape
    assert w > 540, f"the image is {w} px wide: no tile seam to draw across"
    rows = [y for y in range(12, h - 12) if not before[y - 10:y + 11, 488:536].any()]
    assert rows, "no background across the seam to draw on"
    y = rows[len(rows) // 2]
    new_id = int(before.max()) + 1
    pick = lambda x, yy: page.eval("window.__cqEditor.pick(%f, %f)" % _screen_point(page, x, yy))

    _key(page, "b", "KeyB")
    page.wait_for("document.querySelector('[data-tool=\"brush\"]')?.classList.contains('active')", "the brush")
    page.eval("window.__cqPerf.marks.length = 0")
    try:
        _drag_image(page, [(498 + 2 * i, y) for i in range(15)])
        page.wait_for(f"(async () => (await window.__TAURI_INTERNALS__.invoke('editor_pick', {{handle: window.__cqEditor.info().handle,"
                      f" x: 511, y: {y}}})) === {new_id})()", "the stroke in Rust", timeout=20)
        assert (_rust_pick(page, 511, y), _rust_pick(page, 512, y), _rust_pick(page, 526, y)) == (new_id,) * 3
        # The webview's own tiles on both sides of the seam were patched.
        page.wait_for(f"(async () => {{ const v = window.__cqEditor.viewport(); const p = (x, y) => window.__cqEditor.pick("
                      f"(x + 0.5 - v.cx) * v.zoom + v.width / 2, (y + 0.5 - v.cy) * v.zoom + v.height / 2);"
                      f" return (await p(511, {y})) === {new_id} && (await p(512, {y})) === {new_id}; }})()",
                      "the stroke in the webview", timeout=20)
        brush_ms = page.eval("window.__cqPerf.marks.filter(m => m.name === 'brush').map(m => m.ms)")
        if brush_ms:
            ms = sorted(brush_ms)
            print(f"brush pointer-to-pixels: n={len(ms)} p50={ms[len(ms) // 2]:.1f} ms p95={ms[int(len(ms) * 0.95)]:.1f} ms")

        _key(page, "s", "KeyS", ctrl=True)
        page.wait_for(f"{SAVE_STATE} === 'saved'", "the save", timeout=30)
        after = np.load(mask_file)
        assert after.dtype == before.dtype and after.shape == before.shape
        changed = after != before
        assert after[y, 511] == after[y, 512] == new_id
        assert set(np.unique(after[changed]).tolist()) == {new_id}, "only the new cell"
        ys, xs = np.nonzero(changed)
        assert ys.min() >= y - 9 and ys.max() <= y + 9 and xs.min() >= 489 and xs.max() <= 535

        # The whole stroke is one undo.
        _key(page, "z", "KeyZ", ctrl=True)
        page.wait_for(f"(async () => (await window.__TAURI_INTERNALS__.invoke('editor_pick', {{handle: window.__cqEditor.info().handle,"
                      f" x: 512, y: {y}}})) === 0)()", "the stroke undone", timeout=20)
        assert (_rust_pick(page, 498, y), _rust_pick(page, 526, y)) == (0, 0)
        _key(page, "s", "KeyS", ctrl=True)
        page.wait_for(f"{SAVE_STATE} === 'saved'", "the undo saved", timeout=30)
        assert np.array_equal(np.load(mask_file), before), "one undo took the whole stroke back"
        assert pick(512, y) == 0
    finally:
        _key(page, "b", "KeyB")  # the brush put down again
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


def test_video_edit_rois_deletes_one_roi_and_marks_the_video_stale(app, project):
    """Video page -> Edit ROIs opens exactly that video's ROIs on its projection (kind video), says that an
    edit applies to the whole video; deleting one ROI saves the video mask only and marks the video stale.
    The project has no recording, so the video task's saved artifacts (projection and ROI mask) are written
    for its image sets first, as `_persist_video_artifacts` leaves them.
    The Video page then shows Task 10's stale banner for that video (seam T10-BANNER, now wired)."""
    import numpy as np
    from scipy import ndimage as ndi
    from urllib.parse import parse_qs, urlparse

    page = app.page
    page.events.clear()
    page.eval("localStorage.setItem('cq.perf', '1')")  # the editor's test hooks (window.__cqEditor)
    cell_masks = sorted(m for m in (project.output / "masks").glob("*/*_masks.npy")
                        if not m.name.endswith(("_nuclear_masks.npy", "_video_masks.npy")))
    for m in cell_masks:
        cond, base = m.parent.name, m.name[: -len("_masks.npy")]
        labels = np.load(m)
        (project.output / "projections" / cond).mkdir(parents=True, exist_ok=True)
        np.save(project.output / "projections" / cond / f"{base}_projection.npy",
                np.where(labels > 0, 1000.0, 100.0).astype(np.float32))
        np.save(m.parent / f"{base}_video_masks.npy", labels.astype(np.int32))

    page.wait_for("(() => { const a = document.querySelector('a[href=\"/video\"]'); a?.click(); return !!a; })()",
                  "the video link")
    page.wait_for("document.querySelector('[data-testid=\"edit-rois\"]')", "the Edit ROIs button", timeout=60)
    # As a person would: the video's first frame is on screen before they go to the editor.
    page.wait_for("(() => { const i = document.querySelector('img.preview-img'); return !!i && i.complete && i.naturalWidth > 0; })()",
                  "the video preview", timeout=60)
    page.eval("document.querySelector('[data-testid=\"edit-rois\"]').click()")
    page.wait_for("location.pathname === '/editor' && window.__cqEditor && window.__cqEditor.info()"
                  " && window.__cqEditor.info().kind === 'video'", "the editor on the video ROIs", timeout=60)
    query = parse_qs(urlparse(page.eval("location.href")).query)
    cond, base = query["condition"][0], query["base"][0]
    assert query["kind"] == ["video"]
    page.wait_for("/\\d+ cells/.test(document.querySelector('.editor-toolbar').innerText)", "the cell scan")
    info = page.eval("window.__cqEditor.info()")
    assert [c["name"] for c in info["channels"]] == ["projection"] and info["editable"]
    assert page.eval("document.querySelector('[data-kind=\"video\"]').getAttribute('aria-pressed')") == "true"
    assert "applies to the whole video" in page.eval(
        "document.querySelector('[data-testid=\"video-roi-notice\"]').innerText")

    video_mask = project.output / "masks" / cond / f"{base}_video_masks.npy"
    cell_mask = project.output / "masks" / cond / f"{base}_masks.npy"
    cell_before = cell_mask.read_bytes()
    before = np.load(video_mask)
    ids, counts = np.unique(before[before > 0], return_counts=True)
    roi = int(ids[counts.argmax()])
    y, x = (int(v) for v in np.unravel_index(ndi.distance_transform_edt(before == roi).argmax(), before.shape))
    _click_image(page, x, y)
    page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "the ROI selected")
    _key(page, "Delete", "Delete")
    page.wait_for(f"{SAVE_STATE} === 'saved'", "the autosave", timeout=30)

    after = np.load(video_mask)
    assert np.array_equal(after, np.where(before == roi, 0, before)), "only that ROI changed"
    assert cell_mask.read_bytes() == cell_before, "the cell mask of the same image is untouched"
    state = json.loads((project.output / "editor" / "state.json").read_text(encoding="utf-8"))
    assert base in state["stale"]["video"][cond] and base in state["edited"]["video"][cond]
    # The Video page says so (Task 10's banner). No video run recorded its settings here, so it gives the
    # guidance instead of an Update button.
    page.eval("document.querySelector('a[href=\"/video\"]').click()")
    banner = page.wait_for("document.querySelector('[data-workspace=\"video\"] [data-testid=\"stale-banner\"]')?.innerText",
                           "the Video page's stale banner", timeout=30)
    assert "1 video ROI set edited since the traces were computed" in banner
    assert "Run the video analysis once from this page" in banner
    assert not page.eval("!!document.querySelector('[data-workspace=\"video\"] button.stale-update')")
    # The Video page asks for nothing a project without a video run does not have (no 404s): the summary
    # answers an empty list, and the traces are asked for only when the video info says there are some.
    assert not [r for r in page.responses(r"/api/v1/video/") if r[0] == 404]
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


def test_results_page_updates_just_the_edited_images(app, project):
    """The editor tests above saved edits: the Results page says how many images are out of date, and
    Update re-quantifies only those, with the last run's settings; the banner then goes."""
    page = app.page
    page.events.clear()
    page.eval("document.querySelector('a[href=\"/results\"]').click()")
    # The Results page's own banner: the editor's (left behind while its last save finishes) is not it.
    banner = "document.querySelector('[data-workspace=\"results\"] [data-testid=\"stale-banner\"]')"
    text = page.wait_for(f"{banner}?.innerText", "the stale-results banner", timeout=30)
    assert re.search(r"\d+ images? edited since the last quantification", text)
    assert "Every other image keeps its results" in text
    results = project.output / "results" / "ctcf_results.parquet"
    before = results.stat().st_mtime_ns
    page.click_text("[data-workspace=\"results\"] button.stale-update", "Update")
    page.wait_for(f"!{banner}", "the update to finish and the banner to go", timeout=300)
    assert results.stat().st_mtime_ns != before
    runs = json.loads((project.output / "results" / "analysis_runs.json").read_text(encoding="utf-8"))["runs"]
    quants = [r for r in runs if r.get("kind") == "quantification"]
    assert quants[-1]["partial"] is True and quants[-1]["images"]
    assert quants[-1]["params"] == quants[0]["params"]          # the settings of the run that made the results
    assert page.console_errors() == []


def test_resegmenting_asks_before_touching_edited_masks(app, project):
    """Run analysis again: the edited images are listed, Skip is the default, and Cancel runs nothing."""
    page = app.page
    page.events.clear()
    masks = sorted((project.output / "masks").glob("*/*_masks.npy"))
    before = {m: m.read_bytes() for m in masks}
    page.eval("document.querySelector('a[href=\"/segmentation\"]').click()")
    page.wait_for("[...document.querySelectorAll('button')].some(b => b.innerText.trim().startsWith('Run analysis') && !b.disabled)",
                  "the Run analysis button")
    page.click_text("button", "Run analysis")
    page.wait_for("[...document.querySelectorAll('[role=alertdialog] button')].some(b => ['Run analysis', 'Re-run all'].includes(b.innerText.trim()))",
                  "the confirmation dialog")
    page.click_text("[role=alertdialog] button", "Re-run all" if page.eval(
        "[...document.querySelectorAll('[role=alertdialog] button')].some(b => b.innerText.trim() === 'Re-run all')") else "Run analysis")
    edited = "document.querySelector('[data-testid=\"edited-masks\"]')"
    text = page.wait_for(f"{edited}?.innerText", "the edited-masks dialog", timeout=30)
    assert re.search(r"\d+ images? (has a mask|have masks) edited by hand", text)
    assert page.eval("document.activeElement?.innerText.trim()") == "Skip edited images"
    page.click_text("[data-testid=\"edited-masks\"] button", "Cancel")
    page.wait_for(f"!{edited}", "the dialog to close")
    page.pump(2)
    assert not page.responses(r"/segmentation/status/")
    # Asked first (a GET answered 200), so the run was never posted: no 409, nothing in the console.
    assert [s for s, _ in page.responses(r"/segmentation/edited/")] == [200]
    assert not page.responses(r"/segmentation/run$")
    assert {m: m.read_bytes() for m in masks} == before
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


# ── Task 9: cell list, flags, Tab, images, conditions, preload ───────────────────────────────────────────

CELL_COUNT = "document.querySelector('[data-testid=\"cell-list-count\"]')?.innerText.trim()"
SELECTED_ROWS = "[...document.querySelectorAll('.cell-list .row.selected')].map(r => Number(r.dataset.id))"


def _open_stores(page) -> int:
    """How many label stores Rust holds open (the image, its previews, stores kept to finish a save)."""
    return page.eval("window.__TAURI_INTERNALS__.invoke('editor_mem_stats', {}).then(m => m.open_stores)")


def _wait_stores(page, n: int, what: str, timeout: float = 60):
    """Wait until Rust holds exactly `n` stores, and they stay `n` (a preload never goes past it)."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if _open_stores(page) == n:
            settle = time.monotonic() + 1.0
            while time.monotonic() < settle and _open_stores(page) == n:
                time.sleep(0.1)
            if _open_stores(page) == n:
                return
        time.sleep(0.2)
    raise AssertionError(f"{what}: {_open_stores(page)} stores open, not {n}")


def _key_on_focus(page, key: str, code: str, shift: bool = False, ctrl: bool = False) -> bool:
    """A key pressed where focus is (it bubbles to the window like a real one); True when its default was prevented."""
    return not page.eval("document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {key: %s, code: %s,"
                         " shiftKey: %s, ctrlKey: %s, bubbles: true, cancelable: true}))"
                         % (json.dumps(key), json.dumps(code), json.dumps(shift), json.dumps(ctrl)))


def _bbox_centre(labels, cell: int) -> tuple[float, float]:
    import numpy as np

    ys, xs = np.nonzero(labels == cell)
    return (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2


def test_editor_cell_list_flags_tab_and_conditions(app, project):
    """The cell list shows the image's cells and its engine flags; Tab / Shift+Tab on the image step through
    the list's order and centre on the cell; Tab elsewhere keeps its
    default; Ctrl+] / Ctrl+[ open the next / previous condition's first image."""
    import numpy as np

    page = app.page
    _open_experiment(page, project.folder)  # the baseline capture before this test replaced the window's session
    page.events.clear()
    condition, base = _open_first_image(page)
    labels = np.load(project.output / "masks" / condition / f"{base}_masks.npy")
    ids, areas = np.unique(labels[labels > 0], return_counts=True)
    count = page.wait_for(f"/^\\d+ cells · \\d+ flagged$/.test({CELL_COUNT}) && {CELL_COUNT}", "the cell list")
    assert int(count.split()[0]) == len(ids), count
    flags_calls = page.wait_for_responses(r"/api/v1/editor/[^/]+/flags\?", "the cell flags")
    assert all(status == 200 for status, _ in flags_calls), flags_calls
    # Quantified; edited and saved by the tests above (when they ran), so then out of date: no QC rejections.
    note = page.eval("document.querySelector('[data-testid=\"cell-list-note\"]')?.innerText ?? ''")
    assert note == "" or "out of date" in note or "older than this mask" in note, note
    flagged = int(count.split("·")[1].split()[0])
    # Flagged first: the top `flagged` rows carry flags (outliers, or QC-rejected border cells), the rest none.
    sort = ("(v) => { const s = document.querySelector('.cell-list select'); s.value = v;"
            " s.dispatchEvent(new Event('change', {bubbles: true})); }")
    page.eval(f"({sort})('flag')")
    page.wait_for("(() => { const r = [...document.querySelectorAll('.cell-list .row')];"
                  f" const k = {flagged}; return r.length > 0 && r.every((row, i) =>"
                  " row.classList.contains('flagged') === (i < k) && (i >= k || row.querySelector('.flags').innerText.length > 0)); })()",
                  "flagged cells first, with their flags as text")
    page.eval(f"({sort})('id')")

    # Tab on the image with nothing selected moves focus: no trap.
    page.eval("document.querySelector('.editor-canvas canvas').focus()")
    assert not _key_on_focus(page, "Tab", "Tab"), "nothing selected: Tab is the browser's"
    # A cell picked in the list: Tab on the image starts cell stepping (said aloud) and steps in list order.
    page.eval(f"document.querySelector('.cell-list [data-id=\"{int(ids[0])}\"]').click()")
    page.wait_for(f"{SELECTED_ROWS}.length === 1 && {SELECTED_ROWS}[0] === {int(ids[0])}", "the first cell selected")
    page.eval("document.querySelector('.editor-canvas canvas').focus()")
    assert _key_on_focus(page, "Tab", "Tab"), "Tab with a cell selected steps"
    page.wait_for(f"{SELECTED_ROWS}[0] === {int(ids[1])}", "the next cell")
    page.wait_for("document.querySelector('[data-testid=\"canvas-hints\"]').dataset.stepping === 'on'", "the stepping hint")
    assert "Cell stepping on" in page.eval("document.querySelector('[data-testid=\"stepping-status\"]').innerText")
    page.wait_for(f"(() => {{ const v = window.__cqEditor.viewport(); return v.cx === {_bbox_centre(labels, int(ids[1]))[0]}"
                  f" && v.cy === {_bbox_centre(labels, int(ids[1]))[1]}; }})()", "centred on it")
    assert _key_on_focus(page, "Tab", "Tab", shift=True)
    assert _key_on_focus(page, "Tab", "Tab", shift=True)
    page.wait_for(f"{SELECTED_ROWS}[0] === {int(ids[-1])}", "Shift+Tab to wrap to the last cell")
    page.wait_for(f"(() => {{ const v = window.__cqEditor.viewport(); return v.cx === {_bbox_centre(labels, int(ids[-1]))[0]}"
                  f" && v.cy === {_bbox_centre(labels, int(ids[-1]))[1]}; }})()", "centred on the last cell")
    assert page.eval("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)")
    # Esc ends cell stepping (the selection stays), and Tab moves focus again; F6 is never taken by the
    # editor: it is the app's next-region key (spec 13), so it takes focus off the image (no trap).
    assert _key_on_focus(page, "F6", "F6"), "F6 goes to the app's region cycling"
    page.wait_for("!document.activeElement?.closest('.editor-canvas')", "F6 to move focus off the image")
    assert page.eval("document.querySelector('[data-testid=\"canvas-hints\"]').dataset.stepping") == "on"
    page.eval("document.querySelector('.editor-canvas canvas').focus()")
    assert _key_on_focus(page, "Escape", "Escape")
    page.wait_for("document.querySelector('[data-testid=\"stepping-status\"]').innerText"
                  ".startsWith('Cell stepping off')", "the off announcement")
    assert page.eval(f"{SELECTED_ROWS}[0]") == int(ids[-1])

    # Sorted by area (smallest first): Tab from the last id goes to the next cell in that order.
    page.eval(f"({sort})('area')")
    by_area = [int(i) for i, _ in sorted(zip(ids, areas), key=lambda p: (p[1], p[0]))]
    want = by_area[(by_area.index(int(ids[-1])) + 1) % len(by_area)]
    page.eval("document.querySelector('.cell-list [role=listbox]').focus()")
    assert _key_on_focus(page, "ArrowDown", "ArrowDown"), "the arrows step in the list"
    page.wait_for(f"{SELECTED_ROWS}[0] === {want}", "the next cell by area")

    # Only flagged: just the flagged rows are listed.
    page.eval("document.querySelector('.cell-list input[type=checkbox]').click()")
    page.wait_for("[...document.querySelectorAll('.cell-list .row')].every(r => r.classList.contains('flagged'))",
                  "only flagged rows")
    page.eval("document.querySelector('.cell-list input[type=checkbox]').click()")

    # Tab on a toolbar button moves focus as usual, in the sort selector and in the list too.
    page.eval("document.querySelector('.cell-list [role=listbox]').focus()")
    assert not _key_on_focus(page, "Tab", "Tab")
    page.eval("document.querySelector('.editor-toolbar button').focus()")
    assert not _key_on_focus(page, "Tab", "Tab")
    page.eval("document.querySelector('.cell-list select').focus()")
    assert not _key_on_focus(page, "Tab", "Tab")

    # Ctrl+]: the next condition's first image; Ctrl+[: back.
    conditions = page.eval("[...document.querySelector('select.sidebar-select').options].map(o => o.value).filter(Boolean)")
    assert len(conditions) == 2 and conditions[0] == condition, conditions
    handle = page.eval("window.__cqEditor.info().handle")
    page.eval("window.__cqPerf.marks.length = 0")
    _key(page, "]", "BracketRight", ctrl=True)
    page.wait_for(f"document.querySelector('select.sidebar-select').value === {json.dumps(conditions[1])}",
                  "the next condition")
    page.wait_for(f"window.__cqEditor.info() && window.__cqEditor.info().handle !== {handle}"
                  " && window.__cqPerf.marks.some(m => m.name === 'tiles-complete')", "its first image", timeout=120)
    assert not page.eval("window.__cqEditor.info().preview")
    page.wait_for(f"/^\\d+ cells · \\d+ flagged$/.test({CELL_COUNT})", "its cell list")
    _key(page, "]", "BracketRight")  # its only image: nothing past it
    _key(page, "[", "BracketLeft", ctrl=True)
    page.wait_for(f"document.querySelector('select.sidebar-select').value === {json.dumps(condition)}",
                  "back to the first condition")
    page.wait_for("document.querySelector('button.thumb-card.selected')", "its image chosen again")
    assert page.console_errors() == []


def _open_experiment_of(page, folder: Path, n: int):
    """Like _open_experiment, for a folder of `n` image sets."""
    page.wait_for("(() => { const a = document.querySelector('a[href=\"/experiment\"]'); a?.click(); return !!a; })()",
                  "the experiment link")
    box = "input[placeholder^='Select experiment folder']"
    page.wait_for(f"document.querySelector({json.dumps(box)})", "the experiment page")
    page.fill(box, str(folder))
    page.eval(f"document.querySelector({json.dumps(box)}).dispatchEvent(new KeyboardEvent('keydown', {{key: 'Enter', bubbles: true}}))")
    page.wait_for(f"/Total\\s+{n}\\/{n}/.test(document.body.innerText)", f"the scan of {n} image sets", timeout=90)


def test_editor_steps_to_a_preloaded_neighbour(app, dataset):
    """In a condition of three images, the open image's next neighbour is opened as a preview with its
    fit-level tiles once the image is drawn; `]` then opens it as a full store on the same handle (upgraded
    in place), drawn complete quickly; `[` goes back. Only next / previous images are preloaded."""
    page = app.page
    # Run on its own (-k), nothing has signed in yet: do the first-run setup here (no analysis is needed).
    page.wait_for("document.querySelector('a[href=\"/experiment\"]')"
                  " || document.querySelector('h2.form-title')?.innerText.includes('Create the administrator account')",
                  "the app or its first-run setup", timeout=90)
    if not page.eval("!!document.querySelector('a[href=\"/experiment\"]')"):
        _create_admin(page)
    sources = sorted(d for d in dataset.iterdir() if d.is_dir() and any(d.glob("*.tif*")))[:2]
    folder = app.root / "nav data" / "three images"  # a copy, in a path with spaces
    # plate A: three image sets (copies of one); plate B: one.
    for plate, source, copies in (("plate A", sources[0], 3), ("plate B", sources[-1], 1)):
        files = sorted(source.glob("*.tif*"))
        first = CHANNEL_SUFFIX.sub("", files[0].name)
        (folder / plate).mkdir(parents=True)
        base = Path(first).stem  # "img1" of img1_w1.tif
        for k in range(1, copies + 1):
            for f in files:
                if CHANNEL_SUFFIX.sub("", f.name) == first:
                    assert f.name.startswith(base), (f.name, base)
                    shutil.copy2(f, folder / plate / (f"field{k}" + f.name[len(base):]))
    _open_experiment_of(page, folder, 4)

    page.eval("localStorage.setItem('cq.perf', '1')")
    page.eval("window.__cqPerf && (window.__cqPerf.marks.length = 0)")
    page.eval("document.querySelector('a[href=\"/editor\"]').click()")
    page.wait_for("document.querySelector('select.sidebar-select')", "the editor page")
    page.eval("(() => { const s = document.querySelector('select.sidebar-select'); s.value = s.options[1].value;"
              " s.dispatchEvent(new Event('change', {bubbles: true})); })()")
    page.wait_for("document.querySelectorAll('button.thumb-card').length === 3", "the three thumbnails")
    page.events.clear()
    page.click_text("button.thumb-card", "field1")
    page.wait_for("window.__cqPerf.marks.some(m => m.name === 'tiles-complete')", "field 1 drawn", timeout=120)
    # Its only neighbour, field2, opens as a preview: two stores, never three.
    _wait_stores(page, 2, "field1 and the preview of field2")
    # The preview is there already: opening it again (as a preview) adds no store and gives its handle.
    sid = page.eval("decodeURIComponent(new URL(document.querySelector('button.thumb-card img').src).pathname"
                    ".split('/images/')[1].split('/')[0])")  # the session id, from the thumbnail's URL
    probe = page.eval("window.__TAURI_INTERNALS__.invoke('editor_open', {req: {session_id: %s,"
                      " condition: document.querySelector('select.sidebar-select').value,"
                      " base_name: 'field2', kind: 'cell', preview: true}})" % json.dumps(sid))
    assert probe["preview"] is True and probe["editable"] is False, probe
    assert _open_stores(page) == 2, "the preview existed"

    # `]`: field2 opens as a full store on the preview's handle (upgraded in place), from its tiles.
    page.eval("window.__cqPerf.marks.length = 0; window.__cqT0 = performance.now()")
    page.eval("document.querySelector('.editor-canvas canvas').focus()")
    _key(page, "]", "BracketRight")
    page.wait_for("window.__cqPerf.marks.some(m => m.name === 'tiles-complete')", "field 2 drawn", timeout=60)
    latency = page.eval("window.__cqPerf.marks.find(m => m.name === 'tiles-complete').ms - window.__cqT0")
    info = page.eval("window.__cqEditor.info()")
    assert info["handle"] == probe["handle"] and info["preview"] is False, (info, probe)
    assert page.eval("document.querySelector('button.thumb-card.selected .thumb-label').innerText.trim()") == "field2"
    print(f"] to field 2 drawn complete: {latency:.0f} ms")
    assert latency < 1500, f"the preloaded neighbour took {latency:.0f} ms to draw"

    # Now both neighbours are previews (field1 and field3): three stores at most.
    _wait_stores(page, 3, "field2 with its previews field1 and field3")
    page.eval("window.__cqPerf.marks.length = 0")
    _key(page, "[", "BracketLeft")
    page.wait_for("window.__cqPerf.marks.some(m => m.name === 'tiles-complete')"
                  " && document.querySelector('button.thumb-card.selected .thumb-label').innerText.trim() === 'field1'",
                  "back to field 1", timeout=60)
    _key(page, "[", "BracketLeft")  # the first image: nothing before it
    time.sleep(1)
    assert page.eval("document.querySelector('button.thumb-card.selected .thumb-label').innerText.trim()") == "field1"
    assert _open_stores(page) <= 2, "field3 is no longer a neighbour: closed"
    # Leaving the editor closes the image and the previews.
    page.eval("document.querySelector('a[href=\"/experiment\"]').click()")
    page.wait_for("!window.__cqEditor", "the editor to close", timeout=20)
    end = time.monotonic() + 20
    while _open_stores(page) and time.monotonic() < end:
        time.sleep(0.25)
    assert _open_stores(page) == 0, "a store was left open"
    assert page.console_errors() == []


def _mouse_on_canvas(page, kind: str, dx: float = 0.0):
    """A real mouse event (CDP input) at the canvas centre, `dx` CSS pixels to the right."""
    x, y = page.eval("(() => { const r = document.querySelector('.editor-canvas canvas').getBoundingClientRect();"
                     " return [r.left + r.width / 2, r.top + r.height / 2]; })()")
    # `buttons` says the left button is held from the press to the release: a move without it reads as a
    # lost press (the editor ends the stroke, as after Alt+Tab).
    page.call("Input.dispatchMouseEvent", type=kind, x=x + dx, y=y, button="left", clickCount=1,
              buttons=0 if kind == "mouseReleased" else 1)


def test_editor_refuses_to_leave_mid_stroke_and_leaves_a_failing_save_to_its_journal(app, dataset):
    """Mid-stroke, `]` is refused with a toast and the image stays. With the mask held open (every save
    fails), `]` leaves, and the status area says the edits are kept in the recovery journal; once the
    mask is free the save goes through and the notice goes."""
    import numpy as np
    import tifffile

    page = app.page
    page.wait_for("document.querySelector('a[href=\"/experiment\"]')"
                  " || document.querySelector('h2.form-title')?.innerText.includes('Create the administrator account')",
                  "the app or its first-run setup", timeout=90)
    if not page.eval("!!document.querySelector('a[href=\"/experiment\"]')"):
        _create_admin(page)
    sources = sorted(d for d in dataset.iterdir() if d.is_dir() and any(d.glob("*.tif*")))[:2]
    folder = app.root / "leave data" / "two plates"  # a copy, in a path with spaces
    for plate, source, copies in (("plate A", sources[0], 2), ("plate B", sources[-1], 1)):
        files = sorted(source.glob("*.tif*"))
        first = CHANNEL_SUFFIX.sub("", files[0].name)
        base = Path(first).stem
        (folder / plate).mkdir(parents=True)
        for k in range(1, copies + 1):
            for f in files:
                if CHANNEL_SUFFIX.sub("", f.name) == first:
                    shutil.copy2(f, folder / plate / (f"field{k}" + f.name[len(base):]))
    # field1 has a saved mask (one cell), so a save has a file to replace.
    shape = tifffile.imread(next((folder / "plate A").glob("field1*.tif*"))).shape
    mask_file = folder.parent / f"{folder.name}_output" / "masks" / "plate A" / "field1_masks.npy"
    mask_file.parent.mkdir(parents=True)
    cell = np.zeros(shape, np.int32)
    cell[10:40, 10:40] = 1
    np.save(mask_file, cell)
    _open_experiment_of(page, folder, 3)

    page.eval("localStorage.setItem('cq.perf', '1')")
    page.eval("window.__cqPerf && (window.__cqPerf.marks.length = 0)")
    page.eval("document.querySelector('a[href=\"/editor\"]').click()")
    page.wait_for("document.querySelector('select.sidebar-select')", "the editor page")
    page.eval("(() => { const s = document.querySelector('select.sidebar-select'); s.value = s.options[1].value;"
              " s.dispatchEvent(new Event('change', {bubbles: true})); })()")
    page.wait_for("document.querySelectorAll('button.thumb-card').length === 2", "the two thumbnails")
    page.events.clear()
    page.click_text("button.thumb-card", "field1")
    page.wait_for("window.__cqPerf.marks.some(m => m.name === 'tiles-complete')", "field1 drawn", timeout=120)
    page.wait_for("/\\d+ cells/.test(document.querySelector('.editor-toolbar').innerText)", "the cell scan")
    handle = page.eval("window.__cqEditor.info().handle")
    selected = "document.querySelector('button.thumb-card.selected .thumb-label').innerText.trim()"

    # Mid-stroke: refused (while brushing, PgDn is the next-image key; ] sizes the brush).
    _press(page, "b", "KeyB")
    _mouse_on_canvas(page, "mousePressed")
    try:
        _mouse_on_canvas(page, "mouseMoved", 15)
        _key(page, "PageDown", "PageDown")
        try:
            page.wait_for(f"document.body.innerText.includes({json.dumps('Finish the stroke or shape first')})",
                          "the refusal toast", timeout=10)
        except AssertionError as e:
            # Say what the editor saw: its presses (down / up / cancel, and the gesture then) and whether
            # the window had the focus (a blur ends a stroke).
            raise AssertionError(f"{e}; focus {page.eval('document.hasFocus()')}; image"
                                 f" {page.eval(selected)!r}; presses"
                                 f" {page.eval('JSON.stringify((window.__cqPerf?.presses ?? []).slice(-6))')}") from None
        time.sleep(0.5)
        assert page.eval(selected) == "field1" and page.eval("window.__cqEditor.info().handle") == handle
    finally:
        # Released whatever happened: a press left down would turn every later test's click into a drag.
        _mouse_on_canvas(page, "mouseReleased", 15)
    page.wait_for(f"{SAVE_STATE} === 'saved'", "the stroke saved", timeout=30)

    # A failing save: the mask is held open, so the engine cannot replace it.
    holder = open(mask_file, "rb")  # noqa: SIM115 (released in the finally)
    try:
        _mouse_on_canvas(page, "mousePressed", -40)
        _mouse_on_canvas(page, "mouseMoved", -25)
        _mouse_on_canvas(page, "mouseReleased", -25)
        page.wait_for(f"{SAVE_STATE} === 'error'", "the save to fail while the mask is held", timeout=30)
        _press(page, "b", "KeyB")  # the brush down: ] is image navigation again
        _key(page, "]", "BracketRight")
        page.wait_for(f"{selected} === 'field2' && window.__cqEditor.info()"
                      f" && window.__cqEditor.info().handle !== {handle}", "field2 opened", timeout=60)
        notice = page.wait_for("document.querySelector('[data-testid=\"nav-notice\"]')?.innerText",
                               "the status about field1", timeout=20)
        assert "plate A/field1 is not saved yet" in notice and "kept in the recovery journal" in notice, notice
    finally:
        holder.close()
    # Free again: the retry saves it, and the notice goes.
    page.wait_for("!document.querySelector('[data-testid=\"nav-notice\"]')", "the retried save", timeout=120)
    saved = np.load(mask_file)
    assert (saved > 0).sum() > (cell > 0).sum(), "both strokes are in the mask file"
    page.eval("document.querySelector('a[href=\"/experiment\"]').click()")
    page.wait_for("!window.__cqEditor", "the editor to close", timeout=20)


def _open_experiment(page, folder: Path):
    # Polled: a page that has just signed in may still be between documents.
    page.wait_for("(() => { const a = document.querySelector('a[href=\"/experiment\"]'); a?.click(); return !!a; })()",
                  "the experiment link")
    box = "input[placeholder^='Select experiment folder']"
    page.wait_for(f"document.querySelector({json.dumps(box)})", "the experiment page")
    page.fill(box, str(folder))
    seen = len(page.events)
    page.eval(f"document.querySelector({json.dumps(box)}).dispatchEvent(new KeyboardEvent('keydown', {{key: 'Enter', bubbles: true}}))")
    # The page may still show the previous scan of this folder ("Total 2/2"): wait for this scan's own
    # answer, so that nothing goes on with the session it replaces.
    end = time.monotonic() + 90
    while not any(e.get("method") == "Network.responseReceived" and e["params"].get("type") != "Preflight"
                  and re.search(r"/experiments/scan$", e["params"]["response"]["url"]) for e in page.events[seen:]):
        assert time.monotonic() < end, "no answer to the scan within 90 s"
        page.pump(0.25)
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
    # The editor page's notice says it too, offers to take it back, and has nothing else to tell.
    notice = "document.querySelector('[data-testid=\"journal-notice\"]')"
    page.wait_for(f"{notice} && {notice}.innerText.includes('Recovered 1 unsaved edit(s)')"
                  f" && {notice}.innerText.includes('Undo recovered edits')", "the recovery notice", timeout=30)
    assert "only" not in page.eval(f"{notice}.querySelector('.text').innerText"), "no other login's edits"
    assert _rust_pick(page, x, y) == 0, "the deleted cell is still deleted"
    page.wait_for("(async () => (await window.__cqEditor.pick(%f, %f)) === 0)()" % _screen_point(page, x, y),
                  "the webview to show the recovered edit", timeout=30)
    # The recovered edit saves like any other.
    page.wait_for(f"{SAVE_STATE} === 'saved'", "the recovered edit to be saved", timeout=30)
    after = np.load(mask_file)
    assert after.dtype == before.dtype and np.array_equal(after, np.where(before == cell, 0, before))
    assert _journal_records(journal) == 0, "the journal is emptied by the save"
    # "Undo recovered edits" takes it back in one step, and that saves too.
    page.eval(f"[...{notice}.querySelectorAll('button')].find(b => b.innerText.includes('Undo recovered edits')).click()")
    page.wait_for(f"!{notice} || !{notice}.innerText.includes('Undo recovered edits')", "the action to end", timeout=30)
    assert _rust_pick(page, x, y) == cell, "the recovered delete is undone"
    page.wait_for(f"{SAVE_STATE} === 'saved'", "the undo to be saved", timeout=30)
    deadline = time.monotonic() + 30
    while not np.array_equal(np.load(mask_file), before) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert np.array_equal(np.load(mask_file), before), "the file is as before the kill"
    assert page.console_errors() == []


# ── Task 15: end-to-end round trips, view-only, crash recovery, software rendering ───────────────────────

HOLDER_CHILD = Path(__file__).with_name("project_holder_child.py")
ROUND_TRIP: dict = {}  # what test_delete_cell_round_trips_to_disk did, for the tests after it


def _engine_has_route(router: str, suffix: str) -> bool:
    """The engine on this branch serves a route ending `suffix` (features merged from other branches)."""
    module = importlib.import_module(f"cellquant.api.routers.{router}")
    return any(getattr(r, "path", "").endswith(suffix) for r in module.router.routes)


def _feature_skip(router: str, suffix: str, task: str, branch: str):
    if not _engine_has_route(router, suffix):
        pytest.skip(f"needs {task} (the engine's {router} route .../{suffix.lstrip('/')}; branch {branch}), not merged here")


def _largest_cell(labels) -> tuple[int, int, int]:
    """The largest cell's id and an image point (x, y) inside it: its centroid when that lies in the cell
    (the brief's click point), else its innermost pixel."""
    import numpy as np
    from scipy import ndimage as ndi

    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    cell = int(ids[counts.argmax()])
    cy, cx = (int(round(v)) for v in ndi.center_of_mass(labels == cell))
    if labels[cy, cx] != cell:
        cy, cx = (int(v) for v in np.unravel_index(ndi.distance_transform_edt(labels == cell).argmax(), labels.shape))
    return cell, cx, cy


def _delete_and_save(page, mask_file: Path) -> tuple:
    """Centre the largest cell (__cqEditor.setViewport), click it, Delete, Ctrl+S, and wait for the file to
    hold exactly that and the indicator to say Saved. Returns (cell, labels before)."""
    import numpy as np

    page.wait_for(f"['saved', 'clean', undefined].includes({SAVE_STATE})", "nothing left to save", timeout=60)
    before = np.load(mask_file)
    cell, x, y = _largest_cell(before)
    page.eval("window.__cqEditor.setViewport({cx: %f, cy: %f})" % (x + 0.5, y + 0.5))
    page.wait_for("(() => { const v = window.__cqEditor.viewport(); return Math.abs(v.cx - %f) < 1 && Math.abs(v.cy - %f) < 1; })()"
                  % (x + 0.5, y + 0.5), "the cell centred")
    _click_image(page, x, y)
    page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "the cell selected")
    assert _rust_pick(page, x, y) == cell
    _key(page, "Delete", "Delete")
    _key(page, "s", "KeyS", ctrl=True)
    after = _wait_for_mask(page, mask_file, np.where(before == cell, 0, before), "the delete, saved", timeout=60)
    assert page.eval("document.querySelector('.save-indicator').innerText.trim()") == "Saved"
    assert after.dtype == before.dtype and cell not in np.unique(after)
    return cell, before


def test_delete_cell_round_trips_to_disk(app, project):
    """The largest cell deleted and saved: the mask file lacks exactly that id, every other pixel as it was."""
    page = app.page
    # No new scan here: the test before left the project open, and a scan right after leaving the editor
    # replaces the session the left image's RoiSet request still names (a 404 in the console).
    page.events.clear()
    condition, base = _open_first_image(page)
    mask_file = project.output / "masks" / condition / f"{base}_masks.npy"
    cell, before = _delete_and_save(page, mask_file)
    ROUND_TRIP.update(condition=condition, base=base, cell=cell, before=before, mask_file=mask_file)
    assert not list(mask_file.parent.glob(".*.cq-*.tmp")), "no temp file left behind"
    assert page.console_errors() == []


def test_undo_round_trips_to_disk(app, project):
    """Ctrl+Z after the saved delete, saved again: the file equals the original."""
    import numpy as np

    if not ROUND_TRIP:
        pytest.skip("needs test_delete_cell_round_trips_to_disk first")
    page = app.page
    _key(page, "z", "KeyZ", ctrl=True)
    _key(page, "s", "KeyS", ctrl=True)
    after = _wait_for_mask(page, ROUND_TRIP["mask_file"], ROUND_TRIP["before"], "the undo, saved", timeout=60)
    assert page.eval("document.querySelector('.save-indicator').innerText.trim()") == "Saved"
    assert after.dtype == ROUND_TRIP["before"].dtype and np.array_equal(after, ROUND_TRIP["before"])
    assert page.console_errors() == []


def _marks(page, name: str) -> int:
    return page.eval(f"window.__cqPerf.marks.filter(m => m.name === {json.dumps(name)}).length")


def _wait_mark(page, name: str, before: int, what: str, timeout: float = 30):
    """Until the editor has drawn one more `name` edit than `before` (its perf mark: the edit applied and shown)."""
    page.wait_for(f"window.__cqPerf.marks.filter(m => m.name === {json.dumps(name)}).length > {before}", what, timeout=timeout)


def _inner_point(labels, cell: int) -> tuple[int, int]:
    """(x, y) of the cell's pixel farthest from its edge."""
    import numpy as np
    from scipy import ndimage as ndi

    y, x = np.unravel_index(ndi.distance_transform_edt(labels == cell).argmax(), labels.shape)
    return int(x), int(y)


def test_every_edit_tool_undoes_redoes_and_saves(app, project):
    """Grow, shrink, split, draw a new cell and erase, each one undo entry, on the analysed copy: the saved
    file holds each edit and nothing outside the cells it touched; undoing all five saves the original;
    redoing all five saves the edited labels again (then they are undone for the tests after this one)."""
    import numpy as np
    from scipy import ndimage as ndi

    page = app.page
    page.events.clear()
    condition, base = _open_first_image(page)
    mask_file = project.output / "masks" / condition / f"{base}_masks.npy"
    page.wait_for(f"['saved', 'clean', undefined].includes({SAVE_STATE})", "nothing left to save", timeout=60)
    before = np.load(mask_file)
    ids, counts = np.unique(before[before > 0], return_counts=True)
    grown, split, shrunk, erased = (int(v) for v in ids[np.argsort(-counts)][:4])
    boxes = dict(zip(range(1, int(before.max()) + 1), ndi.find_objects(before)))
    h, w = before.shape
    spot = next(((y, x) for y in range(16, h - 40, 6) for x in range(16, w - 40, 6)
                 if not before[y - 6:y + 30, x - 6:x + 30].any()), None)
    assert spot is not None, "no empty 36 px square for a new cell"
    new_id = int(before.max()) + 1  # the split's new part takes this one; the drawn cell the next
    fit = page.eval("window.__cqEditor.viewport()")
    edits = 0
    applied = [0]  # edits in effect now, for the cleanup

    def select(cell):
        _key(page, "Escape", "Escape")
        _click_image(page, *_inner_point(before, cell))
        page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", f"cell {cell} selected")

    try:
        # Grow one cell and shrink another (keys on the selection).
        for cell, key, code, name in ((grown, "+", "Equal", "grow"), (shrunk, "-", "Minus", "shrink")):
            select(cell)
            n = _marks(page, name)
            _key(page, key, code)
            _wait_mark(page, name, n, name)
            edits += 1
            applied[0] += 1
        _key(page, "Escape", "Escape")
        # Split: a horizontal line through the cell's inner point, from outside it to outside it.
        x, y = _inner_point(before, split)
        sl = boxes[split]
        _key(page, "s", "KeyS")
        page.wait_for("document.querySelector('[data-tool=\"split\"]')?.classList.contains('active')", "the split tool")
        n = _marks(page, "split")
        _drag_image(page, [(xx, y) for xx in range(max(0, sl[1].start - 4), min(w, sl[1].stop + 4))])
        _wait_mark(page, "split", n, "the split")
        edits += 1
        applied[0] += 1
        _key(page, "s", "KeyS")
        # Draw: click a hexagon's corners in the empty square (zoomed in: at fit its corners would be a few
        # screen pixels apart), Enter closes it.
        y0, x0 = spot
        page.eval("window.__cqEditor.setViewport({cx: %f, cy: %f, zoom: 4})" % (x0 + 12, y0 + 12))
        _key(page, "d", "KeyD")
        page.wait_for("document.querySelector('[data-tool=\"draw\"]')?.classList.contains('active')", "the draw tool")
        n = _marks(page, "add_polygon")
        for a in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            cx, cy = _client_point(page, x0 + 12 + 10 * np.cos(a), y0 + 12 + 10 * np.sin(a))
            for kind in ("mousePressed", "mouseReleased"):
                page.call("Input.dispatchMouseEvent", type=kind, x=cx, y=cy, button="left", buttons=1 if kind == "mousePressed" else 0,
                          clickCount=1)
            time.sleep(0.55)  # not a double click
        _key(page, "Enter", "Enter")
        _wait_mark(page, "add_polygon", n, "the drawn cell")
        edits += 1
        applied[0] += 1
        _key(page, "d", "KeyD")
        # Erase: one stroke across a cell through its inner point.
        x, y = _inner_point(before, erased)
        page.eval("window.__cqEditor.setViewport({cx: %f, cy: %f, zoom: 2})" % (x + 0.5, y + 0.5))
        _key(page, "e", "KeyE")
        page.wait_for("document.querySelector('[data-tool=\"erase\"]')?.classList.contains('active')", "the eraser")
        _drag_image(page, [(x - 6 + i, y) for i in range(13)])
        page.wait_for(f"(async () => (await window.__TAURI_INTERNALS__.invoke('editor_pick', {{handle: window.__cqEditor.info().handle,"
                      f" x: {x}, y: {y}}})) === 0)()", "the erase in Rust", timeout=20)
        edits += 1
        applied[0] += 1
        _key(page, "e", "KeyE")

        _key(page, "s", "KeyS", ctrl=True)
        page.wait_for(f"{SAVE_STATE} === 'saved'", "the edits saved", timeout=60)
        edited = np.load(mask_file)
        assert edited.dtype == before.dtype and edited.shape == before.shape
        assert (edited == grown).sum() > (before == grown).sum(), "grown"
        assert (edited == shrunk).sum() < (before == shrunk).sum(), "shrunk"
        parts = set(np.unique(edited[before == split]).tolist()) - {0}
        assert len(parts) >= 2, f"split: the cell's pixels now carry {parts}"
        drawn = set(np.unique(edited[y0:y0 + 25, x0:x0 + 25]).tolist()) - {0}
        assert len(drawn) == 1 and drawn.pop() >= new_id, f"the drawn cell, one id above the original largest: {drawn}"
        assert (edited[y0:y0 + 25, x0:x0 + 25] > 0).sum() > 100, "the drawn cell's area"
        assert edited[y, x] == 0 and (edited == erased).sum() < (before == erased).sum(), "erased"
        touched = np.zeros(before.shape, bool)
        for cell in (grown, shrunk, split, erased):
            touched |= ndi.binary_dilation(before == cell, iterations=3)
        touched[y0 - 4:y0 + 30, x0 - 4:x0 + 30] = True
        assert not (edited != before)[~touched].any(), "nothing changed outside the cells the tools touched"

        for name, key, code, expected, what in (("undo", "z", "KeyZ", before, "every edit undone"),
                                                ("redo", "y", "KeyY", edited, "every edit redone")):
            for _ in range(edits):
                n = _marks(page, name)
                _key(page, key, code, ctrl=True)
                _wait_mark(page, name, n, name)
                applied[0] += -1 if name == "undo" else 1
            _key(page, "s", "KeyS", ctrl=True)
            _wait_for_mask(page, mask_file, expected, what, timeout=60)
    finally:
        # Every tool put down, and back to the original for the tests after this one, however far this got.
        for tool, key, code in (("split", "s", "KeyS"), ("draw", "d", "KeyD"), ("erase", "e", "KeyE")):
            if page.eval(f"!!document.querySelector('[data-tool=\"{tool}\"]')?.classList.contains('active')"):
                _key(page, "Escape", "Escape")
                _key(page, key, code)
        page.eval("window.__cqEditor.setViewport({cx: %f, cy: %f, zoom: %f})" % (fit["cx"], fit["cy"], fit["zoom"]))
        for _ in range(applied[0]):
            n = _marks(page, "undo")
            _key(page, "z", "KeyZ", ctrl=True)
            _wait_mark(page, "undo", n, "a cleanup undo")
        _key(page, "s", "KeyS", ctrl=True)
    _wait_for_mask(page, mask_file, before, "the original again", timeout=60)
    assert page.console_errors() == []


def test_leaving_the_image_writes_its_roiset(app, project):
    """Delete and save, then leave the image (Ctrl+]: each condition of the copy has one image, so `]` has
    nowhere to go): `<base>_RoiSet.zip` beside the mask has one entry per cell left, none for the deleted id."""
    import zipfile

    import numpy as np

    _feature_skip("editor", "/roiset", "Task 12 (RoiSet.zip beside the mask)", "origin/desktop/imagej")
    page = app.page
    page.events.clear()
    condition, base = _open_first_image(page)
    mask_file = project.output / "masks" / condition / f"{base}_masks.npy"
    cell, before = _delete_and_save(page, mask_file)
    n_cells = len(np.unique(before[before > 0]))
    roiset = mask_file.with_name(f"{base}_RoiSet.zip")
    page.eval("document.querySelector('.editor-canvas canvas').focus()")
    _key(page, "]", "BracketRight", ctrl=True)
    end = time.monotonic() + 120
    while time.monotonic() < end and not (roiset.is_file() and zipfile.is_zipfile(roiset)
                                          and len(zipfile.ZipFile(roiset).namelist()) == n_cells - 1):
        time.sleep(0.5)
    assert roiset.is_file(), f"no {roiset.name} after leaving the image"
    names = zipfile.ZipFile(roiset).namelist()
    assert len(names) == n_cells - 1, (len(names), n_cells)
    assert not [n for n in names if Path(n).stem == f"Cell_{cell}"], f"Cell_{cell} is still in the RoiSet"
    # Back to the first condition, and the delete undone (and saved) for the tests after this one.
    _key(page, "[", "BracketLeft", ctrl=True)
    page.wait_for(f"document.querySelector('select.sidebar-select').value === {json.dumps(condition)}", "back")
    page.wait_for("window.__cqEditor && window.__cqEditor.info()", "the image again", timeout=60)
    _key(page, "z", "KeyZ", ctrl=True)
    _wait_for_mask(page, mask_file, before, "the undo, saved", timeout=60)


def test_quantification_reads_the_edited_mask(app, project):
    """A cell deleted in the quantified copy: the Results page says it is out of date; Update recomputes
    that image from the edited file (the deleted CellID is gone for that ImageSet, and the manifest holds
    the saved mask's size and mtime_ns)."""
    import pandas as pd

    _feature_skip("editor", "/stale", "Task 10 (stale banner and partial update)", "origin/desktop/resegment-guard")
    page = app.page
    page.events.clear()
    condition, base = _open_first_image(page)
    mask_file = project.output / "masks" / condition / f"{base}_masks.npy"
    cell, _ = _delete_and_save(page, mask_file)
    parquet = project.output / "results" / "ctcf_results.parquet"
    before = parquet.stat().st_mtime_ns
    page.eval("document.querySelector('a[href=\"/results\"]').click()")
    # The Results page's own banner: the editor's stays in the DOM for a moment after leaving the Edit
    # workspace, and its going away is not the update finishing.
    banner = "document.querySelector('[data-workspace=\"results\"] [data-testid=\"stale-banner\"]')"
    page.wait_for(f"!!{banner} && /edited since/.test({banner}.innerText)", "the out-of-date banner", timeout=60)
    page.eval(f"{banner}.querySelector('button.stale-update').click()")
    page.wait_for(f"!{banner}", "the update to finish and the banner to go", timeout=600)
    assert parquet.stat().st_mtime_ns != before, "the update rewrote the results"
    results = pd.read_parquet(parquet)
    rows = results[(results["Condition"] == condition) & (results["ImageSet"] == base)]
    assert len(rows) > 0 and cell not in set(rows["CellID"].astype(int)), f"CellID {cell} is still in {condition}/{base}"
    manifest = json.loads((project.output / "results" / "per_image" / "manifest.json").read_text(encoding="utf-8"))
    fp, st = manifest["images"][condition][base]["mask_fp"], os.stat(mask_file)  # layout: tasks/frames.py
    assert (fp["size"], fp["mtime_ns"]) == (st.st_size, st.st_mtime_ns), "the rows were computed from the edited file"
    assert page.console_errors() == []


def test_view_only_project_refuses_edits(app, project, dataset):
    """A second copy, locked by another engine (a holder child): opened view-only, with the badge naming the
    holder; Delete changes nothing, and nothing of the editor's appears in that output folder."""
    import numpy as np

    page = app.page
    folder = app.root / "held data" / "test dataset"  # a copy, in a path with spaces
    assert copy_subset(dataset, folder) == 2
    output = folder.parent / f"{folder.name}_output"
    shutil.copytree(project.output / "masks", output / "masks",
                    ignore=shutil.ignore_patterns(".edits", ".*.tmp", "*_RoiSet.zip"))
    mask_file = sorted(m for m in (output / "masks").glob("*/*_masks.npy")
                       if not m.name.endswith(("_nuclear_masks.npy", "_video_masks.npy")))[0]
    condition, base = mask_file.parent.name, mask_file.name[: -len("_masks.npy")]
    before_files = {p.relative_to(output) for p in output.rglob("*")}
    holder = subprocess.Popen([sys.executable, str(HOLDER_CHILD), str(output), "lab-colleague", "900"],
                              stdout=subprocess.PIPE, text=True,
                              env=dict(os.environ, PYTHONPATH=str(PROJECT / "src")))
    try:
        assert holder.stdout.readline().strip() == "ready"
        assert page.open_project(folder) == 2
        info = page.open_editor(condition, base)
        assert info["editable"] is False
        page.wait_for("/\\d+ cells/.test(document.querySelector('.editor-toolbar').innerText)", "the cell scan")
        badge = page.wait_for("document.querySelector('.view-only')?.innerText", "the view-only badge")
        assert badge == "View only — this project is open in another CellQuant window (lab-colleague)"
        mtime = mask_file.stat().st_mtime_ns
        labels = np.load(mask_file)
        cell, x, y = _largest_cell(labels)
        page.eval("window.__cqEditor.setViewport({cx: %f, cy: %f})" % (x + 0.5, y + 0.5))
        _click_image(page, x, y)
        _key(page, "Delete", "Delete")
        page.wait_for("document.body.innerText.includes('This mask is view-only')", "the refusal toast", timeout=10)
        time.sleep(4)  # longer than the autosave's idle delay
        assert mask_file.stat().st_mtime_ns == mtime
        assert _rust_pick(page, x, y) == cell
        new = {p.relative_to(output) for p in output.rglob("*")} - before_files
        written = [p for p in new if p.suffix == ".tmp" or ".edits" in p.parts or p.name.endswith("_RoiSet.zip")
                   or p.as_posix() == "editor/state.json"]
        assert written == [], f"the view-only window wrote {written} (all new files: {sorted(map(str, new))})"
    finally:
        holder.kill()
        holder.wait(timeout=30)
    _open_experiment(page, project.folder)  # the analysed project again, for the tests after this one


def test_unsaved_edit_survives_a_crash(app, project, fresh_app):
    """Delete a cell and kill the app within 0.5 s (before the autosave): a fresh launch opening the same
    image says it recovered the edit, and after Saved the id is gone on disk."""
    import numpy as np

    page = app.page
    _open_experiment(page, project.folder)
    page.events.clear()
    condition, base = _open_first_image(page)
    mask_file = project.output / "masks" / condition / f"{base}_masks.npy"
    page.wait_for(f"['saved', 'clean', undefined].includes({SAVE_STATE})", "nothing left to save", timeout=60)
    before = np.load(mask_file)
    cell, x, y = _largest_cell(before)
    page.eval("window.__cqEditor.setViewport({cx: %f, cy: %f})" % (x + 0.5, y + 0.5))
    _click_image(page, x, y)
    page.wait_for("/1 selected/.test(document.querySelector('.editor-toolbar').innerText)", "the cell selected")
    _key(page, "Delete", "Delete")
    t = time.monotonic()
    page.wait_for(f"(async () => (await window.__TAURI_INTERNALS__.invoke('editor_pick', {{handle: window.__cqEditor.info().handle,"
                  f" x: {x}, y: {y}}})) === 0)()", "the delete in Rust", timeout=5)
    app.kill()
    assert app.killed_at - t < 0.5, f"killed {app.killed_at - t:.2f} s after the delete"
    assert np.array_equal(np.load(mask_file), before), "the kill came before any save"

    fresh = fresh_app()
    page = fresh.page
    assert page.open_project(project.folder) == 2
    page.open_editor(condition, base)
    toast = f"Recovered 1 unsaved edit(s) on {condition}/{base}"
    page.wait_for(f"document.body.innerText.includes({json.dumps(toast)})", "the recovery toast", timeout=60)
    _wait_for_mask(page, mask_file, np.where(before == cell, 0, before), "the recovered edit, saved", timeout=60)
    assert cell not in np.unique(np.load(mask_file))
    # The recovered delete undone and saved, for the tests after this one.
    _key(page, "z", "KeyZ", ctrl=True)
    _wait_for_mask(page, mask_file, before, "the undo, saved", timeout=60)


def test_editor_works_with_software_rendering(app, project, fresh_app):
    """Review Focus 5: WebView2 without the GPU (as over remote desktop) still draws upright, picks and
    saves an edit."""
    fresh = fresh_app(browser_args=["--disable-gpu"])
    page = fresh.page
    assert page.open_project(project.folder) == 2
    page.eval("localStorage.setItem('cq.perf', '1')")
    page.events.clear()
    condition, base = _open_first_image(page)
    renderer = page.eval("window.__cqEditor.rendererName()")
    assert re.search(r"SwiftShader|WARP|Basic Render", renderer), renderer
    _check_upright(page, project, condition, base)
    mask_file = project.output / "masks" / condition / f"{base}_masks.npy"
    cell, before = _delete_and_save(page, mask_file)
    _key(page, "z", "KeyZ", ctrl=True)
    _key(page, "s", "KeyS", ctrl=True)
    _wait_for_mask(page, mask_file, before, "the undo, saved", timeout=60)
    assert page.console_errors() == []


def test_killing_the_app_takes_the_engine_with_it(app):
    engine = [p for p in app.engine_processes() if p.name().lower().startswith("python")]
    assert engine, f"no engine process under CellQuant.exe: {app.engine_processes()}"
    app.root_proc.kill()  # only the shell: the engine must follow by itself
    gone, alive = psutil.wait_procs(engine, timeout=3)
    assert not alive, f"engine still running 3 s after the app was killed: {alive}"
    assert len(gone) == len(engine)

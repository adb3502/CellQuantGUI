# CellQuant Desktop — Phase 2 (ROI Editor) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A GPU-drawn ROI editor in the desktop app where lab members move between cells, images and conditions, edit cell, nuclear and video-ROI masks (tracked time-lapse masks view-only), undo, and have every edit saved to the existing mask files without perceptible delay, with crash recovery, ImageJ round-trip and quantification that is flagged stale and updated from the edited masks.

**Architecture:** The Python engine turns each displayed plane into a tiled, multi-resolution pyramid in the per-user cache and answers "what is this image, which mask file, may it be edited". The Rust core owns the label image as a tiled store read from the mask `.npy`, applies every interactive edit, keeps per-tile undo diffs and an on-disk journal, and saves by writing a temp file that the engine commits atomically under the project lock. The webview draws image and label tiles with WebGL2 shaders and talks to the Rust core over Tauri binary IPC; it never receives a file path and never reads masks from the engine.

**Tech Stack:** Rust stable (Tauri 2 commands with `tauri::ipc::Response`, std positioned file reads, `crc32fast` — the only new crate), WebGL2, SvelteKit 2 / Svelte 5, vitest, Python 3.12 with the engine's existing numpy / tifffile / scikit-image / scipy / pandas, pytest, the Phase 1 CDP smoke harness.

**Spec:** `docs/superpowers/specs/2026-12-01-desktop-app-design.md` — this plan implements §7 phase 2: §6.5 (all of it), §6.1 image/mask stores and ROI I/O, §9a (editable masks, remote desktop, image size), §10 #3–#6 and #13, §11 (per-user cache, read-only windows). Phase 1 plan `docs/superpowers/plans/2026-12-02-desktop-shell.md` is the house style and the base; its final review (`.superpowers/sdd/2026-12-02-desktop-shell/final-review.md`) finding F4 makes per-cell editing the lab cut-over gate.

## Architecture decisions

Each line is the one approach chosen and why.

- **Rendering: WebGL2 in the webview.** The spec fixes drawing in the webview canvas, including over remote desktop, where WebView2 falls back to SwiftShader, which still provides WebGL2. WebGPU is not reliably available in that fallback. Each 512×512 tile is its own texture:
  - Channels are `R16UI`, or `R32F` for float planes. Labels are `R32UI` with a 1-pixel apron copied from neighbouring tiles, so outlines are correct across tile seams.
  - Everything is read with `texelFetch`. Contrast, channel colour and blending, fill, outline, hover, selection and flag dimming are all done in one fragment shader.
  - Label colour is a hash of the id in the shader: HSV with `h = fract(id·0.618034)`, s 0.65, v 0.95, and a TypeScript twin for list swatches. There is no LUT texture to rebuild after edits.
  - Per-id state (selected / flagged / hidden) is an `R8UI` texture indexed by id, updated with `texSubImage2D` for the ids an edit touches.
  - Picking is O(1): the webview keeps the CPU copy of every label tile it uploaded and indexes it at the cursor.
- **Image store: pyramids built by the engine.** A raw tiled pyramid lives on disk in `CELLQUANT_CACHE_DIR/pyramids/<key>/`. The engine builds it with `load_image`, the same function quantification uses, so the plane on screen is the plane that is measured. That holds for multi-page, z-stack and float TIFFs, which a separate Rust TIFF decoder could pick differently. This replaces §6.1's "Rust core decodes TIFFs". The Rust core only reads fixed-offset tiles. Video ROIs use the saved projection `.npy` as their plane.
- **Label store: in Rust, read from the `.npy` with positioned reads.** Tiles are loaded on demand. Coarser levels are made by stride sampling. Clean tiles are LRU-evicted under a memory cap; dirty tiles are pinned. The store never memory-maps, because Windows cannot replace a file that is mapped.
- **Edit model: Rust is authoritative.** Edits are not applied optimistically in the webview. Each edit is one in-process IPC call that returns only the changed rectangles, which are patched into textures with `texSubImage2D`. This keeps one source of truth and stays inside 16 ms, since the IPC call is not a network round trip.
  - Undo and redo keep old and new values per tile rectangle, run-length encoded, for every image for the life of the app.
  - The journal records the same forward diffs.
  - Interactive operations are ported to Rust and pinned to Python reference vectors (§9 option): delete, merge, split by line, draw polygon / freehand, brush and eraser, grow / shrink by 1 px, and click-to-add flood fill.
  - Menu operations run the engine's existing Python code on the saved mask: dilate, erode, smooth, fill holes and clean small, on the selection or all cells. The result comes back as a staged file that Rust applies as one undoable diff. These are the operations §9a lets "take longer and show progress".
- **Saving: autosave with a journal, and the engine as the only committer.**
  - When it saves: on `Ctrl+S`, on leaving an image, after 2 s idle, and on window close.
  - How it writes: Rust writes `<mask dir>/.<file>.cq-<pid>.tmp` in the mask's own dtype (widened only if a new id does not fit). The engine's `POST /editor/{sid}/commit` checks the read-only guard (423) and the file fingerprint the store opened (409), then `os.replace`s it.
  - What a commit does: it reloads the engine's in-memory copy that quantification reads, marks the image stale, logs activity and writes `RoiSet.zip` beside the mask.
  - Format: the mask format and layout are unchanged, so Docker-era projects open as they are and no migration is needed.
- **Keyboard: one `KEYMAP` table owns every shortcut.** Phase 3's `?` sheet will read it. Shortcuts never fire while a text input has focus.
  - From the spec: `Tab` / `Shift+Tab` for cells, `]` / `[` for images (`PgDn` / `PgUp` while a brush is active), `Del`, `M`, `S`, `D`, `B`, `E`, `+` / `-`, `H`, `F`, `1`.
  - Added here: `Ctrl+]` / `Ctrl+[` for conditions, `Alt+1…9` for channels, `O` to cycle outline/fill, `W` for the flood wand.
- **Video ROIs and tracked masks.** Video ROI masks are another editable kind, drawn on their projection, and their staleness path re-extracts traces from the saved masks. Tracked time-lapse masks open through the same canvas with `editable = false`, materialised from engine memory into the per-user cache.
- **View-only.** The engine is the authority. `prepare` returns `editable` (false for read-only sessions and tracked masks) with a reason. The Rust store refuses every edit command before touching a tile and writes no journal or temp file. Commit stays behind the existing 423 guard, and the UI shows a "View only — reason" badge with edit tools disabled.
- **Performance is measured, not asserted by eye.**
  - Rust operation micro-benchmarks run as `#[ignore]` release tests.
  - End-to-end budgets come from a CDP harness that reads `performance.now()` marks the editor records in perf mode: input → frame-submitted, and rAF intervals. Each row of the table below is one assertion.
  - The run is local and opt-in (`CELLQUANT_PERF=1`), at the console of SAINILAB-HPC (§9a).
- **Removed** (Task 13):
  - Frontend: `ImageJViewer`, `MaskEditor`, `ImageViewer`, `MaskOverlay`, the `imjoy-core` and `ol` packages, and the napari launch button.
  - Engine: the napari router and bridge; every old mask/image tile and per-edit endpoint except `masks/.../stats` and `masks/.../render` (used by the segmentation and nellie previews) and `images/.../render|thumbnail`; the negative-row shims; the server tile converter; `EditHistory`.
  - Browser mode shows "The ROI editor is part of the CellQuant desktop app."

**Performance budgets** (2048×2048, 4 channels, ~500 cells unless stated; console of SAINILAB-HPC):

| Action | Budget | Pinned by |
|---|---|---|
| Pan / zoom / contrast / channel toggle | p95 frame interval ≤ 1.25 × idle rAF interval, no frame > 50 ms | T14 `test_pan_zoom_contrast_frame_times` |
| Hover highlight, click select | p95 input→frame < 16 ms | T14 `test_hover_and_select_latency` |
| Delete, merge, brush segment, undo | p95 input→frame < 16 ms; Rust op ≤ 3 ms (brush ≤ 1 ms) | T14 `test_edit_latency_fast_ops`; T4/T7 `perf_*` |
| Split, draw new cell, grow/shrink | p95 input→frame < 50 ms; Rust op ≤ 10 ms | T14 `test_edit_latency_slow_ops`; T7 `perf_*` |
| Next image, neighbours preloaded | p95 key→all fit-level tiles drawn < 150 ms | T14 `test_next_image_latency` |
| Open 16384×16384 × 2 ch, 100k cells, pyramid cached | open→first full frame < 1 s; label bytes ≤ cap | T14 `test_large_image_open_and_memory` |
| Pan / zoom on that large image | as row 1 | T14 `test_large_image_frame_times` |

## Global Constraints

- All work is under `cellquant-v3/` in the worktree `.worktrees/desktop-app`. Never modify `_archive/` or anything in the main checkout.
- Analysis code (`core/quantification/*`, `core/segmentation/cellpose_engine.py`, `core/pipeline.py`) and its defaults are not edited. `tasks/worker.py` changes are limited to what Task 10 names, and a full quantification run on unedited masks must give byte-identical results (G7).
- Mask files keep their format and place: `<output>/masks/<condition>/<base>_masks.npy`, `_nuclear_masks.npy`, `_video_masks.npy`; integer labels, 0 = background, C-order. The dtype read is the dtype written unless a new id does not fit (then `<i4`, or `<u4` above `i32::MAX`).
- Coordinates: Rust and TypeScript use `x` = column, `y` = row, row 0 at the top. Python `mask_utils` uses `(row, col)`. Every boundary that converts says so in its test.
- Tile size is 512 for images and labels. Label tiles carry a 1-pixel apron.
- Every webview→engine request goes through `lib/api/base.ts` / `client.ts` helpers (`apiUrl`, `launchHeaders`, `request`, `engineFetch`). Every Rust→engine request sends `X-CellQuant-Launch` from the supervisor's current `EngineInfo`. ImageJ.JS is never mounted.
- The webview never sends a filesystem path to the Rust editor, except the user-chosen ROI file and Fiji executable from native dialogs. Mask, journal and pyramid paths come from the engine's `prepare` response, which Rust fetches itself.
- Read-only sessions and read-only windows never write inside the project's output folder (§11): no temp file, no journal, no `RoiSet.zip`. Pyramids and staged files always live in the per-user cache (`paths.cache_dir()`, env `CELLQUANT_CACHE_DIR`).
- Dependencies:
  - Python: no new packages.
  - Rust: `crc32fast` only.
  - npm: none added; `imjoy-core` and `ol` are removed.
- Live tests run only on temp copies of datasets. The reference venv is read-only.
- Test commands:
  - Python: `cd cellquant-v3 && PYTHONPATH="$PWD/src" /d/Users/adb/dev/lab-tools/CellQuantGUI/.venv/Scripts/python.exe -m pytest <path> -q`
  - Rust: `cd cellquant-v3/desktop/src-tauri && CELLQUANT_TEST_PYTHON=/d/Users/adb/dev/lab-tools/CellQuantGUI/.venv/Scripts/python.exe cargo test <filter>`
  - Frontend: `cd cellquant-v3/frontend && npm run test && npm run check && npm run build`
  - Existing suites stay green after every task.
- Styling is Phase 3. Use the existing CSS variables and components. Editor UI state lives in `lib/editor/state.ts` stores and in `lib/components/editor/*` components so it can be restyled without touching rendering or IPC.
- Commit after every task with a conventional-commit message ending with the session attribution lines.

## Review Focus

1. **Mask replaced underneath an open editor.** A re-segmentation, or another window after a crash released the lock, rewrites `_masks.npy` while the editor is open. Saving must not silently overwrite either side: commit gets 409, autosave stops, and the person chooses Overwrite or Discard; nothing is lost until they choose. → Task 5 `test_commit_conflict_409_when_mask_changed`, `conflict_stops_retries_and_reports`.
2. **Engine restarts or is unreachable while edits are unsaved.** The edits stay in the store and the journal, the indicator says "Not saved", retries continue, and reopening the project replays them. → Task 6 `engine_down_edits_survive`, `replay_after_crash_restores_edits`.
3. **Images that are not a neat square of tiles.** These are non-square, not a multiple of 512, or larger than any GPU texture. Edge tiles must be cropped, orientation correct, and memory bounded by the cap. → Task 2 `edge_tiles_are_cropped_to_image`, `huge_mask_opens_without_reading_it_all`; Task 1 `test_levels_and_tile_layout` (1300×700).
4. **Edits on tile seams.** A cell spanning 2–4 tiles is deleted or merged, or a brush crosses a seam. Every touched tile and every neighbour's apron must update, or outlines go stale at seams. → Task 4 `delete_cell_spanning_four_tiles_clears_only_it`, `apron_updates_on_edge_edit`.
5. **Remote desktop / software rendering.** When WebView2 runs on SwiftShader, the editor must still draw upright, pick correctly and save edits, even if slower. → Task 15 `test_editor_works_with_software_rendering`.

---

## File Structure

```
cellquant-v3/
  src/cellquant/
    paths.py                         MOD  pyramid_cache_dir(), staged_dir()                          (1, 8)
    editor/__init__.py               NEW
    editor/pyramid.py                NEW  pyramid format v1: build, key, warm, prune                 (1)
    editor/sources.py                NEW  prepare(): manifest per mask kind                          (1)
    editor/commit.py                 NEW  atomic commit, fingerprint, reload, RoiSet trigger         (5, 12)
    editor/state.py                  NEW  editor/state.json: edited + stale                          (5, 10)
    editor/ops.py                    NEW  menu ops (bodies moved from masks.py)                      (8)
    editor/flags.py                  NEW  per-cell QC/outlier flags                                  (9)
    editor/roi_import.py             NEW  decode ROI types, rasterise, stage                         (12)
    api/routers/editor.py            NEW  /editor/{sid}/prepare|commit|op|flags|stale|import-rois
    api/schemas/editor.py            NEW
    api/routers/{quantification,video}.py  MOD  /update                                          (10)
    api/routers/{masks,images}.py    MOD  old endpoints removed                                      (13)
    api/routers/napari.py, core/napari_bridge.py, core/segmentation/edit_history.py,
    tiles/converter.py               DEL                                                             (13)
    tasks/worker.py                  MOD  per-image frames, params, subset update, nuclear, video     (10)
    core/io/roi_export.py            MOD  decoder for all spec ROI types                             (12)
    tiles/thumbnail.py               MOD  imagej_auto_limits() (output of imagej_auto_contrast unchanged) (1)
  desktop/src-tauri/
    Cargo.toml                       MOD  crc32fast                                                  (6)
    src/lib.rs                       MOD  manage EditorHost, register editor_* commands
    src/editor/mod.rs                NEW  EditorHost, commands                                       (2+)
    src/editor/{npy,pyramid,labels,protocol,engine_api}.rs   NEW                                     (2)
    src/editor/{ops,history,stats,rle}.rs                    NEW                                     (4, 7)
    src/editor/{save,journal,raster,fiji}.rs                 NEW                                     (5, 6, 7, 12)
    tests/editor_*.rs, tests/fixtures/editor/*               NEW
  frontend/src/lib/editor/
    core.ts protocol.ts viewport.ts tilecache.ts renderer.ts shaders.ts display.ts
    state.ts keys.ts tools.ts nav.ts perf.ts  (+ *.test.ts)  NEW                                     (3–9)
  frontend/src/lib/components/editor/
    EditorCanvas EditorToolbar ChannelPanel CellList SaveIndicator ViewOnlyBadge StaleBanner .svelte NEW
  frontend/src/routes/editor/+page.svelte          MOD (desktop: new editor; browser: notice)
  frontend/src/routes/{results,video,tracking}/+page.svelte  MOD (banner, deep links)               (10, 11)
  scripts/make_editor_fixtures.py   NEW  Python reference vectors + pyramid fixture (--check)        (1, 7)
  scripts/make_perf_dataset.py      NEW                                                              (14)
  tests/editor/                     NEW  engine tests
  tests/desktop/test_desktop_smoke.py  MOD (3, 15);  tests/desktop/test_editor_perf.py NEW (14)
```

---

### Task 1: Engine — image pyramids and the editor manifest

**Files:**
- Create: `src/cellquant/editor/{__init__,pyramid,sources}.py`, `src/cellquant/api/routers/editor.py`, `src/cellquant/api/schemas/editor.py`, `scripts/make_editor_fixtures.py`, `tests/editor/{__init__,conftest,test_pyramid,test_prepare}.py`, `desktop/src-tauri/tests/fixtures/editor/pyramid_small/` (generated, committed)
- Modify: `src/cellquant/paths.py`, `src/cellquant/api/app.py` (include router; start the cache prune thread), `src/cellquant/tiles/thumbnail.py`

**Interfaces:**
- Consumes: `load_image(path)`, `Session.get_mask_path / get_nuclear_mask_path / get_video_mask_path / get_video_projection_path`, `session.tracked_masks`, `session.read_only`, `session.locked_by`, `get_session` (read-only guard), `paths.cache_dir()`.
- Produces the **pyramid format v1**, read by Rust in Task 2:
  - Directory `pyramid_cache_dir()/<key>/` (`pyramid_cache_dir() = cache_dir()/"pyramids"`).
  - `meta.json` = `{"version":1,"width","height","dtype":"u16"|"f32","tile":512,"levels":[{"width","height","cols","rows"}],"display_min","display_max","source"}`.
  - `L{n}.bin` holds tiles in row-major order (row, then column). Each tile is a full 512×512 little-endian slot, zero-padded past the image edge. Row 0 is the top of the image.
  - Level n+1 is the 2×2 mean of level n, with an odd last row or column replicated. u16 uses `(a+b+c+d+2)//4`; f32 uses the float mean. The last level is the first with `max(w,h) ≤ 512`.
  - `uint16` planes are stored as `u16`; every other dtype `load_image` returns is stored as `f32`.
  - The directory is built as `<key>.tmp-<pid>` and renamed into place. A directory without `meta.json` is ignored.
- Produces `pyramid.py`:
  - `pyramid_key(source: Path, variant: str) -> str`: the first 16 hex characters of sha256 over normcase(abspath), `st_size`, `st_mtime_ns`, `variant` and format version.
  - `ensure_pyramid(source: Path, variant: str, load: Callable[[], np.ndarray]) -> PyramidInfo`, where `PyramidInfo(dir: Path, width: int, height: int, dtype: str, levels: int, display_min: float, display_max: float)`. Display limits come from `imagej_auto_limits`. Each use touches `meta.json`'s mtime.
  - `warm_async(jobs: list[tuple[Path, str, Callable]]) -> None` runs one background worker with deduplication.
  - `prune_pyramid_cache(max_bytes: int) -> int` removes least-recently-used directories, skipping any it cannot delete. It runs once in a daemon thread at app start; the cap is `CELLQUANT_PYRAMID_CACHE_GB` (default 20).
- Produces `tiles/thumbnail.py`: `imagej_auto_limits(img) -> tuple[float, float]`. `imagej_auto_contrast` is re-expressed on top of it with identical output.
- Produces `sources.prepare(session, condition: str, base_name: str, kind: Literal["cell","nuclear","video","tracked"]) -> PrepareResponse` and `GET /api/v1/editor/{session_id}/prepare?condition=&base_name=&kind=`. The endpoint is a sync `def`, so it runs in the threadpool, and a GET, so read-only windows can view. `PrepareResponse`:

  ```
  { width, height, kind, editable: bool, view_only_reason: str|None, available_kinds: list[str],
    mask_path: str, mask_exists: bool, mask_fingerprint: {size, mtime_ns}|None, journal_path: str|None,
    channels: [{name, source_path, dtype, pyramid_dir, levels, display_min, display_max}] }
  ```

  - `cell` and `nuclear`: every channel of the image set in scan order (variant `"plane"`).
  - `video`: one channel `"projection"` from the projection `.npy`. 404 if it is missing.
  - `tracked`: the mask is `cache_root/tracked/<cond>/<base>_tracked.npy`, written from `session.tracked_masks` when missing; 404 without tracking results. It is always `editable=False` with reason `"Tracked time-lapse masks are view-only"`.
  - `editable = not session.read_only and kind != "tracked"`. A read-only session gets reason `f"Read-only — in use by {session.locked_by}"`.
  - `journal_path = <mask dir>/.edits/<mask file name>.cqj` when editable, else `None`.
  - Plane and mask shapes must match, otherwise 422 `"mask and image sizes differ"`.
  - After answering, `warm_async` builds pyramids for the condition's other image sets.
- Produces `scripts/make_editor_fixtures.py [--check]`: writes `pyramid_small/` (a 1300×700 u16 ramp `v = (x + 3*y) % 65536`) plus `README.txt` giving three known pixel values. `--check` regenerates the files into a temp folder and exits 1 on any difference. Task 7 extends the script.

- [ ] **Step 1: Write failing tests** (`tests/editor/conftest.py` provides `tiny_project(tmp_path)`, following the `tmp_project` / `scan` pattern of `tests/desktop/test_project_lock.py`: 2 conditions × 2 image sets × 2 channels of 300×200 u16 TIFFs, cell masks for each image, scanned through `TestClient`. It also provides `holder`, a child process holding the project lock as login `alice`, reusing `tests/desktop/project_holder_child.py`. Later tasks add `tiny_project_quantified` (Task 9: quantified on CPU, no mito markers), `tiny_video_project` and `tiny_project_tracked` (Task 11: 3-frame u16 time-lapse with a saved projection and video mask; tracked masks injected into `session.tracked_masks`)):

```python
def test_levels_and_tile_layout(tmp_path):        # 1300x700 ramp
    info = ensure_pyramid(src, "plane", load); assert info.levels == 3 and meta["levels"][0] == {"width":1300,"height":700,"cols":3,"rows":2}
    assert read_slot(info.dir, level=0, col=2, row=1)[5, 10] == img[512+5, 1024+10]          # x=col, y=row, row 0 on top
def test_mean_downsample_level1(): assert lvl1[3, 4] == (img[6,8]+img[6,9]+img[7,8]+img[7,9]+2)//4
def test_float_image_stored_f32_exact(): ...
def test_key_changes_when_source_changes(): os.utime(src, ns=(...)); assert pyramid_key(src,"plane") != k0
def test_partial_build_is_never_used(): (cache/k).mkdir(); assert ensure_pyramid(...).dir.joinpath("meta.json").exists()
def test_prune_removes_lru_until_under_cap(): ...  # three dirs, oldest touched first goes
def test_imagej_auto_contrast_output_unchanged(): assert np.array_equal(imagej_auto_contrast(img), REFERENCE_uint8)  # reference computed before the refactor and saved in the test
def test_prepare_cell_kind(tiny_project): r = get_prepare(...,"cell"); assert r["editable"] and len(r["channels"]) == 2 and r["journal_path"].endswith(".edits\\" + "A1_masks.npy.cqj")
def test_prepare_read_only_is_view_only_and_writes_nothing_in_output(tiny_project, holder):
    before = snapshot(output); r = get_prepare(...); assert not r["editable"] and "alice" in r["view_only_reason"] and r["journal_path"] is None and snapshot(output) == before
def test_prepare_without_mask_reports_missing(): assert r["mask_exists"] is False and r["mask_fingerprint"] is None
def test_prepare_tracked_is_view_only(): ...
def test_prepare_size_mismatch_is_422(): ...
def test_fixture_files_are_current(): assert subprocess.run([PY, "scripts/make_editor_fixtures.py", "--check"]).returncode == 0
```

- [ ] **Step 2: Run** `pytest tests/editor -q`. Expect failures (`No module named cellquant.editor`).
- [ ] **Step 3: Implement** `paths.pyramid_cache_dir()`, `pyramid.py`, `imagej_auto_limits`, `sources.py`, the router and schemas, and the fixture script. Run the script and commit its output.
- [ ] **Step 4: Run** `tests/editor` and then the whole Python suite. Expect all green.
- [ ] **Step 5: Commit** `feat(engine): image pyramids and the editor manifest endpoint`.

### Task 2: Rust core — label store, pyramid reader, open and tile IPC

**Files:**
- Create: `desktop/src-tauri/src/editor/{mod,npy,pyramid,labels,protocol,engine_api}.rs`, `desktop/src-tauri/tests/editor_read.rs`, `desktop/src-tauri/tests/fixtures/editor/tile_batch.bin` (golden; written by the test on first run, then committed)
- Modify: `desktop/src-tauri/src/lib.rs`. Register the commands the same way Phase 1's commands are registered (handler list plus `build.rs` / capabilities as the repo already does).

**Interfaces:**
- Consumes: the pyramid format v1 and `PrepareResponse` (Task 1); `EngineHost` / supervisor `info() -> EngineInfo { base_url, token, state, .. }` (Phase 1).
- Produces:
  - `npy::read_header(f: &File) -> Result<NpyHeader, EditorError>`, with `NpyHeader { dtype: LabelDtype, width: u32, height: u32, fortran: bool, data_offset: u64 }` and `LabelDtype { U8, U16, I16, I32, U32, I64, U64 }`. Header versions 1.0, 2.0 and 3.0 are supported.
  - `npy::read_rect(f, &hdr, x0, y0, w, h, out: &mut [u32]) -> Result<(), EditorError>` uses `FileExt::seek_read`. A negative value or one above `u32::MAX` gives `Invalid("label value out of range")`.
  - `pyramid::Pyramid::open(dir) -> Result<Pyramid, EditorError>`; `read_tile(level, tx, ty) -> Result<TileData, _>`, where `TileData::{U16(Vec<u16>), F32(Vec<f32>)}` is cropped to the real tile width and height.
  - `labels::LabelStore`:
    - `open(src: Option<(PathBuf, NpyHeader)>, width, height, budget: Arc<MemBudget>)`. `None` means an empty, all-zero mask.
    - `tile(level, tx, ty) -> Arc<LabelTile>`, with `LabelTile { w: u16, h: u16, data: Vec<u32> }` of size `(w+2)·(h+2)` including the apron; the apron is 0 outside the image. Level n samples pixel `(x·2ⁿ, y·2ⁿ)` of level 0.
    - `value_at(x, y) -> u32`.
    - `MemBudget::from_env()` reads `CELLQUANT_EDITOR_MEM_MB` (default 1024) and evicts clean tiles LRU. Dirty tiles are never evicted.
  - `engine_api::EngineApi` (trait, `Send + Sync`): `prepare(&OpenRequest) -> Result<Prepared, EditorError>`. Tasks 5, 8 and 12 add `commit`, `op` and `import_rois`. `HttpEngine` reads the supervisor's current info on every call, sends `X-CellQuant-Launch` and uses a 60 s timeout. It maps 404 → `NotFound`, 409 → `Conflict`, 423 → `ReadOnly(detail)` and connect/timeout → `EngineUnavailable`. Tests use a `FakeEngine`.
  - `EditorError` serialises as `{ "kind": "ViewOnly"|"ReadOnly"|"Conflict"|"EngineUnavailable"|"NotFound"|"Invalid"|"Io", "message": String }`.
  - Tauri commands (heavy work on `spawn_blocking`):
    - `editor_open(req: OpenRequest { session_id, condition, base_name, kind: MaskKind }) -> Result<OpenInfo, EditorError>`. `MaskKind` is serde lowercase `cell|nuclear|video|tracked`. Re-opening the same key returns the same handle. `OpenInfo` is:

      ```
      { handle: u32, width: u32, height: u32, tile: u32, levels: u8, channels: Vec<ChannelInfo { name, dtype, display_min: f64, display_max: f64 }>,
        editable: bool, view_only_reason: Option<String>, available_kinds: Vec<String>, kind: MaskKind, max_id: u32,
        recovered_edits: u32, journal_notice: Option<String> }
      ```

      `recovered_edits` is 0 and `journal_notice` is `None` until Task 6.
    - `editor_tiles(handle, reqs: Vec<TileReq { layer: u8, level: u8, tx: u32, ty: u32 }>) -> tauri::ipc::Response`. Layer 0 is labels; layer `1+i` is channel `i`. Each tile is a 20-byte little-endian header `[layer u8][level u8][dtype u8: 1=u16 2=f32 3=u32][apron u8][tx u32][ty u32][w u16][h u16][len u32]` followed by `len` bytes.
    - `editor_cells(handle) -> CellsInfo { ready: bool, cells: Vec<CellStat { id: u32, area: u64, bbox: [u32; 4] } > }`. The bbox is `x0, y0, x1, y1` with exclusive ends. It is filled by a background scan started at open; first paint never waits for it.
    - `editor_close(handle)` and `editor_mem_stats() -> MemStats { label_bytes, dirty_bytes, cap_bytes, open_stores }`.

- [ ] **Step 1: Failing tests** (`tests/editor_read.rs` plus unit tests in modules):

```rust
#[test] fn npy_reads_all_supported_dtypes_and_fortran_order()   // hand-built headers: <u2, <i4, <i8, |u1, fortran <i4
#[test] fn npy_rejects_negative_labels()
#[test] fn reads_python_pyramid_fixture_upright()               // fixture values from README.txt at (x,y) on levels 0 and 1; 3x2 tiles at L0
#[test] fn edge_tiles_are_cropped_to_image()                    // 1300x700: tile (2,1) is 276x188             (Review Focus 3)
#[test] fn label_tiles_have_correct_apron_across_tile_borders() // apron right col of (0,0) == left col of (1,0)
#[test] fn level_n_samples_level0()
#[test] fn memory_cap_evicts_clean_tiles()                      // cap 8 MB, read 30 tiles of 6000x6000 -> label_bytes <= cap
#[test] fn huge_mask_opens_without_reading_it_all()             // 20000x20000 <i4 npy created with set_len; open + 4 tiles < 500 ms, label_bytes < 16 MB  (Review Focus 3)
#[test] fn tile_batch_matches_golden()                          // encode fixed tiles == tests/fixtures/editor/tile_batch.bin
#[test] fn open_maps_engine_errors()                            // FakeEngine NotFound / EngineUnavailable -> EditorError kinds
#[test] fn reopen_same_key_returns_same_handle()
```

- [ ] **Step 2: Run** `cargo test --test editor_read`. Expect red.
- [ ] **Step 3: Implement** the modules and commands, and wire `EditorHost { stores, engine: Arc<dyn EngineApi>, budget }` into `lib.rs`.
- [ ] **Step 4: Run** `cargo test`. Expect all green, Phase 1 tests included.
- [ ] **Step 5: Commit** `feat(desktop): tiled label store, pyramid reader and editor tile IPC`.

### Task 3: WebGL2 canvas — view, pan/zoom, pick and select (vertical slice)

**Files:**
- Create: `frontend/src/lib/editor/{core,protocol,viewport,tilecache,renderer,shaders,display,state,perf}.ts` with `{protocol,viewport,tilecache,state,display}.test.ts`; `frontend/src/lib/components/editor/{EditorCanvas,EditorToolbar,ChannelPanel,ViewOnlyBadge}.svelte`
- Modify: `frontend/src/routes/editor/+page.svelte`. The desktop branch now uses the new editor; condition select and `ThumbnailGrid` stay; the old whole-image buttons leave the desktop branch and return in Task 8. Also modify `tests/desktop/test_desktop_smoke.py`: replace `test_editor_shows_the_image_and_its_mask_overlay` with `test_editor_canvas_is_upright`.

**Interfaces:**
- Consumes: `editor_open`, `editor_tiles`, `editor_cells`, `editor_close` (Task 2); `isDesktop()`; the `sessionId`, `conditions`, `selectedCondition` and `projectAccess` stores.
- Produces:
  - `core.ts`: `openImage(req: OpenRequest): Promise<OpenInfo>`, `fetchTiles(handle: number, reqs: TileReq[]): Promise<Tile[]>`, `getCells(handle): Promise<CellsInfo>`, `closeImage(handle): Promise<void>`, `memStats(): Promise<MemStats>`. Errors reject as `EditorError { kind, message }`.
  - `protocol.ts`: the types above and `decodeTiles(buf: ArrayBuffer): Tile[]`, where `Tile = { layer, level, tx, ty, w, h, apron: 0|1, data: Uint16Array|Float32Array|Uint32Array }`.
  - `viewport.ts` (pure). `Viewport = { cx, cy, zoom, width, height }`, where `cx, cy` are image pixels at the canvas centre, `zoom` is device pixels per image pixel, and `width, height` are device pixels.
    - Movement: `zoomAt(v, sx, sy, factor)`, `panBy(v, dx, dy)`, `fit(v, imgW, imgH)`, `oneToOne(v)`, `centreOnBox(v, bbox, fill = 0.4, maxZoom = 8)`.
    - Coordinates: `screenToImage(v, sx, sy): [number, number]`, `imageToScreen(v, x, y)`.
    - Tiles: `levelFor(zoom, levels) = clamp(floor(log2(1/zoom)), 0, levels-1)`, `visibleTiles(v, imgW, imgH, tile, level, margin = 1): TileKey[]`.
  - `tilecache.ts`: `class TileCache { constructor(capBytes: number); get(key: string); put(key: string, t: Tile); keys(): string[] }`. Keys are `${layer}:${level}:${tx}:${ty}`. The CPU cap is 512 MB.
  - `renderer.ts`: `class EditorRenderer`.
    - Constructed with `new EditorRenderer(canvas)`. It uses `webgl2` with `antialias: false`; a null context shows "This view needs WebGL2".
    - Data: `setImage(info: OpenInfo)`, `upload(t: Tile)`, `patch(p: LabelPatch)` (Task 4), `setIdFlags(ids: Uint32Array, flags: Uint8Array)`.
    - Display: `setDisplay(d: DisplaySettings)`, `setHover(id: number)`.
    - Frames: `draw(v: Viewport): void`, `capture(): { width: number; height: number; rgba: Uint8Array }`, `destroy()`.
    - Texture rules:
      - `UNPACK_ALIGNMENT = 1`, because edge tiles can have odd widths.
      - Up to 6 channel textures plus labels plus id state are bound per tile draw.
      - A missing tile is drawn from the nearest coarser cached tile.
      - GPU textures are LRU-capped at 384 MB.
  - `display.ts`: `DisplaySettings = { channels: { visible: boolean; color: [number, number, number]; min: number; max: number }[]; showMasks: boolean; maskMode: 'fill'|'outline'|'both'; fillAlpha: number; onlyFlagged: boolean }`, `defaultDisplay(info: OpenInfo)`, `hashColor(id: number): [number, number, number]`.
  - `state.ts`: the writable `editor` store `{ handle, info, tool, selection: Set<number>, hovered, display, viewport, cells, flags, save, viewOnly: string | null }` and the actions `select(id, additive)`, `selectMany(ids)`, `clearSelection()`, `pick(x, y): number`. `pick` reads the level-0 CPU tile if it is cached, else the displayed level's tile.
  - `perf.ts`: when `localStorage['cq.perf'] === '1'`, it installs `window.__cqPerf = { frames: number[], marks: { name: string; ms: number }[] }`, `markInput(name)` → `markFrame()`, and `window.__cqEditor = { pick(sx, sy), capture(), viewport(), setViewport(v), info() }`. Otherwise all of these are no-ops.
  - Interaction in this task:
    - Viewing: wheel zooms to the cursor (×1.25 per notch); `Space`+drag and middle-drag pan; `F` fits; `1` goes to 1:1.
    - Selection: hover highlights; click selects; `Shift+click` adds; left-drag on background box-selects every id present in the cached tiles inside the box; `Esc` clears.
    - Display: `H` toggles masks; `O` cycles fill/outline/both; `Alt+1…9` toggles a channel.
    - `ChannelPanel` gives per-channel visible, colour, min/max, **Auto** (the manifest limits) and **Reset** (the dtype's full range, or the plane's min/max for f32).
  - `ViewOnlyBadge` shows "View only — {reason}" whenever `info.editable` is false.

- [ ] **Step 1: Failing vitest cases:**

```ts
it('decodes the golden tile batch', ...)                     // reads desktop/src-tauri/tests/fixtures/editor/tile_batch.bin
it('zoomAt keeps the image point under the cursor', ...)     // |Δ| < 1e-9
it('fit centres a non-square image', ...)                    // 1300x700 into 800x600 -> zoom 800/1300, cx 650, cy 350
it('screenToImage inverts imageToScreen', ...)
it('levelFor picks the coarser level when zoomed out', () => expect(levelFor(0.3, 5)).toBe(1))
it('visibleTiles at fit lists 3x2 level-0 tiles and never negative indices', ...)
it('tile cache evicts least recently used by bytes', ...)
it('select, shift-add and clear', ...)
it('hashColor is stable', () => expect(hashColor(1)).toEqual(HASH_1))   // HASH_1 computed once from the shader formula and written in the test
```

- [ ] **Step 2: Run** `npm run test`. Expect red.
- [ ] **Step 3: Implement** the modules, shaders, components and page.
- [ ] **Step 4: Run** `npm run test && npm run check && npm run build`. Build the debug exe (`cd desktop && npm run tauri build -- --debug --no-bundle`).
- [ ] **Step 5: Smoke test** `test_editor_canvas_is_upright` on a copy of the test dataset, opening the first image at fit with `cq.perf=1`:
  - Image: capture the frame with masks hidden and channel 0 only. Compute the Pearson r between the capture's luminance (cropped to the image rectangle and resized) and the image downsampled to the same size. Compute it again for vertical and horizontal flips. Assert `r_upright > 0.5` and `r_upright - max(r_flipV, r_flipH) > 0.3`.
  - Labels: capture with masks in fill mode and channels off. Assert the IoU of non-black pixels against `labels > 0` is `≥ 0.9` upright and `≥ flipped + 0.2`.
  - Run `pytest tests/desktop/test_desktop_smoke.py -m slow -q -k "upright or analysis"`. Expect pass.
- [ ] **Step 6: Commit** `feat(frontend): WebGL2 editor canvas with pan, zoom, pick and select`.

### Task 4: Edit core — delete, merge, undo/redo, tile patches, view-only refusal

**Files:**
- Create: `desktop/src-tauri/src/editor/{ops,history,stats,rle}.rs`, `desktop/src-tauri/tests/editor_edit.rs`, `desktop/src-tauri/tests/fixtures/editor/edit_result.bin` (golden), `frontend/src/lib/editor/{keys,keys.test}.ts`
- Modify: `editor/{mod,labels,protocol}.rs` (dirty tracking, copy-on-write `Arc` tiles); `frontend/src/lib/editor/{core,protocol,state,renderer}.ts`, `protocol.test.ts`, `state.test.ts`; `EditorCanvas.svelte`, `EditorToolbar.svelte` (Delete, Merge, Undo, Redo)

**Interfaces:**
- Consumes: `LabelStore`, `CellStat`, the handle registry (Task 2); `EditorRenderer`, `state` (Task 3).
- Produces:
  - `EditOp`, a serde enum with `#[serde(tag = "op", rename_all = "snake_case")]`. This task adds `Delete { ids: Vec<u32> }` and `Merge { ids: Vec<u32> }`. Merge relabels to the minimum id, like `mask_utils.merge_cells`; fewer than 2 ids is a no-op.
  - Commands `editor_edit(handle, op: EditOp)`, `editor_undo(handle)` and `editor_redo(handle)`, each returning `tauri::ipc::Response` with an **EditResult**:
    - Framing: `[u32 json_len][json]`, then patches, each `[u32 tx][u32 ty][u16 x][u16 y][u16 w][u16 h][u32 × w·h]` in apron-tile coordinates.
    - JSON: `{ edit_id: u64, label: string, changed: CellStat[], removed: number[], max_id: number, dirty: boolean, coarse_invalid: [level, tx, ty][], message: string|null }`.
    - An empty undo or redo returns `edit_id: 0` and no patches.
    - A store with `editable = false` returns `EditorError::ViewOnly(reason)` before any tile is touched.
  - Operations visit only tiles that intersect the target cells' bboxes from `stats::CellStats`, and never scan the whole image. Patches also cover a neighbour tile's apron when a changed pixel lies on a tile edge.
  - `history`: one history per store key `(session_id, condition, base_name, kind)`, held by `EditorHost` for the app's lifetime so it survives `editor_close` and reopening. It is unbounded. Each entry is a list of per-tile rectangle diffs with old and new values encoded by `rle::encode(&[u32]) -> Vec<(u32, u32)>` / `rle::decode`. A new edit clears redo.
  - `stats::CellStats` updates area and bbox incrementally. A shrinking cell's bbox is recomputed inside its old bbox only.
  - `keys.ts`: `KEYMAP: readonly KeyBinding[]` (`{ keys: string; action: EditorAction; when?: 'brush' | 'not-brush'; label: string }`) and `actionFor(e: KeyboardEvent, ctx: { tool: Tool; typing: boolean }): EditorAction | null`. It returns null when focus is in an input, textarea, select or contenteditable element. This task binds `Delete`/`Backspace` → `delete`, `M` → `merge`, `Ctrl+Z` → `undo`, and `Ctrl+Y`/`Ctrl+Shift+Z` → `redo`, and moves Task 3's keys into `KEYMAP`.
  - `core.ts`: `edit(handle, op: EditOp): Promise<EditResult>`, `undo(handle)`, `redo(handle)`. `decodeEditResult(buf: ArrayBuffer): EditResult`, where `EditResult = { meta, patches: LabelPatch[] }` and `LabelPatch = { tx, ty, x, y, w, h, data: Uint32Array }`.
  - Applying a result: `renderer.patch` for each patch, updating both the texture and the CPU tile; drop and refetch the visible `coarse_invalid` tiles; update `cells`. After a merge the selection is the merged id; after a delete it is empty.
  - View-only UI: edit buttons are disabled, and the first edit shortcut shows the toast "This mask is view-only — {reason}".

- [ ] **Step 1: Failing tests:**

```rust
#[test] fn delete_cell_spanning_four_tiles_clears_only_it()   // patches cover the 4 tiles and neighbour aprons      (Review Focus 4)
#[test] fn apron_updates_on_edge_edit()                       // delete a cell touching x=511: tile (1,0) apron col 0 is 0 (Review Focus 4)
#[test] fn merge_relabels_to_min_id()
#[test] fn undo_redo_restore_exact_labels()                   // 50 random deletes/merges; undo all == original; redo all == final
#[test] fn new_edit_clears_redo()
#[test] fn view_only_store_refuses_edit_without_change()
#[test] fn history_survives_close_and_reopen()
#[test] fn edit_result_matches_golden()
#[test] #[ignore] fn perf_delete_merge_undo_2048()            // --release: 2048², 500 cells; p95 delete, merge(2), undo <= 3 ms
```

```ts
it('decodes the golden edit result', ...)
it('Del deletes, M merges, Ctrl+Z undoes, Ctrl+Y redoes', ...)
it('no action while typing in an input', ...)
it('applying an edit result updates cells and selection', ...)
```

- [ ] **Step 2: Run** `cargo test --test editor_edit` and `npm run test`. Expect red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the Rust and frontend suites (green), plus `cargo test --release --test editor_edit -- --ignored perf_` (green).
- [ ] **Step 5: Commit** `feat(editor): per-cell delete and merge with tile-diff undo/redo`.

### Task 5: Saving — atomic commit, autosave, dtype round-trip (lab cut-over gate)

After this task the desktop editor has per-cell select, delete, merge, undo and save, which is what F4 requires. Cut-over itself stays at the end of Phase 2 (F4 ruling).

**Files:**
- Create: `src/cellquant/editor/{commit,state}.py`, `tests/editor/test_commit.py`, `desktop/src-tauri/src/editor/save.rs`, `desktop/src-tauri/tests/editor_save.rs`, `frontend/src/lib/components/editor/SaveIndicator.svelte`
- Modify: `api/routers/editor.py`, `api/schemas/editor.py`, `editor/{mod,engine_api}.rs`, `frontend/src/lib/editor/{core,state}.ts`, `frontend/src/lib/desktop.ts` (`onExitRequested`), `frontend/src/lib/desktop.test.ts`, editor page (save on leaving an image, `Ctrl+S` in `KEYMAP`)

**Interfaces:**
- Consumes: `prepare` fingerprints and journal paths (Task 1), `LabelStore` dirty tiles (Task 4), `get_session` 423 guard, `log_activity`, `get_current_login()`.
- Produces (engine):
  - `POST /api/v1/editor/{session_id}/commit` (sync def). Body `CommitRequest { condition, base_name, kind: "cell"|"nuclear"|"video", tmp_name: str, base_fingerprint: Fingerprint|None, force: bool = False }`, where `Fingerprint = { size: int, mtime_ns: int }`. Response `CommitResponse { fingerprint, n_cells, saved_at }`.
    - Read-only session → 423 from the existing guard; the file is untouched.
    - `tmp_name` must match `^\.[^\\/:]+\.cq-\d+\.tmp$` and exist in the target's own folder, otherwise 400.
    - Unless `force` is set: the target exists and its fingerprint differs from `base_fingerprint`, or `base_fingerprint` is `None` but the target now exists → 409 `{"detail": "The mask was changed outside the editor since it was opened", "current": Fingerprint}`.
    - On success: `os.replace(tmp, target)`. For `cell`, set `session.masks[cond][base] = np.load(target)`; for `video`, set `session.video_masks[...]`; `nuclear` holds nothing in memory. Delete `cache_root/renders/<cond>/<base>`, call `state.mark_saved(...)`, and `log_activity` `"mask_edit"` with `{condition, base_name, kind, n_cells}`.
  - `editor/state.py`:
    - `load_state(session) -> EditorState` and `mark_saved(session, kind, condition, base_name, login)`.
    - Both use `<output>/editor/state.json`: `{"version":1,"edited":{kind:{cond:{base:{"by","at"}}}},"stale":{...same...}}`.
    - Writes are atomic (temp file plus `os.replace`) under a module lock. Read-only sessions never write it. Task 10 adds the stale logic.
- Produces (Rust):
  - `save::write_npy(snapshot: &StoreSnapshot, dtype: LabelDtype, path: &Path) -> Result<(), EditorError>`.
    - Writes a C-order v1.0 header padded to a multiple of 64 and streams by row band of tiles.
    - Calls `sync_all` before returning.
    - The dtype is the source's own if `max_id` fits; otherwise `<i4`, or `<u4` above `i32::MAX`. A store that started empty writes `<i4`.
  - `EngineApi::commit(&CommitRequest) -> Result<Committed, EditorError>`.
  - Autosave rules:
    - When: a dirty store saves 2 s after its last edit; `editor_save(handle) -> Result<SaveStatus, EditorError>` saves now; `editor_close` saves first.
    - Concurrency: a save snapshots the tile `Arc`s, so edits continue during it.
    - Failure: a failed save keeps the store dirty and retries after 2, 4, 8 … 60 s. A `Conflict` stops retries.
    - Cleanup: on open, `.<name>.cq-<pid>.tmp` files whose pid is not alive are deleted.
  - Event `editor://save`: `SaveEvent { handle, state: "clean"|"dirty"|"saving"|"saved"|"error"|"conflict", message: Option<String>, saved_at: Option<String> }`.
  - `editor_resolve_conflict(handle, choice: "overwrite"|"discard")`. `overwrite` commits with `force = true`. `discard` reloads from disk, keeping this image's history only up to the open.
  - `editor_flush_all() -> FlushReport { saved: u32, failed: Vec<String> }`.
- Produces (frontend):
  - `core.ts`: `save(handle)`, `flushAll()`, `resolveConflict(handle, choice)`, `onSaveEvent(cb): Promise<UnlistenFn>`.
  - `SaveIndicator` is always visible. Its states are "Saved", "Saving…", "Unsaved changes" and "Not saved — {message}" with **Retry**. A conflict opens a dialog: "This mask was changed outside the editor (for example re-segmented) since you opened it." with **Keep my edits (overwrite)** and **Discard my edits**.
  - `onExitRequested` calls `editor_flush_all()` with a 3 s cap before the existing cleanup. The F3 running-job confirmation keeps its place: the person's decision comes first, then the flush.

- [ ] **Step 1: Failing tests:**

```python
def test_commit_replaces_mask_atomically_and_reloads_session(tiny_project): ...  # session.masks[c][b] equals tmp content; no tmp left
def test_commit_read_only_is_423_and_file_untouched(tiny_project, holder): ...
def test_commit_conflict_409_when_mask_changed(tiny_project): ...                # np.save over the mask after prepare        (Review Focus 1)
def test_commit_force_overwrites(tiny_project): ...
def test_commit_rejects_tmp_outside_mask_folder(tiny_project):
    for bad in ("..\\x.cq-1.tmp", "C:\\x.cq-1.tmp", "x.npy"): assert commit(tmp_name=bad).status_code == 400
def test_commit_logs_activity_and_marks_edited(tiny_project): ...
def test_commit_invalidates_render_cache(tiny_project): ...
```

```rust
#[test] fn written_npy_loads_in_python_with_source_dtype()      // sources <u2, <i4, <i8 -> same dtype; np.load equals store
#[test] fn u16_source_widens_when_new_id_exceeds_65535()       // -> <i4
#[test] fn save_during_edit_writes_a_consistent_snapshot()
#[test] fn autosave_after_two_seconds_idle()                   // injected clock
#[test] fn failed_commit_keeps_dirty_and_retries()             // FakeEngine: EngineUnavailable, then Ok
#[test] fn conflict_stops_retries_and_reports()                // FakeEngine: Conflict -> SaveEvent "conflict", no further calls   (Review Focus 1)
#[test] fn stale_tmp_from_dead_pid_removed_on_open()
#[test] fn view_only_store_never_writes_tmp()
```

```ts
it('SaveIndicator shows each state', ...)
it('exit flushes editor saves before closing', ...)
```

- [ ] **Step 2: Run** the three suites. Expect red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the three suites (green). Then a live check with `tauri dev` on a temp copy: delete a cell, wait for "Saved", and confirm with `np.load` that the id is gone.
- [ ] **Step 5: Commit** `feat(editor): autosave through an atomic engine commit`.

### Task 6: Journal and crash recovery

**Files:**
- Create: `desktop/src-tauri/src/editor/journal.rs`, `desktop/src-tauri/tests/editor_journal.rs`
- Modify: `Cargo.toml` (`crc32fast`, needed for torn-write detection: tiny, no dependencies), `editor/{mod,save}.rs`, editor page (recovery toast and notice banner; on a change or clear of `sessionId`, call `flushAll()` and then close every handle)

**Interfaces:**
- Consumes: `journal_path` and fingerprint (Task 1), history diffs (Task 4), the commit lifecycle (Task 5).
- Produces:
  - Journal file at `journal_path`, written only for editable stores.
    - It starts with the magic `CQJ1`, then `[u32 header_len]` and a JSON header `{version:1, fingerprint, width, height, kind, login, created}`.
    - Records follow, each `[u32 len][u32 crc32(payload)][payload]`. The payload is `[u64 edit_id][u8 1=apply 2=undo 3=redo]` followed by the forward per-tile diffs (`tx, ty, x, y, w, h`, RLE new values).
  - Writing:
    - A record is written (`write_all`) before the edit command returns.
    - A writer thread calls `sync_data` at most every 100 ms.
    - After a successful commit the journal is rewritten empty with the new fingerprint.
  - Opening a store with an existing journal:
    - **Fingerprint matches:** replay records up to the first short or bad-CRC record and truncate the tail there. The store becomes dirty, `OpenInfo.recovered_edits = n`, and autosave runs.
    - **Fingerprint differs:** rename the journal to `<name>.cqj.orphaned-<YYYYMMDD-HHMMSS>` and set `journal_notice = "Unsaved edits made by {login} on {created} could not be applied because the mask has changed since. They were kept in {file}."`.
  - The frontend shows a toast "Recovered {n} unsaved edits" and a persistent `journal_notice` banner.

- [ ] **Step 1: Failing tests:**

```rust
#[test] fn replay_after_crash_restores_edits()          // 20 edits, drop store without save, reopen -> labels equal, recovered_edits == 20   (Review Focus 2)
#[test] fn engine_down_edits_survive()                  // FakeEngine commit EngineUnavailable; drop; reopen -> replayed                     (Review Focus 2)
#[test] fn torn_tail_record_is_ignored()                // last record cut by 3 bytes -> 19 replayed, file truncated
#[test] fn journal_emptied_after_commit()
#[test] fn fingerprint_mismatch_orphans_journal()
#[test] fn undo_and_redo_are_journalled()
#[test] fn read_only_store_writes_no_journal()
#[test] #[ignore] fn perf_journal_append_brush_record() // <= 0.5 ms
```

- [ ] **Step 2–4: Red, implement, green** (Rust and frontend suites).
- [ ] **Step 5: Commit** `feat(editor): edit journal with crash recovery`.

### Task 7: Drawing tools — brush, eraser, draw cell, split, grow/shrink, wand

**Files:**
- Create: `desktop/src-tauri/src/editor/raster.rs`, `desktop/src-tauri/tests/editor_ops_vectors.rs`, `desktop/src-tauri/tests/fixtures/editor/vectors/*` (generated), `frontend/src/lib/editor/{tools,tools.test}.ts`
- Modify: `scripts/make_editor_fixtures.py`; `editor/{ops,mod}.rs`; `keys.ts`; `EditorCanvas.svelte` (brush preview circle, polygon rubber band, split line); `EditorToolbar.svelte`

**Interfaces:**
- Consumes: `EditOp`, history and patches (Task 4), the level-0 channel tiles from the pyramid (Task 2).
- Produces the `EditOp` variants. All points are image coordinates `[x, y]`.
  - `AddPolygon { points: Vec<[f32; 2]> }`. Rasterised exactly like `skimage.draw.polygon(rows, cols, shape)` and written only on background (`add_cell(..., overwrite_existing=False)`). The new id is `max_id + 1`. Fewer than 3 points, or zero pixels, is a no-op with a message.
  - `Brush { stroke_id: u32, points: Vec<[f32; 2]>, radius: f32, label: Option<u32>, erase: bool, overwrite: bool }`.
    - Disks are stamped along each segment at a spacing of at most `radius/2`.
    - Painting with `label = None` uses the id under the first point if it is non-zero, otherwise a new id.
    - Without `overwrite`, painting changes only pixels that are 0 or already that id.
    - Erasing sets pixels to 0: any id, or only `label` when it is given.
    - Ops with the same `stroke_id` form one history entry. `editor_end_stroke(handle, stroke_id)` closes it.
  - `Split { points: Vec<[f32; 2]> }`.
    - The polyline is rasterised 4-connected. For each cell it crosses, the line pixels are removed and the rest is split into 4-connected components.
    - The largest component keeps the id; the others get new ids.
    - Each line pixel goes back to the adjacent component with the most 4-neighbours; ties go to the smaller id.
    - Cells not separated are unchanged. If no cell is split, the message is "The line does not cut any cell in two".
  - `Grow { ids }` / `Shrink { ids }`: one iteration with the cross structuring element. Results are identical to the current engine `dilate` / `erode` endpoints with `cell_ids` and `iterations=1`.
  - `FloodAdd { x: u32, y: u32, threshold: f32, channel: u8 }`: identical to `add_cell_from_click` on that channel's level-0 plane (tolerance `value·threshold`, 4-connectivity, background only, no-op on a cell). The default threshold is 0.3 and the default channel is 0. The search is bounded to 4096×4096 around the click, with the message "Region was larger than 4096 px and was cut off" when that bound is hit.
- Produces `tools.ts`:
  - `type Tool = 'select'|'brush'|'erase'|'draw'|'split'|'wand'` and `createToolController(tool, deps): { down(e), move(e), up(e), key(e), cancel() }`, which emits `EditOp`s.
  - Draw: drag for freehand; click to add vertices; double-click or `Enter` closes; `Esc` cancels.
  - Brush: radius 1–200 px, changed with `[` / `]` in 1 px steps; `Alt` held means overwrite.
- Produces `KEYMAP` entries:
  - Tools: `B` brush, `E` eraser, `D` draw, `S` split, `W` wand.
  - Grow and shrink of the selection: `+` / `=` grow, `-` shrink.
  - While brush or eraser is active, `[` / `]` resize, and image navigation moves to `PgDn` / `PgUp` (the navigation itself is Task 9).
- Fixture script additions: vectors from `mask_utils`.
  - `add_cell` on convex, concave and partly off-image polygons.
  - The router's selected-cell `dilate` / `erode` with `iterations=1`.
  - `add_cell_from_click` on a u16 and an f32 plane.
  - Saved as `.npy` plus `cases.json`, with `(row, col)` converted to `x, y` in the JSON.

- [ ] **Step 1: Failing tests:**

```rust
#[test] fn polygon_matches_skimage_vectors()
#[test] fn grow_shrink_match_engine_vectors()
#[test] fn flood_matches_add_cell_from_click_u16_and_f32()
#[test] fn split_line_across_cell_makes_two_cells_and_keeps_area()
#[test] fn split_line_missing_cells_is_noop_with_message()
#[test] fn brush_stroke_is_one_undo_entry()
#[test] fn brush_does_not_take_pixels_from_other_cells_without_overwrite()
#[test] fn brush_across_tile_seam_patches_both_tiles()
#[test] #[ignore] fn perf_drawing_ops()   // brush segment <= 1 ms; split <= 10 ms; grow/shrink one cell <= 5 ms; 200-point polygon <= 10 ms
```

```ts
it('polygon closes on Enter and cancels on Esc', ...)
it('one drag is one stroke id and ends the stroke on pointerup', ...)
it('[ and ] resize the brush; PgDn is image navigation while brushing', ...)
```

- [ ] **Step 2: Run** `scripts/make_editor_fixtures.py`, then the tests. Expect red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the suites and `--ignored perf_` (green). Confirm `make_editor_fixtures.py --check` passes.
- [ ] **Step 5: Commit** `feat(editor): brush, eraser, draw, split, grow/shrink and wand`.

### Task 8: Menu operations through the engine (dilate, erode, smooth, fill holes, clean small)

**Files:**
- Create: `src/cellquant/editor/ops.py`, `tests/editor/test_ops.py`, `desktop/src-tauri/tests/editor_menu_ops.rs`
- Modify: `api/routers/editor.py`, `api/schemas/editor.py`, `paths.py` (`staged_dir()` = `cache_dir()/"editor-staged"`), `editor/{mod,engine_api}.rs`, `EditorToolbar.svelte` (Mask menu), `core.ts`

**Interfaces:**
- Consumes: the commit lifecycle (Task 5), history (Task 4), `mask_utils`.
- Produces:
  - `ops.apply_op(masks: np.ndarray, op: str, cell_ids: list[int], *, iterations=1, sigma=1.0, max_hole_size=None, min_size=50) -> np.ndarray`. The bodies of today's `masks.py` dilate, erode, smooth, fill-holes and clean-small endpoints move here unchanged, including their selected-cells logic. `fill_holes` with a selection applies to the selected ids only; this is new behaviour, since it has no selection today.
  - `POST /api/v1/editor/{session_id}/op` (sync def). Body `OpRequest { condition, base_name, kind, op, cell_ids, iterations, sigma, max_hole_size, min_size, fingerprint: Fingerprint }`. It reads the committed mask, returns 409 if the fingerprint differs, writes `staged_dir()/<uuid4>.npy` and returns `{ staged_path }`. A read-only session gets 423.
  - Rust `EngineApi::op(&OpRequest) -> Result<Staged { staged_path }, EditorError>`.
  - Rust `editor_run_op(handle, req: MenuOp { op, cell_ids, iterations, sigma, max_hole_size, min_size }) -> Response` (EditResult).
    - A view-only store is refused first.
    - Otherwise it saves (commits), calls `op`, and checks that `staged_path` canonicalises under `<cache_dir>/editor-staged`.
    - It diffs the staged file tile by tile against the store and applies the result as one history entry labelled with the op. Then it deletes the staged file.
  - Frontend:
    - The Mask menu acts on the selection if it is non-empty, otherwise on all cells, and labels which: "(3 selected)" or "(all cells)".
    - Its parameters are iterations, sigma, max hole size and min size, with the current defaults.
    - While the op runs, the menu shows "Working…" and that image's edit actions are disabled.
  - `core.runOp(handle, req): Promise<EditResult>`.

- [ ] **Step 1: Failing tests:**

```python
def test_apply_op_matches_legacy_endpoint_results(tiny_project):  # for each op x {selection, all}: equals the old endpoint's output on the same mask
def test_op_read_only_is_423(tiny_project, holder): ...
def test_op_conflict_409(tiny_project): ...
def test_staged_file_is_in_user_cache_not_output(tiny_project): ...
```

```rust
#[test] fn run_op_applies_staged_diff_as_one_undo()   // FakeEngine returns a staged npy
#[test] fn staged_path_outside_cache_is_rejected()
#[test] fn view_only_refuses_run_op()
```

- [ ] **Step 2: Run** the tests. Expect red.
- [ ] **Step 3: Implement.** Write `test_apply_op_matches_legacy_endpoint_results` first, against the endpoints as they still exist.
- [ ] **Step 4: Run** the suites. Expect green.
- [ ] **Step 5: Commit** `feat(editor): whole-image mask operations as undoable edits`.

### Task 9: Navigation — cell list, flags, Tab, images, conditions, preload

**Files:**
- Create: `src/cellquant/editor/flags.py`, `tests/editor/test_flags.py`, `frontend/src/lib/editor/{nav,nav.test}.ts`, `frontend/src/lib/components/editor/CellList.svelte`
- Modify: `api/routers/editor.py`, `client.ts` (`getCellFlags`), `keys.ts`, `state.ts`, `renderer.ts` (hidden bit for "Only flagged"), editor page

**Interfaces:**
- Consumes: `CellStat` / `editor_cells` (Task 2), `centreOnBox` (Task 3), `openImage` / `closeImage` / `save` (Tasks 3, 5), `conditions` store.
- Produces:
  - `GET /api/v1/editor/{session_id}/flags?condition=&base_name=` → `{ quantified: bool, flags: dict[int, list[str]] }`.
    - The rows are `session.results_df` (or `load_results()`) where `Condition == condition` and `ImageSet == base_name`.
    - Each true `is_outlier_<x>` column adds `"outlier:<x>"`.
    - When the image has results, a mask id with no result row gets `"qc_rejected"`.
  - `nav.ts`:
    - Cells: `type CellSort = 'id'|'area'|'flag'`; `sortCells(cells, sort, flags): CellStat[]`, where `flag` puts flagged first, then sorts by id; `nextCell(order, currentId: number | null, dir: 1 | -1): CellStat | null`, which wraps.
    - Images and conditions: `imageList(conditions, cond): string[]`; `stepImage(conditions, cond, base, dir)` and `stepCondition(conditions, cond, dir)`, both returning `{condition, base} | null`. `stepImage` stays inside the condition without wrapping; `stepCondition` goes to the first image of the next condition that has images.
    - Preload: `neighbours(conditions, cond, base): {condition, base}[]`.
  - Keys:
    - Cells: `Tab` / `Shift+Tab` select the next or previous cell in list order and call `centreOnBox`. Tab's default is prevented only while the editor area has focus.
    - Images: `]` / `[`, or `PgDn` / `PgUp` while brush or eraser is active.
    - Conditions: `Ctrl+]` / `Ctrl+[`, or `Ctrl+PgDn` / `Ctrl+PgUp` while brushing.
  - `CellList` is virtualised. Each row shows a swatch (`hashColor`), id, area and flags. It has a sort selector and an **Only flagged** toggle, which sets the hidden bit to dim the others. Clicking a row selects the cell and centres on it. The header reads "N cells · M flagged".
  - Image switching and preload:
    - On switch: call `save` on the old handle without awaiting it, then `closeImage` once the save settles (history is kept, Task 4); fit the new image; keep the mask kind and display settings.
    - After an image opens: open its two neighbours and fetch their fit-level tiles into the CPU cache.
    - At most current + 2 handles stay open.

- [ ] **Step 1: Failing tests:**

```python
def test_flags_map_outlier_columns(tiny_project_quantified): ...
def test_flags_mark_qc_rejected_cells(tiny_project_quantified): ...
def test_flags_unquantified_image(tiny_project): assert r == {"quantified": False, "flags": {}}
```

```ts
it('sort by flag puts flagged first then by id', ...)
it('nextCell wraps both ways', ...)
it('stepImage returns null at the last image', ...)
it('stepCondition skips conditions without images', ...)
it('Tab is not captured while typing', ...)
```

- [ ] **Step 2–4: Red, implement, green.** Do a live check with `tauri dev`: Tab cycles cells, `]` switches image, and the neighbour image shows instantly.
- [ ] **Step 5: Commit** `feat(editor): cell list, flags and keyboard navigation with preload`.

### Task 10: Staleness, partial update (CTCF and video traces) and the re-segmentation guard

**Files:**
- Create: `tests/editor/test_stale_update.py`, `frontend/src/lib/components/editor/StaleBanner.svelte`
- Modify: `src/cellquant/editor/state.py`, `src/cellquant/tasks/worker.py`, `api/routers/{editor,quantification,video,segmentation}.py`, their schemas (including `SegmentationRequest`), `client.ts`, `routes/results/+page.svelte`, `routes/video/+page.svelte`, `routes/segmentation/+page.svelte` (+ `segmentation.test.ts` for the confirm)

**Interfaces:**
- Consumes: `state.mark_saved` (Task 5), `editor://save` events (Task 5), the journal path rule `<mask dir>/.edits/<mask file>.cqj` (Task 1), the existing task progress UI, the segmentation worker's `skip_existing` reporting path.
- Test fixture: `stub_cellpose` (in `tests/editor/conftest.py`) monkeypatches `CellposeEngine` with a CPU stub that returns a fixed label pattern different from the saved masks, so segmentation runs in tests without a GPU.
- Produces:
  - `state.clear_stale(session, kinds: set[str], items: list[tuple[str, str]] | None, before: datetime)`. `None` means all items. Only entries saved before `before` are removed.
  - `GET /api/v1/editor/{session_id}/stale` → `StaleResponse { ctcf: [{condition, base_name, kinds}], video: [{condition, base_name}], ctcf_update: "partial"|"full"|"unavailable", video_update: "partial"|"unavailable" }`.
    - CTCF is stale when a `cell` or `nuclear` mask is stale.
    - `ctcf_update` is `"partial"` when `results/quant_params.json` and `results/per_image/` both exist, `"full"` when only the params file exists, and `"unavailable"` otherwise.
  - Worker `run_quantification_task(..., only: list[tuple[str, str]] | None = None)`:
    - It writes `results/quant_params.json` at start.
    - For every image it writes its pre-outlier frame to `results/per_image/<cond>/<base>.parquet`, empty frames included.
    - With `only`, it recomputes only those images, builds the combined frame by concatenating every per-image frame in `session.masks` iteration order (the same order as a full run), and runs stages 5 and 6 unchanged.
    - On success, `clear_stale({"cell","nuclear"}, only, before=task_start)`. A full run clears all CTCF entries saved before its start.
  - Nuclear (**controller ruling**): when mito correction is active and `(cond, base)` is in `edited["nuclear"]`, stage 3b reads `get_nuclear_mask_path` instead of running the nuclear model. Unedited images keep byte-identical numbers, pinned by `test_full_quantification_on_unedited_masks_unchanged` and `test_edited_nuclear_mask_used_only_when_edited`.
  - `state.edited_items(session, kinds: set[str]) -> list[tuple[str, str]]`.
  - `state.clear_edited(session, kinds: set[str], items: list[tuple[str, str]])` removes those `edited` entries and deletes each item's journal at `<mask dir>/.edits/<mask file>.cqj`. `stale` entries are left alone, because the new masks make results stale anyway.
  - Re-segmentation guard (**controller ruling**: never silently overwrite hand edits):
    - `SegmentationRequest` gains `edited: Literal["overwrite", "skip"] | None = None`.
    - `POST /api/v1/segmentation/run` computes the images it would segment (respecting `condition` and `skip_existing`) that are in `edited_items(session, {"cell", "nuclear"})`.
    - Some are edited and `edited` is `None` → 409 `{"detail": "edited_masks", "edited_count": n, "edited": [{"condition", "base_name"}]}`. No task is submitted.
    - `"skip"`: the worker passes over those images entirely. Their cell and nuclear masks, edited entries and journals stay untouched. Each is reported as `Skipped {cond}/{base} (edited in the editor)`, the same way `skip_existing` reports.
    - `"overwrite"`: segmentation runs as today, and each image calls `clear_edited(session, {"cell", "nuclear"}, [(cond, base)])` right after its new masks are saved.
    - No edited images → behaviour identical to today, with or without `edited`.
    - Segmentation page: on that 409, show a confirm "{n} image(s) have masks edited by hand." with **Skip edited images** (default, focused) and **Overwrite edits**, then resubmit with the choice. Cancel submits nothing.
    - `client.ts`: `runSegmentation(params & { edited?: 'overwrite' | 'skip' })`, which rejects with `ApiError(409)` carrying `edited_count`.
  - `POST /api/v1/quantification/update` body `{session_id}` → `TaskResponse`.
    - It reuses the saved params with `gpu=` as today, and runs partial or full according to `ctcf_update`.
    - Nothing stale → 409 "Nothing to update".
    - `"unavailable"` → 409 "Run quantification once from the Quantification page; later edits can then be updated here."
  - Worker `run_video_task(..., only=None, use_saved_masks=False)`:
    - It writes `results/video_params.json` and `results/video_per_video/<cond>/<base>_{traces,summary}.parquet`.
    - With `use_saved_masks`, masks come from `get_video_mask_path`; there is no segmentation, and the projection is still computed.
    - With `only`, it recomputes only those videos and concatenates the per-video frames in target order.
  - `POST /api/v1/video/update` → `TaskResponse`; it clears video stale entries.
  - `StaleBanner`:
    - Results page: "{n} image(s) edited since the last quantification — **Update**". The `unavailable` variant has no button and gives the guidance text.
    - Video page: "{n} video ROI set(s) edited since traces were computed — **Update**".
    - It refreshes on mount and on `editor://save` "saved".

- [ ] **Step 1: Failing tests** (CPU only; no Cellpose is needed for quantification without mito markers; mito tests stub `CellposeEngine`):

```python
def test_partial_update_equals_full_run(tiny_project_quantified):     # G7: commit a mask with one cell deleted; update;
    pd.testing.assert_frame_equal(after_update, fresh_full_run_on_same_masks, check_exact=True)  # row order and outlier flags included
def test_update_clears_only_entries_saved_before_task_start(): ...
def test_update_without_params_is_409_with_guidance(): ...
def test_project_without_per_image_frames_gets_full_update(): ...
def test_edited_nuclear_mask_used_only_when_edited(monkeypatch): ...   # stub records segment_single calls: none for edited image, one for others
def test_video_update_equals_full_run_with_saved_masks(): ...
def test_stale_endpoint_on_read_only_session_reads_holder_state(holder): ...
def test_full_quantification_on_unedited_masks_unchanged(): ...       # results equal those from the pre-change worker on the same input (capture before editing worker.py)
# Segmentation-guard setup: commit an edit to c1/A1 and write a nuclear mask and a journal file for it.
def test_segmentation_with_edited_images_requires_a_choice(tiny_project):   # run without `edited`
    r = run_seg(); assert r.status_code == 409 and r.json()["edited_count"] == 1 and r.json()["edited"] == [{"condition": "c1", "base_name": "A1"}]
    assert queue_is_empty()
def test_segmentation_skip_leaves_edited_masks_untouched(tiny_project, stub_cellpose):
    before = mask_bytes("A1"), nuc_bytes("A1"), journal_bytes("A1"); run_seg(edited="skip") and wait
    assert (mask_bytes("A1"), nuc_bytes("A1"), journal_bytes("A1")) == before and ("c1","A1") in edited_items(s, {"cell"}) and mask_changed("A2")
def test_segmentation_overwrite_clears_edited_flag_and_journal(tiny_project, stub_cellpose):
    run_seg(edited="overwrite") and wait
    assert mask_changed("A1") and edited_items(s, {"cell","nuclear"}) == [] and not journal_path("A1").exists()
def test_segmentation_without_edited_images_unchanged(tiny_project, stub_cellpose):
    assert run_seg().status_code == 200   # no `edited` needed; same task params as before
```

```ts
it('segmentation 409 edited_masks opens the confirm with Skip as default', ...)
it('choosing Overwrite resubmits with edited: "overwrite"; Cancel submits nothing', ...)
```

- [ ] **Step 2: Capture the reference** for the last test from the unmodified worker. Then run the tests; expect red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the Python suite (including `tests/desktop/test_baseline_regression.py`) and the frontend suite. Expect green.
- [ ] **Step 5: Commit** `feat(engine): stale results after mask edits, partial update, re-segmentation guard`.

### Task 11: Nuclear masks, video ROIs and tracked masks in the editor

**Files:**
- Create: `tests/editor/test_kinds.py`, `frontend/src/lib/editor/kinds.test.ts`
- Modify: editor page (kind switcher, deep link), `state.ts`, `routes/video/+page.svelte` ("Edit ROIs"), `routes/tracking/+page.svelte` ("View masks"), `api/routers/editor.py` (commit refuses `tracked` with 400)

**Interfaces:**
- Consumes: `prepare(kind)` (Task 1), commit (Task 5), stale paths (Task 10).
- Produces:
  - `type EditorKind = 'cell'|'nuclear'|'video'|'tracked'`.
  - The editor route reads `?condition=&base=&kind=` and opens that image and kind.
  - The kind switcher reads **Cells | Nuclei | Video ROIs | Tracked**. Only `available_kinds` are enabled. Switching saves the current store and opens the same image in the other kind.
  - Video ROIs show the single `projection` channel.
  - Tracked shows the ViewOnlyBadge "Tracked time-lapse masks are view-only".

- [ ] **Step 1: Failing tests:**

```python
def test_video_commit_updates_video_masks_and_marks_video_stale(tiny_video_project): ...
def test_nuclear_commit_marks_ctcf_stale(tiny_project): ...
def test_tracked_commit_is_400(tiny_project_tracked): ...
```

```ts
it('deep link opens the requested kind', ...)
it('unavailable kinds are disabled', ...)
```

- [ ] **Step 2–4: Red, implement, green.** Do a live check: Video page → Edit ROIs → delete one ROI → the Video page banner appears.
- [ ] **Step 5: Commit** `feat(editor): nuclear, video-ROI and view-only tracked masks`.

### Task 12: ImageJ/Fiji — RoiSet on save, import, Open in Fiji

**Files:**
- Create: `src/cellquant/editor/roi_import.py`, `tests/editor/test_roi_io.py` (with hand-built byte fixtures), `desktop/src-tauri/src/editor/fiji.rs`, `desktop/src-tauri/tests/editor_import.rs`
- Modify: `core/io/roi_export.py` (decoder), `editor/commit.py` (RoiSet after commit), `api/routers/editor.py`, `editor/{mod,engine_api}.rs`, `EditorToolbar.svelte` (Import ROIs…, Open in Fiji), `core.ts`

**Interfaces:**
- Consumes: commit (Task 5); staged-apply diffing (Task 8); `pickFile` (Phase 1); the existing `extract_cell_contours` / `create_imagej_roi_bytes` used by the Export screen.
- Produces:
  - After each successful commit, a background thread writes `<mask dir>/<base>_RoiSet.zip` (`_nuclear_RoiSet.zip`, `_video_RoiSet.zip` for the other kinds) with the same encoder as Export.
    - It writes to a temp file and then `os.replace`s it.
    - A generation counter makes a newer commit supersede an in-flight write.
    - Read-only sessions never write it.
  - `decode_roi(data: bytes) -> RoiShape | None`, where `RoiShape(kind: str, polygons: list[np.ndarray], rect: tuple | None)` and polygons are `(row, col)` float arrays.
    - Supported: polygon (0), rect (1), oval (2), freehand (7), traced (8), composite (rect type with a non-zero shape-ROI size; even-odd fill), and sub-pixel coordinates (options bit 128).
    - Line, point and angle types return `None` and are reported as skipped.
    - The existing `load_imagej_roi` stays for current callers.
  - `rasterize_rois(shapes, shape) -> np.ndarray[int32]`: ids follow file order, a later ROI wins an overlap, ovals go through `skimage.draw.ellipse`, and polygons through `skimage.draw.polygon`.
  - `POST /api/v1/editor/{session_id}/import-rois` body `{condition, base_name, kind, path}` → `{staged_path, n_rois, skipped: list[str]}`. A read-only session gets 423; a missing or unreadable file gets 400.
  - Rust `editor_import_rois(handle, path: String, mode: "replace"|"add") -> Response` (EditResult) applies the result as one history entry.
    - `replace`: the store becomes the staged labels.
    - `add`: staged ids are offset by `max_id` and written over existing pixels (last wins).
    - The message reads "Imported {n} ROIs; {k} overlapped existing cells".
  - Rust `open_in_fiji(handle, fiji_exe: String) -> Result<(), EditorError>`.
    - It validates the exe: the file name must match `(?i)^(imagej|fiji)[\w.-]*\.exe$` and the file must exist.
    - It saves first, then waits up to 10 s for the RoiSet to be newer than the commit.
    - It spawns `fiji_exe <first channel source_path> <RoiSet path>`, detached.
  - Frontend:
    - **Import ROIs…** opens `pickFile` with filters `roi` and `zip`, then a Replace / Add choice.
    - **Open in Fiji** asks for `Fiji.exe` once via `pickFile` and stores it in `localStorage['cq.fijiPath']`; per-login settings come in Phase 3.

- [ ] **Step 1: Failing tests:**

```python
def test_decode_each_roi_type(): ...                # polygon, subpixel freehand, traced, rect, oval, composite-with-hole; line -> None
def test_export_then_import_round_trip(): ...       # same cell count, per-cell IoU >= 0.9
def test_roiset_written_beside_mask_after_commit(tiny_project): ...
def test_import_read_only_is_423(tiny_project, holder): ...
```

```rust
#[test] fn import_add_mode_last_wins_and_counts_overlaps()
#[test] fn import_replace_mode()
#[test] fn fiji_exe_name_is_validated()
```

- [ ] **Step 2–4: Red, implement, green.** Do a manual check if Fiji is installed: Open in Fiji shows the image with its ROIs in the ROI Manager.
- [ ] **Step 5: Commit** `feat(editor): RoiSet.zip on save, ROI import and Open in Fiji`.

### Task 13: Remove the old editor paths

**Files:**
- Delete:
  - Frontend: `frontend/src/lib/components/viewer/{ImageJViewer,MaskEditor,ImageViewer,MaskOverlay}.svelte`.
  - Engine: `src/cellquant/api/routers/napari.py`, `src/cellquant/core/napari_bridge.py`, `src/cellquant/core/segmentation/edit_history.py`, and `src/cellquant/tiles/converter.py` (or only its two tile functions, if something else imports it).
  - Tests that only cover the deleted code.
- Modify:
  - Frontend: `frontend/package.json` (drop `imjoy-core` and `ol` once no importer remains); `vite.config.ts` (imjoy remnants); `client.ts` (drop the functions for removed endpoints, `launchNapari`, `getImageMetadata` if unused); `routes/editor/+page.svelte` (browser branch: "The ROI editor is part of the CellQuant desktop app.").
  - Engine: `api/app.py`; `api/routers/masks.py` (keep only `stats` and `render`); `api/routers/images.py` (keep only `render` and `thumbnail`; the negative-row shims go with the tile routes); `api/schemas/masks.py`; `sessions/models.py` (drop `edit_history`).
  - Tests: `tests/desktop/test_project_lock.py` (the read-only mutation test now uses `POST /editor/{sid}/commit` → 423, and the GET list drops the removed routes).
  - Docs: `desktop/README.md` (the CSP sentence about ImageJ.JS, final-review F16).

**Interfaces:**
- Consumes: Tasks 3–12 (every capability the old paths provided now exists in the new editor).
- Produces: nothing new.

- [ ] **Step 1: Failing tests:**

```python
def test_removed_endpoints_are_gone(client, tiny_project):   # each removed route -> 404 or 405 (delete-cell, merge-cells, add-cell, add-cell-flood, dilate, erode, smooth, fill-holes, clean-small, undo, undo-depth, edit-status, masks tile/tiff/png/cell-at, images tile/raw/png/metadata, /napari/launch)
def test_no_napari_or_edit_history_imports(): assert not grep(src, r"napari|edit_history")
```

```ts
it('no legacy viewer code', () => { /* glob src/**/*.{ts,svelte}: no "imjoy", "from 'ol", "ImageJViewer", "MaskOverlay", "launchNapari" */ })
```

- [ ] **Step 2: Run** the tests. Expect red. **Step 3: Delete and adjust.**
- [ ] **Step 4: Run** all three suites, `npm run build` and the Phase 1 smoke `-k "not perf"`. Expect green.
- [ ] **Step 5: Commit** `refactor: remove the ImageJ.JS, napari and tile-server editor paths`.

### Task 14: Performance harness and budgets

**Files:**
- Create: `scripts/make_perf_dataset.py`, `tests/desktop/test_editor_perf.py`
- Modify: `frontend/src/lib/editor/perf.ts` (only if a mark is missing), `desktop/README.md` ("Performance" section: how to run, where results print)

**Interfaces:**
- Consumes: `window.__cqPerf` / `window.__cqEditor` (Task 3), the smoke harness `App` / `Page` classes (Phase 1), `editor_mem_stats` (Task 2).
- Produces:
  - `scripts/make_perf_dataset.py <out>` writes two projects the experiment scan detects:
    - `perf-2048`: 2048×2048 × 4 channels, about 500 cells.
    - `perf-16k`: 16384×16384 × 2 channels, about 100 000 cells.
    - Both use u16 TIFF planes and Cellpose-style `_masks.npy` in `<out>_output`.
  - `test_editor_perf.py`:
    - Marked `slow` and `perf`; skipped unless `CELLQUANT_PERF=1`.
    - Run at the SAINILAB-HPC console with the debug exe.
    - It prints a JSON table (budget, measured p50/p95/max, pass) and asserts the budget table in this plan's header.

- [ ] **Step 1: Write** `test_pan_zoom_contrast_frame_times`, `test_hover_and_select_latency`, `test_edit_latency_fast_ops`, `test_edit_latency_slow_ops`, `test_next_image_latency`, `test_large_image_open_and_memory` and `test_large_image_frame_times`.
  - Each drives CDP input: `Input.dispatchMouseEvent` / `dispatchKeyEvent` for wheel, drag, keys, slider and `Alt+1`.
  - Each reads `__cqPerf` and asserts its row of the table.
  - The idle rAF interval is measured first, over 1 s.
  - The large-image test also reports, without asserting, the uncached first-open time and the pyramid build time.
- [ ] **Step 2: Run** `CELLQUANT_PERF=1 pytest tests/desktop/test_editor_perf.py -m slow -q` and `cargo test --release -- --ignored perf_`. Expect pass.
  - If a budget fails, profile it (renderer draw count, IPC size, Rust op time) and fix it in the owning module within this task.
  - If a budget still cannot be met, report it to the controller with the measured numbers; do not loosen the assertion.
- [ ] **Step 3: Commit** `test(editor): performance harness for the spec budgets`.

### Task 15: End-to-end smoke test

**Files:**
- Modify: `tests/desktop/test_desktop_smoke.py`

**Interfaces:**
- Consumes: everything above; Phase 1 `App`, `Page` and `Project` harness classes; `tests/desktop/project_holder_child.py`.
- Produces the following tests, all on temp copies of `CELLQUANT_TEST_DATASET`.
  - Kept from Task 3: `test_editor_canvas_is_upright`.
  - `test_delete_cell_round_trips_to_disk`.
    - Choose the largest cell from the copy's `.npy`.
    - Centre it with `__cqEditor.setViewport`, click its centroid, press `Delete`, then `Ctrl+S`, and wait for "Saved".
    - `np.load` shows the id is absent and every other pixel unchanged.
    - `<base>_RoiSet.zip` has `n_cells - 1` entries.
  - `test_undo_round_trips_to_disk`: `Ctrl+Z`, then "Saved", and the file equals the original.
  - `test_quantification_reads_the_edited_mask`.
    - Start from the quantified copy from `test_analysis_runs_on_a_copy_of_the_dataset`.
    - Delete a cell; the Results page shows the banner; click Update and wait for the task.
    - The banner is gone, and the deleted `CellID` is absent for that `ImageSet`.
    - Recomputing that image in-process with `results/quant_params.json` on the saved mask equals `results/per_image/<cond>/<base>.parquet` exactly.
  - `test_view_only_project_refuses_edits`.
    - A holder child locks a second copy, and the editor opens it.
    - The badge text contains the holder login.
    - `Delete` leaves the mask's mtime unchanged.
    - No `*.tmp`, `.edits` or `editor/state.json` appears in that output folder.
  - `test_unsaved_edit_survives_a_crash`.
    - Delete a cell, then kill `CellQuant.exe` within 0.5 s, before autosave.
    - Relaunch and reopen the image: the "Recovered 1 unsaved edits" toast appears, and after "Saved" the id is absent on disk.
  - `test_editor_works_with_software_rendering` (Review Focus 5).
    - Relaunch with `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS="--remote-debugging-port=<p> --disable-gpu"`.
    - `WEBGL_debug_renderer_info` names SwiftShader, WARP or Basic Render.
    - The orientation check and the delete round-trip both pass.

- [ ] **Step 1: Write the tests.**
- [ ] **Step 2: Build** `cd desktop && npm run tauri build -- --debug --no-bundle`.
- [ ] **Step 3: Run** `CELLQUANT_TEST_DATASET=<path> pytest tests/desktop/test_desktop_smoke.py -m slow -q`. Expect all pass.
- [ ] **Step 4: Commit** `test(desktop): end-to-end editor round-trip, recovery, view-only and software rendering`.

---

## Execution order

Run the tasks in order, 1 → 15.
- 2 needs 1's fixture. 3 needs 2.
- 4 → 5 → 6 share the Rust editor module. The cut-over gate (per-cell edit and save) is met at 5.
- 7 and 8 need 4 and 5. 9 needs 3 and 4.
- 10 needs 5's `state.py`. Its Python and Results/Video-page work touches no Rust or editor-page files, so it may run on a second worktree in parallel with 6–9, merging before 11.
- 11 needs 10. 12 needs 5 and 8.
- 13 runs only after 3–12. 14 needs 13. 15 is last.

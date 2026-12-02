# CellQuant Desktop — Phase 2 (ROI Editor) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A GPU-drawn ROI editor in the desktop app where lab members move between cells, images and conditions, edit cell, nuclear and video-ROI masks (tracked time-lapse masks view-only), undo, and have every edit saved to the existing mask files without perceptible delay, with crash recovery, ImageJ round-trip and quantification that is flagged stale and updated from the edited masks.

**Architecture:** The Python engine turns each displayed plane into a tiled, multi-resolution pyramid in the per-user cache and answers "what is this image, which mask file, may it be edited". The Rust core owns the label image as a tiled store read from the mask `.npy`, applies every interactive edit, keeps per-tile undo diffs and an on-disk journal, and saves by writing a temp file that the engine commits atomically under the project lock. The webview draws image and label tiles with WebGL2 shaders and talks to the Rust core over Tauri binary IPC; it never receives a file path and never reads masks from the engine.

**Tech Stack:** Rust stable (Tauri 2 commands with `tauri::ipc::Response`, std positioned file reads, `crc32fast` — the only new crate), WebGL2, SvelteKit 2 / Svelte 5, vitest, Python 3.12 with the engine's existing numpy / tifffile / scikit-image / scipy / pandas, pytest, the Phase 1 CDP smoke harness.

**Spec:** `docs/superpowers/specs/2026-12-01-desktop-app-design.md` — this plan implements §7 phase 2: §6.5, §6.1 image/mask stores, §9a (editable masks, remote desktop, image size), §10 #3–#6 and #13, §11 (per-user cache, read-only windows). Phase 1 plan `docs/superpowers/plans/2026-12-02-desktop-shell.md` is the house style and the base; its final review (`.superpowers/sdd/2026-12-02-desktop-shell/final-review.md`) finding F4 makes per-cell editing the lab cut-over gate. Pre-flight findings and their resolutions: `.superpowers/sdd/2026-12-02-roi-editor/preflight.md`, `preflight-resolutions.md`.

## Architecture decisions

Each line is the one approach chosen and why. Lines marked **(deviation)** knowingly differ from the spec text; the controller accepted each.

- **Rendering: WebGL2 in the webview.** The spec fixes drawing in the webview canvas, including over remote desktop, where WebView2 falls back to SwiftShader, which still provides WebGL2. WebGPU is not reliably available in that fallback. Each 512×512 tile is its own texture:
  - Channels are `R16UI`, or `R32F` for float planes. At most 6 channels are composited at once.
  - Label tiles do not carry raw ids. They carry a **dense display index** (`R32UI`, 0 = background) with a 1-pixel apron copied from neighbouring tiles, so outlines are correct across tile seams.
    - Rust assigns each id it meets a dense index, in first-seen order per store, and sends the new `(index, id)` pairs with the tiles.
    - This makes per-cell state independent of id size: ids up to `u32::MAX` and sparse ids cost one texel per cell, not per id value.
  - A **state texture** (`RGBA8UI`, 4096 wide, one texel per dense index) holds the label's colour in RGB and flags in A. The flags are bit 1 selected, bit 2 flagged, bit 4 dimmed.
    - The colour is `hashColor(id)` = HSV(`h = fract(id·0.618034)`, s 0.65, v 0.95), computed in TypeScript when the index is first seen.
    - An edit updates only the texels of the indices it touches.
  - Everything is read with `texelFetch`. Contrast, channel colour and blending, fill, outline, hover, selection and dimming are all done in one fragment shader.
  - Picking is exact at every zoom. Over a cached level-0 label tile, it is an O(1) lookup in the webview's CPU copy of that tile. Anywhere else (zoomed out, or tile not cached), the click and box-select are resolved by Rust against full-resolution labels; hover shows the coarse answer at once and corrects when the exact one arrives.
- **Image store: pyramids built by the engine** **(deviation from §6.1 "Rust core decodes TIFFs")**. A raw tiled pyramid lives on disk in `CELLQUANT_CACHE_DIR/pyramids/<key>/`.
  - The engine builds it with `load_image`, so the editor picks the same file and plane as quantification for multi-page, z-stack and float TIFFs.
  - The editor shows that raw plane. Flat-field correction is not applied to the display.
  - The Rust core only reads fixed-offset tiles. Video ROIs use the saved projection `.npy` as their plane.
- **Label store: in Rust, read from the `.npy` with positioned reads.**
  - Tiles are loaded on demand. Coarser levels are made by stride sampling, for display only (picking never uses them).
  - Clean tiles are LRU-evicted under a memory cap; dirty tiles are pinned. The cap is per window, which is per session, because §11 allows one project per window.
  - The store never memory-maps, because Windows cannot replace a file that is mapped.
- **Cell index: one background scan per store** (`stats.rs`). It produces area, bbox and `max_id` per store. `editor_open` returns before it finishes, so first paint never waits. Viewing, panning and picking work during the scan. Every edit command waits for it, because edits need the target cells' bboxes and a fresh id. The UI shows "Indexing cells…" until the `editor://cells` event says it is ready.
- **Edit model: Rust is authoritative.** Edits are not applied optimistically in the webview. Each edit is one in-process IPC call that returns only the changed rectangles, which are patched into textures with `texSubImage2D`. This keeps one source of truth and stays inside 16 ms, since the IPC call is not a network round trip.
  - Undo and redo keep old and new values per tile rectangle, run-length encoded, per image. A history is bound to the mask fingerprint it was built on, and is dropped when the file on disk changes underneath it.
  - The journal records the same forward diffs.
  - Delete, merge, draw polygon, grow / shrink by 1 px and click-to-add flood fill are ported to Rust and pinned to Python reference vectors generated from `mask_utils` (§9 option).
  - Split by line, brush and eraser have no Python equivalent. They are pinned by Rust tests of their stated rules.
  - Menu operations (dilate, erode, smooth, fill holes, clean small, on the selection or all cells) run the engine's Python code on the saved mask. The result comes back as a staged file that Rust applies as one undoable diff.
- **Saving: autosave with a journal, and the engine as the only committer.**
  - When it saves: on `Ctrl+S`, on leaving an image, after 2 s idle, and on window close.
  - How it writes: Rust writes `<mask dir>/.<file>.cq-<pid>.tmp` in the mask's own dtype (widened only if a new id does not fit). The engine's `POST /editor/{sid}/commit` checks the read-only guard (423) and the file fingerprint the store opened (409), then `os.replace`s it.
  - What a commit does: it reloads the engine's in-memory copy that quantification reads, records the image as edited and stale, and logs activity.
  - `RoiSet.zip` is not written per commit. The engine writes it off the save path (Task 12).
  - Format: the mask format and layout are unchanged, so Docker-era projects open as they are and no migration is needed.
  - **(deviation from §6.5 "loses nothing")**: each journal record is written before the edit returns, so an app crash loses nothing, but records are fsynced at most every 100 ms. A power cut can lose the last 100 ms of edits.
- **Keyboard: one `KEYMAP` table owns every shortcut.** Phase 3's `?` sheet will read it. Shortcuts never fire while a text input has focus.
  - From the spec: `Tab` / `Shift+Tab` for cells, `]` / `[` for images (`PgDn` / `PgUp` while a brush is active), `Del`, `M`, `S`, `D`, `B`, `E`, `+` / `-`, `H`, `F`, `1`.
  - Added here: `Ctrl+]` / `Ctrl+[` for conditions, `Alt+1…9` for channels, `O` to cycle outline/fill, `W` for the flood wand.
- **Video ROIs and tracked masks.**
  - Video ROI masks are another editable kind, drawn on their projection. Their staleness path re-extracts traces from the saved masks.
  - Tracked time-lapse masks are view-only through the same canvas. The engine writes them from memory to `paths.cache_dir()/tracked/<digest>.npy`, where `<digest>` is the sha256 of the tracked array's bytes, shape and dtype, so re-tracking never shows an old file. This path is always in the per-user cache, never in `_output`.
- **View-only.** The engine is the authority: `prepare` returns `editable` and a reason, and the UI shows the badge "View only — {reason}". There are exactly three reasons:
  - `"this project is open in another CellQuant window ({login})"`: a read-only session whose `locked_by` is set.
  - `"the output folder cannot be written"`: a read-only session with no `locked_by`.
  - `"tracked time-lapse masks cannot be edited"`.

  The Rust store refuses every edit command before touching a tile and writes no journal or temp file. Commit stays behind the existing 423 guard.
- **Preloading is read-only.** Neighbour images open as previews: pyramid and label tiles for display only. A preview gets no journal recovery, no temp-file cleanup, no autosave and no history, and refuses edits. A preview becomes a full store only when the person opens that image.
- **Performance is measured, not asserted by eye.**
  - Rust operation micro-benchmarks run as `#[ignore]` release tests.
  - End-to-end budgets come from a CDP harness that reads `performance.now()` marks the editor records in perf mode.
  - **(deviation: interpretation of §6.5's table)**: "every frame at display rate" is asserted as p95 frame interval ≤ 1.25 × idle rAF interval with no frame over 50 ms. "< 16 ms" and "< 50 ms" are asserted at p95. A single scripted run has scheduler noise that a max-based assertion would turn into flakes.
  - The run is local and opt-in (`CELLQUANT_PERF=1`), at the console of SAINILAB-HPC (§9a).
- **Whole-image operations** show an indeterminate "Working…" indicator **(deviation: §9a "show progress" read as an indicator; the engine op reports no fraction).**
- **ImageJ files are handled by the engine in Python** **(deviation from §6.1 "ROI I/O in the Rust core")**. This reuses the engine's existing ROI code and test data.
- **Not in Phase 2** **(deviation from §6.6)**: the Segmentation preview and the Tracking overlay keep their current server-rendered images. Moving them onto the new canvas is Phase 3.
- **Removed** (Task 13):
  - Frontend: `ImageJViewer`, `MaskEditor`, `ImageViewer`, `MaskOverlay`, the orphan `ChannelControls`, the `imjoy-core` and `ol` packages, and the napari button.
  - Engine: the napari router, bridge and pyproject extra; every old mask/image tile and per-edit endpoint; the negative-row shims; `tiles/converter.py`; `EditHistory`.
  - Kept: `masks/.../render` (segmentation and nellie previews), `masks/.../stats` (cell count; used by the project-lock tests) and `images/.../render|thumbnail`.
  - Browser mode shows "The ROI editor is part of the CellQuant desktop app."

**Performance budgets** (2048×2048, 4 channels, ~500 cells unless stated; console of SAINILAB-HPC):

| Action | Budget | Pinned by |
|---|---|---|
| Pan / zoom / contrast / channel toggle | p95 frame interval ≤ 1.25 × idle rAF interval, no frame > 50 ms | T14 `test_pan_zoom_contrast_frame_times` |
| Hover highlight, click select | p95 input→frame < 16 ms | T14 `test_hover_and_select_latency` |
| Delete, merge, brush segment, undo | p95 input→frame < 16 ms; Rust op ≤ 3 ms (brush ≤ 1 ms), journal included | T14 `test_edit_latency_fast_ops`; T4/T6/T7 `perf_*` |
| Split, draw new cell, grow/shrink | p95 input→frame < 50 ms; Rust op ≤ 10 ms | T14 `test_edit_latency_slow_ops`; T7 `perf_*` |
| Next image, neighbours preloaded | p95 key→`tiles-complete` mark < 150 ms | T14 `test_next_image_latency` |
| Open 16384×16384 × 2 ch, 100k cells, pyramid cached | open→`tiles-complete` < 1 s; label bytes ≤ cap | T14 `test_large_image_open_and_memory` |
| Pan / zoom on that large image | as row 1 | T14 `test_large_image_frame_times` |

## Global Constraints

- All work is under `cellquant-v3/` in the worktree `.worktrees/desktop-app`. Never modify `_archive/` or anything in the main checkout.
- Analysis code (`core/quantification/*`, `core/segmentation/cellpose_engine.py`, `core/pipeline.py`) and its defaults are not edited.
  - `tasks/worker.py` changes are limited to what Task 10 names.
  - A full quantification run on unedited masks must give byte-identical results (G7).
- Mask files keep their format and place: `<output>/masks/<condition>/<base>_masks.npy`, `_nuclear_masks.npy`, `_video_masks.npy`; integer labels, 0 = background, C-order. The dtype read is the dtype written unless a new id does not fit (then `<i4`, or `<u4` above `i32::MAX`).
- Coordinates: Rust and TypeScript use `x` = column, `y` = row, row 0 at the top. Python `mask_utils` uses `(row, col)`. Every boundary that converts says so in its test.
- Tile size is 512 for images and labels. Label tiles carry a 1-pixel apron.
- Every webview→engine request goes through the `lib/api/base.ts` / `client.ts` helpers.
  - New endpoint functions are added to `client.ts`, which uses its module-private `request()`; other modules use `engineFetch` or those functions.
  - Every Rust→engine request sends `X-CellQuant-Launch` from the supervisor's current `EngineInfo`.
  - ImageJ.JS is never mounted.
- The webview never sends a filesystem path to the Rust editor, except the user-chosen ROI file and Fiji executable from native dialogs. Every mask, journal, RoiSet, pyramid and staged-directory path comes from the engine's `prepare` response, which Rust fetches itself.
- **Staged-path rule.** A staged file path returned by the engine (`op`, `import-rois`) is accepted only if `editor::check_staged(path, &prepared.staged_dir)` passes: canonicalised, inside `staged_dir`, ending `.npy`. Any other path gives `Invalid`.
- Read-only sessions and read-only windows never write inside the project's output folder (§11): no temp file, no journal, no `RoiSet.zip`, no `editor/state.json`. Pyramids, tracked copies and staged files always live in the per-user cache (`paths.cache_dir()`, env `CELLQUANT_CACHE_DIR`).
- Dependencies:
  - Python: no new packages.
  - Rust: `crc32fast` only.
  - npm: none added; `imjoy-core` and `ol` are removed.
- **Tauri commands.** Every new command is added to the `lib.rs` handler list, the `build.rs` `AppManifest::commands` list and `capabilities/default.json` (`allow-<cmd>`), and to the `editor::COMMANDS` constant. The Task 2 test `all_editor_commands_registered` fails when a name is missing from any of them. Any task that adds a command lists those three files in its Modify block.
- Live tests run only on temp copies of datasets. The reference venv is read-only.
- Test commands:
  - Python: `cd cellquant-v3 && PYTHONPATH="$PWD/src" /d/Users/adb/dev/lab-tools/CellQuantGUI/.venv/Scripts/python.exe -m pytest <path> -q`
  - Rust: `cd cellquant-v3/desktop/src-tauri && CELLQUANT_TEST_PYTHON=/d/Users/adb/dev/lab-tools/CellQuantGUI/.venv/Scripts/python.exe cargo test <filter>`
  - Frontend: `cd cellquant-v3/frontend && npm run test && npm run check && npm run build`
  - Existing suites stay green after every task.
- Styling is Phase 3. Use the existing CSS variables and components. Editor UI state lives in `lib/editor/state.ts` stores and in `lib/components/editor/*` components so it can be restyled without touching rendering or IPC.
- Commit after every task with a conventional-commit message ending with the session attribution lines.

## Review Focus

1. **Mask replaced underneath an open editor.** A re-segmentation, or another window after a crash released the lock, rewrites `_masks.npy` while the editor is open. Saving must not silently overwrite either side: commit gets 409, autosave stops, and the person chooses Overwrite or Discard; nothing is lost until they choose. → Task 5 `test_commit_conflict_409_when_mask_changed`, `conflict_stops_retries_and_reports`, `discard_clears_history_and_journal`.
2. **Engine restarts or is unreachable while edits are unsaved.** The edits stay in the store and the journal, the indicator says "Not saved", retries continue, and reopening the project replays them. → Task 6 `engine_down_edits_survive`, `replay_after_crash_restores_edits`.
3. **Images that are not a neat square of tiles.** These are non-square, not a multiple of 512, or larger than any GPU texture. Edge tiles must be cropped, orientation correct, and memory bounded by the cap. → Task 2 `edge_tiles_are_cropped_to_image`, `huge_mask_opens_without_reading_it_all`; Task 1 `test_levels_and_tile_layout` (1300×700).
4. **Edits on tile seams.** A cell spanning 2–4 tiles is deleted or merged, or a brush crosses a seam. Every touched tile and every neighbour's apron must update, or outlines go stale at seams. → Task 4 `delete_cell_spanning_four_tiles_clears_only_it`, `apron_updates_on_edge_edit`.
5. **Remote desktop / software rendering.** When WebView2 runs on SwiftShader, the editor must still draw upright, pick correctly and save edits, even if slower. → Task 15 `test_editor_works_with_software_rendering`.

---

## File Structure

```
cellquant-v3/
  pyproject.toml                     MOD  drop napari extra                                         (13)
  src/cellquant/
    paths.py                         MOD  pyramid_cache_dir(), staged_dir(), tracked_cache_dir()     (1)
    editor/__init__.py               NEW
    editor/pyramid.py                NEW  pyramid format v1: build, key, warm, prune                 (1)
    editor/sources.py                NEW  prepare(): manifest per mask kind, available kinds, reasons (1)
    editor/commit.py                 NEW  atomic commit, fingerprint, reload, activity log           (5)
    editor/state.py                  NEW  editor/state.json: edited + stale                          (5, 10)
    editor/ops.py                    NEW  menu ops (bodies moved from masks.py; masks.py calls them) (8)
    editor/flags.py                  NEW  per-cell QC/outlier flags                                  (9)
    editor/roiset.py                 NEW  exact cell→ROI encoder, incremental RoiSet writer          (12)
    editor/roi_import.py             NEW  decode ROI types, ImageJ-rule rasterise, stage             (12)
    api/routers/editor.py            NEW  /editor/{sid}/prepare|commit|op|flags|stale|roiset|import-rois
    api/schemas/editor.py            NEW
    api/routers/{quantification,video,segmentation}.py  MOD  /update; re-segmentation guard        (10)
    api/schemas/segmentation.py      MOD  SegmentationRequest.edited                                 (10)
    api/routers/{masks,images}.py    MOD  old endpoints removed                                      (8, 13)
    api/routers/napari.py, core/napari_bridge.py, core/segmentation/edit_history.py,
    tiles/converter.py               DEL                                                             (13)
    tasks/worker.py                  MOD  per-image frames + manifest, params, subset update,
                                          edited nuclear, video reuse, segmentation skip/overwrite    (10)
    core/io/roi_export.py            MOD  decode_roi / load_roiset                                   (12)
    tiles/thumbnail.py               MOD  imagej_auto_limits() (output of imagej_auto_contrast unchanged) (1)
  desktop/src-tauri/
    Cargo.toml                       MOD  crc32fast                                                  (6)
    build.rs, capabilities/default.json, src/lib.rs   MOD  every editor_* command                    (2, 3*, 4, 5, 7, 8, 12)
    src/editor/mod.rs                NEW  EditorHost, COMMANDS, commands, check_staged               (2+)
    src/editor/{npy,pyramid,labels,stats,index,protocol,engine_api}.rs   NEW                         (2)
    src/editor/{ops,history,rle}.rs                    NEW                                           (4, 7)
    src/editor/{save,journal,raster,fiji}.rs           NEW                                           (5, 6, 7, 12)
    tests/editor_*.rs, tests/fixtures/editor/*         NEW
  frontend/src/lib/editor/
    core.ts protocol.ts viewport.ts tilecache.ts renderer.ts shaders.ts display.ts
    state.ts keys.ts tools.ts nav.ts kinds.ts perf.ts  (+ *.test.ts)  NEW                            (3–11)
  frontend/src/lib/components/editor/
    EditorCanvas EditorToolbar ChannelPanel CellList SaveIndicator ViewOnlyBadge StaleBanner .svelte NEW
  frontend/src/lib/desktop.ts, desktop-exit.test.ts, routes/+layout.svelte  MOD  flush on close      (5)
  frontend/src/routes/editor/+page.svelte          MOD (desktop: new editor; browser: notice)
  frontend/src/routes/{results,video,tracking,segmentation}/+page.svelte  MOD                         (10, 11)
  scripts/make_editor_fixtures.py   NEW  Python reference vectors + pyramid fixture (--check)        (1, 4, 7)
  scripts/make_perf_dataset.py      NEW                                                              (14)
  tests/editor/                     NEW  engine tests; conftest.py grows in 1, 9, 10, 11
  tests/desktop/harness.py, tests/desktop/conftest.py  NEW  App/Page/Project moved out of the smoke file (14)
  tests/desktop/test_desktop_smoke.py  MOD (3, 14, 15);  tests/desktop/test_editor_perf.py NEW (14)
  tests/desktop/test_project_lock.py   MOD (13)
```

\* Task 3 adds no Rust command; `editor_pick` and `editor_ids_in_rect`, which Task 3 consumes, come from Task 2.

---

### Task 1: Engine — image pyramids and the editor manifest

**Files:**
- Create: `src/cellquant/editor/{__init__,pyramid,sources}.py`, `src/cellquant/api/routers/editor.py`, `src/cellquant/api/schemas/editor.py`, `scripts/make_editor_fixtures.py`, `tests/editor/{__init__,conftest,test_pyramid,test_prepare}.py`, `desktop/src-tauri/tests/fixtures/editor/pyramid_small/` (generated, committed)
- Modify: `src/cellquant/paths.py`, `src/cellquant/api/app.py` (include router; start the cache prune thread), `src/cellquant/tiles/thumbnail.py`

**Interfaces:**
- Consumes: `load_image(path)`, `Session.get_mask_path / get_nuclear_mask_path / get_video_mask_path / get_video_projection_path`, `session.tracked_masks`, `session.read_only`, `session.locked_by`, `session.conditions[c]["nuclear_suffix"]`, `get_session`, `get_current_login()`, `paths.cache_dir()`.
- Produces `paths.py`: `pyramid_cache_dir()`, `staged_dir()` and `tracked_cache_dir()`, which are `cache_dir()` plus `"pyramids"`, `"editor-staged"` and `"tracked"`. Each is created on call.
- Produces the **pyramid format v1**, read by Rust in Task 2:
  - Directory `pyramid_cache_dir()/<key>/` containing `meta.json` = `{"version":1,"width","height","dtype":"u16"|"f32","tile":512,"levels":[{"width","height","cols","rows"}],"display_min","display_max","source"}`.
  - `L{n}.bin` holds tiles in row-major order (row, then column). Each tile is a full 512×512 little-endian slot, zero-padded past the image edge. Row 0 is the top of the image.
  - Level n+1 is the 2×2 mean of level n, with an odd last row or column replicated. u16 uses `(a+b+c+d+2)//4`; f32 uses the float mean. The last level is the first with `max(w,h) ≤ 512`.
  - `uint16` planes are stored as `u16`; every other dtype `load_image` returns is stored as `f32`.
  - The directory is built as `<key>.tmp-<pid>` and renamed into place. A directory without `meta.json` is ignored.
- Produces `pyramid.py`:
  - `pyramid_key(source: Path, variant: str) -> str`: the first 16 hex characters of sha256 over normcase(abspath), `st_size`, `st_mtime_ns`, `variant` and format version.
  - `ensure_pyramid(source: Path, variant: str, load: Callable[[], np.ndarray]) -> PyramidInfo`, where `PyramidInfo(dir: Path, width: int, height: int, dtype: str, levels: int, display_min: float, display_max: float)`. Display limits come from `imagej_auto_limits`. Each use touches `meta.json`'s mtime.
  - `warm_async(jobs: list[tuple[Path, str, Callable]]) -> None` runs one background worker with deduplication.
  - `prune_pyramid_cache(max_bytes: int) -> int` removes least-recently-used directories (by `meta.json` mtime), skipping any it cannot delete, and returns the bytes freed. It runs once in a daemon thread at app start; the cap is `CELLQUANT_PYRAMID_CACHE_GB` (default 20).
- Produces `tiles/thumbnail.py`: `imagej_auto_limits(img) -> tuple[float, float]`. `imagej_auto_contrast` is re-expressed on top of it with identical output.
- Produces `sources.prepare(session, condition: str, base_name: str, kind: Literal["cell","nuclear","video","tracked"]) -> PrepareResponse` and `GET /api/v1/editor/{session_id}/prepare?condition=&base_name=&kind=`. The endpoint is a sync `def` (threadpool) and a GET, so read-only windows can view. `PrepareResponse`:

  ```
  { width, height, kind, editable: bool, view_only_reason: str|None, available_kinds: list[str], login: str,
    mask_path: str, mask_exists: bool, mask_fingerprint: {size, mtime_ns}|None, journal_path: str|None,
    roiset_path: str|None, fiji_image_path: str|None, staged_dir: str,
    channels: [{name, source_path, dtype, pyramid_dir, levels, display_min, display_max}] }
  ```

  - **`available_kinds`** for an image set, in this order:
    - `"cell"`: always.
    - `"nuclear"`: the condition has a `nuclear_suffix`, or `_nuclear_masks.npy` exists.
    - `"video"`: the projection `.npy` exists.
    - `"tracked"`: `session.tracked_masks[condition][base_name]` exists.

    Asking for a kind not in the list gives 404 `"No {kind} masks for this image"`.
  - `cell` and `nuclear`: every channel of the image set in scan order (variant `"plane"`); `fiji_image_path` is the first channel's source file.
  - `video`: one channel `"projection"` from the projection `.npy`; `fiji_image_path` is the image set's time-lapse source file.
  - `tracked`: the mask is written from memory to `tracked_cache_dir()/<digest>.npy` if that file is missing, where the digest is the sha256 of the array's bytes, shape and dtype; `mask_fingerprint` is that file's; channels as `cell`.
  - Editability and reasons:
    - `editable = not session.read_only and kind != "tracked"`.
    - Read-only session with `locked_by`: `"this project is open in another CellQuant window ({locked_by})"`.
    - Read-only session without `locked_by`: `"the output folder cannot be written"`.
    - Tracked: `"tracked time-lapse masks cannot be edited"`.
    - A reason is never built from a `None`.
  - When editable: `journal_path = <mask dir>/.edits/<mask file name>.cqj` and `roiset_path = <mask dir>/<mask stem with the _masks suffix replaced by _RoiSet>.zip` (`A1_RoiSet.zip`, `A1_nuclear_RoiSet.zip`, `A1_video_RoiSet.zip`). Both are `None` when not editable.
  - `login = get_current_login()`. `staged_dir = str(staged_dir())`.
  - Plane and mask shapes must match, otherwise 422 `"mask and image sizes differ"`.
  - After answering, `warm_async` builds pyramids for the condition's other image sets.
- Produces `scripts/make_editor_fixtures.py [--check]`: writes `pyramid_small/` (a 1300×700 u16 ramp `v = (x + 3*y) % 65536`) plus `README.txt` giving three known pixel values. `--check` regenerates the files into a temp folder and exits 1 on any difference. Tasks 4 and 7 extend the script.
- Produces `tests/editor/conftest.py`:
  - `tiny_project(tmp_path)`: 2 conditions `c1`, `c2` × 2 image sets `A1`, `A2` × 2 channels of 300×200 u16 TIFFs, with deterministic cell masks, scanned through `TestClient`; it yields `(client, session_id, output_dir)`.
  - `holder`: a child process holding the project lock as login `alice`, reusing `tests/desktop/project_holder_child.py`.
  - The helper `get_prepare(client, sid, cond, base, kind) -> dict`.

- [ ] **Step 1: Write failing tests:**

```python
def test_levels_and_tile_layout(tmp_path):        # 1300x700 ramp
    info = ensure_pyramid(src, "plane", load); assert info.levels == 3 and meta["levels"][0] == {"width":1300,"height":700,"cols":3,"rows":2}
    assert read_slot(info.dir, level=0, col=2, row=1)[5, 10] == img[512+5, 1024+10]          # x=col, y=row, row 0 on top
def test_mean_downsample_level1(): assert lvl1[3, 4] == (img[6,8]+img[6,9]+img[7,8]+img[7,9]+2)//4
def test_float_image_stored_f32_exact(): assert meta["dtype"] == "f32" and np.array_equal(read_slot(..)[:h,:w], img_f32[:h,:w])
def test_key_changes_when_source_changes(): os.utime(src, ns=(...)); assert pyramid_key(src,"plane") != k0
def test_partial_build_is_never_used(): (cache/k).mkdir(); assert ensure_pyramid(...).dir.joinpath("meta.json").exists()
def test_prune_removes_lru_until_under_cap(): # three 1 MB dirs touched t0<t1<t2, cap 2.5 MB
    prune_pyramid_cache(2_500_000); assert [d.name for d in dirs if d.exists()] == [k1, k2]
def test_imagej_auto_contrast_output_unchanged(): assert np.array_equal(imagej_auto_contrast(img), REFERENCE_uint8)  # reference computed before the refactor, saved as tests/editor/fixtures/autocontrast_ref.npy
def test_prepare_cell_kind(tiny_project): r = get_prepare(..., "c1", "A1", "cell")
    assert r["editable"] and len(r["channels"]) == 2 and r["journal_path"].endswith(".edits\\A1_masks.npy.cqj") and r["roiset_path"].endswith("A1_RoiSet.zip") and r["login"]
def test_prepare_read_only_is_view_only_and_writes_nothing_in_output(tiny_project, holder):
    before = snapshot(output); r = get_prepare(...)
    assert not r["editable"] and r["view_only_reason"] == "this project is open in another CellQuant window (alice)" and r["journal_path"] is None and snapshot(output) == before
def test_prepare_unwritable_folder_reason(tiny_project, monkeypatch):   # session.read_only=True, locked_by=None
    assert get_prepare(...)["view_only_reason"] == "the output folder cannot be written"
def test_reason_never_contains_none(tiny_project, monkeypatch): ...      # all three causes: "None" not in reason
def test_available_kinds_rule(tiny_project): assert get_prepare(...)["available_kinds"] == ["cell", "nuclear"]  # c1 has nuclear_suffix; no projection, no tracking
def test_prepare_without_mask_reports_missing(): assert r["mask_exists"] is False and r["mask_fingerprint"] is None
def test_prepare_tracked_is_view_only_and_keyed_by_content(tiny_project):  # inject tracked mask T1
    r1 = get_prepare(..., "tracked"); assert not r1["editable"] and r1["view_only_reason"] == "tracked time-lapse masks cannot be edited"
    assert Path(r1["mask_path"]).is_relative_to(paths.cache_dir()) ; inject T2 != T1; assert get_prepare(..., "tracked")["mask_path"] != r1["mask_path"]
def test_prepare_unavailable_kind_is_404(): assert prepare(..., "video").status_code == 404
def test_prepare_size_mismatch_is_422(): # save a 10x10 mask for A1
    assert prepare(...).status_code == 422 and prepare(...).json()["detail"] == "mask and image sizes differ"
def test_fixture_files_are_current(): assert subprocess.run([PY, "scripts/make_editor_fixtures.py", "--check"]).returncode == 0
```

- [ ] **Step 2: Run** `pytest tests/editor -q`. Expect failures (`No module named cellquant.editor`).
- [ ] **Step 3: Implement.** First capture `autocontrast_ref.npy` from the unmodified `imagej_auto_contrast`. Run the fixture script and commit its output.
- [ ] **Step 4: Run** `tests/editor` and then the whole Python suite. Expect all green.
- [ ] **Step 5: Commit** `feat(engine): image pyramids and the editor manifest endpoint`.

### Task 2: Rust core — label store, cell index, pyramid reader, open/tiles/pick IPC

**Files:**
- Create: `desktop/src-tauri/src/editor/{mod,npy,pyramid,labels,stats,index,protocol,engine_api}.rs`, `desktop/src-tauri/tests/{editor_read,editor_registration}.rs`, `desktop/src-tauri/tests/fixtures/editor/tile_batch.bin`
- Modify: `desktop/src-tauri/src/lib.rs`, `desktop/src-tauri/build.rs`, `desktop/src-tauri/capabilities/default.json`

**Interfaces:**
- Consumes: the pyramid format v1 and `PrepareResponse` (Task 1); `EngineHost` / supervisor `info() -> EngineInfo { base_url, token, state, .. }` (Phase 1).
- Produces `npy` and `pyramid`:
  - `npy::read_header(f: &File) -> Result<NpyHeader, EditorError>`, with `NpyHeader { dtype: LabelDtype, width: u32, height: u32, fortran: bool, data_offset: u64 }` and `LabelDtype { U8, U16, I16, I32, U32, I64, U64 }`. Header versions 1.0, 2.0 and 3.0 are supported.
  - `npy::read_rect(f, &hdr, x0, y0, w, h, out: &mut [u32]) -> Result<(), EditorError>` uses `FileExt::seek_read`. A negative value or one above `u32::MAX` gives `Invalid("label value out of range")`.
  - `pyramid::Pyramid::open(dir) -> Result<Pyramid, EditorError>`; `read_tile(level, tx, ty) -> Result<TileData, _>`, where `TileData::{U16(Vec<u16>), F32(Vec<f32>)}` is cropped to the real tile width and height.
- Produces `labels::LabelStore`:
  - `open(src: Option<(PathBuf, NpyHeader)>, width, height, budget: Arc<MemBudget>)`. `None` means an empty, all-zero mask.
  - `tile(level, tx, ty) -> Arc<LabelTile>`, with `LabelTile { w: u16, h: u16, ids: Vec<u32> }` of size `(w+2)·(h+2)` including the apron; the apron is 0 outside the image. Level n samples pixel `(x·2ⁿ, y·2ⁿ)` of level 0.
  - `value_at(x, y) -> u32` always reads level 0.
  - `MemBudget::from_env()` reads `CELLQUANT_EDITOR_MEM_MB` (default 1024) and evicts clean tiles LRU. Dirty tiles are never evicted.
- Produces `index::DisplayIndex` (per store):
  - `index_of(id) -> u32` assigns the next dense index on first sight; 0 maps to 0.
  - `id_of(index) -> u32`.
  - `take_new() -> Vec<(u32, u32)>` drains the `(index, id)` pairs assigned since the last call.
- Produces `stats::CellStats`, the **only** owner of the full-file scan:
  - `CellStats::scan(store: &LabelStore) -> CellStats` runs on a background thread started by `editor_open`.
  - Methods: `get(id) -> Option<CellStat>`, `max_id() -> u32`, `cells() -> Vec<CellStat>`, `ready() -> bool`, and `wait_ready()`, which blocks.
  - `CellStat { id: u32, area: u64, bbox: [u32; 4] }`, with the bbox as `x0, y0, x1, y1` and exclusive ends.
  - When the scan finishes, the event `editor://cells` fires with `{ handle, ready: true, max_id }`.
- Produces `engine_api`:
  - `EngineApi` (trait, `Send + Sync`): `prepare(&OpenRequest) -> Result<Prepared, EditorError>`. Tasks 5, 8 and 12 add methods.
  - `Prepared` is the serde mirror of `PrepareResponse`: `{ width, height, kind, editable, view_only_reason: Option<String>, available_kinds, login, mask_path: PathBuf, mask_exists, mask_fingerprint: Option<Fingerprint>, journal_path: Option<PathBuf>, roiset_path: Option<PathBuf>, fiji_image_path: Option<PathBuf>, staged_dir: PathBuf, channels: Vec<PreparedChannel { name, source_path, dtype, pyramid_dir, levels, display_min, display_max }> }`, with `Fingerprint { size: u64, mtime_ns: i64 }`.
  - `HttpEngine` reads the supervisor's current info on every call, sends `X-CellQuant-Launch` and uses a 60 s timeout. It maps 404 → `NotFound`, 409 → `Conflict`, 423 → `ReadOnly(detail)` and connect/timeout → `EngineUnavailable`. Tests use a `FakeEngine`.
- Produces `EditorError`, serialised as `{ "kind": "ViewOnly"|"ReadOnly"|"Conflict"|"EngineUnavailable"|"NotFound"|"Invalid"|"Io", "message": String }`.
- Produces `editor::check_staged(path: &Path, staged_dir: &Path) -> Result<PathBuf, EditorError>`: the global staged-path rule, used by Tasks 8 and 12.
- Produces `editor::COMMANDS: &[&str]`, with each later task appending to it.
- Produces Tauri commands (heavy work on `spawn_blocking`):
  - `editor_open(req: OpenRequest { session_id, condition, base_name, kind: MaskKind, preview: bool }) -> Result<OpenInfo, EditorError>`.
    - `MaskKind` is serde lowercase `cell|nuclear|video|tracked`.
    - `preview: true` opens a display-only store: no journal, no temp cleanup, no autosave, no history, and edits are refused. Re-opening the same key with `preview: false` upgrades that store in place, and from Task 6 on runs journal recovery.
    - Re-opening the same key returns the same handle, also while it is closing.
    - `OpenInfo` is:

      ```
      { handle: u32, width: u32, height: u32, tile: u32, levels: u8,
        channels: Vec<ChannelInfo { name, dtype, display_min: f64, display_max: f64 }>,
        editable: bool, view_only_reason: Option<String>, available_kinds: Vec<String>, kind: MaskKind,
        preview: bool, cells_ready: bool, recovered_edits: u32, journal_notice: Option<String> }
      ```

      `editable` is false for previews. `recovered_edits` is 0 and `journal_notice` is `None` until Task 6.
  - `editor_tiles(handle, reqs: Vec<TileReq { layer: u8, level: u8, tx: u32, ty: u32 }>) -> tauri::ipc::Response`.
    - Layer 0 is labels, as dense indices with an apron; layer `1+i` is channel `i`.
    - Each tile is a 20-byte little-endian header `[layer u8][level u8][dtype u8: 1=u16 2=f32 3=u32][apron u8][tx u32][ty u32][w u16][h u16][len u32]` followed by `len` bytes.
    - The batch ends with one record of `layer = 255` whose payload is the `(index u32, id u32)` pairs from `take_new()`; it is empty when there are none.
  - `editor_cells(handle) -> CellsInfo { ready: bool, max_id: u32, cells: Vec<CellStatIdx { id, index, area, bbox }> }`.
  - `editor_pick(handle, x: u32, y: u32) -> u32`: the id at level 0.
  - `editor_ids_in_rect(handle, x0, y0, x1, y1) -> Vec<u32>`: every id with at least one level-0 pixel in the rectangle. It reads only the tiles that intersect it, and before the scan is ready it reads them all.
  - `editor_close(handle)` returns at once (later tasks: a dirty store stays alive in the background until saved).
  - `editor_mem_stats() -> MemStats { label_bytes, dirty_bytes, cap_bytes, open_stores }`.

- [ ] **Step 1: Failing tests** (`tests/editor_read.rs`, `tests/editor_registration.rs`, plus unit tests in modules):

```rust
#[test] fn npy_reads_all_supported_dtypes_and_fortran_order()   // hand-built headers: <u2, <i4, <i8, |u1, fortran <i4
#[test] fn npy_rejects_negative_labels()
#[test] fn reads_python_pyramid_fixture_upright()               // fixture values from README.txt at (x,y) on levels 0 and 1; 3x2 tiles at L0
#[test] fn edge_tiles_are_cropped_to_image()                    // 1300x700: tile (2,1) is 276x188             (Review Focus 3)
#[test] fn label_tiles_have_correct_apron_across_tile_borders() // apron right col of (0,0) == left col of (1,0)
#[test] fn level_n_samples_level0()
#[test] fn memory_cap_evicts_clean_tiles()                      // 6000x6000 mask (144 tiles); cap 8 MB; read 30 distinct tiles -> label_bytes <= 8 MB
#[test] fn huge_mask_opens_without_reading_it_all()             // 20000x20000 <i4 npy via set_len; open + 4 tiles < 500 ms, label_bytes < 16 MB  (Review Focus 3)
#[test] fn open_returns_before_scan_finishes()                  // same 20000² file: OpenInfo.cells_ready == false; editor_cells later ready with max_id
#[test] fn dense_index_handles_sparse_and_huge_ids()            // ids {1, 70_000, 4_000_000_000}: indices 1,2,3; tile layer 0 carries indices; layer-255 record lists all three pairs once
#[test] fn pick_and_ids_in_rect_are_exact_for_a_one_pixel_cell() // 1-px cell at (1001,777) in 4096²: editor_pick == id; ids_in_rect around it contains id; level 3 tile does not
#[test] fn preview_store_refuses_edits_and_touches_no_files()
#[test] fn tile_batch_matches_golden()                          // expected bytes are written out literally in the test from the documented layout (not produced by the encoder); the test also writes tile_batch.bin for the vitest decoder
#[test] fn open_maps_engine_errors()                            // FakeEngine NotFound / EngineUnavailable -> EditorError kinds
#[test] fn reopen_same_key_returns_same_handle()
#[test] fn check_staged_rejects_paths_outside_staged_dir()      // "..\\x.npy", absolute elsewhere, symlink out, non-.npy
#[test] fn all_editor_commands_registered()                     // every editor::COMMANDS name appears in lib.rs handler list, build.rs manifest and capabilities/default.json
```

- [ ] **Step 2: Run** `cargo test --test editor_read --test editor_registration`. Expect red.
- [ ] **Step 3: Implement** the modules and commands, and wire `EditorHost { stores, engine: Arc<dyn EngineApi>, budget }` into `lib.rs`.
- [ ] **Step 4: Run** `cargo test`. Expect all green, Phase 1 tests included.
- [ ] **Step 5: Commit** `feat(desktop): tiled label store, cell index, pyramid reader and editor tile IPC`.

### Task 3: WebGL2 canvas — view, pan/zoom, pick and select (vertical slice)

**Files:**
- Create: `frontend/src/lib/editor/{core,protocol,viewport,tilecache,renderer,shaders,display,state,keys,perf}.ts` with `{protocol,viewport,tilecache,state,display,keys}.test.ts`; `frontend/src/lib/components/editor/{EditorCanvas,EditorToolbar,ChannelPanel,ViewOnlyBadge}.svelte`
- Modify: `frontend/src/routes/editor/+page.svelte`: the desktop branch now uses the new editor; condition select and `ThumbnailGrid` stay; the old whole-image buttons leave the desktop branch and return in Task 8. Also modify `tests/desktop/test_desktop_smoke.py`: replace `test_editor_shows_the_image_and_its_mask_overlay` with `test_editor_canvas_is_upright`.

**Interfaces:**
- Consumes: `editor_open`, `editor_tiles`, `editor_cells`, `editor_pick`, `editor_ids_in_rect`, `editor_close`, the `editor://cells` event (Task 2); `isDesktop()`; the `sessionId`, `conditions`, `selectedCondition` and `projectAccess` stores.
- Produces `core.ts`: `openImage(req: OpenRequest): Promise<OpenInfo>`, `fetchTiles(handle: number, reqs: TileReq[]): Promise<TileBatch>`, `getCells(handle): Promise<CellsInfo>`, `pickExact(handle, x, y): Promise<number>`, `idsInRect(handle, x0, y0, x1, y1): Promise<number[]>`, `closeImage(handle): Promise<void>`, `memStats(): Promise<MemStats>`, `onCellsReady(cb): Promise<UnlistenFn>`. Errors reject as `EditorError { kind, message }`.
- Produces `protocol.ts`: the types above and `decodeTiles(buf: ArrayBuffer): TileBatch`, where `TileBatch = { tiles: Tile[]; newIndices: [number, number][] }` and `Tile = { layer, level, tx, ty, w, h, apron: 0|1, data: Uint16Array|Float32Array|Uint32Array }`.
- Produces `viewport.ts` (pure). `Viewport = { cx, cy, zoom, width, height }`, where `cx, cy` are image pixels at the canvas centre, `zoom` is device pixels per image pixel, and `width, height` are device pixels.
  - Movement: `zoomAt(v, sx, sy, factor)`, `panBy(v, dx, dy)`, `fit(v, imgW, imgH)`, `oneToOne(v)`, `centreOnBox(v, bbox, fill = 0.4, maxZoom = 8)`.
  - Coordinates: `screenToImage(v, sx, sy): [number, number]`, `imageToScreen(v, x, y)`.
  - Tiles: `levelFor(zoom, levels) = clamp(floor(log2(1/zoom)), 0, levels-1)`, `visibleTiles(v, imgW, imgH, tile, level, margin = 1): TileKey[]`.
- Produces `tilecache.ts`: `class TileCache { constructor(capBytes: number); get(key: string); put(key: string, t: Tile); keys(): string[] }`. Keys are `${layer}:${level}:${tx}:${ty}`. The CPU cap is 512 MB.
- Produces `renderer.ts`: `class EditorRenderer`.
  - Constructed with `new EditorRenderer(canvas)`. It uses `webgl2` with `antialias: false`; a null context shows "This view needs WebGL2".
  - Data: `setImage(info: OpenInfo)`, `upload(t: Tile)`, `patch(p: LabelPatch)` (Task 4), `setIndexState(indices: Uint32Array, rgbaFlags: Uint8Array)`.
  - Display: `setDisplay(d: DisplaySettings)`, `setHover(index: number)`.
  - Frames: `draw(v: Viewport): void`, `capture(): { width: number; height: number; rgba: Uint8Array }`, `destroy()`.
  - The flag bits are `FLAG_SELECTED = 1`, `FLAG_FLAGGED = 2` and `FLAG_DIMMED = 4`; the shader reads only these. `UNPACK_ALIGNMENT = 1`.
  - Channel textures: at most 6 are bound per draw.
  - Fallbacks and caps: a missing tile is drawn from the nearest coarser cached tile; GPU textures are LRU-capped at 384 MB.
- Produces `display.ts`:
  - `DisplaySettings = { channels: { visible: boolean; color: [number, number, number]; min: number; max: number }[]; showMasks: boolean; maskMode: 'fill'|'outline'|'both'; fillAlpha: number }`.
  - `defaultDisplay(info: OpenInfo)` makes the first `min(6, n)` channels visible.
  - `MAX_VISIBLE_CHANNELS = 6`.
  - `toggleChannel(d, i): { display: DisplaySettings; refused: boolean }`. Showing a seventh channel is refused, and the UI shows the toast "At most 6 channels can be shown at once — hide one first". `Alt+7…9` use the same rule.
  - `hashColor(id: number): [number, number, number]`.
- Produces `state.ts`:
  - The writable `editor` store `{ handle, info, tool, selection: Set<number>, hovered, display, viewport, cells, cellsReady, flags, onlyFlagged: boolean, save, viewOnly: string | null }`, with `indexToId: Uint32Array` and `idToIndex: Map<number, number>` held beside it.
  - Selection actions: `select(id, additive)`, `selectMany(ids)`, `clearSelection()`.
  - `pickAt(x, y): Promise<number>`: an O(1) read from the cached level-0 label tile, otherwise `pickExact`.
  - `pickCoarse(x, y): number`: the displayed-level lookup used for instant hover.
  - `refreshIndexState()` rebuilds per-index RGBA (hashColor plus flags). When `onlyFlagged` is on, every unflagged index gets `FLAG_DIMMED`.
- Produces `keys.ts`:
  - `KEYMAP: readonly KeyBinding[]` (`{ keys: string; action: EditorAction; when?: 'brush' | 'not-brush'; label: string }`).
  - `actionFor(e: KeyboardEvent, ctx: { tool: Tool; typing: boolean }): EditorAction | null` returns null when focus is in an input, textarea, select or contenteditable element.
  - This task binds `F`, `1`, `H`, `O`, `Esc` and `Alt+1…9`; later tasks append to the table.
- Produces `perf.ts`. When `localStorage['cq.perf'] === '1'`:
  - It installs `window.__cqPerf = { frames: number[], marks: { name: string; ms: number }[] }`, `markInput(name)` → `markFrame()`, and `markTilesComplete()`, which fires when every visible tile at the target level has been drawn for the current image.
  - It installs `window.__cqEditor = { pick(sx, sy), capture(), viewport(), setViewport(v), info(), rendererName() }`.
  - Otherwise all of these are no-ops.
- Interaction in this task:
  - Viewing: wheel zooms to the cursor (×1.25 per notch); `Space`+drag and middle-drag pan; `F` fits; `1` goes to 1:1.
  - Hover: the coarse answer shows at once and is corrected by the exact one.
  - Selection: click selects via `pickAt`; `Shift+click` adds; left-drag on background box-selects via `idsInRect`; `Esc` clears.
  - Display: `H` toggles masks; `O` cycles fill/outline/both.
  - `ChannelPanel` gives per-channel visible, colour, min/max, **Auto** (the manifest limits) and **Reset** (the dtype's full range, or the plane's min/max for f32).
  - `ViewOnlyBadge` shows `View only — {view_only_reason}` whenever `info.editable` is false and `info.preview` is false.
  - Edit tools stay disabled while `cellsReady` is false, with the label "Indexing cells…".

- [ ] **Step 1: Failing vitest cases:**

```ts
it('decodes the golden tile batch with its index pairs', ...)   // reads desktop/src-tauri/tests/fixtures/editor/tile_batch.bin
it('zoomAt keeps the image point under the cursor', ...)        // |Δ| < 1e-9
it('fit centres a non-square image', ...)                       // 1300x700 into 800x600 -> zoom 800/1300, cx 650, cy 350
it('screenToImage inverts imageToScreen', ...)
it('levelFor picks the coarser level when zoomed out', () => expect(levelFor(0.3, 5)).toBe(1))
it('visibleTiles at fit lists 3x2 level-0 tiles and never negative indices', ...)
it('tile cache evicts least recently used by bytes', ...)
it('select, shift-add and clear', ...)
it('pickAt uses pickExact when only a coarse tile is cached', ...)   // mock core: coarse tile says 0, pickExact says 42 -> 42
it('onlyFlagged dims every unflagged index and nothing else', ...)
it('a seventh visible channel is refused', ...)
it('hashColor is stable', () => expect(hashColor(1)).toEqual(HASH_1))   // HASH_1 computed once from the shader formula and written in the test
it('F, 1, H, O, Esc and Alt+3 map to their actions; none fire while typing', ...)
```

- [ ] **Step 2: Run** `npm run test`. Expect red.
- [ ] **Step 3: Implement** the modules, shaders, components and page.
- [ ] **Step 4: Run** `npm run test && npm run check && npm run build`. Build the debug exe (`cd desktop && npm run tauri build -- --debug --no-bundle`).
- [ ] **Step 5: Smoke test** `test_editor_canvas_is_upright` on a copy of the test dataset, opening the first image at fit with `cq.perf=1`:
  - Image: capture the frame with masks hidden and channel 0 only. Compute the Pearson r between the capture's luminance (cropped to the image rectangle and resized) and the image downsampled to the same size. Compute it again for vertical and horizontal flips. Assert `r_upright > 0.5` and `r_upright - max(r_flipV, r_flipH) > 0.3`.
  - Labels: capture with masks in fill mode and channels off. Assert the IoU of non-black pixels against `labels > 0` is `≥ 0.9` upright and `≥ flipped + 0.2`.
  - Run `pytest tests/desktop/test_desktop_smoke.py -m slow -q -k "upright or analysis"`. Expect pass.
- [ ] **Step 6: Commit** `feat(frontend): WebGL2 editor canvas with pan, zoom, exact pick and select`.

### Task 4: Edit core — delete, merge, undo/redo, tile patches, view-only refusal

**Files:**
- Create: `desktop/src-tauri/src/editor/{ops,history,rle}.rs`, `desktop/src-tauri/tests/editor_edit.rs`, `desktop/src-tauri/tests/fixtures/editor/edit_result.bin`, `desktop/src-tauri/tests/fixtures/editor/vectors/{delete,merge}/*` (generated)
- Modify: `scripts/make_editor_fixtures.py` (delete and merge vectors from `mask_utils.remove_cell` / `merge_cells`); `editor/{mod,labels,stats,protocol}.rs` (dirty tracking, copy-on-write `Arc` tiles); `lib.rs`, `build.rs`, `capabilities/default.json`; `frontend/src/lib/editor/{core,protocol,state,renderer,keys}.ts` with `protocol.test.ts`, `state.test.ts`, `keys.test.ts`; `EditorCanvas.svelte`; `EditorToolbar.svelte` (Delete, Merge, Undo, Redo)

**Interfaces:**
- Consumes: `LabelStore`, `CellStats`, `DisplayIndex`, the handle registry (Task 2); `EditorRenderer`, `state`, `KEYMAP` (Task 3).
- Produces `EditOp`, a serde enum with `#[serde(tag = "op", rename_all = "snake_case")]`. This task adds `Delete { ids: Vec<u32> }` and `Merge { ids: Vec<u32> }`. Merge relabels to the minimum id, like `mask_utils.merge_cells`; fewer than 2 ids is a no-op.
- Produces commands `editor_edit(handle, op: EditOp)`, `editor_undo(handle)` and `editor_redo(handle)`, each returning `tauri::ipc::Response` with an **EditResult**:
  - Every edit command first calls `CellStats::wait_ready()`.
  - A store with `editable = false`, previews included, returns `EditorError::ViewOnly(reason)` before any tile is touched.
  - Framing: `[u32 json_len][json]`, then patches, each `[u32 tx][u32 ty][u16 x][u16 y][u16 w][u16 h][u32 × w·h]` of dense indices in apron-tile coordinates.
  - JSON: `{ edit_id: u64, label: string, changed: CellStatIdx[], removed: number[], new_indices: [index, id][], max_id: number, dirty: boolean, coarse_invalid: [level, tx, ty][], message: string|null }`.
  - An empty undo or redo returns `edit_id: 0` and no patches.
- Operations visit only tiles that intersect the target cells' bboxes from `CellStats`, and never scan the whole image. Patches also cover a neighbour tile's apron when a changed pixel lies on a tile edge. `CellStats` updates area and bbox incrementally; a shrinking cell's bbox is recomputed inside its old bbox only.
- Produces `history`:
  - One `History` per store key `(session_id, condition, base_name, kind)`, held by `EditorHost` for the app's lifetime, with `base: Option<Fingerprint>` = the mask fingerprint its diffs apply to.
  - On `editor_open`, a history whose `base` differs from `Prepared.mask_fingerprint` is dropped.
  - It is unbounded. Each entry is a list of per-tile rectangle diffs with old and new values encoded by `rle::encode(&[u32]) -> Vec<(u32, u32)>` / `rle::decode`.
  - A new edit clears redo. Task 5 updates `base` after each commit.
- Produces `editor::COMMANDS += ["editor_edit", "editor_undo", "editor_redo"]`.
- Produces `keys.ts` additions: `Delete`/`Backspace` → `delete`, `M` → `merge`, `Ctrl+Z` → `undo`, and `Ctrl+Y`/`Ctrl+Shift+Z` → `redo`.
- Produces `core.ts`: `edit(handle, op: EditOp): Promise<EditResult>`, `undo(handle)`, `redo(handle)`; `decodeEditResult(buf: ArrayBuffer): EditResult`, where `EditResult = { meta, patches: LabelPatch[] }` and `LabelPatch = { tx, ty, x, y, w, h, data: Uint32Array }`.
- Applying a result:
  - Register `new_indices`.
  - Call `renderer.patch` for each patch, which updates both the texture and the CPU tile.
  - Drop and refetch the visible `coarse_invalid` tiles, and update `cells`.
  - After a merge the selection is the merged id; after a delete it is empty.
- View-only UI: edit buttons are disabled, and the first edit shortcut shows the toast `This mask is view-only — {reason}`.

- [ ] **Step 1: Failing tests:**

```rust
#[test] fn delete_cell_spanning_four_tiles_clears_only_it()   // patches cover the 4 tiles and neighbour aprons      (Review Focus 4)
#[test] fn apron_updates_on_edge_edit()                       // delete a cell touching x=511: tile (1,0) apron col 0 is 0 (Review Focus 4)
#[test] fn delete_and_merge_match_mask_utils_vectors()        // fixtures/editor/vectors/{delete,merge}: result == Python output, (row,col)->(x,y) noted in cases.json
#[test] fn undo_redo_restore_exact_labels()                   // 50 random deletes/merges; undo all == original; redo all == final
#[test] fn new_edit_clears_redo()
#[test] fn view_only_store_refuses_edit_without_change()
#[test] fn edits_wait_for_cell_scan()                         // 20000² store, delete issued right after open: returns after scan, result correct
#[test] fn history_survives_close_and_reopen()
#[test] fn history_dropped_when_mask_changed_on_disk()        // close, rewrite the npy (new fingerprint), reopen -> undo returns edit_id 0
#[test] fn edit_result_matches_golden()                       // expected bytes written literally in the test from the documented layout
#[test] #[ignore] fn perf_delete_merge_undo_2048()            // --release: 2048², 500 cells; p95 delete, merge(2), undo <= 3 ms
```

```ts
it('decodes the golden edit result', ...)
it('Del deletes, M merges, Ctrl+Z undoes, Ctrl+Y redoes', ...)
it('no action while typing in an input', ...)
it('applying an edit result registers new indices, updates cells and selection', ...)
```

- [ ] **Step 2: Run** the fixture script, `cargo test --test editor_edit` and `npm run test`. Expect red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the Rust and frontend suites (green), plus `cargo test --release --test editor_edit -- --ignored perf_` (green).
- [ ] **Step 5: Commit** `feat(editor): per-cell delete and merge with tile-diff undo/redo`.

### Task 5: Saving — atomic commit, autosave, conflicts, close (lab cut-over gate)

After this task the desktop editor has per-cell select, delete, merge, undo and save, which is what F4 requires. Cut-over itself stays at the end of Phase 2 (F4 ruling).

**Files:**
- Create: `src/cellquant/editor/{commit,state}.py`, `tests/editor/test_commit.py`, `desktop/src-tauri/src/editor/save.rs`, `desktop/src-tauri/tests/editor_save.rs`, `frontend/src/lib/components/editor/SaveIndicator.svelte`
- Modify: `tests/editor/conftest.py` (`tiny_project_signed_in`: `tiny_project` after first-run setup and login through `/auth/setup`, so `get_current_login()` names a real user); `api/routers/editor.py`, `api/schemas/editor.py`; `editor/{mod,engine_api,history}.rs`, `lib.rs`, `build.rs`, `capabilities/default.json`; `frontend/src/lib/editor/{core,state,keys}.ts`; `frontend/src/lib/desktop.ts` (`onExitRequested` gains `flush`); `frontend/src/lib/desktop-exit.test.ts`; `frontend/src/routes/+layout.svelte` (the `onExitRequested` call site); the editor page (save on leaving an image)

**Interfaces:**
- Consumes: `prepare` fingerprints (Task 1); `LabelStore` dirty tiles, `History.base` (Task 4); the `get_session` 423 guard; `get_current_login()`, `get_user_by_username(username)`, and `log_activity(user_id, username, action, resource="", detail=None)`, which is async.
- Produces (engine): `POST /api/v1/editor/{session_id}/commit`.
  - The route is an `async def` that runs the file work in `run_in_threadpool` and then awaits the activity log.
  - Body `CommitRequest { condition, base_name, kind: "cell"|"nuclear"|"video"|"tracked", tmp_name: str, base_fingerprint: Fingerprint|None, force: bool = False }`, where `Fingerprint = { size: int, mtime_ns: int }`. Response `CommitResponse { fingerprint, n_cells, saved_at }`.
  - Responses, in check order:
    - A read-only session gets 423 from the existing guard; the file is untouched.
    - `kind == "tracked"` gets 400 `"Tracked masks are view-only"`.
    - `tmp_name` must match `^\.[^\\/:]+\.cq-\d+\.tmp$` and exist in the target's own folder, otherwise 400.
    - Unless `force` is set: the target exists and its fingerprint differs from `base_fingerprint`, or `base_fingerprint` is `None` but the target now exists → 409 `{"detail": "The mask was changed outside the editor since it was opened", "current": Fingerprint}`.
  - On success:
    - `os.replace(tmp, target)`.
    - For `cell`, set `session.masks[cond][base] = np.load(target)`; for `video`, set `session.video_masks[...]`; `nuclear` holds nothing in memory.
    - Delete `cache_root/renders/<cond>/<base>`.
    - Call `state.mark_saved(session, kind, condition, base_name, login)`.
    - If `get_user_by_username(get_current_login())` finds a user, await `log_activity(user.id, user.username, "mask_edit", resource=f"{condition}/{base_name}", detail={"kind", "n_cells"})`; otherwise skip the log.
- Produces `editor/state.py`, the **single writer** of `<output>/editor/state.json`:
  - Format: `{"version":1,"edited":{kind:{cond:{base:{"by","at"}}}},"stale":{...same...}}`.
  - `load_state(session) -> EditorState`.
  - `mark_saved(session, kind, condition, base_name, login)` writes the entry under **both** `edited[kind]` and `stale[kind]`. Task 10 adds the clearing functions.
  - Writes are atomic (temp file plus `os.replace`) under a module lock. Read-only sessions never write it.
- Produces (Rust):
  - `StoreSnapshot { width, height, dtype: LabelDtype, max_id: u32, tiles: Vec<Arc<LabelTile>> }`, taken under the store lock in O(tiles), with no pixel copy.
  - `save::write_npy(snapshot: &StoreSnapshot, path: &Path) -> Result<(), EditorError>`.
    - Writes a C-order v1.0 header padded to a multiple of 64 and streams by row band of tiles.
    - Calls `sync_all` before returning.
    - The dtype is the source's own if `max_id` fits; otherwise `<i4`, or `<u4` above `i32::MAX`. A store that started empty writes `<i4`.
  - `EngineApi::commit(&CommitRequest) -> Result<Committed { fingerprint: Fingerprint, n_cells: u32, saved_at: String }, EditorError>`. On success `History.base = fingerprint`.
  - Autosave rules:
    - When: a dirty store saves 2 s after its last edit; `editor_save(handle) -> Result<SaveStatus { state, saved_at: Option<String>, fingerprint: Option<Fingerprint> }, EditorError>` saves now.
    - Closing: `editor_close` returns at once; a dirty store stays alive in the background until a save succeeds.
    - Concurrency: a save works on a `StoreSnapshot`, so edits continue during it.
    - Failure: a failed save keeps the store dirty and retries after 2, 4, 8 … 60 s. A `Conflict` stops retries.
    - Cleanup: on a non-preview open, `.<name>.cq-<pid>.tmp` files whose pid is not alive are deleted.
  - Event `editor://save`: `SaveEvent { handle, state: "clean"|"dirty"|"saving"|"saved"|"error"|"conflict", message: Option<String>, saved_at: Option<String> }`.
  - `editor_resolve_conflict(handle, choice: "overwrite"|"discard")`:
    - `overwrite` commits with `force = true`; the history is kept and its `base` becomes the new fingerprint.
    - `discard` reloads the store from disk, clears the image's history (undo and redo) with `base` set to the current file, and (from Task 6) rewrites its journal empty. The person loses exactly the edits they chose to discard.
  - `editor_flush_all() -> FlushReport { saved: u32, failed: Vec<String> }` saves every dirty store, including closing ones.
  - `editor_has_unsaved() -> bool`.
  - `editor::COMMANDS += ["editor_save", "editor_resolve_conflict", "editor_flush_all", "editor_has_unsaved"]`.
- Produces (frontend):
  - `core.ts`: `save(handle)`, `flushAll()`, `resolveConflict(handle, choice)`, `hasUnsaved(): Promise<boolean>`, `onSaveEvent(cb): Promise<UnlistenFn>`. All are no-ops resolving `false` / empty in browser mode.
  - `state.ts` exports `unsavedEdits: Readable<boolean>`, true while any store's last `SaveEvent` is `dirty`, `saving`, `error` or `conflict`.
  - `SaveIndicator` is always visible. Its states are "Saved", "Saving…", "Unsaved changes" and "Not saved — {message}" with **Retry**. A conflict opens a dialog: "This mask was changed outside the editor (for example re-segmented) since you opened it." with **Keep my edits (overwrite)** and **Discard my edits**.
  - `KEYMAP`: `Ctrl+S` → `save`.
  - `desktop.ts`: `onExitRequested({ pending, flush?, cleanup })`.
    - `flush` runs first, capped by the new `EDITOR_FLUSH_TIMEOUT_MS = 3000`; then `cleanup`, keeping its existing `EXIT_CLEANUP_TIMEOUT_MS = 1000`.
    - Neither cap can keep the window open: the close proceeds when they expire, and the journal holds any edit not yet saved.
    - The running-job `ask()` keeps its place: the person's decision comes first.
  - `+layout.svelte` passes `pending: () => (get(sessionId) !== null && get(authToken) !== null) || get(unsavedEdits)` and `flush: flushAll`.

- [ ] **Step 1: Failing tests:**

```python
def test_commit_replaces_mask_atomically_and_reloads_session(tiny_project):
    assert np.array_equal(session.masks["c1"]["A1"], tmp_content) and not tmp.exists()
def test_commit_read_only_is_423_and_file_untouched(tiny_project, holder):
    r = commit(...); assert r.status_code == 423 and mask_bytes() == before
def test_commit_conflict_409_when_mask_changed(tiny_project):                  # np.save over the mask after prepare   (Review Focus 1)
    r = commit(base_fingerprint=fp0); assert r.status_code == 409 and r.json()["current"] == fingerprint(mask) and tmp.exists()
def test_commit_force_overwrites(tiny_project): assert commit(force=True, ...).status_code == 200 and np.array_equal(np.load(mask), tmp_content)
def test_commit_rejects_tmp_outside_mask_folder(tiny_project):
    for bad in ("..\\x.cq-1.tmp", "C:\\x.cq-1.tmp", "x.npy"): assert commit(tmp_name=bad).status_code == 400
def test_commit_tracked_is_400(tiny_project): assert commit(kind="tracked").status_code == 400
def test_commit_marks_edited_and_stale(tiny_project):
    s = load_state(session); assert "A1" in s.edited["cell"]["c1"] and "A1" in s.stale["cell"]["c1"] and s.edited["cell"]["c1"]["A1"]["by"] == login
def test_commit_logs_activity_for_signed_in_user(tiny_project_signed_in):
    assert last_activity() == ("mask_edit", "c1/A1")
def test_commit_without_signed_in_user_still_commits(tiny_project): assert commit(...).status_code == 200
def test_commit_invalidates_render_cache(tiny_project): assert not (cache_root / "renders" / "c1" / "A1").exists()
```

```rust
#[test] fn written_npy_loads_in_python_with_source_dtype()      // sources <u2, <i4, <i8 -> same dtype; np.load equals store
#[test] fn u16_source_widens_when_new_id_exceeds_65535()       // -> <i4
#[test] fn save_during_edit_writes_a_consistent_snapshot()
#[test] fn autosave_after_two_seconds_idle()                   // injected clock
#[test] fn failed_commit_keeps_dirty_and_retries()             // FakeEngine: EngineUnavailable, then Ok
#[test] fn conflict_stops_retries_and_reports()                // FakeEngine: Conflict -> SaveEvent "conflict", no further calls   (Review Focus 1)
#[test] fn overwrite_keeps_history_with_new_base()
#[test] fn discard_clears_history_and_reloads()                // after discard: labels == disk, undo returns edit_id 0           (Review Focus 1)
#[test] fn close_returns_immediately_and_dirty_store_saves_later()
#[test] fn stale_tmp_from_dead_pid_removed_on_open()
#[test] fn view_only_store_never_writes_tmp()
```

```ts
it('SaveIndicator shows each state', ...)
it('close with unsaved edits but no session still flushes', ...)          // desktop-exit.test.ts: pending true via unsavedEdits; flush called before cleanup
it('flush that hangs is abandoned after 3 s and the window closes', ...)  // fake timers
it('running job confirmation still comes before the flush', ...)
```

- [ ] **Step 2: Run** the three suites. Expect red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the three suites (green). Then a live check with `tauri dev` on a temp copy: delete a cell, wait for "Saved", and confirm with `np.load` that the id is gone.
- [ ] **Step 5: Commit** `feat(editor): autosave through an atomic engine commit`.

### Task 6: Journal and crash recovery

**Files:**
- Create: `desktop/src-tauri/src/editor/journal.rs`, `desktop/src-tauri/tests/editor_journal.rs`
- Modify: `Cargo.toml` (`crc32fast`, needed for torn-write detection: tiny, no dependencies), `editor/{mod,save,history}.rs`; the editor page (recovery toast and notice banner; on a change or clear of `sessionId`, call `flushAll()` and then close every handle)

**Interfaces:**
- Consumes: `journal_path`, `login` and fingerprint from `Prepared` (Tasks 1–2), history diffs (Task 4), the commit lifecycle and `editor_resolve_conflict` (Task 5).
- Produces the journal file at `journal_path`, written only for editable, non-preview stores.
  - It starts with the magic `CQJ1`, then `[u32 header_len]` and a JSON header `{version:1, fingerprint: Fingerprint|null, width, height, kind, login, created}`. `login` comes from `Prepared.login`.
  - Records follow, each `[u32 len][u32 crc32(payload)][payload]`. The payload is `[u64 edit_id][u8 1=apply 2=undo 3=redo]` followed by the forward per-tile diffs (`tx, ty, x, y, w, h`, RLE **ids**, not display indices).
  - Exactly one record is written per user action (one Delete, one stroke segment, one undo).
- Writing:
  - A record is written (`write_all`) before the edit command returns.
  - A writer thread calls `sync_data` at most every 100 ms.
  - After a successful commit, and after `discard`, the journal is rewritten empty with the new fingerprint.
- Opening a non-preview store with an existing journal:
  - **Fingerprint matches** (two `null`s match when the mask file is still absent): replay records up to the first short or bad-CRC record and truncate the tail there. The store becomes dirty, `OpenInfo.recovered_edits` = the number of records replayed, the replayed edits become history entries, and autosave runs.
  - **Fingerprint differs:** rename the journal to `<name>.cqj.orphaned-<YYYYMMDD-HHMMSS>` and set `journal_notice = "Unsaved edits made by {login} on {created} could not be applied because the mask has changed since. They were kept in {file}."`.
- Frontend: a toast `Recovered {n} unsaved edit(s) on {condition}/{base}` and a persistent `journal_notice` banner. Previews never show either.

- [ ] **Step 1: Failing tests:**

```rust
#[test] fn replay_after_crash_restores_edits()          // 20 edits, drop store without save, reopen -> labels equal, recovered_edits == 20   (Review Focus 2)
#[test] fn engine_down_edits_survive()                  // FakeEngine commit EngineUnavailable; drop; reopen -> replayed                     (Review Focus 2)
#[test] fn torn_tail_record_is_ignored()                // last record cut by 3 bytes -> 19 replayed, file truncated
#[test] fn journal_emptied_after_commit()
#[test] fn discard_empties_journal()
#[test] fn fingerprint_mismatch_orphans_journal()       // notice names the login from the header
#[test] fn undo_and_redo_are_journalled()
#[test] fn preview_open_does_not_replay_and_upgrade_does()
#[test] fn read_only_store_writes_no_journal()
#[test] #[ignore] fn perf_journal_append_brush_record() // <= 0.5 ms
```

- [ ] **Step 2–4: Red, implement, green** (Rust and frontend suites). Re-run `cargo test --release --test editor_edit -- --ignored perf_` with the journal active and check that the Task 4 budgets still hold.
- [ ] **Step 5: Commit** `feat(editor): edit journal with crash recovery`.

### Task 7: Drawing tools — brush, eraser, draw cell, split, grow/shrink, wand

**Files:**
- Create: `desktop/src-tauri/src/editor/raster.rs`, `desktop/src-tauri/tests/editor_ops_vectors.rs`, `desktop/src-tauri/tests/fixtures/editor/vectors/{polygon,flood}/*` (generated), `frontend/src/lib/editor/{tools,tools.test}.ts`
- Modify: `scripts/make_editor_fixtures.py`; `editor/{ops,mod}.rs`, `lib.rs`, `build.rs`, `capabilities/default.json`; `keys.ts`; `EditorCanvas.svelte` (brush preview circle, polygon rubber band, split line); `EditorToolbar.svelte`

**Interfaces:**
- Consumes: `EditOp`, history and patches (Task 4); the level-0 channel tiles from the pyramid (Task 2); the selected-cell dilate/erode logic in `api/routers/masks.py`. The fixture script imports it there now; Task 8 moves it into `ops.apply_op` without changing it, and switches the script's import to `ops`.
- Produces the `EditOp` variants. All points are image coordinates `[x, y]`.
  - `AddPolygon { points: Vec<[f32; 2]> }`. Rasterised exactly like `skimage.draw.polygon(rows, cols, shape)` and written only on background (`add_cell(..., overwrite_existing=False)`). The new id is `max_id + 1`. Fewer than 3 points, or zero pixels, is a no-op with a message.
  - `Brush { stroke_id: u32, points: Vec<[f32; 2]>, radius: f32, label: Option<u32>, erase: bool, overwrite: bool }`.
    - Disks are stamped along each segment at a spacing of at most `radius/2`.
    - The painting label is `label` when given; the UI passes the single selected id. Otherwise it is the id under the first point if non-zero, otherwise a new id.
    - Without `overwrite`, painting changes only pixels that are 0 or already that id.
    - Erasing sets pixels to 0: any id, or only `label` when it is given.
    - Ops with the same `stroke_id` form one history entry and one journal record per segment. `editor_end_stroke(handle, stroke_id)` closes it.
  - `Split { points: Vec<[f32; 2]> }`.
    - The polyline is rasterised 4-connected. For each cell it crosses, the line pixels are removed and the rest is split into 4-connected components.
    - The largest component keeps the id; the others get new ids.
    - Each line pixel goes back to the adjacent component with the most 4-neighbours; ties go to the smaller id.
    - Cells not separated are unchanged. If no cell is split, the message is "The line does not cut any cell in two".
  - `Grow { ids }` / `Shrink { ids }`: one iteration with the cross structuring element. The result is identical to the engine's selected-cell `dilate` / `erode` logic with `iterations=1`, the code that Task 8 moves into `ops.apply_op` unchanged. Empty `ids` is a no-op, and the UI shows "Select cells first".
  - `FloodAdd { x: u32, y: u32, threshold: f32, channel: u8 }`: identical to `add_cell_from_click` on that channel's level-0 plane (tolerance `value·threshold`, 4-connectivity, background only, no-op on a cell). The default threshold is 0.3 and the default channel is 0. The search is bounded to 4096×4096 around the click, with the message "Region was larger than 4096 px and was cut off" when that bound is hit.
- Produces `tools.ts`:
  - `type Tool = 'select'|'brush'|'erase'|'draw'|'split'|'wand'` and `createToolController(tool, deps): { down(e), move(e), up(e), key(e), cancel() }`, which emits `EditOp`s.
  - Draw: drag for freehand; click to add vertices; double-click or `Enter` closes; `Esc` cancels.
  - Brush: radius 1–200 px, changed with `[` / `]` in 1 px steps; `Alt` held means overwrite.
- Produces `KEYMAP` entries:
  - Tools: `B` brush, `E` eraser, `D` draw, `S` split, `W` wand.
  - Selection: `+` / `=` grow, `-` shrink.
  - While brush or eraser is active, `[` / `]` resize, and image navigation moves to `PgDn` / `PgUp` (the navigation itself is Task 9).
- Produces `editor::COMMANDS += ["editor_end_stroke"]`.
- Fixture script additions, saved as `.npy` plus `cases.json` with `(row, col)` converted to `x, y` in the JSON:
  - `add_cell` on convex, concave and partly off-image polygons.
  - `add_cell_from_click` on a u16 and an f32 plane.
  - Selected-cell `dilate` / `erode` with `iterations=1`.

- [ ] **Step 1: Failing tests:**

```rust
#[test] fn polygon_matches_skimage_vectors()
#[test] fn grow_shrink_match_engine_vectors()
#[test] fn flood_matches_add_cell_from_click_u16_and_f32()
#[test] fn split_line_across_cell_makes_two_cells_and_keeps_area()   // area(id)+area(new) == area before
#[test] fn split_line_missing_cells_is_noop_with_message()
#[test] fn brush_stroke_is_one_undo_entry()
#[test] fn brush_does_not_take_pixels_from_other_cells_without_overwrite()
#[test] fn brush_across_tile_seam_patches_both_tiles()
#[test] fn grow_with_no_ids_is_noop()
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
- Create: `src/cellquant/editor/ops.py`, `tests/editor/test_ops.py`, `tests/editor/fixtures/menu_ops_reference.npz`, `desktop/src-tauri/tests/editor_menu_ops.rs`
- Modify: `scripts/make_editor_fixtures.py` (grow/shrink vectors now come from `ops.apply_op`; `--check` must still pass, which proves the move changed nothing), `api/routers/masks.py` (the five endpoints call `ops.apply_op`; Task 13 deletes them), `api/routers/editor.py`, `api/schemas/editor.py`, `editor/{mod,engine_api}.rs`, `lib.rs`, `build.rs`, `capabilities/default.json`, `EditorToolbar.svelte` (Mask menu), `core.ts`

**Interfaces:**
- Consumes: the commit lifecycle (Task 5), history (Task 4), `check_staged` and `Prepared.staged_dir` (Task 2), `mask_utils`.
- Produces `ops.apply_op(masks: np.ndarray, op: Literal["dilate","erode","smooth","fill_holes","clean_small"], cell_ids: list[int], *, iterations=1, sigma=1.0, max_hole_size=None, min_size=50) -> np.ndarray`. This is the one implementation.
  - The bodies of `masks.py`'s dilate, erode, smooth, fill-holes and clean-small endpoints **move** here, and those endpoints become one-line calls to it.
  - `dilate`, `erode`, `smooth`: unchanged code, with and without `cell_ids`.
  - `fill_holes` with empty `cell_ids` is unchanged. With `cell_ids` (new behaviour) it fills only the selected cells' holes and leaves every other pixel unchanged.
  - `clean_small` with empty `cell_ids` is unchanged, including the sequential relabel. With `cell_ids` (new behaviour) it removes selected cells smaller than `min_size` and does **not** relabel.
- Produces `POST /api/v1/editor/{session_id}/op` (sync def):
  - Body `OpRequest { condition, base_name, kind, op, cell_ids, iterations, sigma, max_hole_size, min_size, fingerprint: Fingerprint }`.
  - It reads the committed mask, returns 409 if the fingerprint differs, writes `staged_dir()/<uuid4>.npy` and returns `{ staged_path }`.
  - A read-only session gets 423.
- Produces Rust `EngineApi::op(&OpRequest) -> Result<Staged { staged_path: PathBuf }, EditorError>` and `editor_run_op(handle, req: MenuOp { op, cell_ids, iterations, sigma, max_hole_size, min_size }) -> Response` (EditResult).
  - A view-only store is refused first.
  - Otherwise it waits for the scan, saves (commits), calls `op`, and runs `check_staged(staged_path, &prepared.staged_dir)`.
  - It diffs the staged file tile by tile against the store and applies the result as one history entry labelled with the op. Then it deletes the staged file.
- Produces `editor::COMMANDS += ["editor_run_op"]`.
- Frontend:
  - The Mask menu acts on the selection if it is non-empty, otherwise on all cells, and labels which: "(3 selected)" or "(all cells)".
  - Its parameters are iterations, sigma, max hole size and min size, with the current defaults.
  - While the op runs, the menu shows an indeterminate "Working…" and that image's edit actions are disabled.
  - `core.runOp(handle, req): Promise<EditResult>`.

- [ ] **Step 1: Capture the reference** before touching `masks.py`.
  - Run a one-off script under `tests/editor/` (committed with the fixture) through `TestClient` on `tiny_project` masks. It calls the **unmodified** endpoints: dilate, erode and smooth with and without `cell_ids`, and fill-holes and clean-small without selection.
  - Save each output to `menu_ops_reference.npz`.
- [ ] **Step 2: Failing tests:**

```python
def test_apply_op_matches_captured_reference(tiny_project):   # every case in menu_ops_reference.npz: np.array_equal(apply_op(...), ref)
def test_legacy_endpoints_now_call_apply_op(tiny_project):    # PUT .../dilate output == apply_op output (one code path)
def test_fill_holes_selection_fills_only_selected():          # two cells with holes, select one: its hole filled, the other's not, all else equal
def test_clean_small_selection_removes_only_selected_small_and_keeps_ids(): # unselected small cell kept; no relabel
def test_op_read_only_is_423(tiny_project, holder): ...
def test_op_conflict_409(tiny_project): assert op(fingerprint=stale_fp).status_code == 409
def test_staged_file_is_in_user_cache_not_output(tiny_project): assert Path(r["staged_path"]).parent == paths.staged_dir()
```

```rust
#[test] fn run_op_applies_staged_diff_as_one_undo()   // FakeEngine returns a staged npy inside staged_dir
#[test] fn staged_path_outside_staged_dir_is_rejected()
#[test] fn view_only_refuses_run_op()
```

- [ ] **Step 3: Run** the tests. Expect red. **Step 4: Implement.**
- [ ] **Step 5: Run** the suites. Expect green.
- [ ] **Step 6: Commit** `feat(editor): whole-image mask operations as undoable edits`.

### Task 9: Navigation — cell list, flags, Tab, images, conditions, preload

**Files:**
- Create: `src/cellquant/editor/flags.py`, `tests/editor/test_flags.py`, `frontend/src/lib/editor/{nav,nav.test}.ts`, `frontend/src/lib/components/editor/CellList.svelte`
- Modify: `tests/editor/conftest.py` (`tiny_project_quantified`: `tiny_project` quantified on CPU with no mito markers), `api/routers/editor.py`, `client.ts` (`getCellFlags`), `keys.ts`, `state.ts`, the editor page

**Interfaces:**
- Consumes: `editor_cells` / `CellStatIdx` (Task 2), `centreOnBox` and `refreshIndexState` (Task 3), `openImage` / `closeImage` / `save` (Tasks 3, 5), the `conditions` store; the per-image frame manifest (Task 10, when present).
- Produces `GET /api/v1/editor/{session_id}/flags?condition=&base_name=` → `{ quantified: bool, stale: bool, flags: dict[int, list[str]] }`.
  - The rows are `session.results_df` (or `load_results()`) where `Condition == condition` and `ImageSet == base_name`.
  - Each true `is_outlier_<x>` column adds `"outlier:<x>"`.
  - `stale` is true when the image is in `state.stale["cell"]` or `state.stale["nuclear"]`.
  - `"qc_rejected"` is inferred only when the image is quantified and not stale: a mask id with no result row. A stale image gets no `qc_rejected` flags, so cells drawn after quantification are never mislabelled.
- Produces `nav.ts`:
  - Cells: `type CellSort = 'id'|'area'|'flag'`; `sortCells(cells, sort, flags): CellStatIdx[]`, where `flag` puts flagged first, then sorts by id; `nextCell(order, currentId: number | null, dir: 1 | -1): CellStatIdx | null`, which wraps.
  - Images and conditions: `imageList(conditions, cond): string[]`; `stepImage(conditions, cond, base, dir)` and `stepCondition(conditions, cond, dir)`, both returning `{condition, base} | null`. `stepImage` stays inside the condition without wrapping; `stepCondition` goes to the first image of the next condition that has images.
  - Preload: `neighbours(conditions, cond, base): {condition, base}[]`.
- Keys:
  - Cells: `Tab` / `Shift+Tab` select the next or previous cell in list order and call `centreOnBox`. Tab's default is prevented only while the editor area has focus.
  - Images: `]` / `[`, or `PgDn` / `PgUp` while brush or eraser is active.
  - Conditions: `Ctrl+]` / `Ctrl+[`, or `Ctrl+PgDn` / `Ctrl+PgUp` while brushing.
- `CellList`:
  - Virtualised. Each row shows a swatch (`hashColor`), id, area and flags; a sort selector sits on top.
  - The **Only flagged** toggle sets `state.onlyFlagged`, which drives `FLAG_DIMMED` through `refreshIndexState`; nothing else dims cells.
  - Clicking a row selects the cell and centres on it. The header reads "N cells · M flagged". While the scan runs, it shows "Indexing cells…".
- Image switching and preload:
  - On switch: call `save` on the old handle without awaiting it, then `closeImage` (Task 5 keeps a dirty store alive); open the new image with `preview: false`; fit it; keep the mask kind and display settings.
  - After an image opens: open its two neighbours with `preview: true` and fetch their fit-level tiles into the CPU cache. Previews run no recovery, autosave or edit state.
  - At most current + 2 previews stay open.

- [ ] **Step 1: Failing tests:**

```python
def test_flags_map_outlier_columns(tiny_project_quantified): assert "outlier:area" in r["flags"][outlier_id]
def test_flags_mark_qc_rejected_cells(tiny_project_quantified): assert r["flags"][rejected_id] == ["qc_rejected"]
def test_stale_image_gets_no_qc_rejected(tiny_project_quantified):   # commit an edit adding a cell; r["stale"] and new id not in r["flags"]
def test_flags_unquantified_image(tiny_project): assert r == {"quantified": False, "stale": False, "flags": {}}
```

```ts
it('sort by flag puts flagged first then by id', ...)
it('nextCell wraps both ways', ...)
it('stepImage returns null at the last image', ...)
it('stepCondition skips conditions without images', ...)
it('neighbours are opened as previews and the target as a full store', ...)   // mock core: openImage calls carry preview flags
it('Tab is not captured while typing', ...)
```

- [ ] **Step 2–4: Red, implement, green.** Do a live check with `tauri dev`: Tab cycles cells, `]` switches image, and the neighbour image shows instantly.
- [ ] **Step 5: Commit** `feat(editor): cell list, flags and keyboard navigation with preload`.

### Task 10: Staleness, partial update (CTCF and video traces) and the re-segmentation guard

**Files:**
- Create: `tests/editor/test_stale_update.py`, `tests/editor/fixtures/quant_reference.parquet`, `frontend/src/lib/components/editor/{StaleBanner.svelte,StaleBanner.test.ts}`, `frontend/src/routes/segmentation/segmentation.test.ts`
- Modify: `tests/editor/conftest.py` (`stub_cellpose`), `src/cellquant/editor/state.py`, `src/cellquant/tasks/worker.py`, `api/routers/{editor,quantification,video,segmentation}.py`, `api/schemas/{editor,quantification,video,segmentation}.py`, `client.ts`, `routes/results/+page.svelte`, `routes/video/+page.svelte`, `routes/segmentation/+page.svelte`

**Interfaces:**
- Consumes: `state.mark_saved` (Task 5), `editor://save` events (Task 5), the journal path rule `<mask dir>/.edits/<mask file>.cqj` (Task 1), the existing task progress UI, the segmentation worker's `skip_existing` reporting path.
- Test fixture `stub_cellpose` monkeypatches `CellposeEngine` with a CPU stub that returns a fixed label pattern different from the saved masks.
- Produces `state.py` additions:
  - `clear_stale(session, kinds: set[str], items: list[tuple[str, str]] | None, before: datetime)`. `None` means all items. Only entries saved before `before` are removed.
  - `edited_items(session, kinds: set[str]) -> list[tuple[str, str]]`.
  - `clear_edited(session, kinds: set[str], items: list[tuple[str, str]])` removes those `edited` entries and deletes each item's journal at `<mask dir>/.edits/<mask file>.cqj`. `stale` entries are left alone.
- Produces **per-image frames**, written by the worker:
  - Files: `results/quant_params.json` (the run's full params) and `results/per_image/manifest.json` = `{cond: {base: {"mask_fp": Fingerprint, "nuclear_fp": Fingerprint|null, "params_sha": str, "rows": int, "file": str|null}}}`.
  - `params_sha` is the sha256 of the canonical JSON of the params. `nuclear_fp` is set only when stage 3b read an edited nuclear file.
  - A frame is stored as `results/per_image/<cond>/<base>.parquet` exactly as the full run appends it (after the `background_method` column is added), and only when `len(df) > 0`; otherwise `rows: 0, file: null`.
  - A frame is **reusable** only when its `mask_fp`, `nuclear_fp` and `params_sha` all equal the current mask file, edited-nuclear file and saved params. A re-segmented or otherwise changed image is therefore never reused.
- Worker `run_quantification_task(..., only: list[tuple[str, str]] | None = None)`:
  - It writes the params and the manifest as above on every run.
  - With `only`, it recomputes the images in `only` and every image whose frame is not reusable, and reads the rest back from disk.
  - The combined frame is `pd.concat([frames of images with rows > 0 in session.masks iteration order], ignore_index=True)`, which reproduces the full run's concat exactly. Then stages 5 and 6 run unchanged.
  - On success, `clear_stale({"cell","nuclear"}, only, before=task_start)`. A full run clears all CTCF entries saved before its start.
- Nuclear (**controller ruling**): when mito correction is active and `(cond, base)` is in `edited["nuclear"]`, stage 3b reads `get_nuclear_mask_path` instead of running the nuclear model. Unedited images keep byte-identical numbers, pinned by `test_full_quantification_on_unedited_masks_unchanged` and `test_edited_nuclear_mask_used_only_when_edited`.
- Produces `GET /api/v1/editor/{session_id}/stale` → `StaleResponse { ctcf: [{condition, base_name, kinds}], video: [{condition, base_name}], ctcf_update: "partial"|"full"|"unavailable", video_update: "partial"|"unavailable" }`.
  - CTCF is stale when a `cell` or `nuclear` mask is stale.
  - `ctcf_update` is `"partial"` when `quant_params.json` and the manifest both exist, `"full"` when only the params exist, and `"unavailable"` otherwise.
- Produces `POST /api/v1/quantification/update` body `{session_id}` → `TaskResponse`.
  - It reuses the saved params with `gpu=` as today.
  - It runs partial (`only` = stale items) or full according to `ctcf_update`.
  - Nothing stale → 409 "Nothing to update".
  - `"unavailable"` → 409 "Run quantification once from the Quantification page; later edits can then be updated here."
- Worker `run_video_task(..., only=None, use_saved_masks=False)`:
  - It writes `results/video_params.json` and `results/video_per_video/manifest.json` (the same keying, with `mask_fp` of `_video_masks.npy`), plus `<cond>/<base>_{traces,summary}.parquet`.
  - With `use_saved_masks`, masks come from `get_video_mask_path`; there is no segmentation, and the projection is still computed.
  - With `only`, it recomputes those videos plus any non-reusable ones and concatenates the per-video frames in target order, skipping empty ones as the full run does.
- Produces `POST /api/v1/video/update` → `TaskResponse`; it clears video stale entries.
- Re-segmentation guard (**controller ruling**: never silently overwrite hand edits):
  - `SegmentationRequest` gains `edited: Literal["overwrite", "skip"] | None = None`. The request has no `condition` field, and the worker visits every condition.
  - `POST /api/v1/segmentation/run` computes the image sets the run would segment (all conditions, minus those `skip_existing` would skip) that are in `edited_items(session, {"cell", "nuclear"})`.
  - Some are edited and `edited` is `None` → 409 `{"detail": "edited_masks", "edited_count": n, "edited": [{"condition", "base_name"}]}`. No task is submitted.
  - `"skip"`: the worker passes over those images entirely. Their cell and nuclear masks, edited entries and journals stay untouched. Each is reported as `Skipped {cond}/{base} (edited in the editor)`, the same way `skip_existing` reports.
  - `"overwrite"`: segmentation runs as today, and each image calls `clear_edited(session, {"cell", "nuclear"}, [(cond, base)])` right after its new masks are saved.
  - No edited images → behaviour identical to today, with or without `edited`.
  - Segmentation page: on that 409, show a confirm "{n} image(s) have masks edited by hand." with **Skip edited images** (default, focused) and **Overwrite edits**, then resubmit with the choice. Cancel submits nothing.
  - `client.ts`: `runSegmentation(params & { edited?: 'overwrite' | 'skip' })`, which rejects with `ApiError(409)` carrying `edited_count`.
- `StaleBanner`:
  - Results page: "{n} image(s) edited since the last quantification — **Update**". The `unavailable` variant has no button and gives the guidance text.
  - Video page: "{n} video ROI set(s) edited since traces were computed — **Update**".
  - It refreshes on mount and on `editor://save` "saved".

- [ ] **Step 1: Capture the reference.** With the **unmodified** worker, run a full CPU quantification of `tiny_project` and save `results_df` to `tests/editor/fixtures/quant_reference.parquet`.
- [ ] **Step 2: Failing tests** (CPU only; mito tests use `stub_cellpose`):

```python
def test_full_quantification_on_unedited_masks_unchanged(tiny_project):   # G7
    pd.testing.assert_frame_equal(run_full(), pd.read_parquet(REF), check_exact=True)
def test_per_image_frame_parquet_round_trip_is_exact(tiny_project_quantified):
    pd.testing.assert_frame_equal(pd.read_parquet(frame_file), in_memory_frame, check_exact=True)
def test_partial_update_equals_full_run(tiny_project_quantified):     # commit A1 with one cell deleted; update
    pd.testing.assert_frame_equal(after_update, fresh_full_run_on_same_masks, check_exact=True)  # row order and outlier flags included
def test_resegmented_image_is_never_reused(tiny_project_quantified):  # overwrite A2's mask outside the editor (not stale), edit A1, update
    assert manifest["c1"]["A2"]["mask_fp"] == fingerprint(A2_mask) and after_update.equals(fresh_full_run)
def test_empty_image_frames_are_skipped_on_combine(tiny_project_quantified):  # A2 mask all zeros
    assert manifest["c1"]["A2"]["rows"] == 0 and partial == full
def test_update_clears_only_entries_saved_before_task_start(): # an edit committed during the task stays stale
    assert ("c1","A1") in stale_after
def test_update_without_params_is_409_with_guidance(): assert r.status_code == 409 and "Quantification page" in r.json()["detail"]
def test_project_without_manifest_gets_full_update(): assert ctcf_update == "full" and all images recomputed
def test_edited_nuclear_mask_used_only_when_edited(stub_cellpose):    # stub records segment_single calls
    assert calls == [("c1","A2"), ("c2","A1"), ("c2","A2")]   # none for edited c1/A1, whose file was read
def test_video_update_equals_full_run_with_saved_masks(tiny_video_project):
    pd.testing.assert_frame_equal(after_update_traces, full_run_saved_masks_traces, check_exact=True)
def test_stale_endpoint_on_read_only_session_reads_holder_state(tiny_project, holder): assert r["ctcf"] == [{"condition":"c1","base_name":"A1","kinds":["cell"]}]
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
it('StaleBanner shows the count and hides the button when unavailable', ...)
```

- [ ] **Step 3: Run** the tests. Expect red. **Step 4: Implement.**
- [ ] **Step 5: Run** the Python suite (including `tests/desktop/test_baseline_regression.py`) and the frontend suite. Expect green.
- [ ] **Step 6: Commit** `feat(engine): stale results after mask edits, partial update, re-segmentation guard`.

### Task 11: Nuclear masks, video ROIs and tracked masks in the editor

**Files:**
- Create: `tests/editor/test_kinds.py`, `frontend/src/lib/editor/{kinds,kinds.test}.ts`
- Modify: `tests/editor/conftest.py`:
  - `tiny_video_project`: a 3-frame u16 time-lapse with a saved projection and video mask.
  - `tiny_project_tracked`: tracked masks injected into `session.tracked_masks`.
- Modify: the editor page (kind switcher, deep link), `state.ts`, `routes/video/+page.svelte` ("Edit ROIs"), `routes/tracking/+page.svelte` ("View masks")

**Interfaces:**
- Consumes: `prepare(kind)` and `available_kinds` (Task 1), commit including its 400 for tracked (Task 5), stale paths (Task 10).
- Produces `kinds.ts`:
  - `type EditorKind = 'cell'|'nuclear'|'video'|'tracked'`, `KIND_LABELS`, and `parseEditorQuery(url: URL): { condition: string; base: string; kind: EditorKind } | null`.
  - `kindButtons(available: string[], current: EditorKind): { kind: EditorKind; label: string; enabled: boolean; active: boolean }[]`.
- The editor route reads `?condition=&base=&kind=` and opens that image and kind.
- The kind switcher reads **Cells | Nuclei | Video ROIs | Tracked**. Only `available_kinds` are enabled. Switching saves the current store and opens the same image in the other kind.
- Video ROIs show the single `projection` channel.
- Tracked shows `View only — tracked time-lapse masks cannot be edited`.

- [ ] **Step 1: Failing tests:**

```python
def test_video_commit_updates_video_masks_and_marks_video_stale(tiny_video_project):
    assert np.array_equal(session.video_masks["c1"]["V1"], saved) and stale_response()["video"] == [{"condition":"c1","base_name":"V1"}]
def test_nuclear_commit_marks_ctcf_stale(tiny_project): assert stale_response()["ctcf"][0]["kinds"] == ["nuclear"]
def test_tracked_prepare_is_view_only_from_cache(tiny_project_tracked): assert not r["editable"] and Path(r["mask_path"]).is_relative_to(paths.cache_dir())
```

```ts
it('deep link opens the requested kind', ...)
it('unavailable kinds are disabled', ...)
```

- [ ] **Step 2–4: Red, implement, green.** Do a live check: Video page → Edit ROIs → delete one ROI → the Video page banner appears.
- [ ] **Step 5: Commit** `feat(editor): nuclear, video-ROI and view-only tracked masks`.

### Task 12: ImageJ/Fiji — RoiSet beside the mask, import, Open in Fiji

**Files:**
- Create: `src/cellquant/editor/{roiset,roi_import}.py`, `tests/editor/test_roi_io.py` (with hand-built byte fixtures), `desktop/src-tauri/src/editor/fiji.rs`, `desktop/src-tauri/tests/editor_import.rs`
- Modify: `core/io/roi_export.py` (decoder), `api/routers/editor.py`, `api/schemas/editor.py`, `editor/{mod,engine_api}.rs`, `lib.rs`, `build.rs`, `capabilities/default.json`, `EditorToolbar.svelte` (Import ROIs…, Write RoiSet, Open in Fiji), `core.ts`, the editor page (RoiSet on leaving an image)

**Interfaces:**
- Consumes: commit (Task 5); `Prepared.roiset_path`, `fiji_image_path` and `staged_dir`, and `check_staged` (Tasks 1–2); staged-apply diffing (Task 8); `pickFile` (Phase 1).
- Produces `roiset.encode_cell_roi(crop: np.ndarray[bool], top: int, left: int, name: str) -> tuple[bytes, bool]`.
  - It emits a **traced** ROI (type 8): the outer boundary of the cell's largest 4-connected component, traced along pixel edges with vertices on integer pixel corners.
  - If any coordinate exceeds 32767, it uses sub-pixel float coordinates (options bit 128, version 228 with header2).
  - The returned bool is `exact`. It is true when the cell has one component and no holes; then the ROI rasterised by the ImageJ rule gives back exactly the cell's pixels.
  - Cells with holes or several fragments are written as the outer boundary of their largest component and reported as `lossy`.
  - The Export screen keeps its current encoder unchanged.
- Produces `roiset.write_roiset(mask_path: Path, roiset_path: Path) -> RoisetReport { n_cells, lossy_ids: list[int], reused: int }`.
  - It finds every cell's crop with `scipy.ndimage.find_objects`, which is O(pixels) once, never once per cell.
  - It is incremental: a sidecar `<roiset>.index.json` keeps, per cell, the sha1 of its crop bytes and its bbox. Unchanged cells reuse their encoded entry from the previous zip.
  - ROI names are `Cell_{id}`.
  - It writes to a temp file and then `os.replace`s it.
- Produces `POST /api/v1/editor/{session_id}/roiset` body `{condition, base_name, kind}` → `RoisetReport`.
  - A read-only session gets 423.
  - It is a no-op returning the previous report when the sidecar's recorded mask fingerprint equals the current one.
- **When the RoiSet is written** (never per commit):
  - On leaving an image, once that image's save has settled: the frontend calls `roiset` if the image has 20 000 cells or fewer.
  - On window close, inside the `flush` step and its 3 s cap; best effort.
  - On demand: the Mask menu's **Write RoiSet** and **Open in Fiji**, at any cell count.
  - Above 20 000 cells (`ROISET_AUTO_MAX_CELLS = 20000`), only on demand.
- Produces `roi_export.decode_roi(data: bytes) -> RoiShape | None` and `roi_export.load_roiset(path: Path) -> list[tuple[str, RoiShape]]`, the latter for a `.roi` or `.zip`.
  - `RoiShape(kind: str, polygons: list[np.ndarray], rect: tuple | None, oval: tuple | None)`, with polygons as `(x, y)` float arrays in ImageJ pixel coordinates.
  - Supported: polygon (0), rect (1), oval (2), freehand (7), traced (8), composite (rect type with a non-zero shape-ROI size; subpaths combined by even-odd fill), and sub-pixel coordinates.
  - Line, point and angle types return `None` and are reported as skipped.
  - The existing `load_imagej_roi` stays for current callers.
- Produces `roi_import.rasterize_rois(named_shapes, shape) -> tuple[np.ndarray[int32], list[str]]`.
  - It uses the **ImageJ rule**: a pixel `(x, y)` belongs to a polygon when its centre `(x+0.5, y+0.5)` is inside, by even-odd. Rects are exact; ovals use the centre-inside-ellipse rule and are approximate against ImageJ's polygonised oval.
  - Ids: if every name matches `Cell_(\d+)` and the ids are unique, those ids are kept, so export → import keeps `CellID`s. Otherwise the ids are 1..n in file order.
  - A later ROI wins an overlap.
- Produces `POST /api/v1/editor/{session_id}/import-rois` body `{condition, base_name, kind, path}` → `{staged_path, n_rois, skipped: list[str]}`. A read-only session gets 423; a missing or unreadable file gets 400.
- Produces Rust `editor_import_rois(handle, path: String, mode: "replace"|"add") -> Response` (EditResult).
  - It waits for the scan and runs `check_staged` on the result, then applies it as one history entry.
  - `replace`: the store becomes the staged labels, ids as staged.
  - `add`: staged ids are offset by `max_id` and written over existing pixels (last wins).
  - The message reads "Imported {n} ROIs; {k} overlapped existing cells".
- Produces Rust `open_in_fiji(handle, fiji_exe: String) -> Result<(), EditorError>`.
  - It validates the exe: the file name must match `(?i)^(imagej|fiji)[\w.-]*\.exe$` and the file must exist.
  - It saves, calls the engine `roiset` endpoint and waits for it, then spawns `fiji_exe <Prepared.fiji_image_path> <Prepared.roiset_path>`, detached. For video that image path is the time-lapse file, never the projection `.npy`.
  - It is refused for view-only stores, which have no RoiSet path.
- Produces `editor::COMMANDS += ["editor_import_rois", "open_in_fiji"]`.
- Frontend:
  - **Import ROIs…** opens `pickFile` with filters `roi` and `zip`, then a Replace / Add choice.
  - **Open in Fiji** asks for `Fiji.exe` once via `pickFile` and stores it in `localStorage['cq.fijiPath']`; per-login settings come in Phase 3.

- [ ] **Step 1: Failing tests:**

```python
def test_decode_each_roi_type(): # hand-built bytes per ImageJ RoiDecoder offsets
    assert [decode_roi(b).kind for b in (POLY, FREEHAND_SUBPIXEL, TRACED, RECT, OVAL, COMPOSITE_HOLE)] == ["polygon","freehand","traced","rect","oval","composite"] and decode_roi(LINE) is None
def test_exact_cells_round_trip_pixel_for_pixel():   # single-component, hole-free cells incl. 1-px and 2x1 cells
    labels, _ = rasterize_rois(load_roiset(write_roiset(...)), shape); assert np.array_equal(labels, mask)
def test_lossy_cells_are_reported(): # a ring cell and a two-fragment cell
    assert report.lossy_ids == [ring_id, frag_id]
def test_coordinates_beyond_32767_use_subpixel_and_round_trip(): # 40000x8 mask, one cell at x=39990
def test_roiset_is_incremental(): # rewrite after deleting one of 50 cells
    assert report.reused == 49 and report.n_cells == 49
def test_roiset_not_written_by_commit(tiny_project): commit(...); assert not roiset_path.exists()
def test_roiset_endpoint_read_only_is_423(tiny_project, holder): ...
def test_import_keeps_cell_ids_from_names(): assert set(np.unique(labels)) == {0, 3, 17}
def test_import_read_only_is_423(tiny_project, holder): ...
def test_roiset_perf_100k_cells(): # @pytest.mark.slow; 16384² synthetic, 100k cells: first write < 60 s, incremental rewrite after one delete < 10 s
```

```rust
#[test] fn import_add_mode_last_wins_and_counts_overlaps()
#[test] fn import_replace_mode()
#[test] fn import_staged_path_checked()
#[test] fn fiji_exe_name_is_validated()
#[test] fn open_in_fiji_refused_for_view_only()
```

- [ ] **Step 2–4: Red, implement, green.** Do a manual check if Fiji is installed: Open in Fiji shows the image with its ROIs in the ROI Manager.
- [ ] **Step 5: Commit** `feat(editor): RoiSet.zip beside the mask, ROI import and Open in Fiji`.

### Task 13: Remove the old editor paths

**Files:**
- Delete:
  - Frontend: `frontend/src/lib/components/viewer/{ImageJViewer,MaskEditor,ImageViewer,MaskOverlay,ChannelControls}.svelte`.
  - Engine: `src/cellquant/api/routers/napari.py`, `src/cellquant/core/napari_bridge.py`, `src/cellquant/core/segmentation/edit_history.py`, `src/cellquant/tiles/converter.py` (only `images.py` and `masks.py` import it).
- Modify:
  - Frontend: `frontend/package.json` (drop `imjoy-core` and `ol`); `vite.config.ts` (imjoy remnants); `client.ts` (drop the functions for removed endpoints, `launchNapari` and `getImageMetadata`); `routes/editor/+page.svelte` (browser branch: "The ROI editor is part of the CellQuant desktop app.").
  - Engine: `pyproject.toml` (drop the `napari` extra and its mention in `all`); `api/app.py`.
  - `api/routers/masks.py`: keep `stats` and `render`, delete the rest, including the five endpoints that call `ops.apply_op`.
  - `api/routers/images.py`: keep `render` and `thumbnail`; the negative-row shims go with the tile routes.
  - `api/schemas/masks.py`; `sessions/models.py` (drop `edit_history`).
  - Tests: `tests/desktop/test_project_lock.py`:
    - `:197-205` (read list): drop the removed routes; add `GET /editor/{sid}/prepare`.
    - `:253` and `:295` (`delete-cell` as the mutation): use `POST /editor/{sid}/commit` with a temp mask the test writes. Expect 423 read-only and 200 writable.
    - `:274` (`napari/launch`): delete the assertion.
    - `:392-393` (stats after repeated `delete-cell`): mutate through commit; `stats` stays.
    - `:760-761` (`RAW_BODIES` PUT tiff): remove the entry; the route walk no longer finds that route.
    - `:861-880` (`test_large_upload_to_writable_session_passes_untouched`): retarget to `POST /editor/{rw}/commit` with a JSON body padded to the same size. Assert the response is not 413 or 423; 400 for the fake `tmp_name` is the expected answer.
    - `tests/editor/test_ops.py::test_legacy_endpoints_now_call_apply_op`: delete it with the endpoints.
  - Docs: `desktop/README.md` (the CSP sentence about ImageJ.JS, final-review F16).

**Interfaces:**
- Consumes: Tasks 3–12 (every capability the old paths provided now exists in the new editor).
- Produces: nothing new.

- [ ] **Step 1: Failing tests:**

```python
def test_removed_endpoints_are_gone(tiny_project):   # each -> 404 or 405: delete-cell, merge-cells, add-cell, add-cell-flood, dilate, erode, smooth, fill-holes, clean-small, undo, undo-depth, edit-status, masks tile/tiff(GET,PUT)/png/cell-at, images tile/raw/png/metadata, /napari/launch
def test_kept_endpoints_still_answer(tiny_project):  # masks stats + render, images render + thumbnail -> 200
def test_no_napari_or_edit_history_references(): assert not grep(["src", "pyproject.toml"], r"napari|edit_history")
```

```ts
it('no legacy viewer code', () => { /* glob src/**/*.{ts,svelte}: no "imjoy", "from 'ol", "ImageJViewer", "MaskOverlay", "ChannelControls", "launchNapari" */ })
```

- [ ] **Step 2: Run** the tests. Expect red. **Step 3: Delete and adjust**, including every `test_project_lock.py` line listed above.
- [ ] **Step 4: Run** all three suites, `npm run build` and the smoke file `-k "not perf"`. Expect green.
- [ ] **Step 5: Commit** `refactor: remove the ImageJ.JS, napari and tile-server editor paths`.

### Task 14: Performance harness and budgets

**Files:**
- Create: `tests/desktop/harness.py`, `tests/desktop/conftest.py`, `scripts/make_perf_dataset.py`, `tests/desktop/test_editor_perf.py`
- Modify: `tests/desktop/test_desktop_smoke.py` (imports the harness; its fixtures move to the conftest), `frontend/src/lib/editor/perf.ts` (only if a mark is missing), `desktop/README.md` ("Performance" section: how to run, where results print)

**Interfaces:**
- Consumes: `window.__cqPerf` / `window.__cqEditor` (Task 3), `editor_mem_stats` (Task 2), the Phase 1 `App` / `Page` / `Project` classes.
- Produces `tests/desktop/harness.py`:
  - `App`, `Page` and `Project` are moved unchanged out of `test_desktop_smoke.py`. `App.__init__` gains `browser_args: list[str] = []`, appended after `--remote-debugging-port=<p>`.
  - `App.kill()` (hard kill, no cleanup) and `App.close()`.
  - `Page.open_project(path: Path)` drives the experiment page's scan and waits for the project to load.
  - `Page.open_editor(condition, base, kind="cell")` navigates to `/editor?condition=&base=&kind=` (Task 11's deep link) and waits for `__cqEditor.info()`.
- Produces `tests/desktop/conftest.py`:
  - The module-scoped `app` and `project` fixtures, moved.
  - A function-scoped `fresh_app(browser_args=[])` factory that first closes the module `app`, because the app is single-instance, and tears its own instance down afterwards.
- Produces `scripts/make_perf_dataset.py <out>`, which writes two projects the experiment scan detects:
  - `perf-2048`: 2048×2048 × 4 channels, about 500 cells.
  - `perf-16k`: 16384×16384 × 2 channels, about 100 000 cells.
  - Both use u16 TIFF planes and Cellpose-style `_masks.npy` in `<out>_output`.
- Produces `test_editor_perf.py`:
  - Marked `slow` and `perf`; skipped unless `CELLQUANT_PERF=1`.
  - Run at the SAINILAB-HPC console with the debug exe.
  - It prints a JSON table (budget, measured p50/p95/max, pass) and asserts the budget table in this plan's header.

- [ ] **Step 1: Move the harness.** Run the existing smoke file and expect it to pass unchanged.
- [ ] **Step 2: Write** `test_pan_zoom_contrast_frame_times`, `test_hover_and_select_latency`, `test_edit_latency_fast_ops`, `test_edit_latency_slow_ops`, `test_next_image_latency`, `test_large_image_open_and_memory` and `test_large_image_frame_times`.
  - Each drives CDP input through `Page.call("Input.dispatchMouseEvent" | "Input.dispatchKeyEvent", ...)` for wheel, drag, keys, slider and `Alt+1`.
  - Each reads `__cqPerf` and asserts its row of the table, measuring latency up to `markFrame` or `markTilesComplete`.
  - The idle rAF interval is measured first, over 1 s.
  - The large-image test also reports, without asserting, the uncached first-open time and the pyramid build time.
- [ ] **Step 3: Run** `CELLQUANT_PERF=1 pytest tests/desktop/test_editor_perf.py -m slow -q` and `cargo test --release -- --ignored perf_`. Expect pass.
  - If a budget fails, profile it (renderer draw count, IPC size, Rust op time) and fix it in the owning module within this task.
  - If a budget still cannot be met, report it to the controller with the measured numbers; do not loosen the assertion.
- [ ] **Step 4: Commit** `test(editor): performance harness for the spec budgets`.

### Task 15: End-to-end smoke test

**Files:**
- Modify: `tests/desktop/test_desktop_smoke.py`

**Interfaces:**
- Consumes: everything above; `tests/desktop/harness.py` and `conftest.py` (Task 14); `tests/desktop/project_holder_child.py`.
- Produces the following tests, all on temp copies of `CELLQUANT_TEST_DATASET`.
  - Kept from Task 3: `test_editor_canvas_is_upright`.
  - `test_delete_cell_round_trips_to_disk`.
    - Choose the largest cell from the copy's `.npy`.
    - Centre it with `__cqEditor.setViewport`, click its centroid, press `Delete`, then `Ctrl+S`, and wait for "Saved".
    - `np.load` shows the id is absent and every other pixel unchanged.
    - Leave the image with `]`; then `<base>_RoiSet.zip` exists, has `n_cells - 1` entries, and none is named `Cell_{deleted id}`.
  - `test_undo_round_trips_to_disk`: `Ctrl+Z`, then "Saved", and the file equals the original.
  - `test_quantification_reads_the_edited_mask`.
    - Start from the quantified copy from `test_analysis_runs_on_a_copy_of_the_dataset`.
    - Delete a cell; the Results page shows the banner; click Update and wait for the task.
    - The banner is gone, and the deleted `CellID` is absent for that `ImageSet`.
    - `results/per_image/manifest.json[cond][base]["mask_fp"]` equals the saved mask's `os.stat` size and `mtime_ns`, so the rows were computed from the edited file.
  - `test_view_only_project_refuses_edits`.
    - A holder child locks a second copy, and `Page.open_project` opens it.
    - The badge reads `View only — this project is open in another CellQuant window (<holder login>)`.
    - `Delete` leaves the mask's mtime unchanged.
    - No `*.tmp`, `.edits`, `*_RoiSet.zip` or `editor/state.json` appears in that output folder.
  - `test_unsaved_edit_survives_a_crash`.
    - Delete a cell, then `app.kill()` within 0.5 s, before autosave.
    - Use `fresh_app()`, then `open_project` and `open_editor` on the same image.
    - The toast `Recovered 1 unsaved edit(s) on <cond>/<base>` appears, and after "Saved" the id is absent on disk.
  - `test_editor_works_with_software_rendering` (Review Focus 5).
    - Use `fresh_app(browser_args=["--disable-gpu"])`.
    - `__cqEditor.rendererName()` contains SwiftShader, WARP or Basic Render.
    - The orientation check and the delete round-trip both pass.

- [ ] **Step 1: Write the tests.**
- [ ] **Step 2: Build** `cd desktop && npm run tauri build -- --debug --no-bundle`.
- [ ] **Step 3: Run** `CELLQUANT_TEST_DATASET=<path> pytest tests/desktop/test_desktop_smoke.py -m slow -q`. Expect all pass.
- [ ] **Step 4: Commit** `test(desktop): end-to-end editor round-trip, recovery, view-only and software rendering`.

---

## Execution order

Strictly in order, 1 → 15. Several tasks share `api/routers/editor.py`, `api/schemas/editor.py`, `client.ts`, `tests/editor/conftest.py` and the Tauri registration files, so no task runs in parallel.
- 2 needs 1 (fixture, `PrepareResponse`). 3 needs 2.
- 4 needs 2 and 3. 5 needs 4. 6 needs 5. The cut-over gate (per-cell edit and save) is met at 5.
- 7 needs 4 and 6. Its grow/shrink vectors reference the logic Task 8 moves; the fixture script calls the router logic until 8 lands.
- 8 needs 5.
- 9 needs 3, 4 and 5.
- 10 needs 5. 11 needs 10.
- 12 needs 5 and 8.
- 13 runs after 3–12. 14 needs 13 and 11 (deep links). 15 is last.

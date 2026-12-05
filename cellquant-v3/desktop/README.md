# CellQuant desktop shell

Tauri 2 shell that hosts the SvelteKit frontend (`../frontend`, built with
adapter-static into `../frontend/build`) in a native Windows window. Windows 11 only.

## Building

Prerequisites: Node 20+, Rust (stable, `x86_64-pc-windows-msvc`) installed per user
with rustup, Visual Studio Build Tools with the MSVC C++ toolset, and the WebView2 runtime.

Toolchain this scaffold was built and verified with:

- `rustc 1.100.1 (20ddd0171 2026-11-25)`
- `cargo 1.100.1 (3acc79c0c 2026-11-05)`
- Tauri 2.13 (`@tauri-apps/cli` 2.13 from npm; there is no `cargo install tauri-cli`)

```powershell
cd frontend; npm ci; cd ..\desktop
npm install
npm run tauri dev                                   # native window on the Vite dev server
cd src-tauri; cargo test; cd ..                     # Rust tests
npm run tauri build -- --debug --no-bundle          # src-tauri\target\debug\CellQuant.exe
```

`beforeDevCommand` / `beforeBuildCommand` run the frontend's `npm run dev` / `npm run build`
automatically. `cargo` lives in `%USERPROFILE%\.cargo\bin`; open a new shell after installing rustup.

## Performance

The editor's budgets (the table in `docs/superpowers/plans/2026-12-02-roi-editor.md`) are measured in
the real app by `tests/desktop/test_editor_perf.py`, on a **release** build, at the console of the lab
machine (not over remote desktop), with the app window visible and no other CellQuant running:

```bash
cd desktop && npm run tauri build -- --no-bundle     # src-tauri/target/release/CellQuant.exe, frontend embedded
cd ..
export CELLQUANT_PERF=1 CELLQUANT_APP_EXE="$PWD/desktop/src-tauri/target/release/CellQuant.exe"
export CELLQUANT_PERF_DATA="$TEMP/cq perf data"      # optional: keep the generated projects between runs
export CELLQUANT_WAIT_FOR_SLOT=1200                  # optional: wait for another CellQuant.exe to close
PYTHONPATH="$PWD/src" python -m pytest tests/desktop/test_editor_perf.py -m slow -s
```

- The synthetic projects come from `scripts/make_perf_dataset.py <out>` (2048² x 4 channels with three
  image sets; 16384² x 2 channels with 100 489 cells; `CELLQUANT_PERF_EXTRA`, default `4096,8192`, adds
  sizes for the whole-image menu operation). About 3 GB on disk; delete the folder afterwards.
- Every measured row prints as a JSON line while the run goes; the whole table is printed at the end
  and written to `CELLQUANT_PERF_OUT` (default `perf-results.json` in the run's temp dir).
- Rows with a budget are asserted (the test fails and names them); the others are reported only.
- The Rust micro-benchmarks: from `src-tauri`, `cargo test --release -- --ignored perf_ --nocapture`
  (a separate `CARGO_TARGET_DIR` keeps the test build, which has other features, from invalidating the
  release exe's build).

## Layout

- `src-tauri/tauri.conf.json` - window, build and bundle configuration
- `src-tauri/capabilities/default.json` - permissions granted to the `main` window
- `src-tauri/src/lib.rs` - application builder; plugins and (later) commands are registered here
- `src-tauri/icons/` - generated from `../frontend/static/favicon.svg` with `npm run tauri icon <png>`

The CSP is still `null`. The ImageJ.JS iframe that needed `https://ij.imjoy.io` was removed with the
old editor paths; a strict CSP is planned for a later phase.

## Window checklist (manual, Studio Panels)

The window is undecorated: CellQuant draws its own title bar. Check at 100 %, 125 % and 150 %
display scaling on the console, and once over Remote Desktop. Record the date and result.

| Check | Result |
|---|---|
| Drag the window by an empty part of the title bar; double-click it maximises and restores | not yet checked |
| Drag to the screen edges and corners snaps (Aero snap) | not yet checked |
| Resize from all 8 edges and corners (if one is dead, set `RESIZE_HANDLES = true` in `WindowControls.svelte`) | not yet checked |
| Resting on Maximize for 400 ms shows the snap layouts flyout | not yet checked |
| Alt+Tab and the taskbar show "CellQuant — {project}" (or "CellQuant") | not yet checked |
| Unplug a monitor the window was on (or edit the window-state file to an off-screen position): the window reopens on the primary monitor | not yet checked |
| The window never flashes white at launch (it shows once the dark shell has painted, 3 s at most) | not yet checked |
| Right-click on chrome shows no browser menu; F5 and Ctrl+R never reload | not yet checked |
| Windows notification while unfocused for a job of 10 s or more, and taskbar progress | not yet checked |

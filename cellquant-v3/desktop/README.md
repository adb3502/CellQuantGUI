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

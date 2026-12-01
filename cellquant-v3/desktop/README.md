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
npm run tauri build -- --debug --no-bundle          # src-tauri\target\debug\cellquant-desktop.exe
```

`beforeDevCommand` / `beforeBuildCommand` run the frontend's `npm run dev` / `npm run build`
automatically. `cargo` lives in `%USERPROFILE%\.cargo\bin`; open a new shell after installing rustup.

## Layout

- `src-tauri/tauri.conf.json` - window, build and bundle configuration
- `src-tauri/capabilities/default.json` - permissions granted to the `main` window
- `src-tauri/src/lib.rs` - application builder; plugins and (later) commands are registered here
- `src-tauri/icons/` - generated from `../frontend/static/favicon.svg` with `npm run tauri icon <png>`

The CSP is `null` for now because the legacy ImageJ.JS iframe needs `https://ij.imjoy.io`;
a strict CSP is planned for a later phase.

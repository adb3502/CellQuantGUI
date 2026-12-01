# CellQuant Desktop — Design Spec

**Date:** 2026-12-01
**Status:** Draft for review
**Target:** `cellquant-v3` (new `desktop/` crate alongside `frontend/` and `src/`)

---

## 1. Intent

CellQuant is used by the whole lab on one workstation, SAINILAB-HPC. People sit at
it, or remote-desktop into it, under Windows accounts; several people may share one
Windows account.

Today it is a website served from Docker inside WSL. Two things are wrong with that:

1. **Features only work on the author's account.** The Windows folder picker needs a
   helper script running in each Windows session, launched from one person's venv via
   a per-account startup shortcut and matched to a CellQuant login by hand. Everyone
   else gets "picker not running".
2. **It does not feel like production software.** It is slow to respond, and ROI
   editing runs through an ImageJ.JS iframe fetched from the internet, with every edit
   a server round trip.

The goal is a real Windows desktop application: installed once for everyone, instant
to respond, good-looking, and with ROI editing that is seamless.

## 2. Goals

- G1. One installer; after it runs, every Windows account on the machine has a working
  CellQuant in the Start menu. No Docker, WSL, helper script, browser or port.
- G2. Every feature works identically for every Windows account, including native
  folder/file dialogs and drag-and-drop from Explorer.
- G3. ROI editing is seamless: move between cells and images, edit, undo, and save
  without perceptible delay (see §6 for numbers).
- G4. The app looks and behaves like polished commercial software (§7).
- G5. ROIs round-trip with ImageJ/Fiji (`.roi` / `RoiSet.zip`).
- G6. CellQuant logins stay. A login identifies a person; a Windows account does not.
- G7. Analysis results are numerically identical to the current app for the same
  inputs and settings.

## 3. Non-goals

- Use from another computer over a browser. Nobody does this; the web server
  deployment (Dockerfile, docker-compose, systemd unit, picker scripts) is retired
  once the desktop app has replaced it. It is not maintained in parallel.
- Rewriting the analysis (Cellpose-SAM, CTCF, background, QC, JC-1, tracking, nellie,
  video, SA-β-gal) in Rust.
- Embedding or driving a real Fiji process, running ImageJ macros or plugins.
- macOS or Linux builds.
- Automatic updates over the internet (the machine is updated by re-running an
  installer).

## 4. Anti-goals

- A feature that works for one Windows account and not another.
- Any code path that depends on a file under a specific user's profile or the repo
  checkout (`D:\Users\adb\...`).
- An editor action that waits on a network or disk round trip before the screen
  updates.
- Numbers that differ from the current pipeline.
- Losing ROI edits on a crash or a closed window.

## 5. Approaches considered

| | Approach | Why / why not |
|---|---|---|
| **A (chosen)** | Rust shell (Tauri 2) hosting the existing Svelte screens, a new GPU-drawn ROI editor, Python analysis as a local engine process | Puts Rust where the lag is (window, pixels, masks, files). Keeps ~12 working screens and the tested analysis. |
| B | Fully native Rust UI (egui/Slint), no web UI | Fastest drawing, but every screen is rebuilt from nothing and Rust toolkits are weak at tables and charts. Months of re-creating working features for speed the user would not notice over A. |
| C | Wrap the current site in a desktop window unchanged | Fixes the picker in days; fixes nothing about speed or the editor. |
| D | Python/Qt with napari for editing | Reuses napari label tools; slow to start and dated-looking — the opposite of G4. |

The user delegated the implementation choice; A is the designer's call.

## 6. Design

### 6.1 Pieces

```
┌──────────────── CellQuant.exe (per Windows session) ────────────────┐
│  Rust core (Tauri)                                                   │
│   • window, menus, native dialogs, drag-drop, single-instance        │
│   • image store: decodes TIFFs, holds 16-bit planes in memory        │
│   • mask store: label images, edit ops, undo/redo, autosave journal  │
│   • ROI I/O: ImageJ .roi / RoiSet.zip read + write                   │
│   • engine supervisor: starts/stops the Python engine, health, logs  │
│                                                                      │
│  Webview UI (existing SvelteKit app, restyled)                       │
│   • all current screens                                              │
│   • new Editor screen: WebGL2 canvas fed raw pixels by the Rust core │
└───────────────┬──────────────────────────────────────────────────────┘
                │ HTTP on 127.0.0.1, random port, per-launch token
┌───────────────▼──────────────────────────────────────────────────────┐
│  Python engine (existing FastAPI app, one per running CellQuant.exe)  │
│   segmentation, quantification, tracking, training, exports, auth     │
└───────────────┬──────────────────────────────────────────────────────┘
                │
   C:\ProgramData\CellQuant\   shared by all Windows accounts
     cellquant.db   users, projects, activity log (SQLite, WAL)
     gpu.lock       machine-wide GPU job queue
     models\        Cellpose weights, trained models
     logs\
```

### 6.2 Why the engine is per-session, not a Windows service

A machine-wide service would run as a service account and could not see a user's
mapped network drives or respect their file permissions — which would recreate the
"works on my account only" class of bug. Running the engine as a child of the app
means it is the logged-in Windows user: every path the native dialog can return, the
engine can read.

Consequences, handled explicitly:

- **Shared database.** All engines open the same SQLite file in `ProgramData` in WAL
  mode with a busy timeout. Writes are small and infrequent (login, project create,
  activity log).
- **Shared GPU.** Torch is imported lazily and models are loaded only while a GPU job
  runs, then released. A GPU job first takes a machine-wide lock (`gpu.lock`). If
  another session holds it, the UI shows "Waiting for GPU — in use by *login name*"
  with a cancel button. Jobs never run concurrently on the GPU.
- **Session state** (`sessions/`) stays keyed by (user, project) but moves to disk
  under the project folder so two windows on the same login see the same state after
  reload. Two windows editing the same project at the same time is guarded by a
  project lock file: the second window opens the project read-only with a notice.

### 6.3 Logins

Kept as they are (users table, bcrypt, JWT, admin page, activity log), because several
people share a Windows account.

- The app opens on a login screen. "Stay signed in on this Windows account" is off by
  default; when on, the token is stored in Windows Credential Manager.
- A visible user chip in the title bar with "Switch user" — the shared-account case is
  a first-class action, not a logout buried in a menu.
- The JWT secret is generated at install time and stored in `ProgramData` (today it
  falls back to a hard-coded dev secret).
- First launch after install with an empty database prompts to create the admin
  account (replaces `CELLQUANT_ADMIN_USER/PASS` env vars). An existing
  `cellquant.db` from the Docker volume can be imported by the installer or from the
  admin page so current accounts and projects carry over.

### 6.4 Files and projects

- Folder and file selection use the native Windows dialog from the Rust core. The
  `/browse`, `/picker-register` endpoints, `cellquant-picker.py`, and the picker
  install scripts are deleted.
- Dragging a folder from Explorer onto the window starts a new experiment from it.
- Outputs continue to be written next to the data in the existing `<folder>_output`
  layout so old results stay readable.
- Recent projects are listed per login.

### 6.5 ROI editor (the centrepiece)

**Model.** The label image (one integer id per cell, same as today's `.npy` masks) is
the single source of truth. It lives in the Rust core while an image is open. Outlines
drawn on screen and ImageJ ROIs are derived from it.

**Drawing.** The Rust core hands the webview raw 16-bit image planes and the label
image once per image (binary, no PNG encoding). A WebGL2 canvas uploads them as
textures. Brightness/contrast, channel colours and blending, mask fill opacity,
outlines, and hover/selection highlight are all computed in the shader, so adjusting
any of them never touches the CPU or the engine. Zoom and pan are a matrix change.

**Editing.** An edit is applied to the label image in Rust, which returns only the
changed rectangle; the canvas patches that region of the texture.

| Group | Actions |
|---|---|
| Navigate | Pan (space-drag / middle-drag), zoom to cursor (wheel), fit (`F`), 1:1 (`1`); next/previous cell (`Tab` / `Shift+Tab`) centres and zooms to it; cell list sidebar sorted by id/area/flag, click to jump; next/previous image (`]` / `[`), next/previous condition; filter "show only flagged cells" (QC/outlier flags from quantification) |
| Select | Click a cell; `Shift+click` adds; drag a box to select many; `Esc` clears |
| Edit | Delete (`Del`); merge selected (`M`); split by drawing a line across a cell (`S`); draw a new cell freehand or by polygon (`D`); brush to add to a cell / eraser to remove (`B` / `E`, `[`/`]` with brush active resizes — image nav keys move to `PgUp`/`PgDn` while a brush is active); grow / shrink selected by 1 px (`+` / `-`); fill holes; smooth; click-to-add by flood fill |
| History | Undo / redo (`Ctrl+Z` / `Ctrl+Y`), unlimited within the session, per image, stored as changed-region diffs rather than whole-mask snapshots |
| Display | Toggle masks (`H`), outlines vs fill, per-channel visibility `1…9` with modifier, contrast auto / reset |

Whole-image operations that exist today (dilate all, erode all, smooth, fill holes,
clean small) stay available from a menu and act on the selection if there is one,
otherwise on all cells.

**Saving.**
- Every edit is appended to an on-disk journal immediately, so a crash or power cut
  loses nothing; on reopening, the journal is replayed.
- The mask file is written on `Ctrl+S`, on leaving the image, and after 2 s idle. A
  small "Saved" / "Saving…" indicator is always visible. There is no state in which
  the user must remember to save.
- On save the app writes the label image in the existing mask format (so the engine
  and old sessions read it unchanged) and a `RoiSet.zip` beside it.
- Saving marks that image's quantification as out of date. The Results screen shows a
  "3 images edited since last quantification — Update" banner; Update re-quantifies
  only the edited images and re-runs outlier flagging on the dataset.

**ImageJ/Fiji.**
- Export: `RoiSet.zip` per image written automatically on save; "Export all ROIs" on
  the export screen as today.
- Import: "Import ROIs…" reads a `.roi` or `RoiSet.zip` and replaces or adds to the
  current image's cells (polygon, freehand, traced, rectangle, oval, and composite
  ROI types). Overlaps resolve last-wins with a count reported.
- "Open in Fiji" button: if a Fiji path is set in Settings, launches Fiji with the
  current image and its RoiSet. One-way convenience only; edits made in Fiji come back
  through Import.
- `imjoy-core`, `ImageJViewer.svelte`, and the napari bridge are removed.

**Performance budget** (2048×2048, 4 channels, ~500 cells, on SAINILAB-HPC):

| Action | Budget |
|---|---|
| Pan / zoom / contrast / channel toggle | every frame at display rate |
| Hover highlight, click select | < 16 ms |
| Delete, merge, brush stroke segment, undo | < 16 ms to screen |
| Split, draw new cell, grow/shrink | < 50 ms |
| Switch to next image (already on disk) | < 150 ms; neighbours pre-loaded |
| App start to usable login screen | < 1.5 s (engine keeps starting behind it) |

Large images (stitched plates beyond GPU texture limits) fall back to tiled textures
in the same canvas; the existing OpenLayers tile viewer is retired once that works.

### 6.6 The rest of the screens

All current screens are kept (experiment, segmentation, quantification, results,
heatmap, logs, tracking, training, video, sabetagal, nellie, admin). They keep talking
to the engine over HTTP, as now. Changes:

- Long jobs report progress to the taskbar icon and raise a Windows notification when
  finished while the window is unfocused.
- The Segmentation screen's image preview and the Tracking overlay reuse the new
  canvas, so there is one viewer in the app.

### 6.7 Look and feel

- One design system (type scale, spacing, colour tokens, light and dark) applied to
  every screen; dark by default since images are viewed on black.
- Custom title bar with project name, user chip, and job status; native window
  snapping and resize preserved.
- Left rail navigation ordered as the workflow: Experiment → Segmentation → Editor →
  Quantification → Results, with the specialised modes below.
- A command palette (`Ctrl+K`) and a keyboard-shortcut sheet (`?`).
- No layout shift, no spinner for anything under 100 ms, skeletons instead of blank
  panels, every destructive action undoable or confirmed.
- Window size, position, last project, and panel layout restored per login.

The visual design itself (palette, typography, the editor layout) is shown to the
user as mockups for approval before the screens are restyled; it is not fixed by this
document.

### 6.8 Installer

- A single per-machine installer (requires admin once). Installs the app to
  `Program Files`, the Python environment (including CUDA torch and Cellpose) as a
  self-contained directory that does not depend on any system Python, and creates
  `C:\ProgramData\CellQuant\` writable by all users.
- Works offline once downloaded. Model weights are bundled or fetched during install,
  never on first use by a non-admin user.
- Uninstall leaves `ProgramData` and all project output untouched.

## 7. Delivery order

Each phase leaves the lab with something better than before and can be used daily.

1. **Desktop shell.** Tauri app, engine supervisor, native dialogs and drag-drop,
   logins against the shared database, GPU lock, installer. Existing screens run
   inside unchanged apart from the picker. *Fixes "only works on my account".*
2. **ROI editor.** Rust image/mask stores, canvas, all editor actions, journal and
   autosave, ImageJ import/export, stale-quantification update. Old editor removed.
3. **Polish.** Design system, title bar, navigation, command palette, notifications,
   state restore, across all screens.
4. **Retire the web deployment.** Remove Docker/WSL/systemd/picker files; migrate the
   live database; update the README.

## 8. Constraints

- Windows 11, one machine, NVIDIA GPU; multiple simultaneous Windows sessions.
- Analysis code paths and defaults are not changed (G7). A regression test compares
  per-cell output of the desktop build against the current app on the `test dataset`.
- Mask file format and output folder layout stay readable by the current app until
  phase 4.
- The engine listens only on 127.0.0.1 and requires a per-launch token, so another
  Windows session on the same machine cannot call someone else's engine.

## 9. Left to the builder

- How the Python environment is packaged inside the installer.
- Exact IPC mechanism for moving pixel buffers from the Rust core to the canvas.
- Rust crates for TIFF decoding, label operations, and ROI encoding; whether existing
  Python `mask_utils` semantics are ported exactly or via shared test vectors (either
  way, each ported operation must match the Python result on the test masks).
- Journal and undo-diff formats.
- Windows notification and credential-store plumbing.
- Whether the SvelteKit app needs restructuring to split engine calls from core calls.

## 9a. Clarifications from design review

- **What a project is.** Today a "session" is created per folder scan and its state
  lives in `<folder>_output`; the `projects` table exists but the UI does not use it.
  In the desktop app a project *is* a data folder plus its `_output` folder. There is
  one analysis per folder, shared by everyone who opens it — not one per login. The
  lock file lives in `_output` and guards the folder: a second window (any login, any
  Windows session) opens it read-only with "In use by *login name*". Because
  per-session engines remove the single server that arbitrates today, this lock ships
  in phase 1. Logins provide attribution (who edited, who ran what) and per-login
  recents and window state.
- **What G7 means.** Given identical masks and settings, quantification output is
  identical to the current app. Segmentation moves from Linux torch to Windows torch
  and is not expected to be bit-identical; it is accepted on cell-count and
  mask-overlap tolerance on the `test dataset` (builder proposes the thresholds). The
  baseline (masks and per-cell results) is generated from the current Docker app and
  committed as test fixtures before anything is retired — `test dataset_output` does
  not currently contain them.
- **Cut-over.** The live database is imported and the lab switches to the desktop app
  at the end of phase 1; the web app is frozen from that point, not run in parallel.
  Between phases 1 and 2 the desktop app carries the old editor. Phase 4 is only the
  deletion of dead deployment files.
- **Logins are attribution, not a security boundary.** Lab members already share
  Windows accounts and a machine. The database and secret in `ProgramData` are
  readable by local users and that is accepted; no privileged broker is built.

- **Remote desktop (user: "not much").** The performance budgets in §6.5 are accepted
  at the console of SAINILAB-HPC. Over remote desktop the app must be fully functional
  and correct, including when the webview falls back to software rendering, but the
  budgets are not guaranteed there. Drawing stays in the webview canvas.
- **Which masks are editable (user-confirmed).** Cell masks, nuclear masks, and video
  ROI masks are editable in the new editor, each with its own staleness path (CTCF
  results; video traces). Per-frame tracked time-lapse masks are view-only in the
  canvas; editing them and repairing tracks is out of scope for this project.
- **Image size (user: unknown, "some may be very big").** The Rust image and mask
  stores are tiled from the start rather than flat buffers with tiling bolted on: fixed
  size tiles, loaded on demand for the visible region plus a margin, with a memory cap
  per session and reduced-resolution levels for zoomed-out views. Edits, undo diffs
  and the journal are expressed per tile. The §6.5 budgets apply to the visible region
  at any image size; whole-image operations (dilate all, clean small, save, RoiSet
  export) on very large images may take longer and show progress. Images that fit in
  one GPU texture simply have few tiles. The line in §6.5 about falling back to tiled
  textures is superseded by this.

## 10. Designer's calls (not explicitly requested — veto freely)

10. One analysis per data folder, shared by all logins, with a read-only second opener.
11. Lab cut-over to the desktop app at the end of phase 1.
12. Logins are for attribution, not protection between lab members.
13. Image and mask storage is tiled from the start, because maximum image size is
    unknown.

1. Engine runs per Windows session rather than as a shared service (§6.2).
2. GPU jobs queue machine-wide instead of running concurrently.
3. Autosave with a journal; no "unsaved changes" prompts.
4. Edits mark quantification out of date and offer a partial update, rather than
   re-quantifying automatically.
5. Fiji integration is file-based (`RoiSet.zip` both ways plus "Open in Fiji"), not an
   embedded ImageJ.
6. napari bridge and ImageJ.JS are removed.
7. The Docker/web deployment is retired, not kept alongside.
8. "Stay signed in" is off by default because Windows accounts are shared.
9. Dark theme by default.

## 11. Corrections made during the build (supersede the text above)

- **Engine logs are per Windows user**, in `%LOCALAPPDATA%\CellQuant\logs` (override `CELLQUANT_LOG_DIR`), not under `ProgramData`. Logs contain file paths and analysis output and should not be readable by other accounts.
- **Built-in model weights are read from the install folder** (`<install dir>\models`, writable only by an administrator), not from `ProgramData\CellQuant\models`. Loading a model file can execute code, so it must not sit where any account can replace it. The installer does not copy weights into `ProgramData`.
- **Read-only windows cache previews per user**, in `%LOCALAPPDATA%\CellQuant\cache` (override `CELLQUANT_CACHE_DIR`); they never write inside the project's output folder.
- **Changing the output folder is all-or-nothing.** If the target is open elsewhere, or jobs are running, the change is refused; a session is never moved onto a folder it cannot own (replaces "becoming read-only" in §9a).
- **A window holds one project at a time.** Opening another folder releases the previous one once its jobs and previews have finished; `POST /experiments/{id}/close` releases it on request. Closing or cleaning up never deletes a project's output folder.
- **Importing the old database over HTTP** works only from the desktop app (launch token active); the `cellquant import-db` command is the other route.
- `ProgramData\CellQuant` therefore holds only `cellquant.db`, `jwt.secret`, and the GPU lock files.

# CellQuant Desktop — Phase 3: Studio Panels (polish and design system)

**Date:** 2026-12-02
**Status:** Draft for review
**Parent spec:** `docs/superpowers/specs/2026-12-01-desktop-app-design.md` (§2 G4, §6.6, §6.7, §7 phase 3)
**Builds on:** Phase 1 (`docs/superpowers/plans/2026-12-02-desktop-shell.md`) and Phase 2 (`docs/superpowers/plans/2026-12-02-roi-editor.md`), both complete before this phase starts.
**Visual reference:** `docs/superpowers/specs/assets/2026-12-02-studio-panels-mockup.html`, direction C, "Studio Panels" (CSS under `.s`, functions `sChrome`, `sSetup`, `sEdit`, `sResults`). The plan's first task copies it there from the mockup author's scratchpad.

---

## 1. Intent

The owner's words about today's UI: "it doesnt have the production software feel, speed or snapiness or polish". Phases 1 and 2 made CellQuant a real Windows program with a fast ROI editor. Its screens are still the web app's: a coloured sidebar, a page header, cards of form fields, a browser context menu, Google-hosted fonts and paginated tables. Phase 3 turns them into one dense, keyboard-driven workstation application. It should look and behave like the tools the lab already respects, such as ZEN, DaVinci Resolve and Figma.

The owner looked at three directions (Quiet Instrument, Guided Workflow, Studio Panels) and chose **Studio Panels**: "Studio panels look good!". This document fixes that direction as a design system and applies it to every screen without changing what any analysis does.

## 2. Goals

- G1. **One design system.** Tokens (colour, type, spacing, radii, elevation, motion) and one set of components are used by every screen. A light theme can be added later by adding one token set.
- G2. **The Studio Panels shell.** It has a custom title bar with a menu bar and window controls, a context bar, docked panels with headers, workspace tabs along the bottom, document tabs for open images, a status area and a command palette.
- G3. **Snappy, with numbers.** Every interaction in §11 has a budget, and a test measures it with the Phase 2 CDP perf harness.
- G4. **Native feel on Windows 11.** Window drag, minimise, maximise, close, snap layouts and resize all work. There is no browser context menu, no stray text selection on chrome and no browser shortcut that reloads or prints. Native dialogs are used. Focus rings are visible and every control can be reached from the keyboard. Window geometry, panel sizes and the last workspace are remembered. The app works at 125 % and 150 % display scaling, at 1366×768, and over Remote Desktop.
- G5. **Every panel has its states.** Each panel has a designed empty, loading and error state. No spinner appears for anything under 150 ms.
- G6. **Exports go where the person says.** A native "Save as" dialog is followed by a "Show in folder" toast. This replaces the silent save to Downloads deferred from Phase 1.
- G7. **Room for the Phase 5 assistant.** A right dock slot, an "Explain" affordance and a palette provider API are reserved. No AI is built.

## 3. Non-goals

- A light theme. The tokens are structured for one, but none ships.
- Free-form docking: dragging panels between docks, floating or tearing off panels, or saving named layouts. Panels resize, collapse and can be hidden from the Window menu.
- Moving the Segment preview and the Tracking overlay onto the WebGL canvas. Phase 2 deferred this to Phase 3; this spec defers it again (§14).
- New analysis features, new parameters or changed defaults. A field the mockup shows but the app lacks, such as Setup's "Pattern" field, is left out.
- Internationalisation and right-to-left layouts.

## 4. Anti-goals

- A big-bang rewrite. At every commit every route works, and the live smoke tests pass.
- Any network fetch by the installed app: fonts, icons, scripts or styles.
- Behaviour that depends on blur, transparency or animation to be understood. Remote Desktop renders these poorly or not at all.
- A second shortcut table. The Phase 2 `KEYMAP` stays the single source for editor shortcuts, and app shortcuts join it through one composed table (§8.3).
- Changing the editor canvas's rendering, IPC or state internals (`lib/editor/{core,renderer,shaders,tilecache,viewport,protocol}.ts`, `EditorCanvas.svelte` rendering).
- A spinner that flashes. A layout that shifts when data arrives.

## 5. The owner's choice

Studio Panels as shown in the mockup:

- **Look.** A mid-grey dark default and dense rows (21–22 px, 11.5 px base type). The type is Geist for text and Geist Mono for numbers. An amber accent marks action and "current"; blue marks selection.
- **Chrome.** A menu bar sits in a custom title bar, with a context bar under it. Panels are docked with headers. Workspace tabs run along the bottom: Setup, Segment, Edit, Quantify and Results with `Shift+1…5`, followed by Video, Tracking, Training and Logs. Document tabs hold open images.
- **Tools.** There are a command palette (`Ctrl+K`), inspector panels, and a status area showing the engine, GPU, queue and save state.

What the mockup author found in the current UI, and which must survive:

- **Flow.** The workflow is Experiment → Segmentation → Editor → Quantification → Results. Video, Tracking, Training, Heatmaps, SA-β-gal, Nellie, Logs and Admin are extra workspaces.
- **Setup.** The channel table has the columns Suffix, Name, Seg / Quant / Nuc roles, Marker and LUT. Conditions come from sub-folders.
- **Results.** It keeps the `*_CTCF` columns and the flag columns `is_outlier_*`, `is_saturated` and `is_dim`, together with "Show flagged", "Include outliers" and the CSV, Excel and ROI exports.
- **Editor.** It keeps the indicator states Saved / Saving… / Unsaved changes / Not saved, the conflict dialog, and the cell and selection counts. It keeps the spec shortcuts (`F`, `1`, `H`, `O`, `M`, `Del`, `Ctrl+Z` / `Ctrl+Y`) and everything else in `KEYMAP`.

## 6. Approaches considered (shell and migration)

| | Approach | Why / why not |
|---|---|---|
| **A (chosen)** | **The shell lives in the root layout; routes stay; screens migrate one at a time.** The URL remains the source of truth for the workspace, and workspace tabs are the existing `<a href>` links. Each route renders its own dock layout inside the shell and hands its context-bar content to the shell as a Svelte snippet. Unmigrated routes render in a legacy container whose old CSS variables are re-pointed at the new tokens. | Every route works at every commit. Deep links (`/editor?condition=&base=&kind=`) and the smoke tests' `a[href="/…"]` clicks keep working. Each screen is one reviewable task. Switching speed comes from preloaded route code and stores that already hold each screen's data, not from keeping pages alive. |
| B | One route and every workspace a kept-alive component (hidden with `display:none`) | Fastest possible switch, and each screen's scroll position is kept for free. But every page moves at once (a big-bang rewrite), routes and deep links break, memory grows with every visited workspace, and the WebGL editor stays alive behind other screens. |
| C | A rewrite on a component framework (shadcn-svelte, Skeleton, Carbon) | It brings a look we would then fight to make dense, and a dependency far larger than the dozen primitives this design needs. The headless `bits-ui` 1.8 package is already a dependency and covers the hard parts (menus, dialogs, tooltips, focus management). |

**Pick: A.** If a measured budget in §11 fails because a route remounts, the fix is a keep-alive for that one route inside A, not a switch to B.

**Libraries.**
- **Reused** (already in `package.json`): `bits-ui` 1.8 for Menubar, DropdownMenu, ContextMenu, Dialog, Tooltip and Popover; `lucide-svelte` for icons; `@tanstack/table-core` if a screen wants its column model.
- **Hand-rolled, because fixed row heights make them small:**
  - The **virtual list and table.** Rows are fixed at 21 px, so the visible window is two divisions. Positioning by spacer rather than `transform` keeps text crisp at 125 % (§12). A library such as `@tanstack/virtual-core` (≈ 4 kB gzipped) would add measurement machinery this design does not need.
  - The **splitter.** It is about 120 lines: pointer capture, min/max, keyboard and a persisted size. `paneforge` (≈ 10 kB) would also work, but its nested-group model is more than fixed dock columns need.
  - The **fuzzy ranker** for the palette, about 60 lines. The palette itself uses bits-ui `Command` only if its filtering can be turned off; otherwise it is a plain `role="combobox"` list.
- **Added:**
  - `@fontsource-variable/geist` and `@fontsource-variable/geist-mono`, 5.3.0, OFL-1.1, about 180 kB unpacked each. They are bundled by Vite into the build, and nothing is fetched at runtime.
  - Two official Tauri plugins, `tauri-plugin-window-state` (window geometry) and `tauri-plugin-notification` (job-finished toasts), both Rust-only.
  - `axe-core` 4.x as a dev dependency for the accessibility smoke test, never shipped.
- **Removed at the end:** Tailwind (`tailwindcss`, `@tailwindcss/vite`). No markup uses its utilities; only its CSS reset was in effect, and `base.css` replaces it.

## 7. Design tokens

All tokens are CSS custom properties on `:root[data-theme="dark"]` in `frontend/src/lib/ui/tokens.css`, prefixed `--cq-`. A future light theme adds `:root[data-theme="light"]` with the same names and no other change. Values are exact from the mockup's `.s` block unless marked *(added)*.

### 7.1 Colour

| Token | Value | Use |
|---|---|---|
| `--cq-bg` | `#1E1F22` | Workspace and document background, active document tab |
| `--cq-p0` | `#18191B` | Title bar, bottom bar, document-tab strip, input field fill |
| `--cq-p1` | `#26272B` | Docked panels, context bar, inactive document tab |
| `--cq-p2` | `#2E2F34` | Panel headers, active workspace tab, open menu title |
| `--cq-p3` | `#3A3B41` | Buttons, `kbd` fill, muted tag fill, slider track |
| `--cq-line` | `#38393F` | Field borders, table header rule, vertical separators |
| `--cq-line-2` | `#2F3035` | Row separators |
| `--cq-gutter` | `#111111` | 1 px gaps between panels; bar borders |
| `--cq-ink` | `#E8E8EA` | Primary text |
| `--cq-muted` | `#A6A8AE` | Secondary text, labels, inactive menu titles (mockup `#A2A4AA`, lightened to reach 4.5:1 on `--cq-p3` and on selected rows) |
| `--cq-faint` | `#6C6E75` | Non-essential hints only: `kbd` text in tabs, placeholders, disabled (§13) |
| `--cq-faint-aa` *(added)* | `#94969D` | Small text that carries meaning but must recede (column headers, table meta); the mockup's chart `mu` `#8A8C93` lightened to reach 4.5:1 on `--cq-p1` and `--cq-p2` |
| `--cq-accent` | `#F2C14E` | Primary buttons, active tool, active workspace underline, current-image dot |
| `--cq-accent-soft` | `rgba(242,193,78,.14)` | Accent wash |
| `--cq-on-accent` | `#1B1606` | Text on accent |
| `--cq-accent-deep` | `#4A3F22` | User chip fill |
| `--cq-sel` | `#4F8EFF` | Selection, focus ring, highlighted palette item |
| `--cq-sel-soft` | `rgba(79,142,255,.2)` | Selected row / tree item / palette item |
| `--cq-ok` | `#6BD49A` | Engine ready, Saved, 0 missing |
| `--cq-bad` | `#FF7A84` | Outlier flags, errors |
| `--cq-bad-soft` | `rgba(255,122,132,.16)` | Bad tag fill |
| `--cq-warn` | `#F2A65A` | Saturated / dim flags, stale banner |
| `--cq-warn-soft` | `rgba(242,166,90,.16)` | Warn tag fill |
| `--cq-warn-banner` | `rgba(242,166,90,.12)` | Banner fill |
| `--cq-canvas` | `#000000` | Image area behind the canvas |
| `--cq-float` | `rgba(38,39,43,.94)` | Floating tool palette over the image |
| `--cq-hint` | `rgba(24,25,27,.9)` | Shortcut hint strip over the image |
| `--cq-tooltip` | `#0F1012` | Tooltip fill (border `--cq-line`) |
| `--cq-palette` | `#202124` | Command palette fill |
| `--cq-palette-line` | `#45464D` | Command palette border |

Chart tokens, used by `chart-theme.ts`:

| Token | Value |
|---|---|
| `--cq-chart-ink` | `#E8E8EA` |
| `--cq-chart-muted` | `#8A8C93` |
| `--cq-chart-grid` | `#34353B` |
| `--cq-chart-1` … `--cq-chart-4` | `#F2C14E`, `#6BD49A`, `#4F8EFF`, `#FF7A84` |

The existing named palettes stay selectable in Results; this four-colour set becomes the default.

Channel LUT colours are data (each channel's chosen colour), not tokens.

### 7.2 Type

| Token | Value |
|---|---|
| `--cq-font-ui` | `'Geist Variable', 'Segoe UI', system-ui, sans-serif` |
| `--cq-font-mono` | `'Geist Mono Variable', Consolas, ui-monospace, monospace` |
| `--cq-fs-xs` | `10px` (kbd 500 / 15 px line; tags 600) |
| `--cq-fs-mono` | `10.5px` (numbers in tables, inspector values, palette group labels) |
| `--cq-fs-base` | `11.5px` (everything else; line-height 1.35) |
| `--cq-fs-md` | `12px` (palette items, toasts) |
| `--cq-fs-lg` | `14px` (palette input, dialog titles) |
| `--cq-fs-xl` *(added)* | `20px` (login wordmark, empty-state titles at most) |

- **Weights.** 400 for text, 500 for table headers and the project name, 600 for panel titles, the primary button and tags.
- **Numbers.** `font-variant-numeric: tabular-nums` is set on the app root. Numbers in tables and inspectors use the mono face at 10.5 px.
- **Case.** Sentence case everywhere. Column names that are data (`TMRM_CTCF`, `is_dim`) are shown verbatim.

### 7.3 Spacing and sizes

Spacing steps: `--cq-s1` 2 px, `--cq-s2` 4 px, `--cq-s3` 6 px, `--cq-s4` 8 px, `--cq-s5` 10 px, `--cq-s6` 12 px, `--cq-s7` 16 px, `--cq-s8` 24 px.

Fixed heights (exact from the mockup):

| Token | px | Element |
|---|---|---|
| `--cq-h-title` | 30 | Title / menu bar |
| `--cq-h-context` | 30 | Context bar |
| `--cq-h-bottom` | 28 | Workspace tabs + status (one bar); tab item 22 |
| `--cq-h-doc` | 26 | Document-tab strip; tab 24 |
| `--cq-h-panel-head` | 24 | Panel header |
| `--cq-h-banner` | 28 | In-panel banner (stale results) |
| `--cq-h-th` | 22 | Table header row (filter row also 22) |
| `--cq-h-row` | 21 | Table row |
| `--cq-h-kv` | 22 | Inspector key–value row (key column 108 px) |
| `--cq-h-tree` | 20 | Tree / list row |
| `--cq-h-control` | 21 | Field, select, button (tag 15) |
| `--cq-h-channel` | 26 | Channel row in the editor |
| `--cq-h-tool` | 30 | Floating tool button |
| `--cq-h-palette-in` / `--cq-h-palette-item` | 40 / 30 | Command palette |
| `--cq-w-winbtn` | 46 | Window control button width |

Panel paddings: header `0 8px`; table cell `0 6px`; context bar `0 10px` with 10 px gaps; field `0 7px`; button `0 8px`.

Panels are separated by a 1 px `--cq-gutter` gap (the grid's gap over a `--cq-gutter` background), never by margins.

### 7.4 Radii

| Token | px | Use |
|---|---|---|
| `--cq-r-xs` | 3 | kbd, tag, table-cell swatch |
| `--cq-r-sm` | 4 | Field, button, menu title, workspace tab, menu item |
| `--cq-r-md` | 5 | Document tab (top corners), tool button, tooltip |
| `--cq-r-lg` | 6 | Shortcut hint strip, toast |
| `--cq-r-xl` | 8 | Floating tool palette, menus, popovers |
| `--cq-r-2xl` | 10 | Command palette, dialogs |

### 7.5 Elevation

| Token | Value | Use |
|---|---|---|
| `--cq-e1` | `0 8px 24px rgba(0,0,0,.45)` | Floating tool palette, menus, popovers, toasts |
| `--cq-e2` | `0 24px 60px rgba(0,0,0,.6)` | Command palette, dialogs |

Panels have no shadow. Nothing uses `backdrop-filter`.

### 7.6 Motion *(added; the mockup is static)*

| Token | Value | Use |
|---|---|---|
| `--cq-dur-fast` | `80ms` | Hover and press colour changes |
| `--cq-dur` | `120ms` | Menu, popover, palette and dialog appear (opacity plus `scale(.98→1)`) |
| `--cq-dur-slow` | `180ms` | Toast slide-in |
| `--cq-ease` | `cubic-bezier(.2,0,0,1)` | |

- Workspace switches, panel collapses and table updates are instant, with no transition.
- A spinner appears only after 150 ms. The tooltip delay is 500 ms, and moving between tooltips within 300 ms shows the next one at once.
- `prefers-reduced-motion: reduce` sets every duration to `0ms`.

### 7.7 Layers

| Token | Value |
|---|---|
| `--cq-z-sticky` | 10 |
| `--cq-z-float` | 100 |
| `--cq-z-dialog` | 1000 |
| `--cq-z-menu` | 1100 |
| `--cq-z-toast` | 1200 (menus, toasts, palette and tooltips stack above dialogs) |
| `--cq-z-palette` | 1300 |
| `--cq-z-tooltip` | 1400 |

### 7.8 The legacy bridge (during migration only)

Until a route is migrated, its old variables are re-pointed at tokens, so an unmigrated page already sits in the new palette and fonts:

| Old variables | New token |
|---|---|
| `--bg` | `--cq-bg` |
| `--bg-elevated` | `--cq-p1` |
| `--bg-hover` | `--cq-p2` |
| `--bg-sunken` | `--cq-p0` |
| `--text` | `--cq-ink` |
| `--text-muted` | `--cq-muted` |
| `--text-faint` | `--cq-faint-aa` |
| `--accent`, `--accent-secondary` | `--cq-accent` |
| `--success` / `--warning` / `--error` | ok / warn / bad |
| `--border` | `--cq-line` |
| `--border-strong` | `--cq-p3` |
| `--font-*` | the two families |

`html` keeps the `dark` class until the last task, so `.dark` rules in old pages still apply. The bridge, the old theme blocks and every legacy class are deleted in the last task.

## 8. The shell

### 8.1 Frame

```
┌ title bar 30 ─────────────────────────────────────────────────────────────────┐
│ ◎ File Edit View Image Cells Analyze Window Help   2026-11-28_HeLa  Edit   ● Queue: 1 job  [PS] priya  ─ ▢ ✕ │
├ context bar 30 (owned by the workspace) ──────────────────────────────────────┤
│ Split │ Line [Straight▾]  ☑ Keep both parts │ Selection Cell #212   …  [Import ROIs…] [Open in Fiji] [Cells▾] │
├ main: the workspace's dock layout ─────────────────────────────────┬ assistant ┤
│ ┌ left dock ┐┌ centre (doc tabs + content) ┐┌ right dock ┐           │ (reserved,│
│ │ panels    ││                              ││ panels     │           │ width 0)  │
│ └───────────┘└──────────────────────────────┘└────────────┘           │           │
├ bottom bar 28 ────────────────────────────────────────────────────────┴───────────┤
│ ▦ Setup ⇧1  ◉ Segment ⇧2  ✎ Edit ⇧3  ⊞ Quantify ⇧4  ▤ Results ⇧5 │ Video Tracking Training Heatmaps SA-β-gal Nellie Logs Admin │  ● Engine  RTX A4000  Saved │
└──────────────────────────────────────────────────────────────────────────────┘
```

- The grid rows are `30px 30px 1fr 28px`, as in the mockup. The context bar keeps its height when a workspace has nothing to put there; it then shows the workspace name.
- The bottom bar has two parts: on the left, the workspace tabs (`<nav aria-label="Workspaces">`, each an `<a href>` with `aria-current="page"` when active); on the right, the status area (`role="status"`).
- Narrow windows:
  - Below 1280 CSS px wide, the secondary workspaces fold into a "More ▾" menu.
  - Below 1100 px, the side docks collapse to their headers. Each one can be opened as an overlay.

### 8.2 Title bar

- **Left to right:** the logo, the menu bar, then centred "**project** workspace" (the project name in ink 500 and the workspace in `--cq-muted`).
- **Right:** the queue chip (shown when jobs exist; it opens the Jobs popover), the user chip (initials on `--cq-accent-deep` plus the login; it opens Switch user and Sign out, the Phase 1 `UserMenu` behaviour), and the window controls (46 px wide each; close turns `#C42B1C` on hover, which is the Windows convention).
- **Drag.** Every empty part of the bar carries `data-tauri-drag-region`. Double-click toggles maximise. Dragging to the screen edges snaps (native Aero snap, since dragging is native).
- **Snap layouts.** Hovering the maximise button for 400 ms shows the Windows 11 snap layouts flyout. The Rust core sends `Win+Z` to the window: an undecorated window has no native maximise button for Windows to hover.
- **Resize.** On all edges. If Tauri's undecorated resize border does not cover an edge at 125 % or 150 %, 4 px edge handles call `startResizeDragging`.
- **Other screens.** The title bar is present on the login and engine-starting screens, with the menu reduced to Help.
- **Window title.** The native title (taskbar, Alt+Tab) is "CellQuant — {project}", or "CellQuant".

### 8.3 Keys, commands, menus and palette: one model

- **One binding table.** `lib/keys/keymap.ts` composes `ALL_BINDINGS` from two lists:
  - the Phase 2 editor `KEYMAP` (scope `editor`, unchanged, still defined in `lib/editor/keys.ts`);
  - `APP_BINDINGS` (scope `app`, new in `lib/keys/app-keys.ts`).

  Every binding is defined exactly once. The shortcut sheet, the menus, the palette's key hints and the tooltips read only `ALL_BINDINGS`.
- **Chords.** They use the Phase 2 grammar and matcher (`parseChord`, `chordMatches`, `isTypingTarget` from `lib/editor/keys.ts`). App bindings never fire while typing, exactly like editor ones. A test fails if an app chord collides with an editor chord.
- **Commands.** `lib/shell/commands.ts` is a registry of `{ id, title, group, run, enabled?, visible?, explain? }`. Routes register their commands on mount and drop them on destroy. A binding's `action` is a command id (scope `app`) or an `EditorAction` (scope `editor`); a command may name an editor action so its menu item shows that key.
- **App bindings:**

  | Keys | Action |
  |---|---|
  | `Shift+1…5` | Setup, Segment, Edit, Quantify, Results |
  | `Ctrl+K` | Command palette |
  | `?` | Shortcut sheet |
  | `Ctrl+O` | Open experiment folder… |
  | `Ctrl+R` | Run the workspace's main job (Segment: Run analysis; Quantify: Run quantification; Results: Update edited images) |
  | `Ctrl+Shift+E` | Export results as CSV… |
  | `F6` / `Shift+F6` | Next / previous region (title bar, context bar, each panel, bottom bar) |
  | `Alt` alone, `Alt+<mnemonic>` | Focus the menu bar / open a menu |

  Mnemonics: File F, Edit E, View V, Image I, Cells C, Analyze A, Window W, Help H.
- **Menus** are data (`lib/shell/menus.ts`) listing command ids. An item whose command is not registered is hidden, and a disabled command shows disabled. Contents:
  - **File:** Open experiment folder…, Open recent ▸, Reopen last experiment on sign-in ☑, Close experiment, Export results as CSV…, as Excel…, Export ROIs for this image…, Switch user, Sign out, Exit.
  - **Edit:** Undo, Redo, Delete cells, Merge cells, Select none, Copy selected rows.
  - **View:** Workspaces ▸, Command palette, Fit, 1:1, Show masks, Fill / outline, Panels ▸ (this workspace's panels, checkable), Reset layout.
  - **Image:** Next / previous image, Next / previous condition, Channels ▸, Auto contrast, Reset contrast, Import ROIs…, Open in Fiji.
  - **Cells:** Next / previous cell, Grow, Shrink, Fill holes, Smooth, Dilate all, Erode all, Clean small, Only flagged.
  - **Analyze:** Run analysis, Run quantification, Update edited images, Run tracking, Run video analysis, Run SA-β-gal, Run Nellie, Cancel running job.
  - **Window:** the workspace list, Jobs, Assistant (hidden until Phase 5), Reset all layouts.
  - **Help:** Keyboard shortcuts, Open engine log, About CellQuant.
- **Palette** (`Ctrl+K`). It is 520 px wide and centred 44 px below the top, with a 40 px input and 30 px items in groups.
  - **Providers:** Commands, Workspaces, Images (open in Edit), Cells (in Edit: `#212` or digits select and centre), Recent experiments.
  - **Behaviour:** the empty query shows the last 8 commands run plus the workspaces. `↑` / `↓` / `Enter` / `Esc` work as expected, focus returns where it was, and at most 50 items show.
  - **Async providers** append their group when they answer, but only if the query has not changed.

### 8.4 Status area

The status area runs left to right:

| Item | Content |
|---|---|
| Engine | A dot plus Starting / Ready / Failed, from `engine`; Failed opens Restart engine / Open engine log |
| GPU | The device name ("RTX A4000") or "CPU only"; "Waiting for GPU — in use by {login}" while queued behind another session |
| Queue | "Queue: N jobs" with a 70 px progress bar; it opens the Jobs popover (each job's name, stage, progress and Cancel) |
| Save state | The editor's `SaveIndicator` (Saved / Saving… / Unsaved changes / Not saved — {message} with Retry), shown in Edit and whenever any image has unsaved edits |
| Workspace extra | Edit adds cursor `x y` (and the channel value if the canvas exposes it), Results adds "Quantified {time}" |

The same job state drives the **taskbar progress** and, when the window is not focused, a **Windows notification** for a job that ran 10 s or more:

- Taskbar: Normal with the mean progress, Paused while waiting for the GPU, Error for 5 s after a failure, then None.
- Notification text: "Segmentation finished — {project}", or "Quantification failed — {message}".

The engine gains one endpoint for this, `GET /api/v1/system/status` (§15).

### 8.5 Panels and docks

- **Panel.** A panel is a header (24 px, `--cq-p2`, 600 title, right-aligned meta in `--cq-faint-aa`, optional actions) and a body. Double-clicking the header, or its chevron, collapses the panel to its header.
- **Dock.** A dock is columns with 1 px splitters, and a column may stack panels with splitters between them. Sizes and collapsed state are saved per workspace (§10).
- **Splitters.** They are `role="separator"` with `aria-valuenow` / `min` / `max`. Arrow keys move 10 px (50 px with Shift), Home and End go to the min and max, and Enter collapses. The visible line is 1 px; the hit area is 5 px.
- **Panel states.** Every panel body is wrapped in `PanelState`:

  | State | What shows |
  |---|---|
  | Ready | The content |
  | Loading | A skeleton matching the content's shape (rows of 21 px bars, key–value pairs); a centred spinner appears only after 150 ms and only for content with no shape |
  | Empty | A title, one sentence that says what to do, and at most one button (e.g. "No images yet. Open an experiment folder in Setup." [Open folder…]) |
  | Error | What failed in plain words, the engine's `detail` when there is one, and Retry |

### 8.6 Document tabs

Edit shows the images opened in this session, up to 8; the oldest unpinned tab drops off. The current tab is `--cq-bg`; others are `--cq-p1`. Middle-click or `×` closes a tab, and the right-click menu offers Close / Close others. Results and Admin use the same strip for their sub-views (Results: Cells, Video recordings when present; Admin: Users, Activity).

## 9. Components

Primitives live in `frontend/src/lib/ui/`, shell pieces in `frontend/src/lib/shell/`. Every component takes `class` and passes `data-testid` through, and none fetches data.

| Component | Role and key behaviour |
|---|---|
| `TitleBar`, `WindowControls` | §8.2. The buttons are labelled "Minimize", "Maximize" / "Restore" and "Close"; the label follows the window state. |
| `MenuBar` | bits-ui Menubar. Alt focuses it and Alt+letter opens a menu, with the mnemonic underlined while Alt is held. An Alt press that was used as a modifier (Alt+drag brush overwrite, Alt+1…9) never focuses the menu. |
| `ContextBar` | Renders the current workspace's snippet; overflowing items fold into "More ▾". |
| `WorkspaceTabs`, `StatusBar`, `JobsPopover` | §8.1 and §8.4. |
| `Dock`, `DockColumn`, `DockStack`, `Panel`, `Splitter` | §8.5. |
| `PanelState`, `Skeleton`, `DelayedSpinner` | §8.5. |
| `DocTabs` | §8.6. |
| `VirtualTable` | The table of record for every grid: fixed 21 px rows, sticky 22 px header and optional 22 px filter row, resizable columns (widths saved), sort indicator, right-aligned mono numeric columns, flag cells as tags.<br>**Keyboard:** ↑ ↓ PgUp PgDn Home End move the active row; Shift extends the selection; Ctrl+A selects all; Ctrl+C copies the selected rows as TSV with a header.<br>**Accessibility:** `role="grid"` with `aria-rowcount` / `aria-rowindex`.<br>**Data:** fed by an array source or a paged source that fetches pages on demand; rows not loaded yet show skeleton bars. |
| `Tree` | Virtualised and 20 px rows; `role="tree"`; ← → collapse and expand; used for Setup's files. |
| `KeyValue` | The inspector grid (108 px key column, 22 px rows); a row can hold a field and an `explain` target. |
| `Field`, `NumberField`, `Select`, `Checkbox`, `Switch`, `Slider` | 21 px. The select is a native `<select>` styled with `color-scheme: dark`, so its list is the Windows one. The number field supports ↑ / ↓ steps (Shift ×10), Enter commits, Esc reverts, and invalid input is shown inline and never sent. The slider pairs with a number field. |
| `Button`, `IconButton` | Variants: default (`--cq-p3`), primary (`--cq-accent` on `--cq-on-accent`, 600), ghost and danger. `kbd` hints render inside. The cursor stays the default arrow. |
| `Kbd`, `Tag` | Tag tones: bad, warn, ok, muted, accent. |
| `Banner` | The in-panel 28 px bar (stale results, read-only, recovered edits). |
| `Toasts` | Bottom right, above the status bar, at most 3. Kinds are error, info and success, and a toast may carry one action ("Show in folder", "Retry"). `aria-live` is polite, or assertive for errors. The existing `showToast(message, kind)` calls keep working. |
| `Dialog`, `ConfirmDialog` | bits-ui Dialog: focus trap, Esc, initial focus on the safe choice, `alertdialog` for destructive ones. `ConfirmDialog` keeps its current props (`open`, `title`, `message`, `actions`, `body`). |
| `Menu`, `ContextMenu`, `Popover` | bits-ui. Right-click menus exist where an object is under the pointer (table rows, cell list, image rows, document tabs); elsewhere right-click does nothing. |
| `Tooltip` | 500 ms delay. Shows a label plus its keys from `ALL_BINDINGS` (e.g. "Split  S  drag across a cell, release to cut"). Never the only place information lives. |
| `CommandPalette` | §8.3. |
| `ShortcutSheet` | Opened by `?` or Help > Keyboard shortcuts. A dialog listing `ALL_BINDINGS` grouped by scope and group, filterable, with each chord as a `Kbd` row. The editor's `when: brush` rows are marked "while brushing". |
| `ExplainButton` | Reserved for Phase 5: renders nothing unless `assistantAvailable` is true (§16). |
| `AssistantSlot` | The reserved right column of the shell; width 0 and nothing rendered until Phase 5. |

The Phase 2 editor components (`EditorToolbar`, `ChannelPanel`, `CellList`, `SaveIndicator`, `ViewOnlyBadge`, `StaleBanner`) are restyled in place with tokens. Their state, IPC and the canvas are untouched.

## 10. State restore

Window geometry is stored per Windows user: the `tauri-plugin-window-state` file under the user's roaming AppData, restoring size, position and maximised state, and never visibility. A position on a monitor that is no longer attached is moved onto the primary one.

Everything else is stored per Windows user and, inside that, per login: WebView2's `localStorage` lives in the user's profile, keys are `cq.v1.u:{login}.{key}` (or `cq.v1.{key}` before sign-in), and writes are debounced 200 ms and wrapped in `try/catch`. Per login:

| Key | Content |
|---|---|
| `layout.{workspace}.{column/panel}` | Size and collapsed state |
| `table.{id}.columns` | Widths |
| `lastWorkspace` | Workspace id |
| `recents` | Up to 10 `{path, name, openedAt}` |
| `reopenLast` | Default on |
| `fijiPath` | Migrated once from Phase 2's `localStorage['cq.fijiPath']` |
| `palette.recentCommands` | The last commands run |

After sign-in, with `reopenLast` on and a most recent experiment present, the app scans that folder as Setup would. On success it goes to the last workspace. If the folder is missing, it shows a notice and Setup with the recents list. If another window holds the folder, it opens read-only exactly as a manual open would. View > Reset layout and Window > Reset all layouts clear the layout keys.

## 11. Performance budgets

Measured at the SAINILAB-HPC console with the debug build and the Phase 2 harness (`tests/desktop/harness.py`, `window.__cqPerf`), opt-in with `CELLQUANT_PERF=1`. "Frame-time" means p95 frame interval ≤ 1.25 × the idle rAF interval and no frame over 50 ms (the Phase 2 definition). Latencies are p95 over at least 20 repetitions.

| Interaction | Budget |
|---|---|
| Launch → window shown with the shell painted (login or engine-starting screen) | ≤ 800 ms; window never shown white |
| Engine Ready → login form usable | ≤ 150 ms (spec §6.5's 1.5 s "app start to usable login" is reported alongside, since engine start dominates it) |
| Workspace switch (`Shift+N` or tab click → first frame of the new workspace's panels, data from the store) | ≤ 100 ms |
| Workspace switch → content complete when its data is already loaded | ≤ 200 ms |
| Panel splitter drag beside the editor canvas and beside the Results table | frame-time |
| Results table scroll over 100 000 rows (wheel and scrollbar drag) | frame-time; DOM rows ≤ 80 |
| Results jump to an unloaded region → rows filled | ≤ 150 ms |
| Results sort or filter change on 100 000 rows → first page filled | ≤ 300 ms |
| Command palette open (`Ctrl+K` → frame with results) | ≤ 50 ms |
| Palette keystroke → updated list, 500 entries | ≤ 16 ms |
| Menu open (`Alt+F` or click → frame) | ≤ 50 ms |
| Tooltip, hover and pressed states | next frame |
| Every existing Phase 2 editor budget | unchanged (re-run after the Edit migration) |

Over Remote Desktop and with `--disable-gpu` the same tests run in report-only mode (spec §9a). The app must work there; the budgets are not guaranteed.

How the budgets are met, as rules for the builder:

- Route code for every workspace is preloaded right after sign-in.
- Screen data stays in the existing stores, so returning to a workspace paints the last data at once and then refreshes it.
- Nothing animates on a workspace switch.
- Splitter drags write one CSS variable per frame instead of re-rendering Svelte.
- The palette is mounted once and hidden.
- Tables are virtualised.
- Engine calls never block a paint; a skeleton shows instead.

## 12. Display scaling, sizes and Remote Desktop

- **Supported sizes.** The window minimum becomes 1024×600 CSS px (down from 1100×700) so the app fits 1920×1080 at 150 % (1280×720 CSS px less the taskbar). Every workspace is checked at 1366×768 @ 100 %, 1920×1080 @ 125 % and 1920×1080 @ 150 % (§17, visual tests). At those sizes there is no horizontal page scroll and no clipped chrome.
- **Crisp rendering at fractional scaling.** Heights are whole CSS pixels. Virtual rows are positioned by a spacer, never by `transform`, so text stays on device pixels at 1.25 and 1.5. Borders are 1 CSS px. Icons come from lucide at whole sizes (11, 12, 13, 15 px, as in the mockup).
- **Remote Desktop.** No blur and no translucency is needed to read anything. The floating tool palette and hint strip use near-opaque fills (`.94`, `.9`). Motion is limited to §7.6, and none of it carries meaning.
- **First paint.** The webview background is `--cq-bg` (window `backgroundColor`), and the window is hidden until the shell has painted. The Rust core shows it after 3 s regardless, so a broken frontend can never leave an invisible app.

## 13. Accessibility

**Keyboard**

- Every control is reachable by Tab in reading order: title bar, context bar, panels left to right and top to bottom, bottom bar.
- `F6` cycles regions, and `Alt` reaches the menus.
- Every action in a menu, a toolbar or a context menu is also a command in the palette.

**Focus**

- `:focus-visible` gives a 2 px `--cq-sel` ring (offset 1 px; inset −2 px inside rows and tabs).
- Focus is never removed. Opening an overlay moves focus into it, and closing returns focus.

**Roles**

- The chrome uses `header`, `nav`, `main` and `footer`.
- Panels are `region` named by their title.
- The menu bar is a `menubar`, the palette a combobox with a listbox, tables `grid`s and the file tree a `tree`.
- The status area is `role="status"`, toasts are `aria-live`, and dialogs are `dialog` or `alertdialog`.

**Contrast**

- Essential text meets WCAG AA (4.5:1): `--cq-ink` and `--cq-muted` on every panel fill, and `--cq-faint-aa` (`#94969D`) on `--cq-bg`, `--cq-p0`, `--cq-p1`, `--cq-p2` and the palette fill (checked by `lib/ui/contrast.test.ts`).
- The mockup's `--cq-faint` (`#6C6E75`, about 2.9:1 on `--cq-p1`) is kept only for text whose meaning is repeated elsewhere or which is inactive: `kbd` hints in tabs, placeholders, disabled controls and the `×` on tabs.

**Target size.** Rows and controls are 20–22 px. This is below WCAG 2.2's 24 px target, by the owner's choice of density. It is mitigated by full keyboard access and by row-wide hit areas.

**Motion and colour.** Reduced motion is honoured (§7.6). Flags are never colour alone: each tag carries its word (Outlier, Saturated, Dim), and outlines of flagged cells are dashed in the editor (Phase 2's dimming stays).

**Text selection.** Chrome, buttons, tabs, headers and labels are `user-select: none`. Inputs, the logs' message column and dialog bodies stay selectable. Table cells copy through Ctrl+C rather than mouse selection.

## 14. Screens

Layouts are text sketches of the mockup's structure at 1366×768. Widths are defaults; every side column is resizable and collapsible. "Ctx:" is the context bar. Each screen's commands join the palette and menus. Every panel lists its empty (E), loading (L) and error (R) state.

### 14.1 Login and engine start (no workspace tabs; title bar with Help only)

```
title bar (logo · Help · ─ ▢ ✕)
┌──────────────── centred 320 px card on --cq-bg ───────────────┐
│ CellQuant (20 px 600)                                          │
│ Sign in  /  Create the administrator account (h2.form-title)  │
│ Username, (Email), Password, (Confirm) — 21 px fields         │
│ ☐ Stay signed in on this Windows account                       │
│ [ Sign in ] primary (button.login-btn)                         │
└────────────────────────────────────────────────────────────────┘
bottom bar: status only — ● Starting engine… / ● Engine ready / ● Engine failed [Restart] [Open log]
```

- The engine-starting state shows the form skeleton. The form becomes usable within 150 ms of Ready (§11).
- Engine failure keeps the existing Phase 1 messages and actions.
- The light/dark toggle on the login page is removed.

### 14.2 Setup (`/experiment`)

```
Ctx: Folder [D:\Imaging\…  placeholder "Select experiment folder…"] [Browse…] │ Output [… _output] [Browse…] [Rescan]  ……  [Next: Segment ⇧2]
┌ Files 250 ───────────┐┌ Image sets ─────────────────────────────┐┌ Inspector 280 ─────────────┐
│ ▾ 2026-11-28_HeLa…   ││ Condition  Set   _C1 _C2 _C3  Size Type ││ Channel _C2                │
│   ▾ Control     36   ││ (row thumbnails 52×17 per channel)      ││ Name [TMRM] Role [Quant▾] │
│     Control_s01_C1… ││ …virtual table                          ││ Marker [Mito▾] LUT ■       │
│   ▸ H2O2_100uM  18   │├ Preview (doc: condition tabs) ──────────┤│ Bit depth 16 Range 112–14,880│
│   (exclude toggles)  ││ ◂ ▸  channel tabs  LUT  Exclude ch/all  ││ Histogram                  │
└──────────────────────┘│ Undo exclusion                          │├ Detection ─────────────────┤
┌ Channels (bottom, full width under centre) ──────────────────────┐│ Conditions 4  Image sets 47│
│ Use Suffix Name Role Seg Quant Mito Nuc Cyto LUT   [Save config] ││ Total 2/2  TIFFs 141       │
└───────────────────────────────────────────────────────────────────┘│ Missing 0  Output …_output │
                                                                     └────────────────────────────┘
```

- The Channels panel is the channel table, with the current fields: exclude, suffix, role, name, colour, use-for-segmentation, quantify, mitochondrial, nuclear-quant and cyto-quant. Headers read Suffix, Name, Role, Seg, Quant, Mito, Nuc, Cyto, LUT, under a group header "Marker / roles".
- Selecting a channel row fills the Inspector. Conditions stay the sub-folders found by the scan.
- The **Detection** key–value list keeps the text "Total {active}/{total}", which the smoke tests read.
- **States:**
  - E: "Choose a folder of TIFFs. Each sub-folder becomes a condition." [Open folder…], plus Recent experiments when there are any.
  - L: a skeleton table while scanning.
  - R: the scan error with Retry.
- Dropping a folder from Explorer still starts a scan, as in Phase 1.

### 14.3 Segment (`/segmentation`)

```
Ctx: Model [cpsam▾] Diameter [auto] Flow [0.4] Cell prob [0.0] Min size [15] ☑ GPU ☑ Also quantify  ……  [Reset] [Cancel] [Run Analysis Ctrl R]
┌ Parameters 300 ──────────┐┌ Preview (doc tabs: by condition) ─────────────────┐┌ Status 300 ─────────────┐
│ Batch size, Nellie ▸     ││ grid of segmentation previews (server-rendered,    ││ Segmentation  ▮▮▮▯ 34/47 │
│ (collapsible sections)   ││ as today), channel toggle, N images                ││ GpuWait (if queued)      │
│ Per-condition overrides  ││                                                     ││ Quantification ▮▮▯       │
│ (table: Condition, Seg   ││                                                     ││ Nellie                   │
│ channels, Diameter, Flow,││                                                     ││ "N outliers flagged"     │
│ Min size, Model, Pre-blur)│└─────────────────────────────────────────────────────┘│ Conditions (✓/…/✕)       │
└──────────────────────────┘                                                       └──────────────────────────┘
```

- "Run Analysis" opens the existing confirm dialog (title and button text unchanged), and the re-segmentation guard dialog from Phase 2 is unchanged.
- **States:**
  - E (no project): "Open an experiment folder in Setup first." [Go to Setup].
  - E (no previews yet): "Previews appear here as images finish."
  - L / R as per job.

### 14.4 Edit (`/editor`)

```
Ctx (EditorToolbar restyled): {Tool} │ tool options (brush radius / split "Keep both" / wand threshold+channel) │ Kind [Cells|Nuclei|Video ROIs|Tracked] │ 1,204 cells · 1 selected │ ViewOnlyBadge │ … [Import ROIs…] [Open in Fiji] [Mask ▾ (3 selected)/(all cells)]
┌ left 220 ─────────────┐┌ doc tabs: H2O2_250uM_s04 × │ Control_s03 │ … ─────────────┐┌ right 300 ───────────────┐
│ Navigator   168%      ││ ┌─┐                                                    ││ Inspector    Cell #212   │
│ (thumbnail + view box)││ │V│ floating tool palette (V B E D S W M Del │ ↶ ↷)      ││ Area, Perimeter, Centroid│
│ Channels   Auto A     ││ │…│                                                    ││ {ch} CTCF …, Flags, Edited│
│ (ChannelPanel rows 26)││ └─┘          WebGL canvas (Phase 2, untouched)          ││ [Grow +][Shrink −][Fill holes][Smooth] │
│ Masks  [Outline] H    ││                                                         │├ Cells  1,204 · 4 flagged ⚑┤
│ Images  [H2O2_250uM▾] ││   hint strip: Esc cancel · Tab next cell · Ctrl Z undo ││ CellList: ID Area {ch}×10⁶ │
│  file rows ● edited   ││   · F fit · 1 1:1 · ? shortcut sheet                    ││ Flag (virtual, sort ▾)   │
└───────────────────────┘└─────────────────────────────────────────────────────────┘└──────────────────────────┘
status: x 1188 y 702 · TMRM 2,215 · SaveIndicator (Saved)
```

- **Images panel.** It replaces the old condition select and thumbnail grid: the condition `<select>` sits in the panel header and the images are 20 px rows. An "edited" dot marks images in `editor/state.json`, and the current image is selected.
- **Document tabs** track opened images. Switching images uses Phase 2's switching (save, close, open, preload).
- **Tool palette.** The floating palette is a new component that sends the same actions as `EditorToolbar`, which stays as the context-bar content (class `editor-toolbar` kept).
- **Inspector.** Cell values come from `GET /quantification/cell-data/{sid}?condition=&image_set=` when the image is quantified and not stale. Otherwise only area and bbox (from `CellStats`) are shown, with "Quantify to see intensities". Grow, Shrink, Fill holes and Smooth are the Phase 2 operations.
- **Navigator.** Clicking it centres the view through the same entry `CellList` uses to centre on a cell. If that entry only takes a cell id, `EditorCanvas` gains one public method, `centreOn(x, y)`; this is its only change in Phase 3.
- **Browser mode** keeps Phase 2's notice.
- **States:**
  - E: "Choose an image on the left, or press `]`."
  - L: "Indexing cells…" (Phase 2).
  - R: the editor's own error text.
  - The conflict dialog, recovery toast, journal banner and view-only badge are unchanged in wording.

### 14.5 Quantify (`/quantification`)

```
Ctx: Background [auto▾] Outlier IQR [1.5] ☑ QC filters  ……  [Reset] [Run quantification Ctrl R]
┌ Parameters 320 ───────────────┐┌ Status ──────────────────────────────────────┐┌ About 280 ─────────────┐
│ Background method, threshold, ││ TaskStatus / GpuWait, progress per condition ││ Enhanced CTCF pipeline  │
│ negative control [Browse…],   ││ log lines                                     ││ (existing explanatory   │
│ manual background, QC filters ││                                               ││  text, collapsible)     │
│ (each: Switch + Slider+Number)││                                               ││                         │
│ Flat-field: dark/flat [Browse]││                                               ││                         │
└───────────────────────────────┘└───────────────────────────────────────────────┘└─────────────────────────┘
```

- **States:**
  - E: no project, or no masks ("Segment images first." [Go to Segment]).
  - L / R as per job.

### 14.6 Results (`/results`)

```
Ctx: Metric [TMRM_CTCF▾] Group [Condition▾] ☑ Show flagged │ 2,301 rows ……  ☐ Include outliers [CSV…] [Excel…] [ROIs for image…]
┌ doc tabs: Cells │ Video recordings (when present) ───────────────┐┌ right 380 ────────────────────┐
│ StaleBanner: 3 images edited since the last quantification … [Update 3 images] ││ Chart  [Box + points▾]          │
│ VirtualTable: # Cell Condition Image Area Perimeter *_CTCF … is_outlier_* is_saturated is_dim │ (Distribution, Scatter, Spatial,│
│ filter row: all / ≥ / any per column; sort on header click     ││  Background, QC, Per-FOV, JC-1) │
│ rows 21 px, flags as TRUE tags, selection → Open in Edit       │├ Summary by condition ─────────┤
│                                                                ││ N cells FOVs mean SEM CV%      │
│                                                                │├ Quality ──────────────────────┤
│                                                                ││ Outliers, Saturated, Dim,      │
└────────────────────────────────────────────────────────────────┘│ Background                     │
                                                                   └────────────────────────────────┘
```

- **The table** shows every row, virtualised and fetched in pages of 500. This replaces 1000-row pages with Previous / Next.
- **Show flagged.** When off, flagged rows are hidden by the engine, so the count and scrolling are right. A row is flagged if any `is_outlier_*`, `is_saturated`, `is_dim` or `low_confidence_background` is true, the same definition as today.
- **Charts.** The chart kinds that are tabs today become the Chart panel's selector; their rendering code is unchanged.
- **Exports.** Include outliers still applies only to exports. CSV, Excel and ROI exports use Save as (§15).
- **Row actions.** A selected row's right-click menu offers Copy and Open in Edit, the latter via the editor deep link.
- **States:**
  - E: "Run quantification to see results." [Go to Quantify].
  - L: skeleton rows.
  - R: Retry.
  - Chart E: "Not enough data for this chart"; it keeps today's per-chart messages, such as "Spatial data not available (centroid columns missing)".

### 14.7 Secondary workspaces

Each keeps all of today's controls; only their arrangement changes.

**Video (`/video`)**
```
Ctx: Condition [▾] Video [◂ ▾ ▸] frames/heat [Off|Cell|Pixel] ▶ speed …… [Edit ROIs] [Run video analysis] [Export ▾]
┌ Parameters 300 ┐┌ Preview (frames / projection, playback) ┐┌ Response stats 340 ┐
│ stimulus frame,││                                          ││ ResponseStatsTable │
│ doses, …       │├ Traces (Lines|Heatmap|3D surface, sort) ┤│ Mean response      │
└────────────────┘└──────────────────────────────────────────┘└────────────────────┘
```
The StaleBanner sits at the top of the centre column. Exports (per kind, and all as ZIP) use Save as.

**Tracking (`/tracking`)**
```
Ctx: Condition [▾] Image [▾] ◂ frame ▸ ▶ …… [Run tracking]
┌ Trackastra params 280 + Results kv ┐┌ Timelapse viewer (server-rendered overlay) ┐┌ Lineage 300 ┐
└────────────────────────────────────┘└─────────────────────────────────────────────┘└─────────────┘
```
"View masks" opens the Phase 2 view-only tracked kind.

**Training (`/training`)**
```
┌ Training data (pairs list, remove) ┐┌ Fine-tune (form + progress, GpuWait) ┐┌ Model library (table) ┐
```

**Heatmaps (`/heatmap`)**
```
Ctx: Condition [▾] Image set [◂ ▾ ▸ 3/12] Channel [▾] [Reload]
centre: grid of heatmap panels, each a Panel with [Save PNG…]   right 300: Cell inspector (selected cell values)
```

**SA-β-gal (`/sabetagal`)**
```
┌ Parameters 300 ┐┌ Percent positive by condition (chart + table) ┐
```

**Nellie (`/nellie`)**
```
┌ Parameters 300 ┐┌ Status + segmentation preview ┐┌ Per-condition summary 340 ┐
              bottom: Per-cell features (VirtualTable, all rows instead of the first 500)
```

**Logs (`/logs`)**
```
┌ Sections 200 ┐┌ Event log (VirtualTable: time, category, message; filter by category in ctx) ┐┌ Details 320 ┐
│ Session params, Channel config, Excluded conditions, Excluded TIFFs (n), QC filtering results  │
```

**Admin (`/admin`, admins only)**
```
doc tabs: Users │ Activity
Users: VirtualTable + Inspector form (New user, role, active, delete with confirm)
Activity: Ctx filters (user, action, date) [Filter] [Refresh]; VirtualTable with paging from the existing endpoint
```

## 15. Exports: Save as and Show in folder

Today the webview fetches a blob and clicks an `<a download>`, and WebView2 saves it silently to Downloads. Video exports are `<a href download>` links, and charts and heatmaps make client-side SVG or PNG bytes.

New flow, for all of these:

1. The person picks an export.
2. The Rust core opens the native Save dialog. Its inputs are a suggested name (today's names, e.g. `cellquant_results.csv` becomes `{project}_results.csv`) and filters (CSV, Excel, ZIP, PNG, SVG). It opens in the last export folder of this Windows user, or the project's output folder the first time. Cancel ends the flow quietly.
3. The webview fetches the bytes exactly as today, through `engineFetch`, so the engine endpoints and their behaviour are unchanged. That includes the copy the engine keeps in `<output>/exports`. Client-made bytes (SVG, PNG) skip the fetch.
4. The bytes go to the Rust core with an opaque token from step 2. The core writes `{name}.cq-part` and renames it into place, so a failure never leaves a half-written file.
5. A success toast reads "Saved {file name}" with **Show in folder**. Show in folder calls `explorer.exe /select,` on that file. An error toast gives the reason, with **Retry**.

Paths never travel from the webview to the core: the core chose the path and holds it behind the token. This is the Phase 2 rule that the webview never sends a filesystem path except a native dialog's result.

Test hook: debug builds honour `CELLQUANT_TEST_SAVE_DIR`. When it is set, step 2 skips the dialog and uses `{dir}/{suggested name}`. Release builds ignore it.

Engine changes this phase makes, all additive, each needed by a screen:

- `GET /api/v1/system/status` → `{ gpu: {name: str|None, available: bool}, gpu_holder: str|None, tasks: [{task_id, session_id, kind, state, progress, message, started_at}] }`.
  - It covers this engine's tasks only.
  - The GPU name comes from `nvidia-smi --query-gpu=name --format=csv,noheader`, read once with a 2 s timeout. Torch is never imported for it.
- `GET /quantification/results/{sid}/page/{page}` gains optional `per_page` (already present), `sort`, `desc`, `hide_flagged`, `conditions` and `filters`.
  - `filters` is JSON: `[{col, op: "ge"|"le"|"eq"|"is_true"|"is_false", value}]`.
  - The response adds `row_ids` (the original row index) and `unfiltered_rows`.
  - Without the new parameters the response is byte-identical to today's.
  - The sorted, filtered order is cached per results frame and dropped when the frame changes.

## 16. Reserved for Phase 5 (assistant)

These pieces are built now, and none of them shows anything or does anything until Phase 5:

- **The right dock slot.** `AssistantSlot` is the last column of the shell grid (width 0). Window > Assistant is a registered-but-invisible command.
- **The Explain affordance.** `ExplainButton` takes a target: `ExplainTarget = { kind: 'parameter'|'column'|'flag'|'result'|'error'|'command', id: string, label: string, value?: unknown, context?: Record<string, unknown> }`. `Field`, `KeyValue` rows, table column headers and palette items accept an optional `explain` target.
  - Parameter ids are `{workspace}.{param}` (e.g. `segment.flow_threshold`, `quantify.background_method`). Column ids are the column names.
  - Clicking calls `requestExplain(target)`, which delivers to the slot when available and is a no-op now. The button renders nothing while `assistantAvailable` is false.
- **The palette provider API.** `registerPaletteProvider({ id, group, order, minQueryLength?, items(query) })` accepts synchronous or async providers. The id `assistant` with group "Ask CellQuant" and order 99 is reserved and documented, not registered.

## 17. Verification

- **Unit (vitest).** Each component and pure module has its tests (keymap composition and collisions, palette ranking, the persisted store, the virtual table window and paged source, the splitter, menus from commands, the native guard, toasts with actions, the export flow with mocked IPC).
- **Rust.** Window config and capabilities, command registration, the export token store and atomic writes, and the test-save-dir hook disabled in release builds.
- **Python.** The status endpoint, the results page parameters (byte-identical without them; sort, filter and hide-flagged correct), and no torch import for the GPU name.
- **Live smoke** (`tests/desktop/test_desktop_smoke.py`). It stays green at every commit. Its selectors are kept, or changed to `data-testid` in the same task that changes the element (the plan lists each).
- **Perf** (`tests/desktop/test_shell_perf.py`). §11.
- **Visual** (`tests/desktop/test_visual.py`, opt-in with `CELLQUANT_VISUAL=1`):
  - Captures: screenshots of every workspace and of the palette, a menu, the shortcut sheet and a dialog, at 1366×768 @ 1.0, 1536×864 @ 1.25 (1920×1080 at 125 %) and 1280×720 @ 1.5. All are taken on the synthetic dataset, with `data-volatile` elements (times, durations) hidden.
  - Baselines are committed after the owner approves them.
  - A capture fails when more than 0.5 % of its pixels differ by more than 16 in any channel.
  - The same run asserts no horizontal overflow and no clipped context bar at each size.
- **Accessibility smoke.**
  - Tab and `F6` reach every region.
  - Every focused element shows a ring.
  - axe-core (WCAG 2 A/AA tags) reports no serious or critical violation; `target-size` is excluded and `color-contrast` is limited per §13.
- **Manual checklist** (in `desktop/README.md`):
  - Window behaviour: snap layouts flyout on maximise hover, drag to edges, resize at each edge at 100 / 125 / 150 %, maximise on a second monitor, Alt+Tab title.
  - Remote Desktop session.
  - Windows notification while unfocused, and taskbar progress.

## 18. Left to the builder

- Icon choice per command, from lucide at the mockup's sizes.
- The exact fuzzy-ranking weights, provided the palette tests' expected orders hold.
- Skeleton shapes per panel.
- Secondary workspaces' default column widths, within 180–380 px.
- Whether `ContextBar` overflow measures with `ResizeObserver` or fixed breakpoints.
- How the Jobs popover groups jobs.
- Whether `Select` uses bits-ui Select anywhere a native `<select>` cannot show what is needed (for example LUT swatches); native is the default.
- How `MenuBar` detects "Alt used as a modifier", provided the Review Focus test holds.

## 19. Designer's calls (not explicitly requested — veto freely)

1. **Dark only for now.** The current light theme and its toggles (in the header and on the login page) are removed. The tokens are ready for a light set.
2. **Fixed dock layouts per workspace** (resizable, collapsible, hideable), no free docking or floating panels.
3. **Segment preview and Tracking overlay stay server-rendered**, deferred again from Phase 2; they are restyled only.
4. **Snap layouts by sending `Win+Z`** on maximise hover. The flyout appears where Windows puts it for Win+Z.
5. **Two additive engine endpoints / parameters** (§15): system status, and results paging with sort and filter.
6. **New dependencies:** two Geist font packages, two official Tauri plugins, and axe-core as a dev dependency. **Removed:** Tailwind.
7. **Setup's primary button goes to Segment** ("Next: Segment"). The mockup's "Segment all" from Setup would move the run out of the Segment workspace, where its parameters live.
8. **Persistence is per login inside each Windows user's profile.** Window geometry alone is per Windows user.
9. **Reopen the last experiment on sign-in is on by default.** It takes that project's lock as a manual open would.
10. **Native `<select>` lists** (Windows-styled pop-up) rather than custom dropdowns.
11. **`--cq-faint` restricted to non-essential text**, and `--cq-faint-aa` added, for contrast.
12. **Window minimum 1024×600**, so the app fits 1920×1080 at 150 %.
13. **Exports keep the engine's own copy** in `<output>/exports`, as today; Save as writes the person's copy.
14. **The Explain affordance is invisible until Phase 5**, with no placeholder UI.
15. **Results shows all rows virtualised**, and "Show flagged" off filters in the engine.
16. **Windows notifications** only when the window is unfocused and the job ran ≥ 10 s.
17. **"Ctrl+R" runs the workspace's main job.** WebView2's reload on Ctrl+R and F5 is disabled.

## 20. Open questions and how the plan handles them

| Question | Plan's handling |
|---|---|
| Should exports stop writing the engine's copy to `<output>/exports`? | Kept (no engine behaviour change); a one-line follow-up if the owner wants it gone. |
| The mockup's Setup "Pattern" field has no feature behind it. | Omitted. |
| Perimeter and centroid in the editor Inspector exist only for quantified, non-stale images. | Shown when available, otherwise "Quantify to see intensities". |
| Which menu items belong under Image vs Cells vs Analyze. | §8.3 as written; menus are data, so moving an item is a one-line change. |
| Is a light theme wanted soon? | Tokens are structured for it; no task builds it. |
| Does the owner want the last experiment reopened automatically? | On by default with a menu toggle (§19 #9). |

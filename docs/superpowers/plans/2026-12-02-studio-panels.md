# CellQuant Desktop — Phase 3 (Studio Panels) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restyle and restructure every CellQuant screen into the owner-approved Studio Panels design. The result is one token-based design system, a custom title bar with menus, docked panels, bottom workspace tabs, a command palette and a status area. It also delivers native Windows window behaviour, measured snappiness, remembered layouts and "Save as" exports. No analysis behaviour changes.

**Architecture:**
- The shell lives in the root SvelteKit layout. The URL stays the source of truth for the workspace, and every route keeps working.
- Screens migrate one task at a time into dock layouts built from new primitives in `lib/ui/` and shell pieces in `lib/shell/`. Until a screen migrates, it renders in a legacy container whose old CSS variables point at the new tokens.
- Shortcuts, menus and the palette share one model:
  - app bindings are composed with the Phase 2 editor `KEYMAP` into `ALL_BINDINGS`;
  - routes register commands in one registry;
  - menus and palette providers read both.
- Rust adds window commands (show-when-painted, snap layouts), a token-guarded export writer and job notifications.
- The engine adds a status endpoint and sort and filter parameters on the results page endpoint.

**Tech Stack:** SvelteKit 2 / Svelte 5, vitest + jsdom, bits-ui 1.8 (already a dependency), lucide-svelte, `@fontsource-variable/geist` and `@fontsource-variable/geist-mono` 5.3.0 (new), Tauri 2.13 with `tauri-plugin-window-state` and `tauri-plugin-notification` (new), the `windows` crate (one new feature), Python 3.12 FastAPI with pandas, pytest, and the Phase 2 CDP harness (`tests/desktop/harness.py`). `axe-core` 4.x is a new dev-only dependency.

**Spec:** `docs/superpowers/specs/2026-12-02-studio-panels-design.md`. It implements parent spec `2026-12-01-desktop-app-design.md` §7 phase 3 (§6.6 notifications and taskbar progress, §6.7 look and feel, state restore). House style and base: the Phase 2 plan `docs/superpowers/plans/2026-12-02-roi-editor.md`. Environment rules: `.superpowers/sdd/2026-12-02-roi-editor/constraints.md`.

## Global Constraints

- **Start condition.** Phase 2 (ROI editor, Tasks 1–15) is merged before Task 1 starts. Paths below are relative to `cellquant-v3/` unless they start with `docs/`.
- **Where work happens.** All work is in the worktree `.worktrees/desktop-app` or a child worktree made for a parallel group. Never modify `_archive/` or the main checkout. Never `git stash`. Use `git add <explicit paths>` only. Never push.
- **No analysis changes.** Do not edit `core/quantification/*`, `core/segmentation/cellpose_engine.py`, `core/pipeline.py` or `tasks/worker.py`, nor any default. The engine gains exactly two things, both additive:
  - `GET /api/v1/system/status` (Task 9);
  - optional `sort`, `desc`, `hide_flagged`, `conditions` and `filters` parameters on `GET /quantification/results/{sid}/page/{page}` (Task 15). Without them the response is byte-identical to today's.
- **Editor internals are not touched.** That means `frontend/src/lib/editor/{core,renderer,shaders,tilecache,viewport,protocol,state,display,perf}.ts` and the rendering, IPC and event code of `EditorCanvas.svelte`.
  - The only permitted canvas change is one public method, `centreOn(x: number, y: number): void`, added in Task 13 and only if `CellList`'s centring entry cannot take a point.
  - Restyling the CSS of the Phase 2 editor components (`EditorToolbar`, `ChannelPanel`, `CellList`, `SaveIndicator`, `ViewOnlyBadge`, `StaleBanner`) is allowed.
  - `lib/editor/keys.ts` is not modified.
- **One binding table.** Editor bindings stay in `lib/editor/keys.ts` `KEYMAP`, and app bindings live in `lib/keys/app-keys.ts`. Every reader (sheet, menus, palette, tooltips) uses `ALL_BINDINGS` from `lib/keys/keymap.ts`. No binding is defined twice.
- **Tokens only.** New and migrated components take colours, fonts, sizes, radii, shadows and durations from `--cq-*` tokens (`lib/ui/tokens.css`, values in spec §7). Hex or rgba literals in a migrated `.svelte` file are allowed only for data (channel LUTs, chart data), never for chrome.
- **No network at runtime.** No `http(s)://` font, CDN or script URL appears in `src/`, `app.html` or built CSS.
- **Dependencies:**
  - npm: add `@fontsource-variable/geist` and `@fontsource-variable/geist-mono` (Task 1) and `axe-core` as a devDependency (Task 28); remove `tailwindcss` and `@tailwindcss/vite` (Task 29). Nothing else.
  - Rust: add `tauri-plugin-window-state` (Task 3) and `tauri-plugin-notification` (Task 9), and the `windows` features `Win32_UI_Input_KeyboardAndMouse` and `Win32_Graphics_Gdi` (Task 3).
  - Python: none.
  - **Never `npm ci`**. A deliberate dependency change updates `package-lock.json` / `Cargo.lock` in the same commit; any other lockfile change is reverted.
- **Tauri commands.** Each new Rust module exports `COMMANDS: &[&str]`, and every name is in the `lib.rs` handler list, the `build.rs` `AppManifest::commands` list and `capabilities/default.json` (`allow-<cmd>`). `tests/shell_registration.rs` (Task 3) fails on a missing name, and later tasks extend its module list.
- **Every route works at every commit.**
  - A migrated route's root element is `<Workspace>` (`lib/shell/Workspace.svelte`, class `cq-workspace`). Anything else inside the shell's main area gets the legacy padding and scrolling (`.cq-main > :not(.cq-workspace)`).
  - Browser mode (`npm run dev`) still works. Desktop-only calls are no-ops there, as in Phase 1.
- **Baselines.** Task 1 step 1 records the vitest pass count and the `npm run check` error and warning counts on the merged Phase 2 head. Every later task keeps vitest green, and check counts must not exceed the recorded ones. The constraints file gives 25 / 64 as the floor; whichever is lower binds. The Python default suite and `cargo test` stay green.
- **Live smoke.** Any task that touches a route, the layout, the title bar or Rust rebuilds the debug exe and runs the live smoke file. A skipped live test is not a pass. Live runs use temp copies of datasets in a path with a space. Never use the real `%ProgramData%\CellQuant`, `%LOCALAPPDATA%\CellQuant` or Downloads, and no other `CellQuant.exe` may run.
- **Smoke selectors.** A task that changes an element the smoke tests read must keep the selector, or change the test to a `data-testid` in the same commit. The inventory is below. `data-testid` values are kebab-case `{area}-{thing}`.
- **Copy.**
  - Sentence case. Buttons say what happens; a button that opens a dialog ends in "…".
  - Errors say what failed and what to do. Empty states invite one action.
  - These strings are read by tests and stay verbatim: "Create the administrator account", "Create account", "Run Analysis", "{n} outliers flagged", "Total {a}/{b}", "{n} cells", "{n} selected", "Saved", the editor conflict text and "Discard my edits", "Recovered {n} unsaved edit(s) on {cond}/{base}", "View only — {reason}", "Update".
- **Commands:**
  - Frontend: `cd cellquant-v3/frontend && npm run test && npm run check && npm run build`.
  - Python: `cd cellquant-v3 && PYTHONPATH="$PWD/src" /d/Users/adb/dev/lab-tools/CellQuantGUI/.venv/Scripts/python.exe -m pytest <path> -q -p no:cacheprovider`.
  - Rust: `cd cellquant-v3/desktop/src-tauri && PATH="$USERPROFILE/.cargo/bin:$PATH" CELLQUANT_TEST_PYTHON=/d/Users/adb/dev/lab-tools/CellQuantGUI/.venv/Scripts/python.exe cargo test`.
  - Debug exe: `cd cellquant-v3/desktop && npm run tauri build -- --debug --no-bundle`.
  - Live smoke: `CELLQUANT_TEST_DATASET=<temp copy> pytest tests/desktop/test_desktop_smoke.py -m slow -q`.
- **Commits.** Commit after every task with a conventional-commit subject. The message ends with the attribution lines the implementing session's instructions specify.

## Review Focus

1. **Typing in a field while app shortcuts exist.**
   - `Shift+1` in a text field types "!" and does not switch workspace. `?` in a textarea types "?" and does not open the sheet.
   - `Ctrl+R` in a field never reloads the page. It runs the workspace's main job, like any Ctrl chord.
   - → Task 2 `app keys never fire while typing…`; Task 3 `F5, Ctrl+R, … are prevented in inputs too`.
2. **Alt used as a modifier.** After an Alt+drag (brush overwrite), Alt+1…9 (channel toggles) or Alt+Tab back into the app, releasing Alt must not focus the menu bar and swallow the next key. → Task 24 `Alt used as a modifier does not focus the menu bar on release`.
3. **Results replaced under an open, scrolled table.** An Update or a re-quantification replaces the results while pages are cached. The table must never show rows mixed from two versions; it refetches from the new version and keeps the scroll position clamped. → Task 7 `a page with a new version drops cached pages and refetches`; Task 15 `stale banner Update … refetches when version changes`.
4. **Remembered layouts that no longer fit.** Sizes may have been saved on a 2560 px monitor and the app reopened over Remote Desktop at 1280×720. Stored values may be malformed, or `localStorage` may throw. Panels must clamp to their min and max and to the window, the centre must stay at least 200 px wide, and nothing may crash. → Task 5 `restored sizes are clamped…`, `a throwing or full localStorage…`, `malformed JSON…`.
5. **Exporting over a file that is open in Excel, or onto a full or read-only disk.** No half-written file appears, the existing file is untouched, the toast says why, and Retry writes again without a second dialog. → Task 26 `write_failure_leaves_no_part_and_keeps_existing`, `a write error shows the reason and Retry…`.

## Smoke selector inventory (Phase 2 end state; Task 1 step 1 re-greps `tests/desktop/*.py` and adds anything missing to this list in its report)

| Selector / text read by `tests/desktop/*.py` | Element | Task that touches it | Kept / changed |
|---|---|---|---|
| `a[href="/experiment"]`, `"/segmentation"`, `"/editor"`, `"/results"`, `"/admin"` | nav links | 4 | Kept: workspace tabs are those anchors |
| `header, nav, aside` | shell | 4 | Kept: `header.cq-titlebar`, `nav.cq-workspaces` |
| admin username in `document.body.innerText` | header user menu | 4 | Kept: the user chip shows the login as text |
| `h2.form-title`, `input#username/#email/#password/#confirm`, `button.login-btn[type=submit]` "Create account" | login | 10 | Kept |
| `input[placeholder^='Select experiment folder']`, Enter to scan, `/Total\s+2\/2/` | experiment | 11 | Kept (context bar field; Detection panel "Total") |
| `button` "Run Analysis" (page, then dialog), `/\d+ outliers flagged/` | segmentation | 12 | Kept |
| `select.sidebar-select`, `button.thumb-card`, `button.thumb-card.selected .thumb-label` | editor sidebar | 13 | **Changed** to `[data-testid=editor-condition]`, `[data-testid=image-row]`, `[data-testid=image-row][aria-selected=true] [data-testid=image-row-label]` |
| `.editor-toolbar` innerText `/\d+ cells/`, `/\d selected/` | editor toolbar | 13 | Kept (EditorToolbar stays the context-bar content, same class and texts) |
| `.editor-canvas canvas`, `.channel-panel input[type=checkbox]`, `[data-masks]`, `[data-mask-mode]` | editor | 13 | Kept |
| `.save-indicator` `dataset.state` / text "Saved", conflict text, "Discard my edits" | SaveIndicator | 9, 13 | Kept (moved into the status bar in Edit) |
| toast "Recovered …", badge "View only — …", Results banner "Update" | Phase 2 Task 15 tests | 8, 13, 15 | Kept |
| `/editor?condition=&base=&kind=` deep link (`Page.open_editor`) | editor | 13 | Kept |
| `'TOTAL CELLS'` in body text | results stat card | 15 | **Changed** to `[data-testid=results-table]` |
| `button` "CSV" + `Page.setDownloadBehavior` | results export | 26 | **Changed**: `CELLQUANT_TEST_SAVE_DIR`, button "CSV…" (still `startsWith("CSV")`) |
| `window.__cqPerf`, `window.__cqEditor` | perf hooks | — | Kept; `window.__cqShell` added (Task 4) |

## Architecture decisions

Each line is the one approach chosen and why. Spec sections give the detail.

- **Shell in the root layout, routes kept** (spec §6 A). Workspace tabs are the existing anchors, so deep links and tests keep working. Speed comes from route-code preloading after sign-in (`preloadCode`) and from the module-level stores pages already use, not from keep-alive. A keep-alive for one route is added only if Task 27 measures a failure.
- **Context bar by snippet.** A page calls `useContextBar(snippet)` during init. The shell renders it and clears it when that page is destroyed. No page imports the shell.
- **Legacy container by CSS, not by a list.** The `<Workspace>` root marks a migrated route, so parallel screen tasks never edit a shared registry.
- **Hand-rolled virtualisation, splitter and fuzzy ranker** (spec §6). Fixed 21 px rows make the windowing two divisions, and spacer positioning keeps text crisp at 125 % and 150 %.
- **bits-ui** (already installed, 1.8) for Menubar, DropdownMenu, ContextMenu, Dialog, Tooltip and Popover; native `<select>` with `color-scheme: dark`.
- **App chords and typing.** An app binding with Ctrl or Alt, or one on a function key, fires while typing (`Ctrl+K`, `Ctrl+O`, `Ctrl+R`, `F6`). One without (`Shift+1…5`, `?`) never does. Editor bindings keep the Phase 2 rule.
- **Snap layouts** come from `SendInput` Win+Z on 400 ms maximise-button hover, which needs no extra crate. Resize uses Tauri's undecorated border, plus `startResizeDragging` edge handles if a manual check finds a dead edge.
- **The window shows when painted.** `visible: false` plus a `window_ready` command after the first shell frame, a 3 s Rust fallback and `backgroundColor: #1E1F22`. The person never sees a white or empty window.
- **Exports.** Rust owns the path: the dialog returns an opaque token, the webview sends bytes with the token, and Rust writes atomically (spec §15).
- **Status.** Engine status is polled at 1 s while jobs run and 5 s when idle, paused while hidden. Taskbar progress uses Tauri's `setProgressBar`. Notifications come from Rust through `tauri-plugin-notification`.

---

## File Structure

```
docs/superpowers/specs/assets/2026-12-02-studio-panels-mockup.html     NEW copy of the chosen mockup (1)
cellquant-v3/
  src/cellquant/
    system_info.py                       NEW gpu_name() via nvidia-smi, cached                    (9)
    api/routers/system.py, api/schemas/system.py   NEW GET /api/v1/system/status                 (9)
    api/app.py                           MOD include system router                                (9)
    tasks/queue.py                       MOD list_tasks() read-only accessor                      (9)
    results_view.py                      NEW sort/filter/hide-flagged order + version, cached     (15)
    api/routers/quantification.py, api/schemas/quantification.py   MOD page params               (15)
  tests/test_system_status.py, tests/test_results_view.py           NEW                          (9, 15)
  scripts/make_perf_dataset.py           MOD --results-rows N                                     (27)
  desktop/src-tauri/
    tauri.conf.json, Cargo.toml, build.rs, capabilities/default.json, src/lib.rs   MOD         (3, 9, 26)
    src/window.rs                        NEW window_ready, show_snap_layouts, fit_to_monitors     (3)
    src/status.rs                        NEW notify_job                                           (9)
    src/export.rs                        NEW export_choose / export_write / export_reveal         (26)
    tests/shell_registration.rs, tests/window_config.rs, tests/export.rs   NEW                    (3, 26)
  desktop/README.md                      MOD manual window checklist, performance                 (3, 27)
  frontend/
    package.json, package-lock.json      MOD fonts (1), axe-core (28), drop tailwind (29)
    src/app.html, src/app.css            MOD dark root, tokens, legacy bridge (1); bridge removed (29)
    src/routes/+layout.svelte            MOD title bar (3), AppShell (4), palette/menus (24), restore (25)
    src/lib/ui/        tokens.css base.css fonts.ts                                               (1)
                       Dock DockColumn DockStack Panel Splitter PanelState Skeleton DelayedSpinner dock.ts (5)
                       Button IconButton Field NumberField Select Checkbox Switch Slider Kbd Tag
                       KeyValue KVRow Tooltip ExplainButton Banner number.ts                       (6)
                       VirtualTable virtual.ts sources.ts Tree tree.ts                            (7)
                       Dialog Menu ContextMenu Popover menu.ts                                     (8)
                       DocTabs doc-tabs.ts                                                          (13)
    src/lib/keys/      keymap.ts app-keys.ts dispatch.ts                                            (2)
    src/lib/shell/     commands.ts explain.ts                                                       (2)
                       TitleBar WindowControls window.ts native.ts                                  (3)
                       AppShell Workspace ContextBar context-bar.ts WorkspaceTabs StatusBar UserChip
                       workspaces.ts perf.ts                                                        (4)
                       persist.ts                                                                   (5)
                       status.ts JobsPopover                                                        (9)
                       recents.ts                                                                   (11)
                       menus.ts MenuBar palette.ts providers.ts CommandPalette ShortcutSheet regions.ts (24)
                       restore.ts                                                                   (25)
                       export.ts                                                                    (26)
    src/lib/components/{experiment,segmentation,results,…}/*Panel.svelte   NEW per screen       (11–23)
    src/lib/components/editor/{ToolPalette,Navigator,ImagesPanel,CellInspector}.svelte NEW       (13)
    src/lib/components/layout/{Sidebar,Header,ThemeToggle}.svelte   DEL                           (4)
  tests/desktop/test_desktop_smoke.py     MOD (3, 4, 13, 15, 26)
  tests/desktop/test_shell_perf.py        NEW (27)
  tests/desktop/test_visual.py, test_a11y.py, visual/baseline/*.png   NEW (28)
```

---

### Task 1: Tokens, bundled fonts, legacy bridge and the reference mockup

**Files:**
- Create: `docs/superpowers/specs/assets/2026-12-02-studio-panels-mockup.html` (copy of `C:\Users\adb\AppData\Local\Temp\claude\4af20136272488db\2b2f646e-fdb4-4249-a5ec-86849262364c\scratchpad\cellquant-mockups.html`, unchanged; if that file is gone, stop and ask the controller), `frontend/src/lib/ui/tokens.css`, `frontend/src/lib/ui/base.css`, `frontend/src/lib/ui/fonts.ts`, `frontend/src/lib/ui/tokens.test.ts`, `frontend/src/lib/ui/no-network.test.ts`
- Modify:
  - `frontend/src/app.css`: drop the Google Fonts `@import` and both theme blocks; import `tokens.css` and `base.css`; add the legacy bridge from spec §7.8.
  - `frontend/src/app.html`: `<html lang="en" class="dark" data-theme="dark">`, `<meta name="color-scheme" content="dark">`, and `style="background:#1E1F22"` on `body`.
  - `frontend/src/routes/+layout.svelte`: `import '$lib/ui/fonts'`.
  - `frontend/src/lib/stores/ui.ts`: `theme` is always `'dark'`; `toggle` and `set` are no-ops until Tasks 4, 10 and 29 remove their callers.
  - `frontend/package.json`, `package-lock.json`.
  - `tests/desktop/test_desktop_smoke.py`: add `test_no_external_requests`.

**Interfaces:**
- Produces every token in spec §7 on `:root[data-theme="dark"]`, with the exact values.
  - The reduced-motion block is `@media (prefers-reduced-motion: reduce) { :root { --cq-dur-fast: 0ms; --cq-dur: 0ms; --cq-dur-slow: 0ms } }`.
  - `base.css`: box-sizing, margins 0, `button, input, select, textarea { font: inherit; color: inherit }`, scrollbars 8 px on `--cq-p3` over `--cq-p0`, `:focus-visible { outline: 2px solid var(--cq-sel); outline-offset: 1px }`, `.cq-chrome { user-select: none; cursor: default }`, `img, a { -webkit-user-drag: none }`, and `.cq-app { font: var(--cq-fs-base)/1.35 var(--cq-font-ui); font-variant-numeric: tabular-nums; color: var(--cq-ink); background: var(--cq-bg) }`.
  - `fonts.ts` imports `@fontsource-variable/geist` and `@fontsource-variable/geist-mono`. The families are `'Geist Variable'` and `'Geist Mono Variable'`.

- [ ] **Step 1: Record baselines.** Run `npm run test` and `npm run check` on the merged Phase 2 head, and note the pass count and the error and warning counts for the task report. Re-grep `tests/desktop/*.py` for `querySelector|innerText|click_text|data-` and report any selector missing from the inventory.
- [ ] **Step 2: Failing tests:**

```ts
it('defines every Studio Panels token with the spec value', () => {   // EXPECTED written out literally from spec §7 (all colour, type, size, radius, elevation, motion, z tokens)
  for (const [name, value] of Object.entries(EXPECTED)) expect(tokenValue(tokensCss, name)).toBe(value);
});
it('reduced motion zeroes every duration', ...)
it('legacy variables point at tokens', () => expect(tokenValue(appCss, '--bg')).toBe('var(--cq-bg)'))   // and each row of spec §7.8
it('nothing in src or app.html fetches from the network', ...)   // glob src/**/*.{ts,svelte,css} + app.html: no /https?:\/\/(fonts\.(googleapis|gstatic)|cdn|unpkg|jsdelivr)/, no @import url(http
it('fonts are bundled from fontsource', ...)                      // fonts.ts imports both packages
```

```python
def test_no_external_requests(app):     # after the login page has loaded
    assert app.page.responses(r"^https?://(?!tauri\.localhost|127\.0\.0\.1)") == []
```

- [ ] **Step 3: Run** `npm run test`. Expect red.
- [ ] **Step 4: Implement.** Run `npm install @fontsource-variable/geist@5.3.0 @fontsource-variable/geist-mono@5.3.0` and copy the mockup.
- [ ] **Step 5: Run** the frontend commands (green, check counts ≤ baseline). Build the debug exe and run the live smoke file. Every test passes, and the unmigrated pages now show Geist on the grey palette.
- [ ] **Step 6: Commit** `feat(frontend): Studio Panels tokens, bundled Geist fonts and legacy bridge`.

### Task 2: One binding table, the command registry and the explain contract

**Files:**
- Create: `frontend/src/lib/keys/{keymap,app-keys,dispatch}.ts`, `frontend/src/lib/keys/keymap.test.ts`, `frontend/src/lib/shell/{commands,explain}.ts`, `frontend/src/lib/shell/commands.test.ts`

**Interfaces:**
- Consumes: `KEYMAP`, `parseChord`, `chordMatches` and `isTypingTarget` from `lib/editor/keys.ts` (unchanged).
- Produces `lib/keys/keymap.ts`:

  ```ts
  export type Scope = 'app' | 'editor';
  export type BindingGroup = 'Workspaces' | 'General' | 'View' | 'Selection' | 'Editing' | 'Navigation' | 'Channels' | 'Tools';
  export interface Binding { keys: string; action: string; scope: Scope; when?: 'brush' | 'not-brush'; label: string; group: BindingGroup }
  export const ALL_BINDINGS: readonly Binding[];          // [...APP_BINDINGS, ...KEYMAP mapped to scope 'editor' with a group per action]
  export function keysFor(action: string, scope?: Scope): string[];
  export function chordParts(keys: string): string[];     // 'Ctrl+Shift+Z' -> ['Ctrl','Shift','Z']; 'Ctrl++' -> ['Ctrl','+']
  ```

- Produces `lib/keys/app-keys.ts`:
  - `type AppAction = 'workspace.setup'|'workspace.segment'|'workspace.edit'|'workspace.quantify'|'workspace.results'|'palette.open'|'shortcuts.open'|'file.open-folder'|'run.main'|'file.export-csv'|'region.next'|'region.prev'`.
  - `APP_BINDINGS`:

    | Keys | Action |
    |---|---|
    | `Shift+1`…`Shift+5` | the five workspace actions |
    | `Ctrl+K` | palette.open |
    | `?` | shortcuts.open |
    | `Ctrl+O` | file.open-folder |
    | `Ctrl+R` | run.main |
    | `Ctrl+Shift+E` | file.export-csv |
    | `F6` / `Shift+F6` | region.next / region.prev |

    The F-key chords need `'F6'` added to the chord grammar. `parseChord` lives in `lib/editor/keys.ts`, which is not modified, so `keymap.ts` handles `F1`–`F12` itself before delegating any other chord.
- Produces `lib/keys/dispatch.ts`:
  - `appActionFor(e: KeyboardEvent): AppAction | null` considers app bindings only.
  - While typing (`isTypingTarget`), only chords with Ctrl or Alt, or F-keys, can match.
  - `installAppKeys(run: (a: AppAction) => void): () => void` listens on `window` `keydown`, and on a match calls `preventDefault()` and `run`.
- Produces `lib/shell/commands.ts`:

  ```ts
  export type CommandGroup = 'File'|'Edit'|'View'|'Image'|'Cells'|'Analyze'|'Window'|'Help'|'Workspace';
  export interface Command { id: string; title: string; group: CommandGroup; run: () => void | Promise<void>;
    enabled?: () => boolean; visible?: () => boolean; keyAction?: { scope: Scope; action: string }; explain?: ExplainTarget }
  export const commands: Readable<ReadonlyMap<string, Command>>;
  export function registerCommands(list: Command[]): () => void;  // same id replaces; the returned fn removes these and restores what they replaced
  export function runCommand(id: string): Promise<boolean>;        // false if missing, invisible or disabled
  export function commandKeys(c: Command): string[];               // keysFor(c.keyAction?.action ?? c.id, c.keyAction?.scope ?? 'app')
  ```

- Produces `lib/shell/explain.ts`:
  - `ExplainTarget` as spec §16.
  - `assistantAvailable: Writable<boolean>` (false).
  - `explainRequests: Readable<ExplainTarget | null>`.
  - `requestExplain(t: ExplainTarget): void`, which sets `explainRequests` only when available and is otherwise a no-op.

- [ ] **Step 1: Failing tests:**

```ts
it('every editor KEYMAP entry appears exactly once in ALL_BINDINGS with scope editor', ...)
it('no app chord can match the same key event as an editor chord', ...)   // pairwise over parsed chords incl. when
it('Shift+1 maps to workspace.setup; 1 and Alt+1 do not', ...)
it('app keys never fire while typing unless Ctrl, Alt or an F-key is held', () => {   // Review Focus 1
  expect(appActionFor(key('1', { shift: true, target: input }))).toBeNull();
  expect(appActionFor(key('?', { target: textarea }))).toBeNull();
  expect(appActionFor(key('k', { ctrl: true, target: input }))).toBe('palette.open');
  expect(appActionFor(key('F6', { target: input }))).toBe('region.next');
});
it('chordParts splits modifiers and keeps a literal plus', ...)
it('registerCommands then its unregister restores the earlier command with that id', ...)
it('runCommand returns false for a disabled or missing command and never calls run', ...)
it('commandKeys reads editor keys for a command bound to an editor action', () =>
  expect(commandKeys({ id: 'editor.delete', keyAction: { scope: 'editor', action: 'delete' }, ... })).toEqual(['Del', 'Backspace']));
it('requestExplain does nothing while the assistant is unavailable', ...)
```

- [ ] **Step 2: Run** `npm run test`. Expect red. **Step 3: Implement.** **Step 4: Run** the frontend commands. Expect green.
- [ ] **Step 5: Commit** `feat(frontend): one binding table, command registry and explain contract`.

### Task 3: Native window — custom title bar, geometry, snap layouts, browser guard

**Files:**
- Create: `desktop/src-tauri/src/window.rs`, `desktop/src-tauri/tests/{window_config,shell_registration}.rs`, `frontend/src/lib/shell/{TitleBar,WindowControls}.svelte`, `frontend/src/lib/shell/{window,native}.ts`, `frontend/src/lib/shell/{WindowControls,native}.test.ts`
- Modify:
  - `desktop/src-tauri/tauri.conf.json`: main window `decorations: false`, `visible: false`, `backgroundColor: "#1E1F22"`, `minWidth: 1024`, `minHeight: 600`, `shadow: true`.
  - `Cargo.toml`: `tauri-plugin-window-state` 2.x; `windows` features `Win32_UI_Input_KeyboardAndMouse` and `Win32_Graphics_Gdi`.
  - `src/lib.rs`: register the window-state plugin and the commands; in `setup`, apply `fit_to_monitors` after the restore and start the 3 s fallback show.
  - `build.rs`.
  - `capabilities/default.json`: `core:window:allow-minimize`, `allow-toggle-maximize`, `allow-internal-toggle-maximize`, `allow-close`, `allow-start-dragging`, `allow-start-resize-dragging`, `allow-is-maximized`, `allow-window-ready`, `allow-show-snap-layouts`.
  - `frontend/src/routes/+layout.svelte`: `<TitleBar>` renders first on every route, including login and the engine gate. Install `installNativeGuard()` on mount, and call `signalReady()` after two animation frames.
  - `desktop/README.md`: a "Window checklist" for the manual items in spec §17.
  - `tests/desktop/test_desktop_smoke.py`.

**Interfaces:**
- Produces Rust `window.rs`:

  ```rust
  pub const COMMANDS: &[&str] = &["window_ready", "show_snap_layouts"];
  #[tauri::command] pub fn window_ready(window: tauri::WebviewWindow) -> Result<(), String>;      // show + set_focus; idempotent
  #[tauri::command] pub fn show_snap_layouts(window: tauri::WebviewWindow) -> Result<(), String>; // focus, then SendInput LWin↓ Z↓ Z↑ LWin↑; no-op below build 22000
  pub struct Rect { pub x: i32, pub y: i32, pub w: i32, pub h: i32 }
  pub fn fit_to_monitors(win: Rect, work_areas: &[Rect], primary: Rect) -> Rect;
  // unchanged if a 64×24 px strip at the window's top-left (title bar) lies on some work area;
  // else centred on primary with size clamped to it
  ```

  The window-state flags are `SIZE | POSITION | MAXIMIZED`, never `VISIBLE` or `DECORATIONS`.
- Produces `tests/shell_registration.rs`: `fn shell_commands_registered()` checks each name in `window::COMMANDS` (later tasks add `status::COMMANDS` and `export::COMMANDS`) against the three registration files.
- Produces `lib/shell/window.ts`:

  ```ts
  export const maximized: Readable<boolean>;          // from isMaximized + onResized
  export function minimize(): Promise<void>; export function toggleMaximize(): Promise<void>;
  export function closeWindow(): Promise<void>;       // window.close(): goes through the Phase 1 onCloseRequested exit flow
  export function startResize(dir: 'North'|'South'|'East'|'West'|'NorthEast'|'NorthWest'|'SouthEast'|'SouthWest'): Promise<void>;
  export function signalReady(): void;                // invoke('window_ready') once; no-op in browser
  export function requestSnapLayouts(): void;         // invoke('show_snap_layouts')
  ```

- Produces `lib/shell/native.ts`:
  - `installNativeGuard(win?: Window): () => void`.
  - It prevents (with `preventDefault` only, so app listeners still run): `contextmenu` outside `input`, `textarea`, `[contenteditable]` and `[data-native-menu]`; `dragstart` on `img` and `a` unless `draggable="true"`; `auxclick` / `mouseup` for buttons 3 and 4; and keydown for `BLOCKED_CHORDS = ['F5','Ctrl+R','Ctrl+Shift+R','Ctrl+P','Ctrl+F','Ctrl+G','Ctrl+U','F3','F7','Alt+ArrowLeft','Alt+ArrowRight','BrowserBack','BrowserForward']`.
- Produces `TitleBar.svelte`:
  - Props `{ project: string | null; workspace: string | null; menus?: Snippet; right?: Snippet }`.
  - Layout: logo, the `menus` slot, the centred title, the `right` slot, then `WindowControls`.
  - Every element that is not interactive carries `data-tauri-drag-region`.
  - The root is `<header class="cq-titlebar cq-chrome" data-region="title">`.
- Produces `WindowControls.svelte` (`data-testid="window-controls"`):
  - Buttons with `aria-label` "Minimize", "Maximize" or "Restore", and "Close"; close hovers `#C42B1C`.
  - A 400 ms hover on Maximize calls `requestSnapLayouts()`.
  - 4 px edge handles calling `startResize` are rendered only if `RESIZE_HANDLES` (a constant in `WindowControls.svelte`) is true. It is set after the manual check in Step 6.

- [ ] **Step 1: Failing tests:**

```rust
#[test] fn config_is_undecorated_hidden_dark_and_fits_150_percent()   // decorations false, visible false, backgroundColor, 1024x600
#[test] fn capabilities_allow_window_controls()
#[test] fn shell_commands_registered()
#[test] fn offscreen_position_moves_to_primary()                        // x = 5000 with one 1920x1040 work area -> centred
#[test] fn partly_visible_window_is_left_alone()
#[test] fn oversized_window_is_clamped_to_the_work_area()
```

```ts
it('shows Minimize, Maximize and Close, and Restore when maximized', ...)
it('each button calls its window API', ...)                              // vi.mock('@tauri-apps/api/window')
it('hovering Maximize for 400 ms asks for snap layouts; leaving earlier does not', ...)   // fake timers
it('drag regions never sit on a button, input or menu', ...)
it('the context menu is blocked outside text fields and allowed inside them', ...)
it('F5, Ctrl+R, Ctrl+P, Ctrl+F, Alt+Left and mouse back are prevented, in inputs too; a later Ctrl+R listener still runs', ...)  // Review Focus 1
it('images and links cannot be dragged out', ...)
it('signalReady invokes window_ready exactly once', ...)
```

```python
def test_custom_title_bar_controls(app):   # 3 buttons in [data-testid=window-controls] with the three labels; window visible
def test_first_frame_is_dark(app):         # Page.captureScreenshot right after window_ready: mean luminance < 0.25
```

- [ ] **Step 2: Run** `cargo test --test window_config --test shell_registration` and `npm run test`. Expect red.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** all three suites. Build the exe and run the live smoke (including `test_window_is_titled_cellquant`). Expect green.
- [ ] **Step 5: Manual check** at 100, 125 and 150 % on the console. Check:
  - drag and double-click;
  - Aero snap to the edges and corners;
  - resize from all 8 edges and corners (if any edge is dead, set `RESIZE_HANDLES = true` and re-check);
  - the snap flyout on maximise hover;
  - the Alt+Tab title;
  - restore position after unplugging a monitor (or simulating it by editing the state file).

  Record the results in the README checklist.
- [ ] **Step 6: Commit** `feat(desktop): custom title bar, remembered geometry, snap layouts and native guard`.

### Task 4: App shell — workspaces, context bar, bottom bar, legacy container

**Files:**
- Create: `frontend/src/lib/shell/{AppShell,Workspace,ContextBar,WorkspaceTabs,StatusBar,UserChip}.svelte`, `frontend/src/lib/shell/{workspaces,context-bar,perf}.ts`, `frontend/src/lib/shell/{workspaces,AppShell,WorkspaceTabs}.test.ts`
- Modify:
  - `frontend/src/routes/+layout.svelte`:
    - `AppShell` replaces `.app-shell`, `Sidebar` and `Header`.
    - `ReadOnlyBanner` moves to the top of the main area.
    - Install `installAppKeys(a => runCommand(a))`.
    - Register the workspace commands `workspace.{id}` (title "Go to {label}").
    - `preloadCode(...WORKSPACES.map(w => w.href))` once signed in.
    - `document.title` = `CellQuant — {project}`, or `CellQuant`.
  - `frontend/src/lib/components/layout/UserMenu.svelte`: restyled inside `UserChip`, same behaviour; `UserMenu.test.ts` is only touched if a selector it uses changes.
  - `frontend/src/lib/stores/ui.ts`: remove `sidebarCollapsed`.
- Delete: `frontend/src/lib/components/layout/{Sidebar,Header,ThemeToggle}.svelte`.

**Interfaces:**
- Consumes: `TitleBar` (Task 3); `installAppKeys`, `runCommand` and `registerCommands` (Task 2); `engine`, `sessionId`, `experimentPath`, `authUser`, `isAdmin`, `unsavedEdits`; `SaveIndicator` (Phase 2); `markInput` and `markFrame` from `lib/editor/perf.ts`.
- Produces `workspaces.ts`:

  ```ts
  export type WorkspaceId = 'setup'|'segment'|'edit'|'quantify'|'results'|'video'|'tracking'|'training'|'heatmaps'|'sabetagal'|'nellie'|'logs'|'admin';
  export interface WorkspaceDef { id: WorkspaceId; label: string; href: string; icon: Component; primary: boolean; keys?: string; adminOnly?: boolean }
  export const WORKSPACES: readonly WorkspaceDef[];   // setup /experiment Shift+1, segment /segmentation Shift+2, edit /editor Shift+3,
                                                      // quantify /quantification Shift+4, results /results Shift+5, then video, tracking, training,
                                                      // heatmaps /heatmap, sabetagal, nellie, logs, admin (adminOnly) — labels per spec §8.1
  export function workspaceFor(pathname: string): WorkspaceDef | null;
  export const currentWorkspace: Readable<WorkspaceDef | null>;
  ```

  The interface is `WorkspaceDef` so that it never clashes with the `Workspace.svelte` component in one import list.
- Produces `ContextBar.svelte`:
  - It renders `$contextBar`, or the workspace label when there is none.
  - A `ResizeObserver` moves trailing items that do not fit into a "More ▾" `Menu`. A page marks foldable items with `data-fold`; the primary action never folds.

- Produces `context-bar.ts`:
  - `contextBar: Readable<Snippet | null>`.
  - `useContextBar(content: Snippet): void`, called during component init, clears on destroy if still current.
  - `statusExtra: Readable<Snippet | null>` and `useStatusExtra(content: Snippet): void`.
- Produces `Workspace.svelte`:
  - Props `{ id: WorkspaceId; children: Snippet }`.
  - Renders `<div class="cq-workspace" data-workspace={id}>` and calls `markShell('workspace-switch')` on mount.
- Produces `AppShell.svelte`:
  - The grid rows are `var(--cq-h-title) var(--cq-h-context) 1fr var(--cq-h-bottom)`; main columns `1fr auto` (the assistant slot arrives in Task 24).
  - Its CSS rule `.cq-main > :not(.cq-workspace)` gives unmigrated pages the old padding `14px 16px 14px 12px` and `overflow:auto`.
  - Region attributes are `data-region="context|main|bottom"`.
  - On `/login`, the context bar and the workspace tabs are not rendered; the status bar is.
- Produces `WorkspaceTabs.svelte`:
  - `<nav class="cq-workspaces" aria-label="Workspaces">` with `<a href>` items; the current one has `aria-current="page"`.
  - Primary items show their `Kbd`. A `ResizeObserver` folds secondary items into "More ▾" below 1280 px.
- Produces `StatusBar.svelte`:
  - The engine dot with Starting / Ready / Failed. Failed offers Restart engine and Open engine log, using the existing `EngineGate` helpers.
  - `SaveIndicator` when on Edit or `$unsavedEdits`, plus the `statusExtra` snippet.
- Produces `UserChip.svelte`: initials on `--cq-accent-deep` plus the login as text, opening the `UserMenu` items.
- Produces `perf.ts`:

  ```ts
  export type ShellMark = 'workspace-switch'|'palette-open'|'palette-filter'|'menu-open'|'rows-filled'|'shell-painted'|'login-usable';
  export function markShell(name: ShellMark, t?: number): void;   // markInput(name, t) then requestAnimationFrame(markFrame)
  export function startFrameSampler(): () => void;                 // perf mode only: rAF loop pushing to __cqPerf.frames
  export function installShellHooks(h: { registerDummyCommands(n: number): void; openPalette(): void; workspace(): string | null }): () => void;  // window.__cqShell
  ```

  For a key-triggered switch, the input time is the keydown's `e.timeStamp`, passed through the command.

- [ ] **Step 1: Failing tests:**

```ts
it('lists the five primary workspaces with Shift+1…5, then the secondary ones in spec order', ...)
it('workspaceFor maps /editor?condition=a to edit and /login to null', ...)
it('renders one link per workspace; the current one has aria-current=page', ...)
it('Admin is listed only for admins', ...)
it('secondary workspaces fold into More below 1280 px', ...)        // mocked ResizeObserver
it('the context bar shows a page snippet and clears it when that page is destroyed', ...)
it('a page without <Workspace> renders inside the legacy padding; one with it does not', ...)
it('Shift+3 goes to /editor; Shift+3 typed in an input does not', ...)   // goto mocked; Review Focus 1
it('status shows Starting, Ready and Failed from the engine store, and the login as text in the user chip', ...)
```

- [ ] **Step 2–4: Red, implement, green.** Build the exe and run the full live smoke. The anchor clicks and `header, nav, aside` checks pass unchanged.
- [ ] **Step 5: Commit** `feat(frontend): Studio Panels shell with workspace tabs, context bar and status bar`.

### Task 5: Docks, panels, panel states and persisted layout

**Files:**
- Create: `frontend/src/lib/shell/persist.ts`, `frontend/src/lib/ui/{Dock,DockColumn,DockStack,Panel,Splitter,PanelState,Skeleton,DelayedSpinner}.svelte`, `frontend/src/lib/ui/dock.ts`, tests `frontend/src/lib/shell/persist.test.ts`, `frontend/src/lib/ui/{dock,Splitter,Panel,PanelState}.test.ts`

**Interfaces:**
- Consumes: `authUser` (login name for the key scope).
- Produces `persist.ts`:

  ```ts
  export function storageKey(key: string, scope: 'login' | 'user', login: string | null): string;  // 'cq.v1.u:alice.layout.edit.left' | 'cq.v1.layout.edit.left'
  export function persisted<T>(key: string, initial: T, opts?: { scope?: 'login' | 'user'; validate?: (v: unknown) => v is T }): Writable<T> & { reset(): void };
  // reads on create and when the login changes; writes debounced 200 ms; every storage call in try/catch (falls back to memory)
  export function clearPersisted(prefix: string): void;  // within the current scope
  ```

- Produces `dock.ts`:
  - `interface ColumnSpec { id: string; size: number | 'fill'; min: number; max?: number; collapsible?: boolean }`.
  - `clampSizes(specs: ColumnSpec[], saved: Record<string, number>, available: number): Record<string, number>`:
    - each saved size is clamped to `[min, max]`;
    - if the fixed columns leave the fill column under `FILL_MIN = 200`, the fixed columns shrink in proportion, down to their mins;
    - non-numeric saved values are ignored.
- Produces the components:
  - `Dock` `{ id: string; direction?: 'row' | 'column'; children }`: provides context. Sizes live in `persisted('layout.' + id, {}, {scope:'login'})`, and splitters go between children automatically.
  - `DockColumn` `{ id; size?: number; fill?: boolean; min?: number; max?: number; collapsible?: boolean; label: string; children }`.
  - `DockStack` `{ id; children }`: a vertical stack of `Panel`s with splitters.
  - `Panel` `{ id; title: string; meta?: string | Snippet; actions?: Snippet; collapsible?: boolean; size?: number; min?: number; fill?: boolean; children; 'data-testid'? }`:
    - Root: `<section role="region" aria-labelledby data-region="panel">`.
    - Header: 24 px; double-click toggles collapse (persisted).
  - `Splitter` `{ orientation: 'vertical' | 'horizontal'; value: number; min: number; max: number; label: string; onchange(v: number): void; oncommit(v: number): void; ontoggle?(): void }`:
    - `role="separator"`, `tabindex="0"`, `aria-valuenow`, `aria-valuemin` and `aria-valuemax`.
    - Pointer capture. While dragging, it sets the CSS variable `--cq-size-{id}` on the dock root once per animation frame and calls `oncommit` on release.
  - `PanelState` `{ state: 'ready'|'loading'|'empty'|'error'; empty?: { title: string; body?: string; action?: { label: string; run: () => void } }; error?: string; onretry?: () => void; skeleton?: 'rows'|'kv'|'grid'|'none'; children }`.
  - `Skeleton` `{ kind: 'rows'|'kv'|'grid'; count?: number }`.
  - `DelayedSpinner` `{ delay?: number = 150; label: string }`.

- [ ] **Step 1: Failing tests:**

```ts
it('storage keys are namespaced per login and fall back to user scope before sign-in', ...)
it('a throwing or full localStorage leaves the store working in memory', ...)                 // Review Focus 4
it('malformed JSON and values failing validate are ignored', ...)                             // Review Focus 4
it('restored sizes are clamped to min/max and to the window, centre ≥ 200 px', () => {        // Review Focus 4
  expect(clampSizes([L(220, 180, 360), C, R(300, 240, 420)], { left: 900, right: 700 }, 1024)).toEqual({ left: 360, right: 420 });
  expect(clampSizes([L(220, 180, 360), C, R(300, 240, 420)], { left: 360, right: 420 }, 700)).toEqual({ left: 180, right: 240 });
});
it('splitter keys: arrows 10 px, Shift 50 px, Home/End to min/max, Enter toggles collapse', ...)
it('dragging calls onchange at most once per frame and oncommit once on release', ...)      // fake rAF
it('double-click on a panel header collapses it and the state persists', ...)
it('PanelState shows the empty title, body and one action; error shows the message and Retry', ...)
it('DelayedSpinner renders nothing before 150 ms', ...)
```

- [ ] **Step 2–4: Red, implement, green** (frontend commands).
- [ ] **Step 5: Commit** `feat(frontend): dock layout, resizable panels and panel states`.

### Task 6: Controls, inspector and the Explain affordance

**Files:**
- Create: `frontend/src/lib/ui/{Button,IconButton,Field,NumberField,Select,Checkbox,Switch,Slider,Kbd,Tag,KeyValue,KVRow,Tooltip,ExplainButton,Banner}.svelte`, `frontend/src/lib/ui/number.ts`, tests `frontend/src/lib/ui/{number,controls,Tooltip,ExplainButton}.test.ts`

**Interfaces:**
- Consumes: `ALL_BINDINGS`, `keysFor` and `chordParts` (Task 2); `ExplainTarget`, `assistantAvailable` and `requestExplain` (Task 2).
- Produces `number.ts`:
  - `parseNumber(text: string, o: { min?: number; max?: number; allowEmpty?: boolean }): { ok: true; value: number | null } | { ok: false; message: string }`. It accepts thousands commas and exponents. Its messages are "Enter a number", "Must be at least {min}" and "Must be at most {max}".
  - `stepValue(v: number, dir: 1 | -1, step: number, big: boolean, o): number` (big = ×10, clamped).
- Produces the components (all 21 px, tokens only):
  - `Button` `{ variant?: 'default'|'primary'|'ghost'|'danger'; keys?: string; icon?: Component; disabled?; title?; type?; onclick?; children; 'data-testid'? }`. `IconButton` `{ label: string; icon: Component; onclick; pressed?: boolean; keys?: string }`.
  - `Field` `{ label?: string; id?: string; explain?: ExplainTarget; error?: string | null; children }`.
  - `NumberField` `{ value: number | null; min?; max?; step?: number; decimals?: number; unit?: string; placeholder?: string; allowEmpty?: boolean; id?; label?: string; explain?: ExplainTarget; onchange(v: number | null): void }`:
    - ↑ / ↓ step, with Shift ×10. Enter or blur commits; Esc reverts.
    - Invalid input shows the message and never calls `onchange`.
  - `Select` `{ value: string; options: { value: string; label: string; disabled?: boolean }[]; id?; label: string; onchange(v: string): void }`: a native `<select>` with `color-scheme: dark`.
  - `Checkbox`, `Switch` `{ checked: boolean; label: string | Snippet; disabled?; onchange(v: boolean): void }`. `Slider` `{ value; min; max; step; label: string; withNumber?: boolean; onchange }`.
  - `Kbd` `{ keys: string }`. `Tag` `{ tone: TagTone; children }`, where `Tag.svelte`'s module script exports `type TagTone = 'bad'|'warn'|'ok'|'muted'|'accent'`. `Banner` `{ tone: 'warn'|'bad'|'info'; children; action?: Snippet; 'data-testid'? }`.
  - `KeyValue` `{ children }` and `KVRow` `{ key: string; mono?: boolean; explain?: ExplainTarget; children; 'data-testid'? }`: a 108 px key column with 22 px rows.
  - `Tooltip` `{ label: string; action?: string; scope?: Scope; hint?: string; children }`: bits-ui Tooltip with `delayDuration` 500 and `skipDelayDuration` 300; shows the label, the `Kbd` for `keysFor(action, scope)[0]` and the hint.
  - `ExplainButton` `{ target: ExplainTarget }`: renders nothing unless `$assistantAvailable`; otherwise an `IconButton` labelled "Explain {label}" calling `requestExplain`.

- [ ] **Step 1: Failing tests:**

```ts
it('parseNumber accepts "1,204" and "1.5e3" and rejects "abc" with "Enter a number"', ...)
it('NumberField: ↑/↓ step, Shift ×10, Enter commits, Esc reverts', ...)
it('NumberField out of range shows the message and does not call onchange', ...)
it('NumberField with allowEmpty commits null for an empty field', ...)
it('Button primary renders its keys as Kbd parts', ...)
it('Select is native, labelled, and dark', ...)
it('Tooltip appears after 500 ms with the label and the keys from ALL_BINDINGS', ...)
it('ExplainButton renders nothing until assistantAvailable is true, then calls requestExplain with its target', ...)
it('KVRow passes its explain target to an ExplainButton', ...)
```

- [ ] **Step 2–4: Red, implement, green.**
- [ ] **Step 5: Commit** `feat(frontend): Studio Panels controls, inspector rows and the Explain affordance`.

### Task 7: Virtual table, tree and chart theme

**Files:**
- Create: `frontend/src/lib/ui/{VirtualTable,Tree}.svelte`, `frontend/src/lib/ui/{virtual,sources,tree}.ts`, tests `frontend/src/lib/ui/{virtual,sources,VirtualTable,tree}.test.ts`, `frontend/src/lib/components/charts/chart-theme.test.ts`
- Modify: `frontend/src/lib/components/charts/chart-theme.ts`. It reads the chart tokens through `getComputedStyle`, falling back to the literal values in spec §7.1. The font is `'Geist Variable'`. The `isDark` branch is dropped, and the default palette starts with `--cq-chart-1…4`.

**Interfaces:**
- Consumes: `persisted` (Task 5), `Tag` (Task 6), `ContextMenu` / `MenuItem` (Task 8; until it lands, `rowMenu` is accepted and ignored).
- Produces `virtual.ts`: `visibleRange(scrollTop: number, viewport: number, rowHeight: number, count: number, overscan = 10): { start: number; end: number; padTop: number; padBottom: number }`.
- Produces `sources.ts`:

  ```ts
  export type Row = Record<string, unknown>;
  export interface RowSource { count: Readable<number>; version: Readable<string>; get(i: number): Row | undefined; ensure(start: number, end: number): void; invalidate(): void }
  export function arraySource(rows: Row[]): RowSource;
  export interface PageResult { rows: Row[]; total: number; version: string }
  export function pagedSource(fetchPage: (page: number, perPage: number) => Promise<PageResult>,
                              opts?: { perPage?: number /* 500 */; maxPages?: number /* 40 */ }): RowSource;
  // LRU of pages; one in-flight request per page; a result whose version differs from the current one
  // drops every cached page, adopts the new version and total, and re-ensures the last requested range (Review Focus 3)
  ```

- Produces `VirtualTable.svelte`:

  ```ts
  props: { id: string; columns: Column[]; source: RowSource; rowHeight?: number /* 21 */; label: string;
    sort?: SortState | null; onsort?(s: SortState | null): void; filterRow?: Snippet;
    selection?: ReadonlySet<number>; onselect?(sel: Set<number>, active: number): void; onactivate?(i: number): void;
    rowMenu?: (i: number) => MenuItem[]; empty?: Snippet; 'data-testid'?: string }
  export interface Column { id: string; label: string; width: number; minWidth?: number; align?: 'left'|'right'; mono?: boolean;
    format?: (v: unknown, row: Row) => string; tag?: (v: unknown) => { tone: TagTone; text: string } | null; explain?: ExplainTarget }
  export type SortState = { col: string; desc: boolean };
  ```

  - Layout: a div grid with `role="grid"`, `aria-rowcount = count + 1`, rows with `aria-rowindex`, and a sticky header (plus the optional filter row).
  - Rows are placed with spacer `padding-top` / `padding-bottom`, never `transform`.
  - Unloaded rows render `Skeleton` bars.
  - Column widths persist under `table.{id}.columns`.
  - Sorting: a header click cycles asc → desc → none.
  - Keyboard: ↑ ↓ PgUp PgDn Home End move the active row; Shift extends; Ctrl+A selects all; Ctrl+C copies the selected rows as TSV with a header row, at most 10 000 rows, with a toast if more were selected.
- Produces `Tree.svelte`: `{ nodes: TreeNode[]; expanded: ReadonlySet<string>; selected: string | null; label: string; rowHeight?: number /* 20 */; ontoggle(id: string): void; onselect(id: string): void }`, where `TreeNode = { id: string; label: string; icon?: Component; meta?: string; muted?: boolean; children?: TreeNode[] }`. It is virtualised over the flattened visible nodes (`tree.ts` `flatten(nodes, expanded)`).

- [ ] **Step 1: Failing tests:**

```ts
it('visibleRange over 100 000 rows at scrollTop 1 575 000 covers row 75 000 ± overscan and pads the rest', ...)
it('renders at most 80 row elements for 100 000 rows', ...)
it('rows are positioned by spacer padding, never transform', ...)
it('pagedSource fetches only the pages a range needs, once each, and evicts LRU beyond maxPages', ...)
it('a page with a new version drops cached pages and refetches', ...)            // Review Focus 3
it('unloaded rows render skeleton cells', ...)
it('↓ moves the active row, Shift+↓ extends, Ctrl+A selects all, Ctrl+C copies TSV with a header', ...)
it('header click cycles sort asc → desc → none', ...)
it('column widths persist under table.{id}.columns', ...)
it('aria-rowcount is count + 1 and rows carry aria-rowindex', ...)
it('Tree: ←/→ collapse and expand, ↑/↓ move, aria-level and aria-expanded', ...)
it('chart theme uses the token colours and Geist', ...)
```

- [ ] **Step 2–4: Red, implement, green.** Run the Results and Video pages in `npm run dev` to confirm the charts still render.
- [ ] **Step 5: Commit** `feat(frontend): virtual table, tree and Studio Panels chart theme`.

### Task 8: Dialogs, toasts and menus

**Files:**
- Create: `frontend/src/lib/ui/{Dialog,Menu,ContextMenu,Popover}.svelte`, `frontend/src/lib/ui/menu.ts`, tests `frontend/src/lib/ui/{Dialog,ContextMenu}.test.ts`, `frontend/src/lib/components/ui/Toasts.test.ts`
- Modify: `frontend/src/lib/components/ui/ConfirmDialog.svelte` (rebuilt on `Dialog`, same props `{ open, title, message, actions, body? }`), `frontend/src/lib/components/ui/Toasts.svelte`, `frontend/src/lib/stores/toast.ts`

**Interfaces:**
- Produces `toast.ts`:

  ```ts
  export interface Toast { id: number; message: string; kind: 'error' | 'info' | 'success'; action?: { label: string; run: () => void } }
  export function showToast(message: string, kind?: Toast['kind'], opts?: { action?: Toast['action']; timeoutMs?: number }): number;
  // 0 when an identical toast is showing; default timeouts: error 8000, info/success 5000, with an action 10000
  export const MAX_VISIBLE_TOASTS = 3;
  ```

- Produces `Toasts.svelte`:
  - Fixed bottom right at `calc(var(--cq-h-bottom) + 8px)`, at most 3 toasts, older ones dropped.
  - Errors use `role="alert"`, others `role="status"`.
  - The action button runs once and dismisses the toast.
- Produces `menu.ts`: `type MenuItem = { kind: 'item'; id: string; label: string; keys?: string; disabled?: boolean; checked?: boolean; run: () => void } | { kind: 'separator' } | { kind: 'submenu'; label: string; items: MenuItem[] }`.
- Produces the overlay components:
  - `Dialog` `{ open: boolean; title: string; role?: 'dialog' | 'alertdialog'; width?: number; initialFocus?: string; onclose(): void; children; footer?: Snippet; 'data-testid'? }`: bits-ui Dialog with `--cq-r-2xl` and `--cq-e2`; focus returns to the opener.
  - `Menu` `{ items: MenuItem[]; trigger: Snippet }`. `ContextMenu` `{ items: MenuItem[] | (() => MenuItem[]); children }` carries `data-native-menu`, so the Task 3 guard lets its `contextmenu` through. `Popover` `{ open: boolean; trigger: Snippet; children; onclose? }`.

- [ ] **Step 1: Failing tests:**

```ts
it('ConfirmDialog keeps its props: title, message, actions in order, body snippet', ...)   // routes/segmentation/segmentation.test.ts stays green
it('Dialog traps focus, Esc closes, focus returns to the opener', ...)
it('an alertdialog focuses the non-destructive action first', ...)
it('a toast with an action renders its button and runs it once', ...)
it('at most three toasts are visible; the oldest drops', ...)
it('showToast(message, kind) calls from before still work and dedupe', ...)
it('a context menu opens on right-click over its target and Esc closes it', ...)
```

- [ ] **Step 2–4: Red, implement, green.** Run the live smoke; the editor conflict dialog text and "Discard my edits" must still match.
- [ ] **Step 5: Commit** `feat(frontend): dialogs, toasts with actions, menus and context menus`.

### Task 9: Status area — engine, GPU, queue, taskbar progress, notifications

**Files:**
- Create: `src/cellquant/system_info.py`, `src/cellquant/api/routers/system.py`, `src/cellquant/api/schemas/system.py`, `tests/test_system_status.py`, `desktop/src-tauri/src/status.rs`, `frontend/src/lib/shell/status.ts`, `frontend/src/lib/shell/JobsPopover.svelte`, `frontend/src/lib/shell/status.test.ts`
- Modify:
  - Engine: `src/cellquant/api/app.py` (include the router), `src/cellquant/tasks/queue.py` (adds `list_tasks`).
  - Rust: `desktop/src-tauri/{Cargo.toml (tauri-plugin-notification 2.x), build.rs, capabilities/default.json (allow-notify-job, core:window:allow-set-progress-bar, notification permission), src/lib.rs, tests/shell_registration.rs}`.
  - Frontend: `frontend/src/lib/shell/{StatusBar,TitleBar}.svelte`, `frontend/src/lib/api/{client,types}.ts`.

**Interfaces:**
- Consumes: the Phase 1 GPU-holder reader that `GpuWait` uses on the engine side (reuse it; do not reimplement), `cancelTask` (client), `engine`, `experimentPath`.
- Produces (engine):

  ```python
  # system_info.py
  def gpu_name() -> str | None   # `nvidia-smi --query-gpu=name --format=csv,noheader`, first line, timeout 2 s, cached for the process (None cached too); never imports torch
  # tasks/queue.py
  def list_tasks(self, session_ids: set[str] | None = None) -> list[TaskInfo]   # snapshot under the queue lock, no side effects
  # GET /api/v1/system/status  (sync def)
  class GpuInfo(BaseModel): name: str | None; available: bool
  class TaskStatusItem(BaseModel): task_id: str; session_id: str; kind: str
      state: Literal['queued','waiting_gpu','running','done','failed','cancelled']; progress: float | None; message: str | None; started_at: str | None
  class SystemStatusResponse(BaseModel): gpu: GpuInfo; gpu_holder: str | None; tasks: list[TaskStatusItem]
  ```

  `state` comes from the existing `TaskInfo` status and stage; `waiting_gpu` comes from `isWaitingForGpu`'s rule (stage or "Waiting for GPU" message).
- Produces (Rust):
  - `status.rs` `COMMANDS = ["notify_job"]`.
  - `#[tauri::command] fn notify_job(app, title: String, body: String) -> Result<(), String>` (the notification plugin from Rust).
- Produces `status.ts`:

  ```ts
  export const systemStatus: Readable<SystemStatus | null>;   // polls every 1000 ms while any task is queued/waiting_gpu/running, else 5000 ms; paused while document.hidden or engine not Ready
  export const activeJobs: Readable<TaskStatusItem[]>;
  export function taskbarState(tasks: TaskStatusItem[], failedRecently: boolean): { status: 'none'|'normal'|'indeterminate'|'paused'|'error'; progress?: number };
  export function jobsToNotify(prev: TaskStatusItem[], next: TaskStatusItem[], focused: boolean, now: number): { title: string; body: string }[];  // finished ≥ 10 s after started_at, window unfocused
  export function watchJobs(): () => void;   // desktop only: setProgressBar + notify_job; failure shows 'error' for 5 s
  ```

- Produces the UI:
  - StatusBar adds "GPU name", "CPU only", or "Waiting for GPU — in use by {login}".
  - The TitleBar right slot gets the queue chip "Queue: N job(s)" with a 70 px bar.
  - `JobsPopover` lists each job (kind, message, progress) with **Cancel** (`cancelTask`).

- [ ] **Step 1: Failing tests:**

```python
def test_status_lists_this_engines_tasks(tiny_project):          # submit a stubbed task -> one item, kind "segmentation", state in {"queued","running"}
def test_status_without_nvidia_smi_reports_no_gpu(monkeypatch):   # PATH without nvidia-smi -> {"name": None, "available": False}
def test_gpu_name_is_cached_and_never_imports_torch():            # fresh interpreter: import app, call gpu_name twice -> one subprocess; "torch" not in sys.modules
def test_gpu_name_times_out_quietly(tmp_path):                    # fake nvidia-smi.cmd sleeping 5 s first on PATH -> None within 2.5 s
def test_status_requires_the_launch_token(...):                   # same guard as other /api/v1 routes
```

```ts
it('polls every second while a job runs, every five seconds when idle, and not while hidden', ...)
it('taskbar: normal with mean progress, paused while waiting for GPU, error after a failure, none when idle', ...)
it('notifies only for jobs that ran ten seconds or more while the window was unfocused', ...)
it('status bar shows the GPU name, CPU only, and Waiting for GPU — in use by {login}', ...)
it('Jobs popover lists jobs and Cancel calls cancelTask', ...)
```

- [ ] **Step 2–4: Red, implement, green** (Python, Rust, frontend). Build the exe and run the live smoke. Do a manual check: run segmentation on a temp copy, minimise the window, and see the taskbar progress and the notification.
- [ ] **Step 5: Commit** `feat: status area with GPU, job queue, taskbar progress and notifications`.

### Task 10: Login and engine start

**Files:**
- Modify: `frontend/src/routes/login/+page.svelte`, `frontend/src/routes/login/login.test.ts` (drop the `$stores/ui` mock), `frontend/src/lib/components/ui/EngineGate.svelte`, `frontend/src/lib/components/ui/EngineGate.test.ts` (only if a text it reads changes; keep the texts), `frontend/src/lib/shell/AppShell.svelte` (calls `markShell('shell-painted')` on first mount)

**Interfaces:**
- Consumes: tokens, `Field`, `Button`, `Checkbox`, `Skeleton`, `StatusBar`, `markShell`.
- Produces the layout in spec §14.1:
  - a 320 px card on `--cq-bg`;
  - `markShell('login-usable')` when the form first becomes enabled;
  - no theme toggle.

  Kept exactly: `h2.form-title` and its two texts, `input#username/#email/#password/#confirm`, `button.login-btn[type=submit]` and its labels, "Stay signed in on this Windows account", and the "Try again" link.
- `EngineGate` while starting renders the form skeleton, with "Starting engine…" in the status bar. On Failed it keeps the Phase 1 message, and Restart / Open log appear in both the card and the status bar.

- [ ] **Step 1: Failing tests:**

```ts
it('login has no theme toggle and keeps its form ids and button labels', ...)
it('while the engine starts, the form skeleton shows and the status bar says Starting engine…', ...)
it('the form becomes usable on Ready and marks login-usable', ...)
```

- [ ] **Step 2–4: Red, implement, green.** Run the live smoke first-run tests (`-k "first_run or creating_the_admin or titled"`). Expect pass.
- [ ] **Step 5: Commit** `feat(frontend): Studio Panels login and engine start`.

### Task 11: Setup workspace (`/experiment`)

**Files:**
- Create: `frontend/src/lib/components/experiment/{FilesPanel,ImageSetsPanel,PreviewPanel,ChannelsPanel,ChannelInspector,DetectionPanel}.svelte`, `frontend/src/lib/shell/recents.ts`, `frontend/src/lib/shell/recents.test.ts`
- Modify: `frontend/src/routes/experiment/+page.svelte` (logic and stores stay; markup becomes `<Workspace id="setup">` + `Dock` + panels; context bar snippet), `frontend/src/routes/experiment/experiment.test.ts`

**Interfaces:**
- Consumes: `Workspace`, `useContextBar`, `Dock`/`DockColumn`/`DockStack`/`Panel`/`PanelState`, `Tree`, `VirtualTable`, `KeyValue`, controls, `registerCommands`, `pickFolder`, `persisted`.
- Produces `recents.ts`:
  - `interface Recent { path: string; name: string; openedAt: string }`.
  - `recents: Readable<Recent[]>`, backed by `persisted('recents', [], { scope: 'login' })`.
  - `addRecent(path: string): void` keeps the most recent first, max 10, and dedupes case-insensitively on Windows paths.
  - `removeRecent(path: string): void`.
  - The page calls `addRecent` after each successful scan.
- Produces the layout in spec §14.2:
  - The context bar folder field keeps `placeholder` "Select experiment folder…", and Enter scans.
  - The **Channels** panel is a table with headers Suffix, Name, Role, Seg, Quant, Mito, Nuc, Cyto, LUT, bound to the existing `channels[i]` fields and `saveChannelConfig`.
  - **Detection** has a `KVRow key="Total"` with `{active}/{total}`.
  - The empty state says "Choose a folder of TIFFs. Each sub-folder becomes a condition." with [Open folder…] and the recents list.
- Produces commands:
  - `file.open-folder` "Open experiment folder…": `pickFolder`, then scan.
  - `setup.rescan` "Rescan folder".
  - `setup.save-config` "Save channel configuration".
  - `run.main` → `goto('/segmentation')` ("Next: Segment").

- [ ] **Step 1: Failing tests:**

```ts
it('the folder field keeps its placeholder and Enter scans', ...)
it('Detection shows Total active/total', ...)
it('the empty state offers Open folder… and the recent experiments', ...)
it('the channel table has Suffix, Name, Role, Seg, Quant, Mito, Nuc, Cyto and LUT, and edits call saveChannelConfig', ...)
it('addRecent keeps ten, newest first, and dedupes D:\\A and d:\\a', ...)
it('the page renders inside <Workspace> with no legacy classes', ...)   // no .section-header / .stat-card / .font-ui in the rendered page
```

- [ ] **Step 2–4: Red, implement, green.** Build and run the full live smoke; the `project` fixture scans unchanged.
- [ ] **Step 5: Commit** `feat(frontend): Setup workspace in Studio Panels`.

### Task 12: Segment workspace (`/segmentation`)

**Files:**
- Create: `frontend/src/lib/components/segmentation/{ParametersPanel,OverridesTable,PreviewPanel,StatusPanel}.svelte`
- Modify: `frontend/src/routes/segmentation/+page.svelte`, `frontend/src/routes/segmentation/segmentation.test.ts`

**Interfaces:**
- Consumes: as Task 11, plus `ConfirmDialog` (Task 8), `TaskStatus`, `GpuWait`, `markShell`.
- Produces the layout in spec §14.3:
  - Every parameter keeps its store binding (`$segParams`, `$nellieSegParams`, the per-condition overrides).
  - Each field carries `explain={{ kind: 'parameter', id: 'segment.<param>', label, value }}`.
  - "Run Analysis" (context bar, primary) opens the existing confirmation, whose title and button texts are unchanged. The Phase 2 `edited_masks` confirm is unchanged.
  - The status panel keeps "{n} outliers flagged".
- Produces commands: `run.main` "Run analysis" (Ctrl+R) opens the confirmation, and `analyze.cancel` "Cancel running job".

- [ ] **Step 1: Failing tests:**

```ts
it('Ctrl+R opens the Run Analysis confirmation', ...)
it('parameters carry explain ids segment.*', ...)
it('without a project the empty state links to Setup', ...)
// existing: segmentation 409 edited_masks tests stay green unchanged
```

- [ ] **Step 2–4: Red, implement, green.** Build and run the full live smoke (the `project` fixture clicks "Run Analysis" twice).
- [ ] **Step 5: Commit** `feat(frontend): Segment workspace in Studio Panels`.

### Task 13: Edit workspace (`/editor`) around the Phase 2 canvas

**Files:**
- Create: `frontend/src/lib/components/editor/{ToolPalette,Navigator,ImagesPanel,CellInspector}.svelte`, `frontend/src/lib/ui/DocTabs.svelte`, `frontend/src/lib/ui/doc-tabs.ts`, tests `frontend/src/lib/ui/doc-tabs.test.ts`, `frontend/src/lib/components/editor/{ToolPalette,ImagesPanel,CellInspector,Navigator}.test.ts`
- Modify:
  - `frontend/src/routes/editor/+page.svelte`: layout only; the image-switching logic stays.
  - Restyle only: `frontend/src/lib/components/editor/{EditorToolbar,ChannelPanel,CellList,SaveIndicator,ViewOnlyBadge,StaleBanner}.svelte`.
  - `frontend/src/lib/components/editor/EditorCanvas.svelte`: **only** adding `export function centreOn(x: number, y: number)`, and only if `CellList`'s centring entry needs a cell id.
  - `frontend/src/lib/api/client.ts`: `getCellData(sessionId, condition, imageSet)` for `GET /quantification/cell-data/{sid}`, if absent.
  - `tests/desktop/harness.py` and `tests/desktop/test_desktop_smoke.py`: `_open_first_image` and the editor selectors, per the inventory.

**Interfaces:**
- Consumes:
  - From Phase 2 (unchanged): `editor`, `saveStates`, `unsavedEdits`, `select`, `clearSelection`, `KEYMAP`, the `EditorToolbar` `onAction` actions, `EditorCanvas.runAction`, `nav.ts`, `kinds.ts`, and `load_state` edited items through the existing stale/edited endpoint the page already reads.
  - From this phase: `markShell`, `useContextBar`, `useStatusExtra`, `Dock`, `Panel`, `Tooltip`, `registerCommands`.
- Produces `doc-tabs.ts`:
  - `interface DocTab { key: string; label: string; pinned?: boolean }`.
  - `openTab(tabs: DocTab[], tab: DocTab, max = 8): DocTab[]` drops the oldest unpinned tab past `max`.
  - `closeTab(tabs, key, currentKey): { tabs: DocTab[]; next: string | null }` returns the right neighbour, else the left.
- Produces `DocTabs.svelte`: `{ tabs: DocTab[]; current: string | null; onselect(key): void; onclose(key): void; label: string }`. It is a `role="tablist"` with a context menu offering Close and Close others.
- Produces `ToolPalette.svelte`, the floating vertical palette: V select, B brush, E eraser, D draw, S split, W wand, M merge, Del delete, then undo and redo.
  - Each button sends the same action as its key.
  - Each tooltip shows `keysFor(action, 'editor')` and the Phase 2 tool hint ("Split  S  drag across a cell, release to cut").
  - It is disabled with "Indexing cells…" while `cellsReady` is false.
- Produces `ImagesPanel.svelte`:
  - A condition `<select data-testid="editor-condition">` in the panel header.
  - 20 px rows `[data-testid=image-row]` with `aria-selected`, a label `[data-testid=image-row-label]`, and an "edited" dot for images edited since the last quantification.
- Produces `CellInspector.svelte`:
  - Area, Perimeter, Centroid, `{channel} CTCF…`, Flags and Edited, when the image is quantified and not stale (`getCellData`). Otherwise area and bbox from `editor.cells`, plus "Quantify to see intensities".
  - Buttons Grow, Shrink, Fill holes and Smooth send the Phase 2 actions.
- Produces `Navigator.svelte`: the condition thumbnail (`thumbnailUrl`) with the viewport rectangle from `editor.viewport`; a click centres via `CellList`'s entry or `centreOn`.
- Layout per spec §14.4:
  - `EditorToolbar` is the context-bar snippet, keeping `class="editor-toolbar"` and its "{n} cells" / "{n} selected" texts.
  - `SaveIndicator` renders in the status bar while in Edit.
  - The hint strip is `--cq-hint` at the canvas bottom.
- Produces commands: `editor.{delete,merge,undo,redo,fit,one-to-one,toggle-masks,cycle-mask-mode,save,next-image,prev-image,next-condition,prev-condition,grow,shrink,import-rois,open-in-fiji}`, each with `keyAction: { scope: 'editor', action }` where `KEYMAP` has one; `run.main` is not registered here.

- [ ] **Step 1: Failing tests:**

```ts
it('opening a ninth image drops the oldest unpinned tab; closing the current tab activates its neighbour', ...)
it('each tool button sends the same action as its key and shows that key in its tooltip', ...)
it('the images panel marks the current image aria-selected and edited images with a dot', ...)
it('the inspector shows CTCF values for a quantified, current image and "Quantify to see intensities" otherwise', ...)
it('a navigator click centres the view on that image point', ...)
it('EditorToolbar in the context bar keeps the "N cells" and "N selected" texts', ...)
```

- [ ] **Step 2–4: Red, implement, green.** Build the exe and run the full live smoke, including every Phase 2 editor test with the updated selectors. Then run `CELLQUANT_PERF=1 pytest tests/desktop/test_editor_perf.py -m slow -q`. Every Phase 2 budget still passes; if one fails, profile the shell around the canvas (re-renders and layout thrash). Do not touch the canvas internals.
- [ ] **Step 5: Commit** `feat(frontend): Edit workspace in Studio Panels around the Phase 2 canvas`.

### Task 14: Quantify workspace (`/quantification`)

**Files:**
- Create: `frontend/src/lib/components/quantification/{ParametersPanel,StatusPanel,AboutPanel}.svelte`
- Modify: `frontend/src/routes/quantification/+page.svelte`, `frontend/src/routes/quantification/quantification.test.ts`

**Interfaces:**
- Consumes: as Task 12.
- Produces the layout in spec §14.5:
  - Each QC filter is a `Switch` and a `Slider withNumber`; the slider is disabled when its switch is off.
  - The Browse buttons use `pickFile` / `pickFolder` as today.
  - Explain ids are `quantify.<param>`.
- Produces the command `run.main` "Run quantification" (Ctrl+R).

- [ ] **Step 1: Failing tests:**

```ts
it('a QC filter switch disables its slider and keeps its value', ...)
it('Ctrl+R starts quantification with the same parameters the button sends', ...)
it('without masks the empty state links to Segment', ...)
```

- [ ] **Step 2–4: Red, implement, green.** Run the live smoke.
- [ ] **Step 5: Commit** `feat(frontend): Quantify workspace in Studio Panels`.

### Task 15: Results workspace (`/results`) with an engine-sorted virtual table

**Files:**
- Create: `src/cellquant/results_view.py`, `tests/test_results_view.py`, `tests/fixtures/results_page_ref.json` (captured in Step 1), `frontend/src/lib/components/results/{ResultsTablePanel,ChartPanel,SummaryPanel,QualityPanel}.svelte`, `frontend/src/lib/components/results/results-query.test.ts`
- Modify:
  - Engine: `src/cellquant/api/routers/quantification.py` (the page route only), `src/cellquant/api/schemas/quantification.py` (`ResultsPageResponse`).
  - Frontend: `frontend/src/lib/api/{client,types}.ts`; `frontend/src/routes/results/+page.svelte` (the chart render functions are kept and called from `ChartPanel`); `frontend/src/lib/components/video/VideoResultsSection.svelte` (shown as the "Video recordings" document tab).
  - `tests/desktop/test_desktop_smoke.py`: `'TOTAL CELLS'` becomes `[data-testid=results-table]`.

**Interfaces:**
- Consumes: `pagedSource`, `VirtualTable`, `DocTabs`, `StaleBanner` (Phase 2), `ContextMenu`, the existing `exportCsv` / `exportExcel` / `exportRois` (Task 26 replaces their insides), and the Phase 2 quantification update call `StaleBanner` makes.
- Produces (engine):

  ```python
  FLAG_RULE: a column is a flag if it starts with "is_outlier_" or is one of {"is_saturated", "is_dim", "low_confidence_background"}
  @dataclass(frozen=True) class Filter: col: str; op: Literal["ge","le","eq","is_true","is_false"]; value: float | str | None
  def results_order(df, *, sort: str | None, desc: bool, hide_flagged: bool, conditions: list[str] | None, filters: list[Filter]) -> np.ndarray
      # positional indices; stable (mergesort); NaN last in both directions; unknown column -> ValueError
  def results_version(df) -> str      # computed once per frame object (cached by identity): sha1 of len, columns and pd.util.hash_pandas_object(df).values
  # GET /quantification/results/{sid}/page/{page}?per_page=&sort=&desc=&hide_flagged=&conditions=&conditions=&filters=<json>
  #   no new params -> response identical to today's; any new param -> rows from results_order, plus row_ids, unfiltered_rows, version
  #   unknown column / bad op -> 422 "Unknown column {col}" / "Unknown filter {op}"
  #   order cached per (frame identity, params), at most 8 entries per session
  ```

- Produces (frontend):
  - `client.ts`:

    ```ts
    export interface ResultsQuery { sort?: string | null; desc?: boolean; hideFlagged?: boolean; conditions?: string[]; filters?: { col: string; op: string; value: unknown }[] }
    export function getResultsPage(sessionId: string, page: number, query?: ResultsQuery, perPage?: number): Promise<ResultsPage>
    // ResultsPage gains optional row_ids, unfiltered_rows, version
    ```

  - Layout per spec §14.6:
    - The table is `data-testid="results-table"`. The filter row uses `Select` ("all" / a condition), `NumberField` (≥) and flag selects (any / TRUE / false).
    - Show flagged maps to `hideFlagged = !showFlagged`. Include outliers stays export-only.
    - Row right-click offers Copy and "Open in Edit", which goes to `/editor?condition=&base=&kind=cell`.
    - The chart selector offers Distribution, Scatter, Spatial, Background, QC summary, Per-FOV and JC-1 (every former tab).
- Produces commands:
  - `run.main` "Update edited images" (enabled when the stale banner shows).
  - `file.export-csv`, `file.export-excel`, `file.export-rois` (the last enabled when a row is selected).
  - `results.refresh`.

- [ ] **Step 1: Capture the reference.** Before editing the router, call today's endpoint through `TestClient` on `tiny_project_quantified` for pages 0 and 1, and save the JSON to `tests/fixtures/results_page_ref.json`.
- [ ] **Step 2: Failing tests:**

```python
def test_page_without_new_params_is_identical_to_before(tiny_project_quantified):   # == results_page_ref.json
def test_sort_desc_puts_nan_last_and_is_stable():
def test_hide_flagged_uses_the_page_flag_rule():           # each flag column alone hides its row; other is_* columns do not
def test_filters_ge_le_eq_true_false_and_conditions():
def test_unknown_column_is_422(tiny_project_quantified):
def test_version_changes_when_results_are_replaced(tiny_project_quantified):
@pytest.mark.slow
def test_sort_and_first_page_of_100k_rows_under_300_ms():   # synthetic 100 000-row frame, warm call
```

```ts
it('the table fetches pages with the current sort, filters and Show flagged', ...)
it('changing sort scrolls to the top and keeps the selection by row id', ...)
it('Include outliers applies to exports only', ...)
it('stale banner Update runs the update and the table refetches when version changes', ...)   // Review Focus 3
it('right-click a row offers Copy and Open in Edit with the deep link', ...)
it('the chart selector offers every former tab', ...)
```

- [ ] **Step 3–5: Red, implement, green** (Python and frontend). Build and run the full live smoke, including Phase 2's `test_quantification_reads_the_edited_mask`.
- [ ] **Step 6: Commit** `feat: Results workspace with an engine-sorted virtual table`.

### Tasks 16–23: Secondary workspaces

Each task migrates one route to `<Workspace>`, `Dock` and panels as sketched in spec §14.7. Each keeps every control, store binding and text the page has today, gives every panel its empty, loading and error state (spec §8.5), and registers the commands named. Each touches only its own route, its own components folder and its own test file. **Exports keep their current code**, which Task 26 replaces. Every task has the same shape:

- **Step 1: Failing tests** in `frontend/src/routes/<route>/<route>.test.ts` (create it if missing):
  - `it('renders inside <Workspace id="<id>"> with its panels and no legacy classes')`;
  - `it('without a project the empty state links to Setup')`, where the screen needs a project;
  - the task's own cases, listed below.
- **Step 2–4: Red, implement, green.** Run the frontend commands, then build the exe and run the live smoke.
- **Step 5: Commit** `feat(frontend): <Name> workspace in Studio Panels`.

| Task | Route / files | Commands | Own test cases |
|---|---|---|---|
| **16 Video** | `routes/video/+page.svelte`; `lib/components/video/{MeanTraceChart,ResponseStatsTable,VideoExportButtons,VideoResultsSection}.svelte` (restyle) | `run.main` "Run video analysis"; `video.edit-rois` (Phase 2 deep link, kind `video`) | ← / → still step frames when focus is not in a field; the StaleBanner shows at the top of the centre column |
| **17 Tracking** | `routes/tracking/+page.svelte`; `lib/components/tracking/*` | `run.main` "Run tracking"; `tracking.view-masks` | playback controls live in the context bar; View masks opens the tracked kind |
| **18 Training** | `routes/training/+page.svelte` | `run.main` "Start fine-tuning" | the model library is a VirtualTable; removing a pair asks for confirmation (existing behaviour) |
| **19 Heatmaps** | `routes/heatmap/+page.svelte` | `image.next`, `image.prev` (`]` / `[` are editor-scope keys; here these are palette and menu only) | each heatmap is a Panel with "Save PNG…" (still the old download until Task 26); the cell inspector fills on click |
| **20 SA-β-gal** | `routes/sabetagal/+page.svelte` | `run.main` "Run SA-β-gal" | the parameters are NumberFields with explain ids `sabetagal.*` |
| **21 Nellie** | `routes/nellie/+page.svelte` | `run.main` "Run Nellie" | per-cell features are a VirtualTable over **all** rows through `pagedSource(getNellieResultsPage)` (was the first 500) |
| **22 Logs** | `routes/logs/+page.svelte` | `logs.filter` | the event log is a VirtualTable with time, category and message; the category filter sits in the context bar; the message column is selectable text |
| **23 Admin** | `routes/admin/+page.svelte` | `admin.new-user` | Users / Activity document tabs; user delete uses an `alertdialog` with the safe choice focused; activity paging uses the existing endpoint |

### Task 24: Menu bar, command palette, shortcut sheet and region focus

**Files:**
- Create: `frontend/src/lib/shell/{menus,palette,providers,regions}.ts`, `frontend/src/lib/shell/{MenuBar,CommandPalette,ShortcutSheet,AssistantSlot}.svelte`, tests `frontend/src/lib/shell/{menus,palette,regions,MenuBar,CommandPalette,ShortcutSheet}.test.ts`
- Modify:
  - `frontend/src/lib/shell/TitleBar.svelte`: the `MenuBar` goes in its `menus` slot; on `/login` only Help shows.
  - `frontend/src/lib/shell/AppShell.svelte`: mount `CommandPalette`, `ShortcutSheet` and `AssistantSlot` once.
  - `frontend/src/routes/+layout.svelte`: register `palette.open`, `shortcuts.open`, `region.next`, `region.prev`, `file.close-experiment`, `file.switch-user`, `file.sign-out`, `file.exit`, `view.reset-layout`, `window.reset-layouts`, `window.jobs`, `window.assistant` (`visible: () => get(assistantAvailable)`), `help.engine-log` and `help.about`.

**Interfaces:**
- Consumes: `commands`, `runCommand`, `commandKeys` (Task 2); `ALL_BINDINGS`; `WORKSPACES`; `recents`; `conditions`; `editor` (cells provider); bits-ui Menubar; `Dialog`; `Kbd`; `markShell`; `clearPersisted`.
- Produces `menus.ts`:

  ```ts
  export type MenuEntry = { command: string } | { separator: true } | { submenu: string; items: MenuEntry[] } | { dynamic: 'recents' | 'workspaces' | 'panels' | 'channels' };
  export interface MenuDef { id: string; label: string; mnemonic: string; items: MenuEntry[] }
  export const MENUS: readonly MenuDef[];      // File F, Edit E, View V, Image I, Cells C, Analyze A, Window W, Help H — contents exactly spec §8.3
  export function menuItemsFor(def: MenuDef, cmds: ReadonlyMap<string, Command>, dyn: DynamicMenus): MenuItem[];   // hides unregistered/invisible, disables !enabled(), keys from commandKeys
  ```

- Produces `MenuBar.svelte`:
  - `role="menubar"` (bits-ui Menubar) and `data-region="title"`.
  - `Alt` pressed and released with no other key, pointer button or wheel in between focuses the first menu, and mnemonics are underlined while Alt is down.
  - `Alt+<mnemonic>` opens that menu. Esc returns focus to the element that had it.
  - It calls `markShell('menu-open')` on open.
- Produces `palette.ts`:

  ```ts
  export interface PaletteItem { id: string; title: string; subtitle?: string; icon?: Component; keys?: string; group: string; run: () => void | Promise<void>; explain?: ExplainTarget }
  export interface PaletteProvider { id: string; group: string; order: number; minQueryLength?: number; items(query: string): PaletteItem[] | Promise<PaletteItem[]> }
  export function registerPaletteProvider(p: PaletteProvider): () => void;   // id 'assistant' is reserved for Phase 5 (throws if registered before assistantAvailable)
  export function rankItems(query: string, items: PaletteItem[]): PaletteItem[];  // subsequence match; word-start and prefix bonuses; shorter title wins ties; max 50
  export const paletteOpen: Writable<boolean>;
  export const recentCommands: Writable<string[]>;   // persisted('palette.recentCommands', [], login), last 8
  ```

- Produces `providers.ts`:
  - `commandsProvider` (order 0), `workspacesProvider` (1), `imagesProvider` (2; opens the editor deep link) and `recentsProvider` (4).
  - `cellsProvider` (3) is active only on `/editor` with a query of `#n` or digits; it selects the cell and centres on it.
  - `registerBuiltInProviders(): () => void`.
- Produces `CommandPalette.svelte`:
  - Mounted once and hidden; `role="dialog"`, with an input `role="combobox"` and a `role="listbox"`.
  - Opening calls `markShell('palette-open')` and each keystroke calls `markShell('palette-filter')`.
  - The empty query shows `recentCommands`, then workspaces.
  - Async provider groups append only if the query is unchanged.
  - Esc closes and restores focus.
- Produces `ShortcutSheet.svelte`: a `Dialog` listing every `ALL_BINDINGS` entry grouped by scope and `group`, filterable, with `when: 'brush'` shown as "while brushing".
- Produces `regions.ts`: `nextRegion(dir: 1 | -1, root?: Document): HTMLElement | null`. It cycles `[data-region]` elements in DOM order (`title`, `context`, each `panel`, `bottom`) and focuses the first focusable inside each, or the region itself with `tabindex="-1"`.
- Produces `AssistantSlot.svelte`: renders nothing while `$assistantAvailable` is false (the shell's last main column, width 0).

- [ ] **Step 1: Failing tests:**

```ts
it('menus hide items whose command is not registered, disable disabled ones and show their keys', ...)
it('Alt alone focuses the menu bar; Alt+F opens File; Esc returns focus', ...)
it('Alt used as a modifier does not focus the menu bar on release', () => {   // Review Focus 2
  // Alt down, '1' down/up, Alt up -> menubar not focused; Alt down, pointerdown/move/up, Alt up -> not focused;
  // window blur while Alt held, then Alt up -> not focused
});
it('palette: the empty query shows recent commands then workspaces; ↑↓ Enter runs; Esc restores focus', ...)
it('rankItems ranks "Run segmentation" and "Go to Segment" above "Settings" for "seg"; word start beats substring', ...)
it('an async provider appends its group only if the query is unchanged', ...)
it('cells provider: "#212" in Edit selects and centres cell 212', ...)
it('registering the assistant provider id is refused while the assistant is unavailable', ...)
it('the shortcut sheet lists every ALL_BINDINGS entry once, grouped, and filters', ...)
it('F6 cycles title bar, context bar, each panel and the bottom bar; Shift+F6 reverses', ...)
```

- [ ] **Step 2–4: Red, implement, green.** Build and run the full live smoke. Do a manual pass: every menu item in every workspace runs or is disabled with a reason.
- [ ] **Step 5: Commit** `feat(frontend): menu bar, command palette, shortcut sheet and F6 regions`.

### Task 25: State restore — last workspace, reopen last experiment, Fiji path

**Files:**
- Create: `frontend/src/lib/shell/restore.ts`, `frontend/src/lib/shell/restore.test.ts`
- Modify: `frontend/src/routes/+layout.svelte` (calls `restoreAfterSignIn` once after sign-in and records `lastWorkspace` on every navigation), `frontend/src/lib/components/editor/EditorToolbar.svelte` (reads the Fiji path from `fijiPath` instead of `localStorage['cq.fijiPath']`), `frontend/src/lib/shell/menus.ts` (the "Reopen last experiment on sign-in" checkable item)

**Interfaces:**
- Consumes: `persisted`, `recents`, `WORKSPACES`, `isAdmin`, `goto`, `showToast`.
- Produces `restore.ts`:

  ```ts
  export const lastWorkspace: Writable<WorkspaceId | null>;   // persisted('lastWorkspace', null, login)
  export const reopenLast: Writable<boolean>;                  // persisted('reopenLast', true, login)
  export const fijiPath: Writable<string | null>;              // persisted('fijiPath', null, login)
  export function migrateFijiPath(): void;                     // once: moves localStorage['cq.fijiPath'] into fijiPath, removes the old key
  export async function restoreAfterSignIn(deps: { scan(path: string): Promise<'ok'|'missing'|'failed'>; goto(href: string): Promise<void>; isAdmin: boolean }): Promise<'reopened'|'setup'>;
  // reopenLast && recents[0]: scan -> 'ok' -> goto(lastWorkspace href, unless adminOnly && !isAdmin -> /experiment);
  // 'missing' -> toast "{name} was moved or deleted" and Setup; 'failed' -> Setup (the scan already showed its error)
  ```

  A project opened read-only (held elsewhere) counts as `'ok'`, exactly as a manual open.

  The layout's `scan` dependency reuses the path Explorer drops already take, so the experiment page's scan code is not touched:
  1. It asks the Phase 1 `path_kind` command whether the folder exists; if not, the answer is `'missing'`.
  2. Otherwise it sets `pendingScanFolder` (`lib/stores/experiment.ts`) and goes to `/experiment`.
  3. It waits for `scanInProgress` to go false. A set `sessionId` gives `'ok'`; anything else gives `'failed'`.
- View > Reset layout calls `clearPersisted('layout.' + workspace)`. Window > Reset all layouts calls `clearPersisted('layout.')` and `clearPersisted('table.')`.

- [ ] **Step 1: Failing tests:**

```ts
it('reopens the last experiment and returns to the last workspace', ...)
it('a moved folder shows the toast and stays in Setup with the recents list', ...)
it('an admin-only last workspace is not restored for a non-admin', ...)
it('reopenLast off goes to Setup without scanning', ...)
it('the Fiji path migrates once from the Phase 2 key and is per login', ...)
it('Reset layout clears only that workspace\'s layout keys', ...)
```

- [ ] **Step 2–4: Red, implement, green.** Build and run the live smoke. Do a manual check: sign in, open a temp copy, go to Results, close, relaunch, sign in; the app lands in Results with the project open and the panel sizes kept.
- [ ] **Step 5: Commit** `feat(frontend): restore the last experiment, workspace and per-login settings`.

### Task 26: Exports — native Save as and Show in folder

**Files:**
- Create: `desktop/src-tauri/src/export.rs`, `desktop/src-tauri/tests/export.rs`, `frontend/src/lib/shell/export.ts`, `frontend/src/lib/shell/export.test.ts`
- Modify:
  - Rust: `desktop/src-tauri/{src/lib.rs, build.rs, capabilities/default.json (allow-export-choose, allow-export-write, allow-export-reveal), tests/shell_registration.rs}`.
  - Frontend:
    - `frontend/src/lib/api/client.ts`: `downloadFile` becomes `fetchExportBytes(path, method)`; `exportCsv` / `exportExcel` / `exportRois` call `saveExport`; new `fetchVideoExport(sessionId, kind | 'all')` uses `engineFetch` GET.
    - `frontend/src/lib/components/video/VideoExportButtons.svelte` (anchors become Buttons), `frontend/src/lib/components/charts/ChartCard.svelte` (SVG through `saveExport`).
    - `frontend/src/routes/heatmap/+page.svelte` (PNG through `saveExport`), `frontend/src/routes/results/+page.svelte` (labels "CSV…", "Excel…", "ROIs for image…").
  - Tests: `tests/desktop/harness.py` (`App` passes `CELLQUANT_TEST_SAVE_DIR` through `env`) and `tests/desktop/test_desktop_smoke.py`.

**Interfaces:**
- Consumes: `tauri-plugin-dialog` (Rust API, already a dependency), `showToast` with actions (Task 8), `experimentPath` / `outputPath`.
- Produces `export.rs`:

  ```rust
  pub const COMMANDS: &[&str] = &["export_choose", "export_write", "export_reveal"];
  #[derive(Deserialize)] pub struct FileFilter { name: String, extensions: Vec<String> }
  #[derive(Deserialize)] pub struct ChooseRequest { suggested_name: String, filters: Vec<FileFilter>, default_dir_hint: Option<String> }
  #[derive(Serialize)]   pub struct Chosen { token: u64, file_name: String, display_path: String }
  #[tauri::command] pub async fn export_choose(app: AppHandle, req: ChooseRequest) -> Result<Option<Chosen>, String>;
  //   start dir: last export dir of this Windows user (app config dir export.json), else the hint if it is an existing directory;
  //   debug build && CELLQUANT_TEST_SAVE_DIR set -> no dialog, <dir>\<suggested_name>; release ignores the variable
  #[tauri::command] pub async fn export_write(request: tauri::ipc::Request<'_>) -> Result<u64, String>;
  //   raw body = bytes, header "x-cq-token"; unknown token -> Err("Unknown export"); write_atomically; on success the token becomes "written" and the dir is remembered
  #[tauri::command] pub fn export_reveal(token: u64) -> Result<(), String>;   // only for written tokens: explorer.exe /select,"<path>"
  pub(crate) fn write_atomically(path: &Path, bytes: &[u8]) -> io::Result<()>;   // <path>.cq-part, sync_all, rename over; on any error remove the .cq-part (Review Focus 5)
  pub(crate) fn test_save_dir(debug: bool) -> Option<PathBuf>;                   // reads the env only when debug
  ```

- Produces `export.ts`:

  ```ts
  export interface SaveRequest { suggestedName: string; filters: FileFilter[]; bytes: () => Promise<ArrayBuffer> }
  export async function saveExport(req: SaveRequest): Promise<'saved' | 'cancelled' | 'failed'>;
  // choose -> (cancel: nothing fetched, no toast) -> bytes() -> invoke('export_write', bytes, { headers: { 'x-cq-token' } })
  // -> success toast "Saved {file_name}" with action "Show in folder" (export_reveal)
  // -> failure toast "Could not save {file_name}: {reason}" with "Retry" (writes again with the same token; no second dialog)
  // browser mode: today's blob + <a download>
  export function suggestedName(kind: 'csv'|'xlsx'|'rois'|'video'|'video-all'|'svg'|'png', ctx: { project: string | null; base?: string; videoKind?: string; title?: string }): string;
  // '{project}_results.csv', '{project}_results.xlsx', '{base}_rois.zip', '{project}_video_{videoKind}.csv', '{project}_video_all.zip',
  // '{title}.svg' (spaces → _), heatmap keeps '{cond}_{set}_{channel}_{metric}.png'; a null project gives 'cellquant'
  ```

- [ ] **Step 1: Failing tests:**

```rust
#[test] fn write_replaces_an_existing_file_only_on_success()
#[test] fn write_failure_leaves_no_part_and_keeps_existing()   // target is a directory / parent read-only -> Err, existing bytes unchanged, no .cq-part (Review Focus 5)
#[test] fn token_is_unknown_after_restart_and_reveal_refuses_unwritten_tokens()
#[test] fn test_save_dir_is_ignored_in_release()               // test_save_dir(false) == None with the env set
#[test] fn shell_commands_registered()                         // now includes export::COMMANDS
```

```ts
it('cancel in the dialog fetches nothing and shows nothing', ...)
it('success shows "Saved {name}" with Show in folder, which reveals that token', ...)
it('a write error shows the reason and Retry, which writes again without a second dialog', ...)   // Review Focus 5
it('suggested names follow the project and kind', ...)
it('browser mode falls back to a download', ...)
```

```python
def test_results_export_saves_to_the_chosen_file(app, project, tmp_path):   # replaces test_results_export_downloads_a_file
    # app launched with CELLQUANT_TEST_SAVE_DIR=tmp_path/"saved files"; click "CSV"; file "<project>_results.csv" appears,
    # equals the engine's export byte for byte; the toast shows "Saved" and a "Show in folder" button; nothing lands in Downloads
```

- [ ] **Step 2–4: Red, implement, green** (Rust, frontend). Build and run the full live smoke. Do a manual check: export CSV over a file open in Excel; the error toast appears, Retry after closing Excel succeeds, and Show in folder selects the file.
- [ ] **Step 5: Commit** `feat(desktop): exports use a native Save as dialog with Show in folder`.

### Task 27: Performance measurement of the shell budgets

**Files:**
- Create: `tests/desktop/test_shell_perf.py`
- Modify: `scripts/make_perf_dataset.py` (`--results-rows N` writes a synthetic results parquet at `Session.get_results_path()` for `perf-16k`, with `Condition`, `ImageSet`, `CellID`, `Area`, `Perimeter`, `x_centroid`, `y_centroid`, three `*_CTCF`, three `*_Background`, three `is_outlier_*`, `is_saturated` and `is_dim`), `frontend/src/lib/shell/perf.ts` (only if a mark is missing), `desktop/README.md` (Performance: the shell budgets and how to run them)

**Interfaces:**
- Consumes: `tests/desktop/harness.py` (`App`, `Page`, `fresh_app`, `open_project`), `window.__cqPerf`, `window.__cqShell`, and the marks `shell-painted`, `login-usable`, `workspace-switch`, `palette-open`, `palette-filter`, `menu-open`, `rows-filled`, plus the frame sampler.
- Produces `test_shell_perf.py`:
  - Marked `slow` and `perf`, skipped unless `CELLQUANT_PERF=1`.
  - It prints a JSON table (budget, p50, p95, max, pass) and asserts spec §11.
  - The idle rAF interval is measured first, over 1 s.
  - Window-shown time comes from `EnumWindows` / `IsWindowVisible` polling at 10 ms against `Popen` time. Shell paint is `performance.timeOrigin + shell-painted mark` against `Popen` time (both epoch ms).

- [ ] **Step 1: Write the tests:**

```python
def test_first_paint_after_launch():                 # 5 launches via fresh_app: window shown and shell painted p95 <= 800 ms; first frame dark
def test_login_usable_after_engine_ready():          # login-usable - engine Ready <= 150 ms; total launch->usable reported
def test_workspace_switch_latency(app, perf_project):   # Shift+1..5 x 20 via CDP keys, data loaded: workspace-switch p95 <= 100 ms; content complete <= 200 ms
def test_panel_resize_frame_times(app, perf_project):   # drag the Edit right splitter and the Results right splitter 400 px over 1 s: frame-time rule
def test_results_scroll_100k(app, perf_project):        # wheel 200 notches + scrollbar drag end to end: frame-time rule; ≤ 80 row elements
def test_results_jump_fill(app, perf_project):          # scrollTop to row 75 000: rows-filled p95 <= 150 ms
def test_results_sort_filter_100k(app, perf_project):   # header click / hide flagged: rows-filled p95 <= 300 ms
def test_palette_open_and_filter(app):                  # __cqShell.registerDummyCommands(450): Ctrl+K p95 <= 50 ms; each keystroke p95 <= 16 ms
def test_menu_open_latency(app):                        # Alt+F and click: menu-open p95 <= 50 ms
def test_software_rendering_report_only():              # fresh_app(browser_args=["--disable-gpu"]): run the above, print, never assert
```

- [ ] **Step 2: Run** `CELLQUANT_PERF=1 pytest tests/desktop/test_shell_perf.py -m slow -q` at the SAINILAB-HPC console with the debug exe, and re-run `tests/desktop/test_editor_perf.py`.
  - If a budget fails, profile it (Performance panel over CDP: long tasks, layout, Svelte re-renders) and fix it in the owning shell or screen file within this task. A keep-alive for one route is allowed here (Architecture decisions).
  - If it still fails, report the numbers to the controller; do not loosen an assertion.
- [ ] **Step 3: Commit** `test(desktop): performance harness for the Studio Panels budgets`.

### Task 28: Visual regression, display scaling and accessibility smoke

**Files:**
- Create: `tests/desktop/test_visual.py`, `tests/desktop/test_a11y.py`, `tests/desktop/visual/baseline/*.png` (after approval), `tests/desktop/visual/.gitignore` (ignores `candidate/` and `diff/`)
- Modify: `frontend/package.json`, `package-lock.json` (`axe-core` 4.x devDependency); add `data-volatile` to time and duration texts that a capture would see change (status "Quantified 13:48", job elapsed, toast timestamps).

**Interfaces:**
- Consumes: the harness; `synthetic_dataset.py` (a deterministic project), quantified through the UI once per module.
- Produces `test_visual.py`:
  - Skipped unless `CELLQUANT_VISUAL=1`.
  - For each size in `[(1366, 768, 1.0), (1536, 864, 1.25), (1280, 720, 1.5)]`, it calls `Emulation.setDeviceMetricsOverride(width, height, deviceScaleFactor, mobile=False)` and injects `[data-volatile]{visibility:hidden}`.
  - It captures `login`, every workspace, `palette-open`, `menu-file-open`, `shortcut-sheet` and `confirm-dialog` into `visual/candidate/{name}@{w}x{h}@{dpr}.png`.
  - Comparison against the baseline fails when more than 0.5 % of pixels differ by more than 16 in any channel; the diff PNG goes to `visual/diff/`.
  - `--update-visual` (a conftest option) copies candidate to baseline.
- Produces `test_a11y.py` (slow, on the live app):
  - `test_keyboard_reaches_every_region`: Tab from the body visits the title bar, context bar, every panel and the bottom bar; F6 reaches each region.
  - `test_focus_ring_visible_on_every_focusable`: for every focusable in each workspace, `getComputedStyle(el, ':focus-visible')` after keyboard focus has `outline-style != none` or a box-shadow.
  - `test_axe_no_serious_violations[workspace]`: inject `node_modules/axe-core/axe.min.js` through `Runtime.evaluate` and run `axe.run(document, { runOnly: { type: 'tag', values: ['wcag2a','wcag2aa'] }, rules: { 'target-size': { enabled: false } } })`. No `serious` or `critical` violations are allowed, except `color-contrast` on elements matching `.cq-hint, [aria-disabled=true], ::placeholder` (spec §13).
  - `test_no_horizontal_overflow_or_clipped_chrome[size]`: `scrollWidth <= innerWidth` for `html` and `.cq-contextbar`, and no context-bar control clipped (overflow folded into More).

- [ ] **Step 1: Write the tests** and run them to produce candidates.
- [ ] **Step 2: Owner approval.** The controller shows the candidate PNGs to the owner. Fix what they reject (in the owning screen task's files), then run `--update-visual` and commit the baselines.
- [ ] **Step 3: Run** `CELLQUANT_VISUAL=1 pytest tests/desktop/test_visual.py tests/desktop/test_a11y.py -m slow -q`. Expect pass.
- [ ] **Step 4: Commit** `test(desktop): visual baselines at three scales and accessibility smoke`.

### Task 29: Remove the old layout, styles and Tailwind

**Files:**
- Modify:
  - `frontend/src/app.css`: remove the legacy bridge and the `.section-header`, `.stat-card`, `.badge-*` and `.progress-*` rules; what remains imports tokens and base, or delete the file and import those from the layout.
  - `frontend/src/app.html`: drop `class="dark"`.
  - `frontend/src/lib/shell/AppShell.svelte`: drop the `.cq-main > :not(.cq-workspace)` rule.
  - `frontend/vite.config.ts`: drop the Tailwind plugin and the `imjoy-core` `optimizeDeps` remnant if Phase 2 left it.
  - `frontend/package.json`, `package-lock.json`: remove `tailwindcss` and `@tailwindcss/vite`.
  - Any file still using `.dark` selectors, `var(--bg…)` / `var(--text…)` / `var(--accent…)` or the `font-ui` / `font-display` / `font-mono` classes (found by the test below).
- Delete: `frontend/src/lib/stores/ui.ts`, `frontend/src/lib/components/tables/{VirtualTable,ResultsTable}.svelte` (placeholders), and `frontend/src/lib/components/forms/ExportForm.svelte` if nothing imports it.
- Create: `frontend/src/lib/ui/no-legacy.test.ts`

**Interfaces:**
- Consumes: everything above.
- Produces: no new interface.

- [ ] **Step 1: Failing tests:**

```ts
it('no legacy variables, classes or dark selectors remain in src', ...)   // grep: var\(--(bg|text|accent|border|success|warning|error|font)\b, \.section-header, \.stat-card, class="[^"]*\bfont-(ui|display|mono)\b, :global\(\.dark\), \.dark\s
it('no raw colours in .svelte styles outside lib/ui/tokens.css, except data colours', ...)   // allowlist: channel LUT defaults, chart palettes in chart-theme.ts
it('tailwind is gone', ...)                                                 // package.json has neither package; no @import "tailwindcss"
```

- [ ] **Step 2–4: Red, delete and adjust, green.** Run all three suites and `npm run build`. Build the exe and run the full live smoke, then `CELLQUANT_VISUAL=1 pytest tests/desktop/test_visual.py -m slow -q`; no diff beyond tolerance. Re-run `test_shell_perf.py`.
- [ ] **Step 5: Commit** `refactor(frontend): remove the pre-Studio layout, legacy styles and Tailwind`.

---

## Execution order and parallel groups

Parallel groups run in **separate child worktrees** created with `superpowers:using-git-worktrees` from the current branch head when the group starts. Each child runs `npm install` in `frontend/` (never `npm ci`) and reverts any unintended lockfile change. Merges back happen in task-number order. After a group merges, the controller runs all three suites, the build, the debug exe and the full live smoke on the merged head before the next group starts.

| Group | Tasks | Mode | Why no conflict / why serial |
|---|---|---|---|
| A | **1 ∥ 2** | parallel | Task 1 touches `app.css`, `app.html`, `lib/ui/{tokens,base,fonts}`, `package.json`, `stores/ui.ts` and the smoke file. Task 2 creates only `lib/keys/*` and `lib/shell/{commands,explain}.ts`. |
| B | **3 → 4** | serial | Both edit `routes/+layout.svelte`; Task 4 needs `TitleBar`. |
| B′ | **5 ∥ 6 ∥ 7 ∥ 8**, alongside 3 → 4 | parallel | New files under `lib/ui/` and `lib/shell/persist.ts` only. The other edits are disjoint: Task 7 `chart-theme.ts`; Task 8 `ConfirmDialog.svelte`, `Toasts.svelte` and `stores/toast.ts`. Task 6 needs Task 2. Task 7's `rowMenu` waits for Task 8 only at runtime. |
| — | **9** | serial | Needs 4 and 8. Touches `StatusBar`/`TitleBar` and the Rust registration files. |
| C | **10 → 11 → 12 → 13 → 14 → 15** | serial | All share `tests/desktop/test_desktop_smoke.py` / `harness.py` and the login → experiment → segmentation → editor → results flow the `project` fixture drives. 13 and 15 change selectors. |
| D | **16 ∥ 17 ∥ 18 ∥ 19 ∥ 20 ∥ 21 ∥ 22 ∥ 23**, after 9, alongside C | parallel | Each touches only its own route, its own components folder and its own test file. None touches the smoke file, exports or a shared registry (the `<Workspace>` root marks migration). |
| — | **24** | serial | After C and D: menus need every screen's commands. Touches `TitleBar`, `AppShell` and the layout. |
| E | **25 ∥ 26** | parallel | Task 25: layout, experiment page, `EditorToolbar`, `menus.ts`. Task 26: Rust export and registration files, `client.ts`, results, video, heatmap, `ChartCard`, harness and smoke file. Disjoint. |
| — | **27 → 28 → 29** | serial | Perf fixes may change visuals before the baselines are captured; the cleanup is last and must keep both green. |

Dependencies in one line each:
- 3 needs 1.
- 4 needs 2 and 3.
- 5 needs 1.
- 6 needs 1 and 2.
- 7 needs 1 and 5.
- 8 needs 1.
- 9 needs 4 and 8.
- 10–23 need 4–9.
- 13 also needs Phase 2's components.
- 15 also needs 7.
- 24 needs 10–23.
- 25 needs 11 and 24.
- 26 needs 15, 16, 19 and 24.
- 27 needs 24–26.
- 28 needs 27.
- 29 needs 28.

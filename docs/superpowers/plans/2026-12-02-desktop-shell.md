# CellQuant Desktop — Phase 1 (Desktop Shell) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A per-machine Windows installer that gives every Windows account a working CellQuant window — native dialogs, logins against a shared database, a machine-wide GPU queue — with the existing screens running inside it.

**Architecture:** A Tauri 2 (Rust) app in `cellquant-v3/desktop/` bundles the SvelteKit build and supervises one Python engine process per running app (the existing FastAPI app on `127.0.0.1:<random port>`, gated by a per-launch token). Shared state lives in `C:\ProgramData\CellQuant\`. The engine ships as a relocatable Python directory extracted by the installer.

**Tech Stack:** Rust stable (MSVC), Tauri 2, `@tauri-apps/cli` + `@tauri-apps/api` + `plugin-dialog` + `plugin-single-instance`, `keyring` crate, SvelteKit 2 / Svelte 5, vitest, Python 3.12, FastAPI, `filelock`, `uv`, NSIS (via Tauri bundler).

**Spec:** `docs/superpowers/specs/2026-12-01-desktop-app-design.md` — this plan implements §7 phase 1 (§6.1–6.4, §6.8, §8, §9a). Phases 2–4 get their own plans.

## Global Constraints

- All work is under `cellquant-v3/`. Never modify `_archive/`.
- Windows 11 only. Paths with spaces are the norm (`C:\Program Files\CellQuant`, `C:\Users\Saini Lab`, `test dataset`): every spawned command and every path test uses one.
- No code path may reference `D:\Users\adb\...`, a specific user profile, or the repo checkout at runtime. Dev-only fallbacks read `CELLQUANT_DEV_PYTHON`.
- Shared data dir is `%ProgramData%\CellQuant\` (override: env `CELLQUANT_DATA_DIR`). Contents: `cellquant.db`, `jwt.secret`, `gpu.lock`, `gpu.holder.json`, `models\`, `logs\`.
- Engine listens only on `127.0.0.1`; every request except `GET /api/health` needs the per-launch token.
- Analysis code (`core/quantification`, `core/segmentation/cellpose_engine.py`, `core/pipeline.py`) and its defaults are not edited.
- Mask file format and `<folder>_output` layout are unchanged.
- Python tests: `cd cellquant-v3 && ../.venv/Scripts/python.exe -m pytest tests -q`. Existing tests must stay green (picker tests are deleted in Task 2).
- Commit after every task with a conventional-commit message; end messages with the session attribution lines.
- GPU jobs never run concurrently across processes.

## Review Focus

1. **Engine cannot start or dies mid-session** (Python missing, import error, crash) — the user sees a clear message with "Show log" and "Retry", never a blank or frozen window. → Tasks 7, 8.
2. **App or engine killed while holding the GPU lock or a project lock** — the next user is not blocked; the lock is released by the OS and the holder note is treated as stale. → Tasks 4, 5.
3. **Two Windows sessions writing the database at once** (login + activity log) — no `database is locked` errors. → Task 1.
4. **Shared Windows account** — after closing and reopening the app, the previous person is not signed in unless they ticked "Stay signed in"; "Switch user" removes the stored credential. → Task 10.
5. **App crash leaves no orphan** — when `CellQuant.exe` is killed, its Python engine exits too (Job Object), so GPU memory and locks are freed. → Task 7.

---

## File Structure

```
cellquant-v3/
  src/cellquant/
    paths.py                      NEW  data-dir resolution (Task 1)
    auth/database.py              MOD  connect() helper, WAL, no default seed (1, 3)
    auth/auth.py                  MOD  secret from file, remember-me expiry (1, 3)
    api/launch_token.py           NEW  per-launch token middleware (2)
    api/app.py                    MOD  drop picker install, add middleware (2)
    api/routers/experiments.py    MOD  drop /browse, /picker-register; lock on scan (2, 5)
    api/routers/auth.py           MOD  setup-status, setup, import-db, remember (3)
    core/gpu_lock.py              NEW  machine-wide GPU slot (4)
    tasks/queue.py                MOD  gpu=True submission, waiting stage, cancel (4)
    sessions/project_lock.py      NEW  per-_output lock (5)
    api/read_only.py              NEW  423 on mutation of read-only session (5)
    cli.py                        MOD  serve reads CELLQUANT_LAUNCH_TOKEN; import-db cmd (2, 3)
  desktop/                        NEW  Tauri app (6)
    package.json, src-tauri/{Cargo.toml,tauri.conf.json,capabilities/default.json}
    src-tauri/src/{main.rs,lib.rs}
    src-tauri/src/engine.rs       supervisor (7)
    src-tauri/src/credentials.rs  Windows Credential Manager (10)
    src-tauri/nsis/hooks.nsh      installer hooks (13)
  frontend/src/lib/api/base.ts    NEW  engine URL + token, apiUrl/wsUrl (8)
  frontend/src/lib/desktop.ts     NEW  isDesktop, pickFolder, drag-drop, credentials (9, 10)
  scripts/build-engine.ps1        NEW  relocatable engine dir + zip (12)
  scripts/build-desktop.ps1       NEW  frontend + engine + installer (13)
  scripts/baseline.py             NEW  capture/compare regression baseline (14)
  tests/desktop/                  NEW  python tests for tasks 1–5, 14
DELETED: cellquant-picker.py, install-picker.bat (both copies), setup-sainilab-picker.ps1,
         tests/test_picker_agent.py, tests/test_picker_register.py,
         frontend/src/lib/components/ui/FolderPicker.svelte (if unused after Task 9)
```

---

### Task 1: Shared data directory, concurrent-safe database, real JWT secret

**Files:**
- Create: `src/cellquant/paths.py`, `tests/desktop/__init__.py`, `tests/desktop/test_paths_db.py`
- Modify: `src/cellquant/auth/database.py`, `src/cellquant/auth/auth.py`

**Interfaces:**
- Produces (`cellquant.paths`): `data_dir() -> Path` (env `CELLQUANT_DATA_DIR`, else `%ProgramData%\CellQuant` on Windows, else `~/.cellquant`; created on call), `db_path() -> Path` (env `CELLQUANT_DB` wins), `jwt_secret_path()`, `gpu_lock_path()`, `gpu_holder_path()`, `models_dir()`, `logs_dir()`.
- Produces (`cellquant.auth.database`): `connect()` — async context manager wrapping `aiosqlite.connect(db_path(), timeout=10)` that runs `PRAGMA busy_timeout=10000` and, once per process, `PRAGMA journal_mode=WAL`. Every existing `aiosqlite.connect(get_db_path())` call in the module is replaced by it. `get_db_path()` stays as a thin wrapper over `paths.db_path()`.
- Produces (`cellquant.auth.auth`): `get_secret_key() -> str` — env `JWT_SECRET` if set; else contents of `jwt_secret_path()`, created atomically (`open(..., "x")`) with `secrets.token_hex(32)` if absent, re-read if another process won the race. The literal `dev-secret-change-in-production` is removed. Encode/decode call `get_secret_key()` at use time, not import time.
- Changes: `init_db()` seeds an admin **only** when `CELLQUANT_ADMIN_USER` and `CELLQUANT_ADMIN_PASS` are both set; no `admin/changeme` default.

- [ ] **Step 1: Write failing tests** in `tests/desktop/test_paths_db.py` (use `monkeypatch.setenv("CELLQUANT_DATA_DIR", str(tmp_path / "data dir"))` and reset module caches in a fixture):

```python
def test_data_dir_env_override_and_created(tmp_env): assert paths.data_dir() == tmp_env and tmp_env.is_dir()
def test_db_path_defaults_inside_data_dir(tmp_env): assert paths.db_path() == tmp_env / "cellquant.db"
def test_secret_created_once_and_stable(tmp_env):
    a = auth.get_secret_key(); b = auth.get_secret_key()
    assert a == b and len(a) == 64 and paths.jwt_secret_path().read_text().strip() == a
def test_no_default_admin_seed(tmp_env): run(init_db()); assert run(count_users()) == 0
def test_env_admin_seed_still_works(tmp_env, monkeypatch): ...  # both vars set -> 1 admin
def test_wal_enabled(tmp_env): run(init_db()); assert sqlite3.connect(paths.db_path()).execute("PRAGMA journal_mode").fetchone()[0] == "wal"
def test_two_processes_write_concurrently(tmp_env):
    # spawn 2 subprocesses, each inserts 200 activity_log rows via log_activity()
    assert all(p.returncode == 0 for p in procs) and row_count == 400
```

- [ ] **Step 2: Run** `pytest tests/desktop/test_paths_db.py -q` — expect failures (`No module named cellquant.paths`).
- [ ] **Step 3: Implement** `paths.py`, `connect()`, `get_secret_key()`, seed change.
- [ ] **Step 4: Run** the new file, then the whole suite; fix any existing test that relied on the default admin by setting the env vars in that test.
- [ ] **Step 5: Commit** `feat(engine): shared data dir, WAL database, file-backed JWT secret`.

### Task 2: Launch-token gate; remove the picker agent

**Files:**
- Create: `src/cellquant/api/launch_token.py`, `tests/desktop/test_launch_token.py`
- Modify: `src/cellquant/api/app.py`, `src/cellquant/api/middleware.py`, `src/cellquant/api/routers/experiments.py`, `src/cellquant/cli.py`, `frontend/src/lib/api/client.ts` (remove the picker-path error text only)
- Delete: `cellquant-picker.py`, `install-picker.bat`, `setup-sainilab-picker.ps1`, `../install-picker.bat`, `tests/test_picker_agent.py`, `tests/test_picker_register.py`

**Interfaces:**
- Produces: `install_launch_token(app: FastAPI) -> None`. Reads env `CELLQUANT_LAUNCH_TOKEN` once. If unset: no-op (dev and tests keep working). If set: every HTTP and WebSocket request except `GET /api/health` and CORS preflight (`OPTIONS`) must carry the token as header `X-CellQuant-Launch`, **or** query parameter `lt`, **or** cookie `cq_lt`; compared with `hmac.compare_digest`; otherwise `401 {"detail":"launch token required"}` (WebSocket: close code 4401).
- Changes: `app.py` loses `_install_picker_for_all_users`, `_install_via_powershell` and their call. `experiments.py` loses `/browse`, `/picker-register`, `_picker_registry`, `_is_loopback` and the picker header constant. `/list-dir` stays until Task 9.
- Changes: `cellquant serve` keeps its flags (the Rust supervisor picks the port); the banner `print` and the `webbrowser` timer are skipped when `--no-browser` is passed. CORS `allow_origins` becomes `["http://tauri.localhost", "tauri://localhost", "http://localhost:5173", "http://127.0.0.1:5173"]`.

- [ ] **Step 1: Failing tests** (`TestClient(create_app())`, env set via monkeypatch before app creation):

```python
def test_health_open_without_token(): assert c.get("/api/health").status_code == 200
def test_api_rejected_without_token(): assert c.post("/api/v1/auth/login", json={...}).status_code == 401
def test_header_query_cookie_all_accepted():
    for kw in ({"headers": {"X-CellQuant-Launch": T}}, {"params": {"lt": T}}, {"cookies": {"cq_lt": T}}):
        assert c.get("/api/v1/auth/me", **kw).status_code != 401 or "launch" not in c.get(...).text
def test_wrong_token_rejected(): assert c.get("/api/v1/auth/me", headers={"X-CellQuant-Launch": "x"}).json()["detail"] == "launch token required"
def test_websocket_rejected_without_token(): with pytest.raises(WebSocketDisconnect) as e: ...; assert e.value.code == 4401
def test_no_env_means_no_gate(): ...
def test_picker_routes_gone(): assert c.post("/api/v1/experiments/browse").status_code in (404, 405)
def test_no_hardcoded_checkout_paths():
    hits = [p for p in Path("src").rglob("*.py") if r"D:\Users\adb" in p.read_text(encoding="utf-8")]
    assert hits == []
```

- [ ] **Step 2: Run, expect failures.**
- [ ] **Step 3: Implement** as a pure-ASGI middleware (so WebSockets are covered) added in `create_app()` after CORS.
- [ ] **Step 4: Run** new tests and full suite.
- [ ] **Step 5: Commit** `feat(engine): per-launch token gate; remove picker agent`.

### Task 3: First-run setup, database import, remember-me, current login

**Files:**
- Modify: `src/cellquant/api/routers/auth.py`, `src/cellquant/auth/auth.py`, `src/cellquant/auth/database.py`, `src/cellquant/cli.py`
- Create: `src/cellquant/auth/current.py`, `tests/desktop/test_first_run.py`

**Interfaces:**
- `GET /api/v1/auth/setup-status` → `{"needs_setup": bool}` (true iff zero users). No auth.
- `POST /api/v1/auth/setup` body `{username, email, password}` → creates the first admin and returns the same shape as login. `409` if any user exists. Password minimum 8 characters (`422` otherwise).
- `POST /api/v1/auth/import-db` body `{"path": str}` → allowed only when zero users (`409` otherwise). Validates the file is SQLite with a `users` table having ≥1 row (`400 {"detail": "..."} ` otherwise), then copies `users`, `projects`, `activity_log` rows into the live database inside one transaction. Returns `{"users": n, "projects": n, "activity": n}`. Never replaces the live file.
- `cellquant import-db <path>` CLI: same function, prints the counts, exit code 1 with the message on failure.
- Login body gains optional `remember: bool = False`; `create_access_token(..., remember=False)` uses 480 minutes, or 30 days when true.
- `cellquant.auth.current`: `set_current_login(username: str | None)`, `get_current_login() -> str` (returns `"unknown"` if unset). Set on successful login/setup, cleared on logout. Used by Tasks 4 and 5 for "in use by *name*".

- [ ] **Step 1: Failing tests:**

```python
def test_setup_status_true_on_empty_db(): assert c.get(".../setup-status").json() == {"needs_setup": True}
def test_setup_creates_admin_then_closes():
    r = c.post(".../setup", json=ADMIN); assert r.status_code == 200 and r.json()["role"] == "admin"
    assert c.get(".../setup-status").json() == {"needs_setup": False}
    assert c.post(".../setup", json=ADMIN).status_code == 409
def test_setup_rejects_short_password(): assert c.post(".../setup", json={**ADMIN, "password": "short"}).status_code == 422
def test_import_db_copies_users_projects_activity(old_db):  # fixture builds a db with 2 users, 1 project, 3 log rows
    assert c.post(".../import-db", json={"path": str(old_db)}).json() == {"users": 2, "projects": 1, "activity": 3}
    assert c.post(".../login", json={"username": "alice", "password": "alice-pass"}).status_code == 200
def test_import_db_refused_when_users_exist(): ... == 409
def test_import_db_rejects_non_sqlite(tmp_path): ... == 400
def test_remember_extends_expiry():
    short = decode(login(remember=False)); long = decode(login(remember=True))
    assert long["exp"] - short["exp"] > 29 * 86400 - 480 * 60
def test_current_login_tracks_login_and_logout(): ...
```

- [ ] **Step 2: Run, expect failures.** **Step 3: Implement.** **Step 4: Run all.**
- [ ] **Step 5: Commit** `feat(auth): first-run admin setup, database import, remember-me`.

### Task 4: Machine-wide GPU queue

**Files:**
- Create: `src/cellquant/core/gpu_lock.py`, `tests/desktop/test_gpu_lock.py`
- Modify: `src/cellquant/tasks/queue.py`, GPU-using submit sites in `src/cellquant/api/routers/{segmentation,quantification,tracking,video,sabetagal,training,nellie}.py`, `pyproject.toml` (add `filelock>=3.13`)

**Interfaces:**
- `gpu_slot(login: str, task_type: str, *, on_wait: Callable[[dict], None] | None = None, is_cancelled: Callable[[], bool] | None = None, poll: float = 0.5) -> ContextManager[None]` — acquires an OS file lock on `paths.gpu_lock_path()` (`filelock.FileLock`), polling every `poll` seconds. While waiting, calls `on_wait(holder)` where `holder = read_holder()`. Raises `GpuWaitCancelled` if `is_cancelled()` turns true. On acquire writes `gpu.holder.json` = `{"login", "windows_user", "pid", "task_type", "since"}`; on release deletes it.
- `read_holder() -> dict | None` — returns the note, or `None` if the file is missing, unparsable, or the lock is currently free (a note with a free lock is stale and is ignored).
- `TaskQueue.submit(..., gpu: bool = False)` (keep the existing signature, add the keyword). When `gpu=True` the task function runs inside `gpu_slot(get_current_login(), task.task_type, on_wait=..., is_cancelled=...)`. While waiting: `task.status = "running"`, `task.stage = "waiting_gpu"`, `task.message = f"Waiting for GPU — in use by {holder['login']}"` and subscribers are notified. `GpuWaitCancelled` ends the task as `"cancelled"`.
- Every submit call for segmentation, quantification (it may run a nuclear Cellpose model), tracking, video, sabetagal, training and nellie passes `gpu=True`. When the request's own `use_gpu` parameter is false, pass `gpu=False`.
- `cellpose_engine.py` already frees GPU memory at task end (`clear_gpu_memory`); do not edit it. Confirm by reading that the engine object is not cached across tasks; if it is cached at module level, drop the cache reference at the end of each task in `worker.py` so VRAM is released before the lock is.

- [ ] **Step 1: Failing tests** (all against `CELLQUANT_DATA_DIR=tmp`):

```python
def test_slot_writes_and_clears_holder():
    with gpu_slot("alice", "segmentation"):
        h = read_holder(); assert h["login"] == "alice" and h["pid"] == os.getpid()
    assert read_holder() is None
def test_second_process_waits_then_runs():
    # child holds the slot for 1.5 s; parent records on_wait calls
    assert waits and waits[0]["login"] == "child-user" and elapsed >= 1.0
def test_cancel_while_waiting_raises(): with pytest.raises(GpuWaitCancelled): ...
def test_holder_killed_releases_lock():          # Review Focus 2
    child holds slot; child.kill(); t0 = time.time()
    with gpu_slot("bob", "x"): pass
    assert time.time() - t0 < 3 and read_holder() is None
def test_stale_holder_note_ignored(): write note by hand with lock free -> read_holder() is None
def test_queue_gpu_task_reports_waiting_stage():
    # child holds slot; submit(gpu=True); poll task -> stage == "waiting_gpu", "in use by child-user" in message
def test_queue_non_gpu_task_does_not_take_lock(): ...
```

- [ ] **Step 2–4: Run red, implement, run green + full suite.**
- [ ] **Step 5: Commit** `feat(engine): machine-wide GPU queue with wait and cancel`.

### Task 5: Project lock and read-only sessions

**Files:**
- Create: `src/cellquant/sessions/project_lock.py`, `src/cellquant/api/read_only.py`, `tests/desktop/test_project_lock.py`
- Modify: `src/cellquant/sessions/models.py` (fields), `src/cellquant/sessions/manager.py`, `src/cellquant/api/routers/experiments.py` (scan, set-output), `src/cellquant/api/schemas/` (`ScanResponse`), `src/cellquant/api/app.py`

**Interfaces:**
- `class ProjectLock: __init__(output_dir: Path)`, `acquire(login: str) -> bool` (non-blocking OS file lock on `<output_dir>/.cellquant.lock`, writes `<output_dir>/.cellquant.owner.json` = `{"login","windows_user","pid","since"}` on success), `owner() -> dict | None` (None when lock is free — stale note ignored), `release()`. The lock is held for the life of the session object and released on `delete_session`, on re-scan of a different folder by the same session, and at process exit.
- `Session` gains `read_only: bool = False`, `locked_by: str | None = None`, `_project_lock`.
- `ScanResponse` gains `read_only: bool`, `locked_by: str | None`. A scan of a folder whose `_output` is locked by another process succeeds, loads existing state, and returns `read_only=True, locked_by=<login>`. Re-scanning the same folder in the same engine reuses the held lock (never locks itself out).
- `install_read_only_guard(app)`: ASGI middleware — for any non-`GET`/`HEAD`/`OPTIONS` request whose path matches `/api/v1/<router>/{session_id}/...` with a known session that is `read_only`, return `423 {"detail": "Project is open read-only — in use by <login>"}`. Exempt: `/experiments/scan`, `/auth/*`, `/experiments/{id}/open-folder`, exports that only write to a user-chosen location are **not** exempt in phase 1 (keep it simple: all session mutations are blocked).
- Existing behaviour to pin with a test: scanning a folder whose `_output` already has `session.json` and masks restores them (the spec's "two windows see the same state after reload").

- [ ] **Step 1: Failing tests:**

```python
def test_first_opener_gets_lock(tmp_project): r = scan(c, tmp_project); assert r["read_only"] is False and r["locked_by"] is None
def test_second_process_opens_read_only(tmp_project):
    # child process acquires ProjectLock(out).acquire("alice") and sleeps
    r = scan(c, tmp_project); assert r["read_only"] is True and r["locked_by"] == "alice"
def test_read_only_blocks_mutation_allows_reads(...):
    assert c.put(f"/api/v1/masks/{sid}/{cond}/{base}/delete-cell", json={...}).status_code == 423
    assert "alice" in c.put(...).json()["detail"]
    assert c.get(f"/api/v1/experiments/{sid}").status_code == 200
def test_owner_killed_frees_project(tmp_project):       # Review Focus 2
    child.kill(); assert scan(c, tmp_project)["read_only"] is False
def test_rescan_same_folder_same_engine_stays_writable(tmp_project): ...
def test_rescan_restores_saved_masks(tmp_project_with_masks): ...
def test_folder_with_spaces_and_unicode(tmp_path): scan(c, tmp_path / "Saini Lab" / "β-gal plate 1")  # 200
```

- [ ] **Step 2–4: Red, implement, green + full suite.**
- [ ] **Step 5: Commit** `feat(engine): per-project lock with read-only second opener`.

### Task 6: Rust toolchain and Tauri scaffold

**Files:**
- Create: `desktop/package.json`, `desktop/src-tauri/{Cargo.toml,build.rs,tauri.conf.json,capabilities/default.json,icons/*}`, `desktop/src-tauri/src/{main.rs,lib.rs}`, `desktop/README.md`, `desktop/.gitignore`
- Modify: `frontend/package.json` (add `@tauri-apps/api`, `@tauri-apps/plugin-dialog`), `.gitignore`

**Interfaces:**
- Toolchain: install rustup (stable, `x86_64-pc-windows-msvc`, default profile) for the current user if `cargo` is absent. Tauri CLI comes from npm (`@tauri-apps/cli` in `desktop/package.json`), not `cargo install`.
- `tauri.conf.json`: `productName` "CellQuant", `identifier` "in.ac.iisc.sainilab.cellquant", `version` from `pyproject.toml` (3.1.0), `build.frontendDist` "../../frontend/build", `build.devUrl` "http://localhost:5173", `beforeDevCommand`/`beforeBuildCommand` running the frontend's `npm run dev`/`npm run build` with `--prefix ../frontend`. One window: label "main", title "CellQuant", 1440×900, min 1100×700, `dragDropEnabled: true`. `app.security.csp`: `null` in phase 1 (the legacy ImageJ.JS iframe needs `https://ij.imjoy.io`; a strict CSP arrives with phase 2).
- Plugins registered in `lib.rs`: `tauri-plugin-single-instance` (second launch focuses the existing window), `tauri-plugin-dialog`.
- Capabilities: `core:default`, `dialog:allow-open`, window `core:window:allow-set-focus`, `core:webview:default`, plus custom commands added in later tasks.
- Produces: `cd desktop && npm run tauri dev` opens the frontend in a native window; `npm run tauri build -- --debug --no-bundle` produces `desktop/src-tauri/target/debug/cellquant-desktop.exe`.
- Icon: generate the icon set from the existing frontend favicon/logo with `npm run tauri icon <png>`; if no ≥512 px source exists, render one from the favicon SVG.

- [ ] **Step 1:** Install toolchain; record `rustc --version` and `cargo --version` in `desktop/README.md` under "Building".
- [ ] **Step 2:** Scaffold the files above (hand-written, not `create-tauri-app`, so nothing template-ish is left behind).
- [ ] **Step 3: Write a Rust test** in `lib.rs`: `fn config_points_at_frontend_build()` parses `tauri.conf.json` and asserts `frontendDist == "../../frontend/build"` and window label `"main"`.
- [ ] **Step 4: Verify:** `cd frontend && npm ci && npm run build`; `cd ../desktop && npm install && cd src-tauri && cargo test && cd .. && npm run tauri build -- --debug --no-bundle` — expect exit 0 and the exe to exist.
- [ ] **Step 5: Commit** `feat(desktop): Tauri shell scaffold`.

### Task 7: Engine supervisor

**Files:**
- Create: `desktop/src-tauri/src/engine.rs`, `desktop/src-tauri/tests/engine_supervisor.rs`, `desktop/src-tauri/tests/fixtures/fake_engine.py`
- Modify: `desktop/src-tauri/src/lib.rs`, `Cargo.toml` (`tokio`, `reqwest` with `rustls-tls` default-features off, `rand`, `serde`, `windows` crate features for Job Objects, `chrono`), `capabilities/default.json`

**Interfaces:**
- `pub struct EngineSpec { pub python: PathBuf, pub args: Vec<String>, pub cwd: Option<PathBuf>, pub env: Vec<(String, String)> }`
- `pub fn resolve_engine(exe_dir: &Path) -> Result<EngineSpec, EngineError>` — in order: `<exe_dir>\engine\python.exe` (installed layout, args `["-m","cellquant.cli","serve"]`); env `CELLQUANT_DEV_PYTHON` (dev; also sets `PYTHONPATH` from env `CELLQUANT_DEV_SRC` if present); otherwise `EngineError::NotFound` whose message names both locations.
- `pub enum EngineState { Starting, Ready, Failed }` and `#[derive(Serialize, Clone)] pub struct EngineInfo { pub state: EngineState, pub base_url: String, pub token: String, pub error: Option<String>, pub log_path: String }`
- `pub struct Supervisor`; `Supervisor::start(spec: EngineSpec, data_dir: PathBuf, on_change: impl Fn(EngineInfo) + Send + Sync + 'static) -> Arc<Supervisor>`; `info(&self) -> EngineInfo`; `restart(&self)`; `shutdown(&self)`.
- Behaviour:
  - Port: bind `127.0.0.1:0`, read the port, drop the listener, pass `--host 127.0.0.1 --port <p> --no-browser`.
  - Token: 32 random bytes, hex; passed as env `CELLQUANT_LAUNCH_TOKEN`. Also sets `CELLQUANT_DATA_DIR`, `CELLPOSE_LOCAL_MODELS_PATH=<data_dir>\models`, `PYTHONUNBUFFERED=1`, `PYTHONIOENCODING=utf-8`.
  - Spawn with `CREATE_NO_WINDOW`; stdout+stderr appended to `<data_dir>\logs\engine-<windows user>-<YYYYMMDD>.log`.
  - The child is assigned to a Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, the handle owned by the supervisor, so the engine dies if the app dies for any reason.
  - Readiness: poll `GET {base_url}/api/health` every 200 ms; `Ready` on 200; `Failed` with the last 20 log lines as `error` if the process exits first or 60 s pass.
  - If a `Ready` engine exits unexpectedly: restart once automatically (new port, same token); a second unexpected exit within 60 s → `Failed`.
- Tauri commands: `engine_info() -> EngineInfo`, `engine_restart()`, `open_engine_log()` (opens the log in the default text viewer). Event `engine://state` carries `EngineInfo` on every change. The window is created and shown **before** the supervisor starts, so the UI paints while Python boots.
- `fake_engine.py`: stdlib-only HTTP server taking the same `--host/--port/--no-browser` flags, serving `/api/health`; honours env `FAKE_DELAY`, `FAKE_EXIT_CODE` (exit immediately printing "boom"), `FAKE_DIE_AFTER` seconds.

- [ ] **Step 1: Failing integration tests** (`tests/engine_supervisor.rs`, run with the system/venv Python found via env `CELLQUANT_TEST_PYTHON`):

```rust
#[test] fn becomes_ready_and_health_answers()        // state Ready; GET base_url/api/health == 200
#[test] fn failed_start_reports_log_tail()           // FAKE_EXIT_CODE=3 -> Failed, error contains "boom"   (Review Focus 1)
#[test] fn missing_python_is_not_found_error()       // resolve_engine on empty dir, no env -> NotFound naming "engine\\python.exe"
#[test] fn unexpected_exit_restarts_once()           // FAKE_DIE_AFTER=1 -> Ready, then Ready again on a different port
#[test] fn shutdown_kills_child()                    // pid no longer exists within 2 s
#[test] fn dropping_job_handle_kills_child()         // simulate app death: drop Supervisor without shutdown() -> pid gone   (Review Focus 5)
#[test] fn works_from_path_with_spaces()             // copy fake_engine.py under "tmp/Program Files/Cell Quant/" and run from there
#[test] fn token_is_64_hex_and_passed_to_child()     // fake engine echoes env at /api/health?echo=1
```

- [ ] **Step 2: Run** `cargo test --test engine_supervisor` — red.
- [ ] **Step 3: Implement** `engine.rs`; wire into `lib.rs` `setup` (resolve from `current_exe().parent()`; `data_dir` = env `CELLQUANT_DATA_DIR` or `%ProgramData%\CellQuant`); call `shutdown()` on `RunEvent::Exit`.
- [ ] **Step 4: Green**, then a real-engine check: `CELLQUANT_DEV_PYTHON=<repo>\.venv\Scripts\python.exe CELLQUANT_DEV_SRC=<repo>\cellquant-v3\src CELLQUANT_DATA_DIR=<tmp> npm run tauri dev` and confirm in the log file that uvicorn started and `/api/health` answered.
- [ ] **Step 5: Commit** `feat(desktop): engine supervisor with job object, health and restart`.

### Task 8: Frontend talks to the supervised engine

**Files:**
- Create: `frontend/src/lib/api/base.ts`, `frontend/src/lib/api/base.test.ts`, `frontend/src/lib/components/ui/EngineGate.svelte`, `frontend/vitest.config.ts`
- Modify: `frontend/package.json` (vitest, `"test": "vitest run"`), `frontend/src/lib/api/client.ts`, `frontend/src/lib/api/websocket.ts`, `frontend/src/lib/components/viewer/ImageJViewer.svelte`, `frontend/src/routes/nellie/+page.svelte`, `frontend/src/routes/+layout.svelte`, `frontend/vite.config.ts` (drop the `imjoy-core` proxy assumptions only if they break), every other file containing a literal `/api/v1` or `window.location.host`

**Interfaces:**
- `base.ts` exports:
  - `isDesktop(): boolean` — `'__TAURI_INTERNALS__' in window`.
  - `type EngineInfo = { state: 'Starting' | 'Ready' | 'Failed'; base_url: string; token: string; error: string | null; log_path: string }`
  - `engine: Readable<EngineInfo>` — desktop: seeded from `invoke('engine_info')` and updated from the `engine://state` event. Browser dev: constant `{ state: 'Ready', base_url: '', token: '', ... }`.
  - `apiUrl(path: string): string` — `path` starts with `/` and is relative to `/api/v1`; returns `${base_url}/api/v1${path}` with `lt=<token>` appended (respecting an existing query string) when a token exists. Used for every `<img src>`, download link, tile URL and iframe URL.
  - `wsUrl(path: string): string` — same, with `ws://`/`wss://` (browser dev derives from `window.location`).
  - `launchHeaders(): Record<string, string>` — `{ 'X-CellQuant-Launch': token }` or `{}`.
  - `whenReady(): Promise<void>`.
- `client.ts` `request()` builds its URL with `apiUrl` semantics minus the query token (it sends `launchHeaders()` instead) and awaits `whenReady()` first. `BASE` is removed.
- `EngineGate.svelte` wraps the app in `+layout.svelte`: `Starting` → the login/app chrome renders immediately with a slim "Starting analysis engine…" bar and inputs that need the engine disabled; `Failed` → a centred panel with the error text, buttons **Retry** (`invoke('engine_restart')`) and **Show log** (`invoke('open_engine_log')`); `Ready` → children.
- Rule enforced by test: no literal `/api/v1` and no `window.location.host`/`hostname` outside `base.ts`.

- [ ] **Step 1: Failing unit tests** (`base.test.ts`, vitest, jsdom):

```ts
it('apiUrl is relative with no engine', () => expect(apiUrl('/auth/me')).toBe('/api/v1/auth/me'))
it('apiUrl adds base and token', () => { setEngineForTest(READY); expect(apiUrl('/images/x.png')).toBe('http://127.0.0.1:5123/api/v1/images/x.png?lt=abc') })
it('apiUrl keeps existing query', () => expect(apiUrl('/r?ch=w1')).toBe('http://127.0.0.1:5123/api/v1/r?ch=w1&lt=abc'))
it('wsUrl switches scheme', () => expect(wsUrl('/ws/s1')).toBe('ws://127.0.0.1:5123/api/v1/ws/s1?lt=abc'))
it('launchHeaders carries the token', () => expect(launchHeaders()).toEqual({ 'X-CellQuant-Launch': 'abc' }))
it('no stray API literals', () => { /* glob src/**/*.{ts,svelte} except base.ts & tests; expect no match for /['"`]\/api\/v1/ or /window\.location\.(host|hostname)/ */ })
```

- [ ] **Step 2: Red.** **Step 3: Implement**, converting every call site. **Step 4:** `npm run test`, `npm run check`, `npm run build` all pass; then `npm run tauri dev` with the dev env from Task 7 and confirm manually via the log that the login screen reaches the engine (`POST /api/v1/auth/login` appears in the engine log after an attempt).
- [ ] **Step 5: Commit** `feat(frontend): route all engine traffic through base.ts; engine gate`.

### Task 9: Native folder dialog and drag-and-drop

**Files:**
- Create: `frontend/src/lib/desktop.ts`, `frontend/src/lib/desktop.test.ts`
- Modify: `frontend/src/lib/api/client.ts` (`browseFolder`), `frontend/src/routes/experiment/+page.svelte`, `frontend/src/routes/+layout.svelte`, any other caller of `browseFolder`/`FolderPicker` (grep), `src/cellquant/api/routers/experiments.py` (remove `/list-dir` if unused), `desktop/src-tauri/capabilities/default.json`
- Delete: `frontend/src/lib/components/ui/FolderPicker.svelte` if no remaining importer

**Interfaces:**
- `pickFolder(opts?: { title?: string; defaultPath?: string }): Promise<string | null>` — desktop: `open({ directory: true, multiple: false, title })` from `@tauri-apps/plugin-dialog`. Browser dev: `window.prompt('Folder path')`.
- `pickFile(opts: { title?: string; filters?: { name: string; extensions: string[] }[] }): Promise<string | null>`.
- `onFolderDropped(handler: (path: string) => void): () => void` — desktop: `getCurrentWebview().onDragDropEvent`; calls the handler for the first dropped path on `drop`; returns an unlisten function. A dropped **file** resolves to its parent folder.
- `browseFolder()` in `client.ts` becomes a re-export of `pickFolder` (same `Promise<string | null>` contract, so callers do not change).
- Layout: a folder dropped anywhere while logged in navigates to `/experiment` and starts a scan of that folder via the existing scan flow (expose the experiment page's scan as a store action if it is currently page-local). While a drag hovers, show a full-window "Drop a folder to open it" overlay.
- Every other "choose a path" control in the app (output folder, calibration frames, model file, export destination — find them by grepping for text inputs bound to path fields) gets a Browse button using `pickFolder`/`pickFile`.

- [ ] **Step 1: Failing tests** (mock `@tauri-apps/plugin-dialog` and `@tauri-apps/api/webview`):

```ts
it('pickFolder returns the chosen path', ...)            // 'C:\\Users\\Saini Lab\\β-gal plate 1'
it('pickFolder returns null on cancel', ...)
it('dropped file resolves to its parent folder', ...)    // 'D:\\data\\run 1\\img.tif' -> 'D:\\data\\run 1'
it('drop handler ignores hover events', ...)
```

- [ ] **Step 2–4: Red, implement, green** (`npm run test && npm run check && npm run build`; Python suite still green after removing `/list-dir`).
- [ ] **Step 5: Commit** `feat(desktop): native folder dialogs and drag-and-drop`.

### Task 10: Login for a shared Windows account

**Files:**
- Create: `desktop/src-tauri/src/credentials.rs`
- Modify: `desktop/src-tauri/src/lib.rs`, `Cargo.toml` (`keyring` with `windows-native`), `capabilities/default.json`, `frontend/src/lib/stores/auth.ts`, `frontend/src/lib/desktop.ts`, `frontend/src/lib/api/client.ts` (login `remember`, setup, import), `frontend/src/routes/login/+page.svelte`, `frontend/src/lib/components/layout/Header.svelte`, `frontend/src/lib/stores/auth.test.ts` (new)

**Interfaces:**
- Rust commands (service name `"CellQuant"`, account `"session"`): `cred_save(token: String, username: String) -> Result<(), String>`, `cred_load() -> Option<{ token, username }>`, `cred_clear() -> Result<(), String>`.
- `auth.ts`: the token lives **in memory only** by default (no `localStorage`, no `sessionStorage`); `setToken(t, { remember, username })` calls `cred_save` only when `remember` is true; `clearAuth()` always calls `cred_clear`. On startup, after the engine is `Ready`: `cred_load()` → validate with `getMe()` → signed in, or `cred_clear()` on 401. Any leftover `localStorage['cellquant_token']` is deleted on startup. `client.ts` reads the token from the store, not `localStorage`.
- Login page: "Stay signed in on this Windows account" checkbox, unchecked by default, with helper text "Leave off if other people use this Windows account." When `GET /auth/setup-status` says `needs_setup`, the page shows "Create the administrator account" (username, email, password, confirm) and a secondary action "Import accounts from the previous CellQuant…" → `pickFile` filtered to `*.db` → `POST /auth/import-db` → shows "Imported N users, N projects" and returns to the sign-in form.
- Header: a user chip (initial + username) opening a menu with **Switch user** (clears auth and credential, goes to `/login`, keeps the app and engine running) and **Sign out** (same in phase 1). `beforeunload` confirmation is removed in desktop mode.

- [ ] **Step 1: Failing tests:**

```ts
it('token is not persisted without remember', () => { setToken('t', { remember: false, username: 'a' }); expect(localStorage.length).toBe(0); expect(invoke).not.toHaveBeenCalledWith('cred_save', expect.anything()) })   // Review Focus 4
it('remember saves to the credential store', ...)
it('clearAuth always clears the credential', ...)
it('startup removes a legacy localStorage token', ...)
it('startup with a rejected stored credential clears it and stays signed out', ...)
```
```rust
#[test] fn save_load_clear_roundtrip()   // uses service "CellQuant-test"; load after clear == None
```

- [ ] **Step 2–4: Red, implement, green.**
- [ ] **Step 5: Commit** `feat(desktop): shared-account login, first-run setup, switch user`.

### Task 11: Surface read-only projects and GPU waiting

**Files:**
- Modify: `frontend/src/lib/api/types.ts` (`ScanResponse.read_only`, `locked_by`; task `stage`), `frontend/src/lib/stores/experiment.ts`, `frontend/src/lib/api/client.ts` (423 handling), `frontend/src/routes/+layout.svelte`, the shared progress component under `frontend/src/lib/components/progress/`
- Create: `frontend/src/lib/components/ui/ReadOnlyBanner.svelte`, `frontend/src/lib/api/client.test.ts`

**Interfaces:**
- Store `projectAccess: Readable<{ readOnly: boolean; lockedBy: string | null }>` set from every scan response.
- `ReadOnlyBanner` (rendered under the header on every page when `readOnly`): "Read-only — this project is open in another CellQuant window (**{lockedBy}**). You can look, but changes are disabled." with a **Try again** button that re-scans the same folder.
- `request()` turns a `423` into `ApiError` with `status 423` and the server's `detail` as message; the layout shows it as a toast instead of an unhandled rejection.
- Progress component: when `stage === 'waiting_gpu'`, show the task `message` verbatim ("Waiting for GPU — in use by alice"), an indeterminate bar, and the existing Cancel control (add one wired to the existing cancel endpoint if the component has none; grep `cancel` in `client.ts`).

- [ ] **Step 1: Failing tests:** `request` rejects with `ApiError(423, 'Project is open read-only — in use by alice')`; `projectAccess` updates from a scan response with `read_only: true`.
- [ ] **Step 2–4: Red, implement, green** (`npm run test && npm run check && npm run build`).
- [ ] **Step 5: Commit** `feat(frontend): read-only banner and GPU waiting state`.

### Task 12: Relocatable engine package

**Files:**
- Create: `scripts/build-engine.ps1`, `scripts/engine-requirements.txt`, `tests/desktop/test_engine_package.py`
- Modify: `.gitignore` (`dist/`)

**Interfaces:**
- `scripts/engine-requirements.txt`: exact pins (`==`) for every package the engine needs, produced from the working `.venv` (`uv pip freeze --python ..\.venv`), minus dev-only packages (pytest*, napari, pyqt5, ipython, jupyter*). Torch stays at the `.venv`'s CUDA build with its `--extra-index-url` line.
- `scripts/build-engine.ps1 [-OutDir dist\engine] [-Zip]`:
  1. `uv python install 3.12`, locate it with `uv python find 3.12`, copy that whole standalone Python directory to `OutDir` (so `OutDir\python.exe` exists).
  2. `uv pip install --python OutDir\python.exe --break-system-packages -r scripts\engine-requirements.txt`, then build the `cellquant` wheel from `cellquant-v3/` and install it the same way (not editable).
  3. Copy Cellpose-SAM weights into `dist\models\` (from `%USERPROFILE%\.cellpose\models\`, downloading through the freshly built engine if absent).
  4. Smoke test (below). With `-Zip`: `tar -a -c -f dist\cellquant-engine.zip -C dist engine models`.
- The result must not depend on any system Python, the repo, or its own absolute location.

- [ ] **Step 1: Write the test** (`@pytest.mark.slow`, skipped unless `dist/engine/python.exe` exists):

```python
def test_engine_runs_from_moved_location(tmp_path):
    moved = tmp_path / "Program Files" / "CellQuant" / "engine"; shutil.copytree(ENGINE, moved)   # or junction if copy is too slow
    env = {"SystemRoot": os.environ["SystemRoot"], "CELLQUANT_DATA_DIR": str(tmp_path / "data")}   # deliberately no PATH/PYTHONPATH
    out = subprocess.run([moved / "python.exe", "-c",
        "import cellquant, torch, cellpose; print(cellquant.__version__, torch.cuda.is_available())"], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.split()[1] == "True"
def test_engine_serves_health_from_moved_location(tmp_path): ...  # start `-m cellquant.cli serve --port <free> --no-browser`, GET /api/health == 200, kill
def test_no_repo_paths_baked_in(): assert not any(b"D:\\\\Users\\\\adb" in p.read_bytes() or b"D:/Users/adb" in p.read_bytes() for p in ENGINE.rglob("*.pth"))
```

- [ ] **Step 2:** Write `engine-requirements.txt` and `build-engine.ps1`; run it; run `pytest tests/desktop/test_engine_package.py -m slow -q` — expect pass.
- [ ] **Step 3: Commit** `build(desktop): relocatable engine package`.

### Task 13: Per-machine installer

**Files:**
- Create: `desktop/src-tauri/nsis/hooks.nsh`, `scripts/build-desktop.ps1`, `desktop/INSTALL.md`
- Modify: `desktop/src-tauri/tauri.conf.json` (`bundle`)

**Interfaces:**
- `bundle`: `targets: ["nsis"]`, `windows.nsis.installMode: "perMachine"`, `windows.nsis.installerHooks: "nsis/hooks.nsh"`, `windows.webviewInstallMode: { "type": "offlineInstaller" }`, publisher "Saini Lab, IISc", start-menu folder "CellQuant".
- `hooks.nsh`:
  - `NSIS_HOOK_PREINSTALL`: require `$EXEDIR\cellquant-engine.zip`; if missing, message box "cellquant-engine.zip must be in the same folder as this installer." and `Abort`.
  - `NSIS_HOOK_POSTINSTALL`: remove any old `$INSTDIR\engine`; `tar -xf "$EXEDIR\cellquant-engine.zip" -C "$INSTDIR"` (creates `engine\` and `models\`); create `C:\ProgramData\CellQuant\{models,logs}`; copy `$INSTDIR\models\*` into `ProgramData\CellQuant\models` without overwriting existing files; `icacls "C:\ProgramData\CellQuant" /grant *S-1-5-32-545:(OI)(CI)M /T` (local Users: modify). Abort with the tar exit code shown if extraction fails.
  - `NSIS_HOOK_POSTUNINSTALL`: remove `$INSTDIR\engine` and `$INSTDIR\models`; never touch `C:\ProgramData\CellQuant`.
- `scripts/build-desktop.ps1`: frontend `npm ci && npm run build` → `build-engine.ps1 -Zip` (skippable with `-SkipEngine` when the zip exists) → `npm run tauri build` → collect `dist\CellQuant-Setup-<version>.exe` and `dist\cellquant-engine.zip` side by side, print both paths and sizes.
- `INSTALL.md` (for the lab admin, plain language): copy both files to the machine, right-click → Run as administrator, first launch creates the admin account or imports the old database (with the `docker cp` command to get `cellquant.db` out of the old container), how to update (run the new installer over the top), what uninstall leaves behind.

- [ ] **Step 1:** Write hooks, config, script, doc.
- [ ] **Step 2: Verify the build:** `scripts\build-desktop.ps1 -SkipEngine` exits 0 and both artefacts exist.
- [ ] **Step 3: Verify the hook logic without admin:** a PowerShell test `scripts\test-installer-layout.ps1` that extracts the setup exe with 7-Zip if available (else skips) and asserts `CellQuant.exe` is present, and separately runs the exact `tar -xf` command against the zip into a temp dir with a space in its name, asserting `engine\python.exe` and `models\` exist.
- [ ] **Step 4: Commit** `build(desktop): per-machine NSIS installer`.

The real install (needs administrator rights and writes to `Program Files`) is run by the user, not by an agent.

### Task 14: Regression baseline and end-to-end smoke test

**Files:**
- Create: `scripts/baseline.py`, `tests/desktop/test_baseline_regression.py`, `tests/desktop/test_desktop_smoke.py`, `tests/fixtures/baseline/README.md`

**Interfaces:**
- `scripts/baseline.py capture --url <engine url> [--user U --password P] [--launch-token T] --folder <path as the engine sees it> --out tests/fixtures/baseline/<name>`: logs in, scans, configures channels with the app's defaults for that folder, runs segmentation then quantification with default parameters, waits on the task endpoints, and saves per image `masks/<condition>/<base>.npy`, plus `results.parquet`, plus `params.json` (every parameter sent, engine version, torch version).
- `scripts/baseline.py compare --baseline <dir> --candidate <dir>` → JSON report; exit 1 on failure. Checks:
  - **Quantification identity (G7):** re-run quantification in-process on the **baseline masks** with `params.json`; every numeric column equals the baseline `results.parquet` exactly (`pandas.testing.assert_frame_equal(check_exact=True)`).
  - **Segmentation tolerance:** per image, cell count within ±2% (minimum ±1) and mean best-match IoU ≥ 0.90 between baseline and candidate masks.
- `test_baseline_regression.py`: skipped with a clear reason when `tests/fixtures/baseline/` holds no capture; otherwise runs `compare` for the identity check (no GPU needed) and, marked `slow`, the segmentation tolerance check.
- `test_desktop_smoke.py` (`slow`, skipped unless `desktop/src-tauri/target/debug/cellquant-desktop.exe` exists): launches the debug exe with `CELLQUANT_DATA_DIR=<tmp>`, the dev engine env, and `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--remote-debugging-port=<free>`; connects with Playwright over CDP; asserts: window title "CellQuant"; the admin-setup form appears; creating an admin lands on the app shell; the engine log exists under `<tmp>/logs`; after killing the exe the engine PID is gone within 3 s.

- [ ] **Step 1:** Write `baseline.py` and both tests.
- [ ] **Step 2:** Document the capture command in `tests/fixtures/baseline/README.md`. The spec's reference is the live Docker app, and capturing from it needs a CellQuant login, so the capture itself is run by the supervisor with the user; until a capture is committed the regression tests skip. Do not capture a baseline from the Windows `.venv` engine and present it as the reference.
- [ ] **Step 3:** Run `pytest tests/desktop/test_desktop_smoke.py -m slow -q` against the debug build — expect pass.
- [ ] **Step 4: Commit** `test(desktop): regression baseline tooling and end-to-end smoke test`.

---

## Execution order

Tasks 1 → 2 → 3 → 4 → 5 touch overlapping Python files and run in that order. Task 6 → 7 are independent of them. Task 8 needs 2 and 7; 9, 10, 11 need 8 (10 also needs 3; 11 needs 4 and 5). Task 12 needs 1–5; 13 needs 6–12; 14 needs 13's debug build path from 6–10.

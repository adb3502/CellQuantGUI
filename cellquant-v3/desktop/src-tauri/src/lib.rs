pub mod credentials;
pub mod editor;
pub mod engine;
pub mod export;
pub mod status;
pub mod window;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use engine::{
    engine_log_dir, engine_log_path, resolve_engine, EngineError, EngineInfo, EngineState,
    Supervisor,
};
use tauri::{AppHandle, Emitter, Manager, RunEvent, State};
use windows::core::{w, HSTRING, PCWSTR};
use windows::Win32::UI::Shell::ShellExecuteW;
use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

/// Label of the single application window (see `tauri.conf.json`).
const MAIN_WINDOW: &str = "main";

/// Event carrying an [`EngineInfo`] on every engine state change.
const ENGINE_STATE_EVENT: &str = "engine://state";

/// The app's engine, once `setup` has decided how to run it.
#[derive(Default)]
struct EngineHost(Mutex<Option<Engine>>);

enum Engine {
    Supervised(Arc<Supervisor>),
    /// No engine could be found; the info explains why.
    Unavailable(EngineInfo),
}

impl EngineHost {
    fn info(&self) -> EngineInfo {
        match &*self.0.lock().unwrap_or_else(|e| e.into_inner()) {
            Some(Engine::Supervised(supervisor)) => supervisor.info(),
            Some(Engine::Unavailable(info)) => info.clone(),
            None => EngineInfo {
                state: EngineState::Starting,
                base_url: String::new(),
                token: String::new(),
                error: None,
                log_path: String::new(),
            },
        }
    }

    fn supervisor(&self) -> Option<Arc<Supervisor>> {
        match &*self.0.lock().unwrap_or_else(|e| e.into_inner()) {
            Some(Engine::Supervised(supervisor)) => Some(Arc::clone(supervisor)),
            _ => None,
        }
    }

    /// Restart the supervised engine. If there is none yet (first start) or
    /// it was not found, (re)launch it with `launch`.
    fn restart_or_launch(&self, launch: impl FnOnce() -> Engine) {
        let mut engine = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match &*engine {
            Some(Engine::Supervised(supervisor)) => supervisor.restart(),
            Some(Engine::Unavailable(_)) | None => *engine = Some(launch()),
        }
    }
}

#[tauri::command]
fn engine_info(host: State<'_, EngineHost>) -> EngineInfo {
    host.info()
}

#[tauri::command]
fn engine_restart(app: AppHandle, host: State<'_, EngineHost>) {
    host.restart_or_launch(|| launch_engine(&app));
}

/// Open the engine log in the user's default viewer for `.log` files.
#[tauri::command]
fn open_engine_log(host: State<'_, EngineHost>) -> Result<(), String> {
    let log_path = host.info().log_path;
    if log_path.is_empty() || !Path::new(&log_path).is_file() {
        return Err("The engine log does not exist yet.".into());
    }
    open_in_default_viewer(Path::new(&log_path))
}

/// What a dropped path is, so the frontend can open a file's folder instead.
/// The webview cannot stat paths itself.
///
/// Async so the filesystem call runs on a worker thread: a dead mapped drive or
/// UNC share can block for the network timeout, and must not freeze the window.
#[tauri::command]
async fn path_kind(path: String) -> &'static str {
    tauri::async_runtime::spawn_blocking(move || kind_of(Path::new(&path)))
        .await
        .unwrap_or("missing")
}

fn kind_of(path: &Path) -> &'static str {
    match std::fs::metadata(path) {
        Ok(m) if m.is_dir() => "dir",
        Ok(_) => "file",
        Err(_) => "missing",
    }
}

fn open_in_default_viewer(path: &Path) -> Result<(), String> {
    let file = HSTRING::from(path.as_os_str());
    // SAFETY: all strings outlive the call.
    let result = unsafe {
        ShellExecuteW(None, w!("open"), &file, PCWSTR::null(), PCWSTR::null(), SW_SHOWNORMAL)
    };
    // ShellExecuteW reports success with a value greater than 32.
    if result.0 as isize > 32 {
        return Ok(());
    }
    // No viewer is associated with .log files: fall back to Notepad.
    std::process::Command::new("notepad.exe")
        .arg(path)
        .spawn()
        .map(drop)
        .map_err(|e| format!("Could not open {}: {e}", path.display()))
}

/// Shared data directory: `CELLQUANT_DATA_DIR`, else `%ProgramData%\CellQuant`.
fn data_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("CELLQUANT_DATA_DIR").filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
    }
    let program_data = std::env::var_os("ProgramData")
        .filter(|d| !d.is_empty())
        .unwrap_or_else(|| r"C:\ProgramData".into());
    PathBuf::from(program_data).join("CellQuant")
}

fn exe_dir() -> Result<PathBuf, EngineError> {
    let exe = std::env::current_exe()
        .map_err(|e| EngineError::NotFound(format!("cannot locate CellQuant itself: {e}")))?;
    exe.parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| EngineError::NotFound(format!("{} has no parent directory", exe.display())))
}

/// Find the engine and start supervising it, reporting state as events.
/// When it cannot be found, report `Failed` with the reason.
fn launch_engine(app: &AppHandle) -> Engine {
    match exe_dir().and_then(|dir| resolve_engine(&dir)) {
        Ok(spec) => {
            let events = app.clone();
            Engine::Supervised(Supervisor::start(spec, data_dir(), move |info| {
                let _ = events.emit(ENGINE_STATE_EVENT, info);
            }))
        }
        Err(err) => {
            let info = EngineInfo {
                state: EngineState::Failed,
                base_url: String::new(),
                token: String::new(),
                error: Some(err.to_string()),
                log_path: engine_log_path(&engine_log_dir()).display().to_string(),
            };
            let _ = app.emit(ENGINE_STATE_EVENT, info.clone());
            Engine::Unavailable(info)
        }
    }
}

/// The ROI editor's stores. Its engine calls use whatever address and token
/// the supervisor reports at the time; its events go to the webview.
fn editor_host(app: &AppHandle) -> editor::EditorHost {
    let engine_app = app.clone();
    let engine = editor::engine_api::HttpEngine::new(Arc::new(move || engine_app.state::<EngineHost>().info()));
    let events = app.clone();
    editor::EditorHost::new(
        Arc::new(engine),
        Arc::new(editor::labels::MemBudget::from_env()),
        Arc::new(move |name: &str, payload| {
            let _ = events.emit(name, payload);
        }),
    )
}

/// The native dialog Fiji's program is chosen in, opened by Rust (never by
/// the webview), over the main window.
fn fiji_dialog(app: &AppHandle) -> editor::fiji_trust::Dialog {
    use tauri_plugin_dialog::DialogExt;
    let app = app.clone();
    Arc::new(move |req: &editor::fiji_trust::DialogRequest| {
        let mut dialog = app.dialog().file().set_title(&req.title).add_filter("Fiji or ImageJ program", &["exe"]);
        if let Some(dir) = &req.start_dir {
            dialog = dialog.set_directory(dir);
        }
        if let Some(window) = app.get_webview_window(MAIN_WINDOW) {
            dialog = dialog.set_parent(&window);
        }
        dialog.blocking_pick_file().and_then(|f| f.into_path().ok())
    })
}

/// Build and run the Tauri application.
pub fn run() {
    tauri::Builder::default()
        // A second launch focuses the existing window instead of starting another app.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window(MAIN_WINDOW) {
                let _ = window.unminimize();
                let _ = window.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        // Size, position and maximised state per Windows user; never visibility or
        // decorations (the window stays hidden until the shell has painted).
        .plugin(
            tauri_plugin_window_state::Builder::default()
                .with_state_flags(
                    tauri_plugin_window_state::StateFlags::SIZE
                        | tauri_plugin_window_state::StateFlags::POSITION
                        | tauri_plugin_window_state::StateFlags::MAXIMIZED,
                )
                .build(),
        )
        .manage(EngineHost::default())
        .manage(export::ExportTokens::default())
        .invoke_handler(tauri::generate_handler![
            engine_info,
            engine_restart,
            open_engine_log,
            path_kind,
            credentials::cred_save,
            credentials::cred_load,
            credentials::cred_clear,
            editor::editor_open,
            editor::editor_tiles,
            editor::editor_cells,
            editor::editor_pick,
            editor::editor_ids_in_rect,
            editor::editor_close,
            editor::editor_mem_stats,
            editor::editor_edit,
            editor::editor_undo,
            editor::editor_redo,
            editor::editor_save,
            editor::editor_resolve_conflict,
            editor::editor_flush_all,
            editor::editor_has_unsaved,
            editor::editor_close_all,
            editor::editor_end_stroke,
            editor::editor_run_op,
            editor::editor_close_session,
            editor::editor_undo_recovery,
            editor::editor_preview_import,
            editor::editor_import_rois,
            editor::editor_open_in_fiji,
            editor::editor_choose_fiji,
            editor::editor_fiji_status,
            window::window_ready,
            window::show_snap_layouts,
            status::notify_job,
            export::export_choose,
            export::export_write,
            export::export_reveal
        ])
        .setup(|app| {
            // Before the window shows, so no editor command can find it missing.
            let editor = editor_host(app.handle());
            editor.set_fiji_dialog(fiji_dialog(app.handle()));
            editor.start_autosave();
            app.manage(editor);
            // The window shows once the shell has painted (window_ready), or after a
            // fallback delay; Python takes a while to boot, so start it right away.
            if let Some(window) = app.get_webview_window(MAIN_WINDOW) {
                window::setup_main_window(&window);
            }
            let handle = app.handle();
            app.state::<EngineHost>().restart_or_launch(|| launch_engine(handle));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building CellQuant")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                if let Some(supervisor) = app.state::<EngineHost>().supervisor() {
                    supervisor.shutdown();
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_points_at_frontend_build() {
        let raw = include_str!("../tauri.conf.json");
        let conf: serde_json::Value = serde_json::from_str(raw).expect("valid tauri.conf.json");
        assert_eq!(conf["build"]["frontendDist"], "../../frontend/build");
        assert_eq!(conf["app"]["windows"][0]["label"], "main");
    }

    #[test]
    fn capabilities_allow_the_engine_commands() {
        let raw = include_str!("../capabilities/default.json");
        let caps: serde_json::Value = serde_json::from_str(raw).expect("valid capability file");
        let permissions = caps["permissions"].as_array().expect("permissions list");
        for command in ["allow-engine-info", "allow-engine-restart", "allow-open-engine-log", "allow-path-kind", "allow-cred-save", "allow-cred-load", "allow-cred-clear", "core:window:allow-destroy"] {
            assert!(permissions.iter().any(|p| p == command), "missing {command}");
        }
    }

    #[test]
    fn path_kind_tells_folders_files_and_missing_paths_apart() {
        let root = std::env::temp_dir().join(format!("cq path kind {}", std::process::id()));
        let folder = root.join("run 1");
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("img 01.tif");
        std::fs::write(&file, b"x").unwrap();
        let kind = |p: &Path| tauri::async_runtime::block_on(path_kind(p.to_string_lossy().into_owned()));
        assert_eq!(kind(&folder), "dir");
        assert_eq!(kind(&file), "file");
        assert_eq!(kind(&root.join("nope")), "missing");
        std::fs::remove_dir_all(&root).unwrap();
    }

    fn not_found(message: &str) -> Engine {
        Engine::Unavailable(EngineInfo {
            state: EngineState::Failed,
            base_url: String::new(),
            token: String::new(),
            error: Some(message.into()),
            log_path: String::new(),
        })
    }

    #[test]
    fn restart_without_an_engine_looks_for_it_again() {
        let host = EngineHost::default();
        host.restart_or_launch(|| not_found("not found"));
        assert_eq!(host.info().state, EngineState::Failed);

        // Still missing: a new search runs and the state stays Failed.
        let mut searched = false;
        host.restart_or_launch(|| {
            searched = true;
            not_found("not found")
        });
        assert!(searched);
        assert_eq!(host.info().error.as_deref(), Some("not found"));
        assert!(host.supervisor().is_none());
    }

    #[test]
    fn restart_starts_the_engine_once_it_resolves() {
        let host = EngineHost::default();
        host.restart_or_launch(|| not_found("not found"));

        // The engine appeared (here: a python that does not exist, so the
        // new supervisor fails on its own; what matters is that it exists).
        let dir = std::env::temp_dir().join(format!("cq lib restart {}", std::process::id()));
        let spec = engine::EngineSpec {
            python: dir.join("missing python.exe"),
            args: Vec::new(),
            cwd: None,
            env: Vec::new(),
            log_dir: dir.join("logs"),
            models_dir: None,
        };
        host.restart_or_launch(|| {
            Engine::Supervised(Supervisor::start(spec, dir.join("data"), |_| {}))
        });
        let supervisor = host.supervisor().expect("a supervisor after the engine resolves");

        // A further restart goes to the supervisor, not to a new search.
        host.restart_or_launch(|| panic!("must not search again"));
        supervisor.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}

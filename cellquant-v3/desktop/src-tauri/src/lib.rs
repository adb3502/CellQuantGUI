pub mod engine;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use engine::{resolve_engine, EngineError, EngineInfo, EngineState, Supervisor};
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

    fn set(&self, engine: Engine) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(engine);
    }
}

#[tauri::command]
fn engine_info(host: State<'_, EngineHost>) -> EngineInfo {
    host.info()
}

#[tauri::command]
fn engine_restart(host: State<'_, EngineHost>) {
    if let Some(supervisor) = host.supervisor() {
        supervisor.restart();
    }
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
fn start_engine(app: &AppHandle) {
    let engine = match exe_dir().and_then(|dir| resolve_engine(&dir)) {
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
                log_path: String::new(),
            };
            let _ = app.emit(ENGINE_STATE_EVENT, info.clone());
            Engine::Unavailable(info)
        }
    };
    app.state::<EngineHost>().set(engine);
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
        .manage(EngineHost::default())
        .invoke_handler(tauri::generate_handler![engine_info, engine_restart, open_engine_log])
        .setup(|app| {
            // Paint the UI first; Python takes a while to boot.
            if let Some(window) = app.get_webview_window(MAIN_WINDOW) {
                window.show()?;
            }
            start_engine(app.handle());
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
        for command in ["allow-engine-info", "allow-engine-restart", "allow-open-engine-log"] {
            assert!(permissions.iter().any(|p| p == command), "missing {command}");
        }
    }
}

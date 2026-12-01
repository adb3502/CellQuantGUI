use tauri::Manager;

/// Label of the single application window (see `tauri.conf.json`).
const MAIN_WINDOW: &str = "main";

/// Build and run the Tauri application. Later modules (engine supervisor,
/// credential storage) register their state and commands here.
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
        .run(tauri::generate_context!())
        .expect("error while running CellQuant");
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
}

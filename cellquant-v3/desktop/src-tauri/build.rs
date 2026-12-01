fn main() {
    // Declaring the app's commands makes Tauri generate `allow-<command>`
    // permissions and deny any command a capability does not grant.
    let commands = tauri_build::AppManifest::new().commands(&[
        "engine_info",
        "engine_restart",
        "open_engine_log",
        "path_kind",
        "cred_save",
        "cred_load",
        "cred_clear",
    ]);
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(commands))
        .expect("failed to run tauri-build");
}

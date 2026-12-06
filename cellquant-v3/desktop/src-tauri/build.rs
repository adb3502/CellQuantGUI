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
        "editor_open",
        "editor_tiles",
        "editor_cells",
        "editor_pick",
        "editor_ids_in_rect",
        "editor_close",
        "editor_mem_stats",
        "editor_edit",
        "editor_undo",
        "editor_redo",
        "editor_save",
        "editor_resolve_conflict",
        "editor_flush_all",
        "editor_has_unsaved",
        "editor_close_all",
        "editor_end_stroke",
        "editor_run_op",
        "editor_close_session",
        "editor_undo_recovery",
        "editor_preview_import",
        "editor_import_rois",
        "editor_open_in_fiji",
        "editor_choose_fiji",
        "editor_fiji_status",
        // Studio Panels shell (window.rs)
        "window_ready",
        "show_snap_layouts",
        // status.rs
        "notify_job",
        // Studio Panels exports (export.rs)
        "export_choose",
        "export_write",
        "export_reveal",
    ]);
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(commands))
        .expect("failed to run tauri-build");
}

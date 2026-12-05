//! Exports with a native Save as dialog (spec §15). Rust owns the path: the dialog returns an
//! opaque token, the webview sends the bytes with that token, and Rust writes atomically
//! (`<path>.cq-part`, sync, rename over), so a failed write never leaves a half file and
//! never touches the existing one (Review Focus 5). "Show in folder" reveals only a file
//! this run has written.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use tauri::{AppHandle, Manager, State};

pub const COMMANDS: &[&str] = &["export_choose", "export_write", "export_reveal"];

/// The environment variable a debug build's tests use instead of the dialog.
pub const TEST_SAVE_DIR_ENV: &str = "CELLQUANT_TEST_SAVE_DIR";
const TOKEN_HEADER: &str = "x-cq-token";

#[derive(Debug, Clone, Deserialize)]
pub struct FileFilter {
    pub name: String,
    pub extensions: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChooseRequest {
    pub suggested_name: String,
    #[serde(default)]
    pub filters: Vec<FileFilter>,
    #[serde(default)]
    pub default_dir_hint: Option<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Chosen {
    pub token: u64,
    pub file_name: String,
    pub display_path: String,
}

/// Chosen destinations of this run, by token. A restart forgets them all.
#[derive(Default)]
pub struct ExportTokens {
    next: AtomicU64,
    map: Mutex<HashMap<u64, (PathBuf, bool)>>,
}

impl ExportTokens {
    pub fn insert(&self, path: PathBuf) -> u64 {
        let token = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        self.map.lock().unwrap().insert(token, (path, false));
        token
    }

    pub fn path(&self, token: u64) -> Option<PathBuf> {
        self.map.lock().unwrap().get(&token).map(|(p, _)| p.clone())
    }

    pub fn mark_written(&self, token: u64) {
        if let Some(entry) = self.map.lock().unwrap().get_mut(&token) {
            entry.1 = true;
        }
    }

    /// The path of a token whose file has been written; an unknown or unwritten token is refused.
    pub fn written_path(&self, token: u64) -> Result<PathBuf, String> {
        match self.map.lock().unwrap().get(&token) {
            Some((path, true)) => Ok(path.clone()),
            Some((_, false)) => Err("Nothing has been saved there yet".into()),
            None => Err("Unknown export".into()),
        }
    }
}

/// Write `bytes` to `path` all-or-nothing: on any error the `.cq-part` is removed and an
/// existing file at `path` is left as it was.
pub fn write_atomically(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut part = path.as_os_str().to_owned();
    part.push(".cq-part");
    let part = PathBuf::from(part);
    let result = (|| {
        let mut f = std::fs::File::create(&part)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&part, path) // replaces an existing file on Windows (MoveFileEx)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    result
}

/// `CELLQUANT_TEST_SAVE_DIR`, read only by a debug build: a release build always asks.
pub fn test_save_dir(debug: bool) -> Option<PathBuf> {
    if !debug {
        return None;
    }
    std::env::var_os(TEST_SAVE_DIR_ENV).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// A file name that Windows accepts: path separators and reserved characters become `_`.
pub fn safe_file_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || c.is_control() { '_' } else { c })
        .collect();
    let trimmed = cleaned.trim().trim_end_matches(['.', ' ']).to_string();
    if trimmed.is_empty() { "export".into() } else { trimmed }
}

fn settings_file(app: &AppHandle) -> Option<PathBuf> {
    app.path().app_config_dir().ok().map(|d| d.join("export.json"))
}

fn last_dir(app: &AppHandle) -> Option<PathBuf> {
    let text = std::fs::read_to_string(settings_file(app)?).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let dir = PathBuf::from(v.get("last_dir")?.as_str()?);
    dir.is_dir().then_some(dir)
}

fn remember_dir(app: &AppHandle, file: &Path) {
    let (Some(settings), Some(dir)) = (settings_file(app), file.parent()) else { return };
    if let Some(parent) = settings.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let body = serde_json::json!({ "last_dir": dir.display().to_string() }).to_string();
    let _ = write_atomically(&settings, body.as_bytes());
}

fn chosen(tokens: &ExportTokens, path: PathBuf) -> Chosen {
    let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let display_path = path.display().to_string();
    Chosen { token: tokens.insert(path), file_name, display_path }
}

#[tauri::command]
pub async fn export_choose(app: AppHandle, req: ChooseRequest) -> Result<Option<Chosen>, String> {
    let tokens = app.state::<ExportTokens>();
    let name = safe_file_name(&req.suggested_name);
    if let Some(dir) = test_save_dir(cfg!(debug_assertions)) {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        return Ok(Some(chosen(&tokens, dir.join(name))));
    }
    use tauri_plugin_dialog::DialogExt;
    let mut dialog = app.dialog().file().set_file_name(&name);
    for f in &req.filters {
        let exts: Vec<&str> = f.extensions.iter().map(String::as_str).collect();
        dialog = dialog.add_filter(&f.name, &exts);
    }
    let hint = req.default_dir_hint.as_deref().map(PathBuf::from).filter(|d| d.is_dir());
    if let Some(dir) = last_dir(&app).or(hint) {
        dialog = dialog.set_directory(dir);
    }
    // The dialog blocks until the person answers: off the async runtime's threads.
    let picked = tauri::async_runtime::spawn_blocking(move || dialog.blocking_save_file())
        .await
        .map_err(|e| e.to_string())?;
    let Some(picked) = picked else { return Ok(None) };
    let path = picked.into_path().map_err(|e| e.to_string())?;
    Ok(Some(chosen(&tokens, path)))
}

#[tauri::command]
pub async fn export_write(app: AppHandle, request: tauri::ipc::Request<'_>) -> Result<u64, String> {
    let tokens = app.state::<ExportTokens>();
    let token: u64 = request
        .headers()
        .get(TOKEN_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok())
        .ok_or("Unknown export")?;
    let path = tokens.path(token).ok_or("Unknown export")?;
    let tauri::ipc::InvokeBody::Raw(bytes) = request.body() else {
        return Err("The export arrived without its bytes".into());
    };
    write_atomically(&path, bytes).map_err(|e| describe(&e))?;
    tokens.mark_written(token);
    remember_dir(&app, &path);
    Ok(bytes.len() as u64)
}

/// The reason in plain words, for the toast.
fn describe(e: &io::Error) -> String {
    match e.raw_os_error() {
        Some(32) | Some(33) => "the file is open in another program (close it, then Retry)".into(),
        Some(5) => "access was denied (the folder or file is read-only)".into(),
        Some(112) => "the disk is full".into(),
        _ => e.to_string(),
    }
}

#[tauri::command]
pub fn export_reveal(tokens: State<'_, ExportTokens>, token: u64) -> Result<(), String> {
    let path = tokens.written_path(token)?;
    // explorer.exe selects the file; its own exit code is 1 even on success.
    let mut cmd = std::process::Command::new("explorer.exe");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.raw_arg(format!("/select,\"{}\"", path.display()));
    }
    #[cfg(not(windows))]
    cmd.arg(&path);
    cmd.spawn()
        .map(|_| ())
        .map_err(|e| e.to_string())
}

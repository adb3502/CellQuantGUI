//! The "Stay signed in" credential, kept in the Windows Credential Manager.
//!
//! Credential Manager entries belong to one Windows account, so a remembered
//! login is never visible to another account on the same machine. It is the
//! *only* place a login survives closing the app: the webview's own storage is
//! per Windows account and so shared by everyone using it.

use keyring::Entry;
use serde::{Deserialize, Serialize};

/// Credential Manager target name. Tests and live checks override it with
/// `CELLQUANT_CRED_SERVICE` so the real entry is never touched.
const DEFAULT_SERVICE: &str = "CellQuant";
const ACCOUNT: &str = "session";

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct SavedLogin {
    pub token: String,
    pub username: String,
}

fn service_name() -> String {
    std::env::var("CELLQUANT_CRED_SERVICE")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_SERVICE.to_string())
}

fn entry(service: &str) -> Result<Entry, String> {
    Entry::new(service, ACCOUNT).map_err(|e| format!("The credential store is not available: {e}"))
}

fn save(service: &str, login: &SavedLogin) -> Result<(), String> {
    let json = serde_json::to_string(login).map_err(|e| e.to_string())?;
    entry(service)?
        .set_password(&json)
        .map_err(|e| format!("Could not remember this sign-in: {e}"))
}

fn load(service: &str) -> Result<Option<SavedLogin>, String> {
    match entry(service)?.get_password() {
        Ok(json) => Ok(serde_json::from_str(&json).ok()),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(format!("Could not read the saved sign-in: {e}")),
    }
}

fn clear(service: &str) -> Result<(), String> {
    match entry(service)?.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(format!("Could not forget the saved sign-in: {e}")),
    }
}

#[tauri::command]
pub fn cred_save(token: String, username: String) -> Result<(), String> {
    save(&service_name(), &SavedLogin { token, username })
}

/// The remembered login, if any. An unreadable store is an error (not "none"),
/// so a caller verifying that a login was removed cannot mistake it for empty.
#[tauri::command]
pub fn cred_load() -> Result<Option<SavedLogin>, String> {
    load(&service_name())
}

#[tauri::command]
pub fn cred_clear() -> Result<(), String> {
    clear(&service_name())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_load_clear_roundtrip() {
        // A name no real install uses, so the real entry is never touched.
        let service = format!("CellQuant-test-{}", std::process::id());
        let login = SavedLogin { token: "header.payload.sig".into(), username: "Ana María".into() };

        assert_eq!(load(&service).unwrap(), None);
        save(&service, &login).unwrap();
        assert_eq!(load(&service).unwrap(), Some(login));

        clear(&service).unwrap();
        assert_eq!(load(&service).unwrap(), None);
        // Clearing what is not there is fine.
        clear(&service).unwrap();
    }

    #[test]
    fn saving_again_replaces_the_earlier_login() {
        let service = format!("CellQuant-test-replace-{}", std::process::id());
        let first = SavedLogin { token: "one".into(), username: "a".into() };
        let second = SavedLogin { token: "two".into(), username: "b".into() };
        save(&service, &first).unwrap();
        save(&service, &second).unwrap();
        let loaded = load(&service).unwrap();
        clear(&service).unwrap();
        assert_eq!(loaded, Some(second));
    }
}

//! Job notifications: a Windows notification when a long job ends while the window is not
//! focused (the frontend decides when; spec §8.4).

use tauri::{AppHandle, Runtime};
use tauri_plugin_notification::NotificationExt;

pub const COMMANDS: &[&str] = &["notify_job"];

/// Longest title and body the notification gets (Windows truncates anyway).
const MAX_TITLE: usize = 120;
const MAX_BODY: usize = 400;

fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max - 1).collect();
    out.push('…');
    out
}

#[tauri::command]
pub fn notify_job<R: Runtime>(app: AppHandle<R>, title: String, body: String) -> Result<(), String> {
    app.notification()
        .builder()
        .title(clip(&title, MAX_TITLE))
        .body(clip(&body, MAX_BODY))
        .show()
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::clip;

    #[test]
    fn long_text_is_clipped_with_an_ellipsis() {
        assert_eq!(clip("short", 10), "short");
        assert_eq!(clip("abcdefghij", 5), "abcd…");
    }
}

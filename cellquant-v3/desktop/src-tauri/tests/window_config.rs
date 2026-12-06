//! The main window is undecorated (custom title bar), hidden until the shell has painted,
//! dark from the first frame, and small enough to fit 1920x1080 at 150 % scaling.

use cellquant_desktop_lib::window::{fit_to_monitors, Rect};

fn source(rel: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

#[test]
fn config_is_undecorated_hidden_dark_and_fits_150_percent() {
    let conf: serde_json::Value = serde_json::from_str(&source("tauri.conf.json")).unwrap();
    let main = &conf["app"]["windows"][0];
    assert_eq!(main["label"], "main");
    assert_eq!(main["decorations"], false);
    assert_eq!(main["visible"], false);
    assert_eq!(main["backgroundColor"], "#1E1F22");
    assert_eq!(main["minWidth"], 1024);
    assert_eq!(main["minHeight"], 600);
    assert_eq!(main["shadow"], true);
    assert_eq!(main["title"], "CellQuant");
}

#[test]
fn capabilities_allow_window_controls() {
    let caps: serde_json::Value = serde_json::from_str(&source("capabilities/default.json")).unwrap();
    let perms: Vec<&str> = caps["permissions"].as_array().unwrap().iter().filter_map(|p| p.as_str()).collect();
    for p in [
        "core:window:allow-minimize",
        "core:window:allow-toggle-maximize",
        "core:window:allow-internal-toggle-maximize",
        "core:window:allow-close",
        "core:window:allow-start-dragging",
        "core:window:allow-start-resize-dragging",
        "core:window:allow-is-maximized",
        "core:window:allow-set-title",
        "allow-window-ready",
        "allow-show-snap-layouts",
        "core:window:allow-set-progress-bar",
        "allow-notify-job",
    ] {
        assert!(perms.contains(&p), "missing {p}");
    }
}

const WORK: Rect = Rect { x: 0, y: 0, w: 1920, h: 1040 };

#[test]
fn offscreen_position_moves_to_primary() {
    let out = fit_to_monitors(Rect { x: 5000, y: 100, w: 1440, h: 900 }, &[WORK], WORK);
    assert_eq!(out, Rect { x: 240, y: 70, w: 1440, h: 900 });
}

#[test]
fn partly_visible_window_is_left_alone() {
    let win = Rect { x: 1800, y: 900, w: 1440, h: 900 };
    assert_eq!(fit_to_monitors(win, &[WORK], WORK), win);
    // On a second monitor to the left (negative coordinates) it stays where it is.
    let left = Rect { x: -1920, y: 0, w: 1920, h: 1040 };
    let on_left = Rect { x: -1500, y: 50, w: 1000, h: 700 };
    assert_eq!(fit_to_monitors(on_left, &[WORK, left], WORK), on_left);
}

#[test]
fn title_bar_off_the_top_counts_as_offscreen() {
    // Only the bottom of the window is visible; its title bar is above the work area.
    let win = Rect { x: 100, y: -880, w: 1440, h: 900 };
    let out = fit_to_monitors(win, &[WORK], WORK);
    assert_eq!(out, Rect { x: 240, y: 70, w: 1440, h: 900 });
}

#[test]
fn oversized_window_is_clamped_to_the_work_area() {
    let out = fit_to_monitors(Rect { x: 4000, y: 0, w: 2560, h: 1400 }, &[WORK], WORK);
    assert_eq!(out, Rect { x: 0, y: 0, w: 1920, h: 1040 });
}

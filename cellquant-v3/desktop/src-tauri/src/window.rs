//! The main window: shown only once the shell has painted (or after a 3 s fallback),
//! Windows 11 snap layouts for the custom title bar, and a remembered position that is
//! moved back onto a monitor when the one it was on is gone.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use tauri::{Manager, Runtime, WebviewWindow};

pub const COMMANDS: &[&str] = &["window_ready", "show_snap_layouts"];

/// How long the window may stay hidden if the frontend never says it painted.
pub const SHOW_FALLBACK: Duration = Duration::from_secs(3);

static SHOWN: AtomicBool = AtomicBool::new(false);

fn show_once<R: Runtime>(window: &WebviewWindow<R>) -> Result<(), String> {
    if SHOWN.swap(true, Ordering::SeqCst) {
        return Ok(());
    }
    window.show().map_err(|e| e.to_string())?;
    let _ = window.set_focus();
    Ok(())
}

/// The shell painted its first frame: show the window and focus it. Idempotent.
#[tauri::command]
pub fn window_ready(window: WebviewWindow) -> Result<(), String> {
    show_once(&window)
}

/// Show the Windows 11 snap layouts flyout for this window by sending Win+Z: an
/// undecorated window has no native maximise button for Windows to hover. The app
/// supports Windows 11 only, where Win+Z is that flyout.
#[tauri::command]
pub fn show_snap_layouts(window: WebviewWindow) -> Result<(), String> {
    window.set_focus().map_err(|e| e.to_string())?;
    send_win_z()
}

fn send_win_z() -> Result<(), String> {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYBD_EVENT_FLAGS, KEYEVENTF_KEYUP, VIRTUAL_KEY, VK_LWIN,
    };
    const VK_Z: VIRTUAL_KEY = VIRTUAL_KEY(0x5A);
    let key = |vk: VIRTUAL_KEY, up: bool| INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: 0,
                dwFlags: if up { KEYEVENTF_KEYUP } else { KEYBD_EVENT_FLAGS(0) },
                time: 0,
                dwExtraInfo: 0,
            },
        },
    };
    let inputs = [key(VK_LWIN, false), key(VK_Z, false), key(VK_Z, true), key(VK_LWIN, true)];
    // SAFETY: `inputs` is a valid array of INPUT structures for the duration of the call.
    let sent = unsafe { SendInput(&inputs, std::mem::size_of::<INPUT>() as i32) };
    if sent as usize == inputs.len() {
        Ok(())
    } else {
        Err("Windows refused the snap layouts shortcut".into())
    }
}

/// A rectangle in physical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    fn contains(&self, inner: &Rect) -> bool {
        inner.x >= self.x && inner.y >= self.y && inner.x + inner.w <= self.x + self.w && inner.y + inner.h <= self.y + self.h
    }
}

/// The title-bar strip that must be on a screen for the window to be reachable.
const GRAB_W: i32 = 64;
const GRAB_H: i32 = 24;

/// `win` unchanged if a 64x24 strip at its top-left (where the title bar is) lies on some
/// work area; otherwise centred on `primary` with its size clamped to it.
pub fn fit_to_monitors(win: Rect, work_areas: &[Rect], primary: Rect) -> Rect {
    let grab = Rect { x: win.x, y: win.y, w: GRAB_W, h: GRAB_H };
    if work_areas.iter().any(|a| a.contains(&grab)) {
        return win;
    }
    let w = win.w.min(primary.w);
    let h = win.h.min(primary.h);
    Rect { x: primary.x + (primary.w - w) / 2, y: primary.y + (primary.h - h) / 2, w, h }
}

/// Move a restored window back onto a monitor if its saved position is on none, then show
/// it after [`SHOW_FALLBACK`] even if the frontend never signals that it painted.
pub fn setup_main_window<R: Runtime>(window: &WebviewWindow<R>) {
    if let Err(e) = fit_restored(window) {
        eprintln!("could not check the window position: {e}");
    }
    let fallback = window.clone();
    std::thread::spawn(move || {
        std::thread::sleep(SHOW_FALLBACK);
        let w = fallback.clone();
        let _ = fallback.app_handle().run_on_main_thread(move || {
            let _ = show_once(&w);
        });
    });
}

fn fit_restored<R: Runtime>(window: &WebviewWindow<R>) -> tauri::Result<()> {
    if window.is_maximized()? {
        return Ok(());
    }
    let pos = window.outer_position()?;
    let size = window.outer_size()?;
    let rect = |p: tauri::PhysicalPosition<i32>, s: tauri::PhysicalSize<u32>| Rect { x: p.x, y: p.y, w: s.width as i32, h: s.height as i32 };
    let monitors = window.available_monitors()?;
    let areas: Vec<Rect> = monitors.iter().map(|m| rect(m.work_area().position, m.work_area().size)).collect();
    let Some(primary) = window.primary_monitor()?.map(|m| rect(m.work_area().position, m.work_area().size)) else {
        return Ok(());
    };
    let current = rect(pos, size);
    let fitted = fit_to_monitors(current, &areas, primary);
    if fitted != current {
        window.set_size(tauri::PhysicalSize::new(fitted.w as u32, fitted.h as u32))?;
        window.set_position(tauri::PhysicalPosition::new(fitted.x, fitted.y))?;
    }
    Ok(())
}

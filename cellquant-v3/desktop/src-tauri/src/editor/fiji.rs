//! ImageJ / Fiji: importing ROIs into a mask, and opening an image with its
//! RoiSet in Fiji.
//!
//! An import is staged by the engine (`POST /editor/{session}/import-rois`)
//! and applied by the same path as a Mask-menu operation
//! ([`EditorHost::run_op`]): the staged file is checked ([`super::check_staged`],
//! then its header and size), diffed into the labels under the history lock
//! as ONE undoable, journalled edit, and deleted. An image with no mask file
//! yet imports onto an empty mask of its size.
//!
//! Fiji is started only as [`super::fiji_trust`] allows: the program is
//! chosen in Rust (the native dialog, or a well-known install folder), never
//! named by the webview, kept per user, validated again and compared with
//! what was chosen at every launch, and started with an argument list (no
//! shell). Tests inject the dialog, the launcher and the system probes.

use std::path::{Path, PathBuf};

use serde::Serialize;

use super::engine_api::{ImportRequest, RoisetRequest};
use super::fiji_trust::{
    candidates, launch_arg, load_choice, minimal_env, store_choice, validate_exe, Dialog, DialogRequest, FijiChoice, FijiEnv,
    LaunchSpec, Validated,
};
use super::journal::EditKind;
use super::ops::{self, EditResult};
use super::{check_staged, EditorError, EditorHost, Gate, MenuOpGuard, StagedFile};

pub use super::fiji_trust::is_fiji_name;

/// How an import combines with the mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportMode {
    /// The mask becomes the ROIs, ids as imported.
    Replace,
    /// The ROIs are added with ids above the largest, over existing pixels.
    Add,
}

impl ImportMode {
    pub fn parse(mode: &str) -> Result<ImportMode, EditorError> {
        match mode {
            "replace" => Ok(ImportMode::Replace),
            "add" => Ok(ImportMode::Add),
            other => Err(EditorError::Invalid(format!("unknown import mode {other:?}: use \"replace\" or \"add\""))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            ImportMode::Replace => "replace",
            ImportMode::Add => "add",
        }
    }
}

const NOT_FOUND: &str = "Fiji was not found. Use \u{201c}Choose Fiji\u{2026}\u{201d} in the ImageJ menu to pick its \
     program (fiji-windows-x64.exe or ImageJ-win64.exe, in the Fiji folder); it is remembered for next time.";
const NO_SETTINGS: &str = "The choice of Fiji cannot be kept: this Windows account has no local application data folder.";
/// The native dialog's title when the person chooses Fiji.
pub const CHOOSE_TITLE: &str = "Choose Fiji's program: fiji-windows-x64.exe (or ImageJ-win64.exe) in the Fiji folder";
/// The native dialog's title when the chosen program changed since it was chosen.
pub const CONFIRM_TITLE: &str = "Fiji's program changed since you chose it. To start it, choose it again \
     (fiji-windows-x64.exe or ImageJ-win64.exe)";
const NOT_CONFIRMED: &str = "Fiji was not started: its program changed since you chose it (an update, or another \
     program put in its place) and it was not chosen again.";

/// The kept choice of Fiji, for the menu.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct FijiStatus {
    /// The program CellQuant will start; `None` when none is kept yet.
    pub path: Option<PathBuf>,
    /// `"chosen"` (in the dialog) or `"found"` (in a well-known install folder).
    pub how: Option<String>,
}

impl FijiStatus {
    fn of(choice: Option<FijiChoice>) -> FijiStatus {
        match choice {
            Some(c) => FijiStatus { path: Some(c.exe), how: Some(c.how) },
            None => FijiStatus { path: None, how: None },
        }
    }
}

/// "a, b, c and 4 more".
fn some_of(items: &[String], n: usize) -> String {
    let mut s = items.iter().take(n).cloned().collect::<Vec<_>>().join("; ");
    if items.len() > n {
        s.push_str(&format!("; and {} more", items.len() - n));
    }
    s
}

impl EditorHost {
    /// Import the ImageJ ROIs in `path` (`.roi` or RoiSet `.zip`) into the
    /// store as ONE undoable, journalled edit. `Replace`: the store becomes
    /// the imported labels (ids as imported: `Cell_<n>` names keep their
    /// ids). `Add`: the imported ids are offset by the mask's largest id and
    /// written over existing pixels (the later one wins).
    ///
    /// Refused by the edit gate ([`EditorHost::edit_gate`], before the path
    /// is looked at) like every edit: a tracked, view-only or preview store,
    /// another operation or import running on the image, a save conflict
    /// waiting for the person; the store is saved first (a conflict found by
    /// that save refuses too), the engine combines the file with the
    /// committed mask (or, when the image has no mask file yet, an empty one
    /// of the image's size), and the staged result goes through
    /// [`check_staged`] and [`ops::apply_staged`] exactly as a menu
    /// operation's does.
    pub fn import_rois(&self, handle: u32, path: &str, mode: ImportMode) -> Result<EditResult, EditorError> {
        let store = self.edit_gate(handle, Gate::Edit)?;
        let src = PathBuf::from(path);
        let ext_ok = src.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("roi") || e.eq_ignore_ascii_case("zip"));
        if !src.is_absolute() || !ext_ok {
            return Err(EditorError::Invalid("choose an ImageJ .roi file or a RoiSet .zip".into()));
        }
        if !src.is_file() {
            return Err(EditorError::NotFound(format!("{} was not found", src.display())));
        }
        let _running = MenuOpGuard::start(&store.menu_op)?;
        store.stats.wait_ready()?;

        self.save_store(&store, false)?;
        // `None`: the image has no mask file yet; the import starts from an empty mask.
        let base = store.labels.fingerprint();
        let (session_id, condition, base_name, kind) = store.key.clone();
        let staged = self.0.engine.import_rois(&ImportRequest {
            session_id,
            condition,
            base_name,
            kind,
            path: src,
            mode: mode.as_str().into(),
            fingerprint: base,
            width: store.labels.width(),
            height: store.labels.height(),
        })?;
        let staged_dir = &store.prepared.staged_dir;
        // Declared before `mask`, so the file is closed before it is deleted.
        let _cleanup = StagedFile::claim(&staged.staged_path, staged_dir);
        let path = check_staged(&staged.staged_path, staged_dir)?;
        let mask = ops::open_staged(&path, store.labels.width(), store.labels.height())?;
        let n = staged.n_rois;
        let label = match mode {
            ImportMode::Replace => format!("Import {n} ROIs (replace)"),
            ImportMode::Add => format!("Import {n} ROIs (add)"),
        };
        let mut message = match mode {
            ImportMode::Add => format!("Imported {n} ROIs; {} overlapped existing cells", staged.overlapped),
            ImportMode::Replace => format!("Imported {n} ROIs; they replace the mask's cells"),
        };
        if !staged.clipped.is_empty() {
            message.push_str(&format!(". {} reach past the image edge and were cut there", staged.clipped.len()));
        }
        if !staged.skipped.is_empty() {
            message.push_str(&format!(". Skipped {}: {}", staged.skipped.len(), some_of(&staged.skipped, 5)));
        }
        let empty = format!("The import changed nothing. {message}");
        let mut result = self.edit_with(handle, EditKind::Apply, Gate::OwnMenuOp, |store, history| {
            ops::apply_staged(store, history, &mask, base, label, &empty, &self.0.next_edit).map(|e| (e.result, e.segment))
        })?;
        if result.meta.edit_id != 0 {
            result.meta.message = Some(message);
        }
        Ok(result)
    }

    /// Replace everything Fiji needs from the system (tests).
    pub fn set_fiji_env(&self, env: FijiEnv) {
        *self.0.fiji.lock().unwrap_or_else(|e| e.into_inner()) = env;
    }

    /// The native file dialog Fiji is chosen in (the app sets it at start).
    pub fn set_fiji_dialog(&self, dialog: Dialog) {
        self.0.fiji.lock().unwrap_or_else(|e| e.into_inner()).dialog = dialog;
    }

    fn fiji_env(&self) -> FijiEnv {
        self.0.fiji.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The kept choice of Fiji (nothing is validated or started).
    pub fn fiji_status(&self) -> FijiStatus {
        let env = self.fiji_env();
        FijiStatus::of(env.settings.as_deref().and_then(load_choice))
    }

    /// Let the person choose Fiji's program in the native dialog, opened
    /// here; validate it and keep it, with its size, mtime and SHA-256.
    /// `None`: the dialog was cancelled (the kept choice is unchanged).
    pub fn choose_fiji(&self) -> Result<Option<FijiStatus>, EditorError> {
        let _one = self.0.fiji_choice.lock().unwrap_or_else(|e| e.into_inner());
        let env = self.fiji_env();
        let settings = env.settings.clone().ok_or_else(|| EditorError::Io(NO_SETTINGS.into()))?;
        let start_dir = load_choice(&settings).and_then(|c| c.exe.parent().map(Path::to_path_buf));
        let Some(picked) = (env.dialog)(&DialogRequest { title: CHOOSE_TITLE.into(), start_dir }) else {
            return Ok(None);
        };
        let exe = validate_exe(&picked, &env.system_forbidden, &*env.probes)?;
        (env.log)(&format!("chosen as Fiji: {} ({})", exe.path.display(), env.probes.signature(&exe.path)));
        let choice = FijiChoice::of(&exe, "chosen");
        store_choice(&settings, &choice)?;
        Ok(Some(FijiStatus::of(Some(choice))))
    }

    /// The program to start as Fiji, validated against `forbidden` and held
    /// open: the kept choice if it is unchanged since it was chosen; if it
    /// changed, only once the person has chosen it again in the dialog; with
    /// nothing kept, the first valid program in a well-known install folder
    /// (then kept).
    fn resolve_fiji(&self, env: &FijiEnv, forbidden: &[PathBuf]) -> Result<Validated, EditorError> {
        let _one = self.0.fiji_choice.lock().unwrap_or_else(|e| e.into_inner());
        let probes = &*env.probes;
        let settings = env.settings.as_deref();
        if let Some(choice) = settings.and_then(load_choice) {
            let exe = validate_exe(&choice.exe, forbidden, probes)?;
            if exe.stamp == choice.stamp {
                return Ok(exe);
            }
            drop(exe);
            (env.log)(&format!("{} changed since it was chosen; asking the person to choose it again", choice.exe.display()));
            let start_dir = choice.exe.parent().map(Path::to_path_buf);
            let Some(picked) = (env.dialog)(&DialogRequest { title: CONFIRM_TITLE.into(), start_dir }) else {
                return Err(EditorError::Invalid(NOT_CONFIRMED.into()));
            };
            let exe = validate_exe(&picked, forbidden, probes)?;
            store_choice(settings.expect("a choice was loaded from it"), &FijiChoice::of(&exe, "chosen"))?;
            return Ok(exe);
        }
        for candidate in candidates(&env.search_roots) {
            if let Ok(exe) = validate_exe(&candidate, forbidden, probes) {
                if let Some(settings) = settings {
                    store_choice(settings, &FijiChoice::of(&exe, "found"))?;
                }
                (env.log)(&format!("found Fiji at {}", exe.path.display()));
                return Ok(exe);
            }
        }
        Err(EditorError::NotFound(NOT_FOUND.into()))
    }

    /// Open the image in Fiji with its RoiSet in the ROI Manager: find the
    /// program ([`Self::resolve_fiji`]), save the store, have the engine
    /// bring the RoiSet up to date (any cell count), then start
    /// `Fiji <image> <RoiSet.zip>` detached. For a time-lapse the image is
    /// the time-lapse file, never the projection.
    ///
    /// The program is never named by the caller. Refused by the edit gate
    /// ([`EditorHost::edit_gate`], before Fiji is looked for or asked about):
    /// a store that may not be edited (it has no RoiSet path), a Mask-menu
    /// operation or ROI import running on the image (the RoiSet would miss
    /// its result), a save conflict waiting for the person (the RoiSet would
    /// be written from a mask that is not what they see); `NotFound` when no
    /// Fiji is kept or found; `Invalid` when the kept program may not be started.
    pub fn open_in_fiji(&self, handle: u32) -> Result<(), EditorError> {
        let store = self.edit_gate(handle, Gate::Edit)?;
        let prepared = &store.prepared;
        let roiset = prepared
            .roiset_path
            .clone()
            .ok_or_else(|| EditorError::ViewOnly("this mask has no RoiSet: it cannot be edited".into()))?;
        let image = prepared
            .fiji_image_path
            .clone()
            .ok_or_else(|| EditorError::NotFound("this image has no file Fiji could open".into()))?;
        let image_dir = image.parent().map(Path::to_path_buf).unwrap_or_default();
        // <output>/masks/<condition>/<mask>: the output folder is three up.
        let output_dir = prepared.mask_path.ancestors().nth(3).map(Path::to_path_buf).unwrap_or_default();
        let mask_dir = prepared.mask_path.parent().map(Path::to_path_buf).unwrap_or_default();
        // The dataset folder itself: the output is always `<dataset folder>_output` beside it.
        let dataset_dir = output_dir
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix("_output"))
            .filter(|n| !n.is_empty())
            .and_then(|n| output_dir.parent().map(|p| p.join(n)));
        let env = self.fiji_env();
        let mut forbidden = vec![image_dir.clone(), output_dir.clone(), prepared.staged_dir.clone()];
        forbidden.extend(dataset_dir.clone());
        forbidden.extend(env.system_forbidden.iter().cloned());
        let exe = self.resolve_fiji(&env, &forbidden)?;
        (env.log)(&format!("starting {} ({})", exe.path.display(), env.probes.signature(&exe.path)));

        store.stats.wait_ready()?;
        self.save_store(&store, false)?;
        let (session_id, condition, base_name, kind) = store.key.clone();
        let report = self.0.engine.roiset(&RoisetRequest { session_id, condition, base_name, kind, auto: false })?;
        if !report.written || report.roiset_path != roiset {
            return Err(EditorError::Invalid("the engine did not write this image's RoiSet".into()));
        }
        let roiset = launch_arg(&roiset, &mask_dir, "RoiSet")?;
        let image = launch_arg(&image, dataset_dir.as_deref().unwrap_or(&image_dir), "image")?;
        let cwd = exe.path.parent().map(Path::to_path_buf).unwrap_or_default();
        let spec = LaunchSpec { exe: exe.path.clone(), args: vec![image, roiset], cwd, env: minimal_env(std::env::vars_os()) };
        let started = (env.launcher)(&spec).map_err(|e| EditorError::Io(format!("Fiji could not be started: {e}")));
        // Held until it has been started.
        drop(exe);
        started
    }
}

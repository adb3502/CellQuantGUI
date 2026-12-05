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
    candidates, launch_arg, load_choice, minimal_env, store_choice, validate_exe, validate_roi_file, Dialog, DialogRequest,
    FijiChoice, FijiEnv, LaunchSpec, Validated,
};
use super::journal::EditKind;
use super::ops::{self, EditResult};
use std::sync::atomic::Ordering;

use super::engine_api::StagedImport;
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

const CHANGED_SINCE: &str = "The image changed since the import's summary was shown (an edit, an undo or a save): \
     import the ROIs again to see what it would do now";

/// An import previewed and not yet applied (one per image; a new preview replaces it).
#[derive(Debug, Clone)]
pub(super) struct PendingImport {
    token: u64,
    path: PathBuf,
    mode: ImportMode,
    /// The mask file the preview was made from.
    base: Option<super::engine_api::Fingerprint>,
    sha256: String,
}

/// What an import would do, for the person to confirm.
#[derive(Debug, Clone, Serialize)]
pub struct ImportPreview {
    /// Names this preview for [`EditorHost::apply_import`].
    pub token: u64,
    pub mode: String,
    /// The ROI file's name (not its folder).
    pub file: String,
    /// The summary in plain sentences.
    pub lines: Vec<String>,
    pub summary: StagedImport,
}

fn file_name(path: &str) -> String {
    Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn ids(list: &[u64], total: u32) -> String {
    let mut s = list.iter().take(8).map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
    if total as usize > list.len().min(8) {
        s.push_str(&format!(" and {} more", total as usize - list.len().min(8)));
    }
    s
}

/// "1 cell", "3 cells".
fn cells(n: u32) -> String {
    if n == 1 { "1 cell".to_string() } else { format!("{n} cells") }
}

fn names(list: &[String], total: u32) -> String {
    let mut s = list.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
    if total as usize > list.len().min(5) {
        s.push_str(&format!(" and {} more", total as usize - list.len().min(5)));
    }
    s
}

/// The import's summary in plain sentences: what stays, what changes, what is
/// new, what is removed or loses pixels, and what is left out and why.
pub fn summary_lines(s: &StagedImport, mode: ImportMode) -> Vec<String> {
    let mut out = Vec::new();
    if s.n_unchanged > 0 {
        out.push(format!("{} cells come back exactly as CellQuant wrote them and stay as they are", s.n_unchanged));
    }
    // Only what is known: where the file was edited is never known, and
    // whether a Cell_<id> ROI was edited at all is known only from a sidecar
    // that describes the mask as it is now.
    if s.sidecar == "earlier" {
        // Cells the ROI set and the mask disagree on: redrawn ones that change,
        // ROIs that become cells and (Replace) cells without an ROI.
        let removed = if mode == ImportMode::Replace { s.n_removed } else { 0 };
        let differ = s.changed_differ + s.n_new + removed;
        let verb = if differ == 1 { "differs" } else { "differ" };
        out.push(format!(
            "This ROI set was saved from an earlier version of the mask; {} {verb} from the current mask",
            cells(differ)
        ));
    }
    if s.n_changed > 0 {
        let which = names(&s.changed, s.n_changed);
        let one = s.n_changed == 1;
        let same = s.n_changed.saturating_sub(s.changed_differ);
        let same_note = if same > 0 && s.changed_differ > 0 {
            format!("; {same} of them already {} the current mask", if same == 1 { "matches" } else { "match" })
        } else if same > 0 {
            format!("; {} the current mask", if one { "it already matches" } else { "they already match" })
        } else {
            String::new()
        };
        let (are, their_rois, has) = if one { ("is", "its ROI", "has") } else { ("are", "their ROIs", "have") };
        match s.sidecar.as_str() {
            "current" => out.push(format!(
                "{} {} from what CellQuant wrote into this ROI set and {are} redrawn from {their_rois} ({which})",
                cells(s.n_changed),
                if one { "differs" } else { "differ" }
            )),
            "earlier" => out.push(format!("{} {are} redrawn from {their_rois} ({which}){same_note}", cells(s.n_changed))),
            _ => out.push(format!(
                "{} of the mask {has} an ROI of {} name and {are} redrawn from it ({which}){same_note}",
                cells(s.n_changed),
                if one { "its" } else { "their" }
            )),
        }
    }
    if s.n_new > 0 {
        out.push(format!("{} ROIs become new cells ({})", s.n_new, names(&s.new, s.n_new)));
    }
    if mode == ImportMode::Replace && s.n_removed > 0 {
        out.push(format!("{} cells have no ROI in the file and are removed (cells {})", s.n_removed, ids(&s.removed, s.n_removed)));
    }
    if s.n_losing > 0 {
        out.push(format!("{} existing cells lose pixels (cells {})", s.n_losing, ids(&s.losing, s.n_losing)));
    }
    if s.overlapped > 0 {
        out.push(format!("{} new ROIs cover pixels of existing cells", s.overlapped));
    }
    if s.off_plane > 0 {
        out.push(format!(
            "{} ROIs are left out because they belong to another slice, frame or channel of a stack; only ROIs on the first plane, or on every plane, are imported",
            s.off_plane
        ));
    }
    let other = s.n_skipped.saturating_sub(s.off_plane);
    if other > 0 {
        let why: Vec<&String> = s.skipped.iter().filter(|r| !r.contains("of a stack, not on this image")).take(5).collect();
        let mut line = format!("{other} ROIs are left out: {}", why.iter().map(|r| r.as_str()).collect::<Vec<_>>().join("; "));
        if other as usize > why.len() {
            line.push_str(&format!("; and {} more", other as usize - why.len()));
        }
        out.push(line);
    }
    if !s.clipped.is_empty() {
        out.push(format!("{} ROIs reach past the image edge and are cut there", s.clipped.len()));
    }
    out
}


impl EditorHost {
    /// The folders of the experiment `prepared` belongs to: the image's
    /// folder, the dataset folder (`<dataset>` beside `<dataset>_output`) and
    /// the output folder.
    fn experiment_dirs(prepared: &super::engine_api::Prepared) -> (PathBuf, Option<PathBuf>, PathBuf) {
        let image_dir = prepared
            .fiji_image_path
            .as_deref()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .unwrap_or_default();
        // <output>/masks/<condition>/<mask>: the output folder is three up.
        let output_dir = prepared.mask_path.ancestors().nth(3).map(Path::to_path_buf).unwrap_or_default();
        let dataset_dir = output_dir
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix("_output"))
            .filter(|n| !n.is_empty())
            .and_then(|n| output_dir.parent().map(|p| p.join(n)));
        (image_dir, dataset_dir, output_dir)
    }

    /// Step 1 of an import: what importing the ImageJ ROIs in `path` (`.roi`
    /// or RoiSet `.zip`) as `mode` would do, before anything is applied: how
    /// many cells stay exactly as they are (their `Cell_<id>` ROI is what
    /// CellQuant wrote), are redrawn, are new, are removed (Replace) or lose
    /// pixels, and which ROIs are left out and why (other slices, frames or
    /// channels of a stack; outlines ImageJ draws from more than their points).
    /// The answer's `token` names this preview for [`Self::apply_import`].
    ///
    /// Refused by the edit gate ([`EditorHost::edit_gate`], before the path
    /// is looked at): a tracked, view-only or preview store, another operation
    /// or import running on the image, a save conflict. The path is checked in
    /// Rust ([`validate_roi_file`]: a plain local path of a regular `.roi` or
    /// `.zip`, no share, link or junction, size-capped; on a fixed drive or in
    /// the experiment's folders) and the file held open while the engine
    /// reads it. The store is saved first (a conflict found then refuses).
    pub fn preview_import(&self, handle: u32, path: &str, mode: ImportMode) -> Result<ImportPreview, EditorError> {
        let store = self.edit_gate(handle, Gate::Edit)?;
        let (_image_dir, dataset_dir, output_dir) = Self::experiment_dirs(&store.prepared);
        let mut allowed = vec![output_dir];
        allowed.extend(dataset_dir);
        let env = self.fiji_env();
        let file = validate_roi_file(Path::new(path), &allowed, &*env.probes)?;
        let _running = MenuOpGuard::start(&store.menu_op)?;
        store.stats.wait_ready()?;
        self.save_store(&store, false)?;
        let base = store.labels.fingerprint();
        let summary = self.0.engine.import_rois(&self.import_request(&store, &file.path, mode, base.clone(), true, None))?;
        drop(file);
        let token = self.0.next_import.fetch_add(1, Ordering::SeqCst);
        let preview = ImportPreview { token, mode: mode.as_str().into(), file: file_name(path), lines: summary_lines(&summary, mode), summary };
        self.0.imports.lock().unwrap_or_else(|e| e.into_inner()).insert(
            handle,
            PendingImport { token, path: PathBuf::from(path), mode, base, sha256: preview.summary.source_sha256.clone() },
        );
        Ok(preview)
    }

    /// Step 2: apply the import previewed as `token`, as ONE undoable,
    /// journalled edit (by the menu-operation path: the staged file is checked
    /// with [`check_staged`] and applied with [`ops::apply_staged`]). Refused
    /// by the edit gate as the preview is; refused when no such preview is
    /// pending for the image, when the image's mask changed since the preview
    /// (an edit, an undo, a save of other edits) or when the ROI file did
    /// (the engine compares its SHA-256): the person is asked to import again,
    /// so what is applied is exactly what was summarised.
    pub fn apply_import(&self, handle: u32, token: u64) -> Result<EditResult, EditorError> {
        let store = self.edit_gate(handle, Gate::Edit)?;
        let pending = {
            let mut imports = self.0.imports.lock().unwrap_or_else(|e| e.into_inner());
            match imports.get(&handle) {
                Some(p) if p.token == token => imports.remove(&handle).unwrap(),
                _ => return Err(EditorError::Invalid("This import's summary is no longer current: import the ROIs again".into())),
            }
        };
        let (_image_dir, dataset_dir, output_dir) = Self::experiment_dirs(&store.prepared);
        let mut allowed = vec![output_dir];
        allowed.extend(dataset_dir);
        let env = self.fiji_env();
        let file = validate_roi_file(&pending.path, &allowed, &*env.probes)?;
        let _running = MenuOpGuard::start(&store.menu_op)?;
        store.stats.wait_ready()?;
        self.save_store(&store, false)?;
        let base = store.labels.fingerprint();
        if base != pending.base || store.history().is_dirty() {
            return Err(EditorError::Invalid(CHANGED_SINCE.into()));
        }
        let mode = pending.mode;
        let staged = self
            .0
            .engine
            .import_rois(&self.import_request(&store, &file.path, mode, base.clone(), false, Some(pending.sha256.clone())))?;
        drop(file);
        let staged_path = staged
            .staged_path
            .clone()
            .ok_or_else(|| EditorError::Invalid("the engine staged no result for the import".into()))?;
        let staged_dir = &store.prepared.staged_dir;
        // Declared before `mask`, so the file is closed before it is deleted.
        let _cleanup = StagedFile::claim(&staged_path, staged_dir);
        let path = check_staged(&staged_path, staged_dir)?;
        let mask = ops::open_staged(&path, store.labels.width(), store.labels.height())?;
        let n = staged.n_rois;
        let label = match mode {
            ImportMode::Replace => format!("Import {n} ROIs (replace)"),
            ImportMode::Add => format!("Import {n} ROIs (add)"),
        };
        let message = summary_lines(&staged, mode).join(". ");
        let empty = format!("The import changed nothing. {message}");
        let mut result = self.edit_with(handle, EditKind::Apply, Gate::OwnMenuOp, |store, history| {
            ops::apply_staged(store, history, &mask, base, label, &empty, &self.0.next_edit).map(|e| (e.result, e.segment))
        })?;
        if result.meta.edit_id != 0 {
            result.meta.message = Some(format!("Imported. {message}"));
        }
        Ok(result)
    }

    /// Preview and apply in one step (scripts and tests; the webview always
    /// shows the preview's summary and asks first).
    pub fn import_rois(&self, handle: u32, path: &str, mode: ImportMode) -> Result<EditResult, EditorError> {
        let preview = self.preview_import(handle, path, mode)?;
        self.apply_import(handle, preview.token)
    }

    fn import_request(
        &self,
        store: &super::Store,
        path: &Path,
        mode: ImportMode,
        fingerprint: Option<super::engine_api::Fingerprint>,
        dry_run: bool,
        expect_sha256: Option<String>,
    ) -> ImportRequest {
        let (session_id, condition, base_name, kind) = store.key.clone();
        ImportRequest {
            session_id,
            condition,
            base_name,
            kind,
            path: path.to_path_buf(),
            mode: mode.as_str().into(),
            fingerprint,
            width: store.labels.width(),
            height: store.labels.height(),
            dry_run,
            expect_sha256,
        }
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

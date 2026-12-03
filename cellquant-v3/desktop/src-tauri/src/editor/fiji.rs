//! ImageJ / Fiji: importing ROIs into a mask, and opening an image with its
//! RoiSet in Fiji.
//!
//! An import is staged by the engine (`POST /editor/{session}/import-rois`)
//! and applied by the same path as a Mask-menu operation
//! ([`EditorHost::run_op`]): the staged file is checked ([`super::check_staged`],
//! then its header and size), diffed into the labels under the history lock
//! as ONE undoable, journalled edit, and deleted.
//!
//! Fiji is found only from the path the person chose (kept by the webview)
//! or in well-known install folders, never in the dataset or output folders,
//! and is started with an argument list (no shell). Tests inject the launcher.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::engine_api::{ImportRequest, RoisetRequest};
use super::journal::EditKind;
use super::ops::{self, EditResult};
use super::{check_staged, is_reparse_point, EditorError, EditorHost, MenuOpGuard, StagedFile};

/// Starts a program with arguments, detached. Tests substitute a fake.
pub type Launcher = Arc<dyn Fn(&Path, &[PathBuf]) -> std::io::Result<()> + Send + Sync>;

/// The real launcher: `exe args...`, no shell, no console, not waited for.
pub fn system_launcher() -> Launcher {
    Arc::new(|exe: &Path, args: &[PathBuf]| {
        use std::os::windows::process::CommandExt;
        use std::process::{Command, Stdio};
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        let mut cmd = Command::new(exe);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
        if let Some(dir) = exe.parent() {
            cmd.current_dir(dir);
        }
        cmd.spawn().map(drop)
    })
}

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

/// The file name a Fiji or ImageJ launcher has:
/// `(?i)^(imagej|fiji)[\w.-]*\.exe$` (`ImageJ-win64.exe`, `fiji-windows-x64.exe`).
pub fn is_fiji_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let Some(stem) = lower.strip_suffix(".exe") else { return false };
    let rest = stem.strip_prefix("imagej").or_else(|| stem.strip_prefix("fiji"));
    rest.is_some_and(|r| r.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')))
}

const NOT_FOUND: &str = "Fiji was not found. Choose its program (fiji-windows-x64.exe or \
     ImageJ-win64.exe, in the Fiji.app folder) when Open in Fiji asks for it; \
     it is remembered for next time.";

/// `exe` if it may be started as Fiji: an absolute path to a plain file
/// (not a link or junction) named like Fiji's launcher, and not inside any
/// of `forbidden` (the dataset and output folders, which anyone with access
/// to the share can write to). Returns its canonical path.
pub fn validate_exe(exe: &Path, forbidden: &[PathBuf]) -> Result<PathBuf, EditorError> {
    let bad = |why: &str| EditorError::Invalid(format!("{} cannot be used as Fiji: {why}", exe.display()));
    if !exe.is_absolute() {
        return Err(bad("it is not a full path"));
    }
    let name = exe.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    if !is_fiji_name(name) {
        return Err(bad("choose Fiji's program, fiji-windows-x64.exe or ImageJ-win64.exe"));
    }
    let meta = std::fs::symlink_metadata(exe).map_err(|_| EditorError::NotFound(format!("{} does not exist", exe.display())))?;
    if meta.file_type().is_symlink() || is_reparse_point(&meta) || !meta.is_file() {
        return Err(bad("it is a link, not the program itself"));
    }
    let real = std::fs::canonicalize(exe).map_err(|_| EditorError::NotFound(format!("{} does not exist", exe.display())))?;
    for dir in forbidden {
        if let Ok(dir) = std::fs::canonicalize(dir) {
            if real.starts_with(&dir) {
                return Err(bad("it is inside the experiment's folders"));
            }
        }
    }
    Ok(real)
}

/// Where Fiji is usually installed, most likely first.
pub fn well_known_locations() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for var in ["ProgramFiles", "ProgramW6432", "LOCALAPPDATA", "USERPROFILE"] {
        if let Some(v) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            let root = PathBuf::from(v);
            if root.is_absolute() && !roots.contains(&root) {
                roots.push(root);
            }
        }
    }
    let mut out = Vec::new();
    for root in &roots {
        for folder in ["Fiji.app", "Fiji", "fiji"] {
            for exe in ["fiji-windows-x64.exe", "ImageJ-win64.exe"] {
                out.push(root.join(folder).join(exe));
                out.push(root.join(folder).join("Fiji.app").join(exe));
            }
        }
    }
    out
}

/// Fiji: `explicit` (the person's choice) when given, which must be valid;
/// otherwise the first valid well-known location.
pub fn find_fiji(explicit: &str, forbidden: &[PathBuf], candidates: &[PathBuf]) -> Result<PathBuf, EditorError> {
    let explicit = explicit.trim();
    if !explicit.is_empty() {
        return validate_exe(Path::new(explicit), forbidden);
    }
    candidates
        .iter()
        .find_map(|c| validate_exe(c, forbidden).ok())
        .ok_or_else(|| EditorError::NotFound(NOT_FOUND.into()))
}

/// A plain file (not a link) that exists, inside `dir`.
fn plain_file_in(path: &Path, dir: &Path, what: &str) -> Result<PathBuf, EditorError> {
    let meta = std::fs::symlink_metadata(path).map_err(|_| EditorError::NotFound(format!("the {what} {} does not exist", path.display())))?;
    if meta.file_type().is_symlink() || is_reparse_point(&meta) || !meta.is_file() {
        return Err(EditorError::Invalid(format!("the {what} {} is a link, not a file", path.display())));
    }
    let real = std::fs::canonicalize(path)?;
    let dir = std::fs::canonicalize(dir)?;
    if !real.starts_with(&dir) {
        return Err(EditorError::Invalid(format!("the {what} {} is not where it belongs", path.display())));
    }
    Ok(real)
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
    /// Refused like every edit for a view-only, preview or tracked store, and
    /// while another operation runs on the image; the store is saved first
    /// (a store in conflict refuses), the engine combines the file with the
    /// committed mask, and the staged result goes through [`check_staged`]
    /// and [`ops::apply_staged`] exactly as a menu operation's does.
    pub fn import_rois(&self, handle: u32, path: &str, mode: ImportMode) -> Result<EditResult, EditorError> {
        let store = self.editable_store(handle)?;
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
        let Some(base) = store.labels.fingerprint() else {
            let history = store.history();
            return Ok(ops::unchanged_result(
                &store,
                &history,
                Some("ROIs can be imported once the image has a saved mask: segment it or draw a cell first".into()),
            ));
        };
        let (session_id, condition, base_name, kind) = store.key.clone();
        let staged = self.0.engine.import_rois(&ImportRequest {
            session_id,
            condition,
            base_name,
            kind,
            path: src,
            mode: mode.as_str().into(),
            fingerprint: base,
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
        let mut result = self.edit_with(handle, EditKind::Apply, |store, history| {
            ops::apply_staged(store, history, &mask, base, label, &empty, &self.0.next_edit).map(|e| (e.result, e.segment))
        })?;
        if result.meta.edit_id != 0 {
            result.meta.message = Some(message);
        }
        Ok(result)
    }

    /// Open the image in Fiji with its RoiSet in the ROI Manager: save the
    /// store, have the engine bring the RoiSet up to date (any cell count),
    /// then start `Fiji <image> <RoiSet.zip>` detached. For a time-lapse the
    /// image is the time-lapse file, never the projection.
    ///
    /// `fiji_exe` is the person's choice, or empty to look in the usual
    /// install folders. Refused for a store that may not be edited (it has no
    /// RoiSet path), for an exe that is not Fiji's launcher or lies inside the
    /// dataset or output folders, and when Fiji is not found (`NotFound`).
    pub fn open_in_fiji(&self, handle: u32, fiji_exe: &str) -> Result<(), EditorError> {
        let store = self.editable_store(handle)?;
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
        let mut forbidden = vec![image_dir.clone(), output_dir];
        forbidden.extend(dataset_dir);
        let exe = find_fiji(fiji_exe, &forbidden, &well_known_locations())?;

        store.stats.wait_ready()?;
        self.save_store(&store, false)?;
        let (session_id, condition, base_name, kind) = store.key.clone();
        let report = self.0.engine.roiset(&RoisetRequest { session_id, condition, base_name, kind, auto: false })?;
        if !report.written || report.roiset_path != roiset {
            return Err(EditorError::Invalid("the engine did not write this image's RoiSet".into()));
        }
        let roiset = plain_file_in(&roiset, &mask_dir, "RoiSet")?;
        let image = plain_file_in(&image, &image_dir, "image")?;
        let launch = self.0.launcher.lock().unwrap_or_else(|e| e.into_inner()).clone();
        launch(&exe, &[image, roiset]).map_err(|e| EditorError::Io(format!("Fiji could not be started: {e}")))
    }

    /// Tests only (and integration tests): start Fiji through `launcher`.
    pub fn set_launcher(&self, launcher: Launcher) {
        *self.0.launcher.lock().unwrap_or_else(|e| e.into_inner()) = launcher;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fiji_names() {
        for ok in ["ImageJ-win64.exe", "fiji-windows-x64.exe", "Fiji.exe", "FIJI-WIN64.EXE", "imagej.exe", "fiji_2.exe"] {
            assert!(is_fiji_name(ok), "{ok}");
        }
        for bad in ["fiji.bat", "cmd.exe", "notfiji.exe", "fiji .exe", "fiji$.exe", "fiji.exe.lnk", "imagej", "Fiji.app"] {
            assert!(!is_fiji_name(bad), "{bad}");
        }
    }

    #[test]
    fn well_known_locations_are_absolute_fiji_names() {
        for p in well_known_locations() {
            assert!(p.is_absolute() && is_fiji_name(p.file_name().unwrap().to_str().unwrap()), "{}", p.display());
        }
    }
}

//! Which program CellQuant may start as Fiji, where that choice is kept, and
//! how it is started.
//!
//! The webview never names the program. The choice is made only in Rust:
//! - by the person, in the NATIVE file dialog that Rust opens itself
//!   (`editor_choose_fiji`), or
//! - by looking in well-known install folders (Program Files, the person's
//!   local programs folder, their profile) when nothing was chosen yet.
//!
//! It is kept per Windows user in `%LOCALAPPDATA%\CellQuant\fiji.json`
//! (`CELLQUANT_SETTINGS_DIR` overrides the folder, for tests), never in a
//! dataset or in the shared `%ProgramData%`, with the program's size, mtime
//! and SHA-256 as they were when it was chosen.
//!
//! At every launch the program is validated again ([`validate_exe`]): a
//! plain path on a FIXED local drive (no `\\server\share`, `\\?\UNC`, device
//! or `\\?\` paths, no network, removable or substituted drive), named like
//! Fiji's launcher, a regular file with no link, junction or other reparse
//! point anywhere on its path (and its real path, read from the open handle,
//! equal to the path given), and not inside the experiment's folders, the
//! per-user CellQuant folders or a temp folder. If its size, mtime or SHA-256
//! changed since it was chosen, the person is asked to confirm it again in
//! the native dialog instead of it being started. The Authenticode signature
//! is checked and logged, never required (Fiji's launcher is not signed).
//!
//! It is started with an argument list (no shell), a minimal environment (no
//! `CELLQUANT_*` token, no `JAVA_TOOL_OPTIONS`, a system-only `PATH`), the
//! Fiji folder as working directory, and only the image and RoiSet paths as
//! arguments; the program file is held open (others may read it, not change,
//! rename or delete it) from validation until it has been started.

use std::ffi::OsString;
use std::fs::File;
use std::io::Read;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{is_reparse_point, EditorError};

/// `GetDriveTypeW`: a fixed local disk.
pub const DRIVE_FIXED: u32 = 3;
/// Larger than any Fiji launcher by far; nothing bigger is hashed.
const MAX_EXE_BYTES: u64 = 1 << 30;
const MAX_SETTINGS_BYTES: u64 = 64 * 1024;
const SETTINGS_FILE: &str = "fiji.json";
const SETTINGS_VERSION: u32 = 1;
const FILE_SHARE_READ: u32 = 0x1;

/// What [`Launcher`] starts: `exe args...` in `cwd`, with exactly `env`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchSpec {
    pub exe: PathBuf,
    pub args: Vec<PathBuf>,
    pub cwd: PathBuf,
    pub env: Vec<(OsString, OsString)>,
}

/// Starts a program, detached. Tests substitute a fake that records the spec.
pub type Launcher = Arc<dyn Fn(&LaunchSpec) -> std::io::Result<()> + Send + Sync>;

/// What the native "choose Fiji" dialog shows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialogRequest {
    pub title: String,
    pub start_dir: Option<PathBuf>,
}

/// The native file dialog, opened by Rust: the file chosen, `None` when cancelled.
pub type Dialog = Arc<dyn Fn(&DialogRequest) -> Option<PathBuf> + Send + Sync>;

/// Where Fiji notes go (the desktop log).
pub type Log = Arc<dyn Fn(&str) + Send + Sync>;

/// What the operating system says about a path. Tests substitute fakes.
pub trait Probes: Send + Sync {
    /// `GetDriveTypeW` of a drive root (`C:\`).
    fn drive_type(&self, root: &Path) -> u32;
    /// The real path of the open `file` (`GetFinalPathNameByHandleW`, DOS
    /// volume names): `\\?\C:\...`, or `\\?\UNC\...` on a share. `path` is
    /// the path it was opened by.
    fn final_path(&self, file: &File, path: &Path) -> std::io::Result<PathBuf>;
    /// The program's Authenticode signature, in words (logged; never required).
    fn signature(&self, path: &Path) -> String;
}

/// The real [`Probes`].
pub struct SystemProbes;

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain(Some(0)).collect()
}

impl Probes for SystemProbes {
    fn drive_type(&self, root: &Path) -> u32 {
        use windows::core::PCWSTR;
        use windows::Win32::Storage::FileSystem::GetDriveTypeW;
        let root = wide(root);
        unsafe { GetDriveTypeW(PCWSTR(root.as_ptr())) }
    }

    fn final_path(&self, file: &File, _path: &Path) -> std::io::Result<PathBuf> {
        use std::os::windows::io::AsRawHandle;
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::Storage::FileSystem::{GetFinalPathNameByHandleW, GETFINALPATHNAMEBYHANDLE_FLAGS};
        // FILE_NAME_NORMALIZED | VOLUME_NAME_DOS (both 0).
        let flags = GETFINALPATHNAMEBYHANDLE_FLAGS(0);
        let handle = HANDLE(file.as_raw_handle());
        let mut buf = vec![0u16; 1024];
        loop {
            let n = unsafe { GetFinalPathNameByHandleW(handle, &mut buf, flags) } as usize;
            if n == 0 {
                return Err(std::io::Error::last_os_error());
            }
            if n < buf.len() {
                buf.truncate(n);
                return Ok(PathBuf::from(OsString::from_wide(&buf)));
            }
            if n > 1 << 16 {
                return Err(std::io::Error::other("the path is too long"));
            }
            buf.resize(n + 1, 0);
        }
    }

    fn signature(&self, path: &Path) -> String {
        use windows::core::PCWSTR;
        use windows::Win32::Foundation::{HWND, INVALID_HANDLE_VALUE, TRUST_E_NOSIGNATURE, TRUST_E_SUBJECT_FORM_UNKNOWN};
        use windows::Win32::Security::WinTrust::{
            WinVerifyTrust, WINTRUST_ACTION_GENERIC_VERIFY_V2, WINTRUST_DATA, WINTRUST_FILE_INFO, WTD_CACHE_ONLY_URL_RETRIEVAL,
            WTD_CHOICE_FILE, WTD_REVOCATION_CHECK_NONE, WTD_REVOKE_NONE, WTD_STATEACTION_CLOSE, WTD_STATEACTION_VERIFY,
            WTD_UI_NONE,
        };
        let name = wide(path);
        let mut file_info = WINTRUST_FILE_INFO {
            cbStruct: std::mem::size_of::<WINTRUST_FILE_INFO>() as u32,
            pcwszFilePath: PCWSTR(name.as_ptr()),
            ..Default::default()
        };
        let mut data = WINTRUST_DATA {
            cbStruct: std::mem::size_of::<WINTRUST_DATA>() as u32,
            dwUIChoice: WTD_UI_NONE,
            fdwRevocationChecks: WTD_REVOKE_NONE,
            dwUnionChoice: WTD_CHOICE_FILE,
            dwStateAction: WTD_STATEACTION_VERIFY,
            // Never fetch anything from the network for this check.
            dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
            ..Default::default()
        };
        data.Anonymous.pFile = &mut file_info;
        let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
        let no_ui = HWND(INVALID_HANDLE_VALUE.0);
        let status = unsafe { WinVerifyTrust(no_ui, &mut action, (&mut data as *mut WINTRUST_DATA).cast()) };
        data.dwStateAction = WTD_STATEACTION_CLOSE;
        unsafe { WinVerifyTrust(no_ui, &mut action, (&mut data as *mut WINTRUST_DATA).cast()) };
        match status {
            0 => "Authenticode: signed, and Windows trusts the signature".into(),
            s if s == TRUST_E_NOSIGNATURE.0 => "Authenticode: not signed".into(),
            s if s == TRUST_E_SUBJECT_FORM_UNKNOWN.0 => "Authenticode: not a program Windows can check".into(),
            s => format!("Authenticode: the signature is not trusted (0x{:08X})", s as u32),
        }
    }
}

/// Everything Fiji needs from the system; [`FijiEnv::system`] is the real one.
#[derive(Clone)]
pub struct FijiEnv {
    /// The file the choice is kept in; `None`: it cannot be kept (no `%LOCALAPPDATA%`).
    pub settings: Option<PathBuf>,
    pub probes: Arc<dyn Probes>,
    pub dialog: Dialog,
    pub launcher: Launcher,
    /// Folders looked in for Fiji when nothing was chosen.
    pub search_roots: Vec<PathBuf>,
    /// Folders Fiji may never be started from, whatever the session: the
    /// per-user CellQuant folders and the temp folders.
    pub system_forbidden: Vec<PathBuf>,
    pub log: Log,
}

fn env_dir(var: &str) -> Option<PathBuf> {
    std::env::var_os(var).filter(|v| !v.is_empty()).map(PathBuf::from).filter(|p| p.is_absolute())
}

impl FijiEnv {
    /// The real system: settings under `%LOCALAPPDATA%\CellQuant`, the
    /// native dialog unavailable until [`super::EditorHost::set_fiji_dialog`]
    /// (lib.rs) gives the app's, the real launcher, notes in the desktop log.
    pub fn system() -> FijiEnv {
        FijiEnv {
            settings: settings_path_from(std::env::var_os("CELLQUANT_SETTINGS_DIR"), std::env::var_os("LOCALAPPDATA")),
            probes: Arc::new(SystemProbes),
            dialog: Arc::new(|_| None),
            launcher: system_launcher(),
            search_roots: search_roots_from(std::env::var_os("CELLQUANT_FIJI_SEARCH_ROOTS")),
            system_forbidden: system_forbidden(),
            log: Arc::new(|line: &str| {
                use std::io::Write;
                let dir = crate::engine::engine_log_dir();
                let _ = std::fs::create_dir_all(&dir);
                let path = crate::engine::engine_log_path(&dir);
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                    let now = chrono::Local::now().format("%Y-%m-%d %H:%M:%S");
                    let _ = writeln!(f, "[{now}] [fiji] {line}");
                }
            }),
        }
    }
}

/// `<CELLQUANT_SETTINGS_DIR>\fiji.json`, else `%LOCALAPPDATA%\CellQuant\fiji.json`.
pub fn settings_path_from(override_dir: Option<OsString>, local_app_data: Option<OsString>) -> Option<PathBuf> {
    let absolute = |v: Option<OsString>| v.filter(|v| !v.is_empty()).map(PathBuf::from).filter(|p| p.is_absolute());
    if let Some(dir) = absolute(override_dir) {
        return Some(dir.join(SETTINGS_FILE));
    }
    absolute(local_app_data).map(|d| d.join("CellQuant").join(SETTINGS_FILE))
}

/// The install roots Fiji is looked for under: `CELLQUANT_FIJI_SEARCH_ROOTS`
/// (`;`-separated; empty: look nowhere), else Program Files, the person's
/// local programs folder and their profile.
pub fn search_roots_from(override_roots: Option<OsString>) -> Vec<PathBuf> {
    if let Some(list) = override_roots {
        return list
            .to_string_lossy()
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .collect();
    }
    let mut roots: Vec<PathBuf> = Vec::new();
    let local = env_dir("LOCALAPPDATA");
    for root in [env_dir("ProgramFiles"), env_dir("ProgramW6432"), local.as_ref().map(|l| l.join("Programs")), local, env_dir("USERPROFILE")]
        .into_iter()
        .flatten()
    {
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
    roots
}

/// Where Fiji is usually installed under `roots`, most likely first.
pub fn candidates(roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for root in roots {
        for folder in ["Fiji.app", "Fiji", "fiji"] {
            for exe in ["fiji-windows-x64.exe", "ImageJ-win64.exe"] {
                out.push(root.join(folder).join(exe));
                out.push(root.join(folder).join("Fiji.app").join(exe));
            }
        }
    }
    out
}

/// The per-user CellQuant folders (settings, logs, cache, staged files) and
/// the temp folders: places other programs or downloads write to.
pub fn system_forbidden() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let local = env_dir("LOCALAPPDATA");
    let system_root = env_dir("SystemRoot");
    let candidates = [
        local.as_ref().map(|l| l.join("CellQuant")),
        local.as_ref().map(|l| l.join("Temp")),
        env_dir("ProgramData").map(|p| p.join("CellQuant")),
        env_dir("CELLQUANT_DATA_DIR"),
        env_dir("CELLQUANT_CACHE_DIR"),
        env_dir("CELLQUANT_LOG_DIR"),
        env_dir("CELLQUANT_SETTINGS_DIR"),
        env_dir("TEMP"),
        env_dir("TMP"),
        Some(std::env::temp_dir()).filter(|p| p.is_absolute()),
        system_root.map(|s| s.join("Temp")),
    ];
    for dir in candidates.into_iter().flatten() {
        if !out.contains(&dir) {
            out.push(dir);
        }
    }
    out
}

/// The file name a Fiji or ImageJ launcher has:
/// `(?i)^(imagej|fiji)[\w.-]*\.exe$` (`ImageJ-win64.exe`, `fiji-windows-x64.exe`).
pub fn is_fiji_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let Some(stem) = lower.strip_suffix(".exe") else { return false };
    let rest = stem.strip_prefix("imagej").or_else(|| stem.strip_prefix("fiji"));
    rest.is_some_and(|r| r.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')))
}

/// A program's size, modification time and SHA-256.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stamp {
    pub size: u64,
    pub mtime_ns: i64,
    pub sha256: String,
}

/// A program that may be started as Fiji, held open (shared for reading
/// only) so that it cannot be changed, renamed or deleted until it is dropped.
#[derive(Debug)]
pub struct Validated {
    /// Its real path (`C:\...`).
    pub path: PathBuf,
    pub stamp: Stamp,
    _held: File,
}

/// `path` as a plain `X:\a\b` path: a drive letter, a root and plain names
/// only. Refuses UNC, `\\?\`, `\\?\UNC`, device (`\\.\`) and relative paths,
/// and `.` or `..` parts.
pub fn plain_disk_path(path: &Path) -> Result<PathBuf, String> {
    let mut parts = path.components();
    match parts.next() {
        Some(Component::Prefix(p)) => match p.kind() {
            Prefix::Disk(_) => {}
            Prefix::UNC(..) | Prefix::VerbatimUNC(..) => return Err("it is on a network share".into()),
            Prefix::DeviceNS(_) => return Err("it is a device path".into()),
            Prefix::Verbatim(_) | Prefix::VerbatimDisk(_) => return Err("it is a \\\\?\\ path; choose it by its normal path".into()),
        },
        _ => return Err("it is not a full path with a drive letter".into()),
    }
    if parts.next() != Some(Component::RootDir) {
        return Err("it is not a full path with a drive letter".into());
    }
    let mut out = PathBuf::from(path.components().next().unwrap().as_os_str());
    out.push("\\");
    let mut names = 0;
    for part in parts {
        match part {
            Component::Normal(name) => {
                out.push(name);
                names += 1;
            }
            _ => return Err("it has . or .. in it".into()),
        }
    }
    if names == 0 {
        return Err("it is a drive, not a program".into());
    }
    Ok(out)
}

/// A real path from [`Probes::final_path`] as a plain path: `\\?\C:\x` →
/// `C:\x`; a share (`\\?\UNC\...`) or a volume GUID path is refused.
fn final_as_plain(real: &Path) -> Result<PathBuf, String> {
    let s = real.to_string_lossy();
    let rest = s.strip_prefix(r"\\?\").unwrap_or(&s);
    if rest.len() >= 4 && rest[..4].eq_ignore_ascii_case("UNC\\") {
        return Err("it is really on a network share".into());
    }
    plain_disk_path(Path::new(rest)).map_err(|e| format!("its real location is not usable ({e})"))
}

fn lower(path: &Path) -> Vec<String> {
    path.components().map(|c| c.as_os_str().to_string_lossy().to_lowercase()).collect()
}

/// `path` equals `dir` or is inside it (case-insensitive, by whole names).
pub fn is_within(path: &Path, dir: &Path) -> bool {
    let (p, d) = (lower(path), lower(dir));
    !d.is_empty() && p.len() >= d.len() && p[..d.len()] == d[..]
}

/// `dir` by its real path when it exists (links followed), else as given.
fn real_dir(dir: &Path) -> PathBuf {
    std::fs::canonicalize(dir)
        .ok()
        .and_then(|r| final_as_plain(&r).ok())
        .or_else(|| plain_disk_path(dir).ok())
        .unwrap_or_else(|| dir.to_path_buf())
}

fn stamp_of(file: &File) -> Result<Stamp, std::io::Error> {
    let meta = file.metadata()?;
    if meta.len() > MAX_EXE_BYTES {
        return Err(std::io::Error::other("it is far too large to be Fiji's launcher"));
    }
    let mtime_ns = meta
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX))
        .unwrap_or(0);
    let mut hasher = Sha256::new();
    let mut reader = file;
    let mut buf = vec![0u8; 1 << 16];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > MAX_EXE_BYTES {
            return Err(std::io::Error::other("it is far too large to be Fiji's launcher"));
        }
        hasher.update(&buf[..n]);
    }
    let sha256 = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    Ok(Stamp { size: meta.len(), mtime_ns, sha256 })
}

/// `exe` if it may be started as Fiji (see the module documentation),
/// held open. `forbidden`: folders it may not be inside (the experiment's,
/// the per-user CellQuant and temp folders).
pub fn validate_exe(exe: &Path, forbidden: &[PathBuf], probes: &dyn Probes) -> Result<Validated, EditorError> {
    let bad = |why: &str| EditorError::Invalid(format!("{} cannot be used as Fiji: {why}", exe.display()));
    let plain = plain_disk_path(exe).map_err(|e| bad(&e))?;
    let name = plain.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    if !is_fiji_name(name) {
        return Err(bad("choose Fiji's program, fiji-windows-x64.exe or ImageJ-win64.exe"));
    }
    let root = PathBuf::from(format!("{}\\", plain.components().next().unwrap().as_os_str().to_string_lossy()));
    if probes.drive_type(&root) != DRIVE_FIXED {
        return Err(bad("it is not on a fixed local drive (network, removable and other drives are refused)"));
    }
    // No link, junction or other reparse point on the way, nor the file itself.
    let mut walk = root.clone();
    let names: Vec<_> = plain.components().skip(2).collect();
    for (i, part) in names.iter().enumerate() {
        walk.push(part.as_os_str());
        let meta = std::fs::symlink_metadata(&walk).map_err(|_| EditorError::NotFound(format!("{} does not exist", exe.display())))?;
        if meta.file_type().is_symlink() || is_reparse_point(&meta) {
            return Err(bad("a link, junction or other reparse point is on its path; choose the program at its real location"));
        }
        let last = i + 1 == names.len();
        if last && !meta.is_file() {
            return Err(bad("it is not a regular file"));
        }
    }
    // Held open, shared for reading only: nobody can change, rename or delete it now.
    let held = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(&plain)
        .map_err(|e| bad(&format!("it cannot be opened ({e})")))?;
    if !held.metadata().map(|m| m.is_file()).unwrap_or(false) {
        return Err(bad("it is not a regular file"));
    }
    let real = probes.final_path(&held, &plain).map_err(|e| bad(&format!("its real location cannot be read ({e})")))?;
    let real = final_as_plain(&real).map_err(|e| bad(&e))?;
    if lower(&real) != lower(&plain) {
        return Err(bad("it is reached through a link, junction or substituted drive; choose the program at its real location"));
    }
    for dir in forbidden {
        if is_within(&real, &real_dir(dir)) {
            return Err(bad("it is inside a folder programs are never started from (the experiment's folders, CellQuant's own folders or a temp folder)"));
        }
    }
    let stamp = stamp_of(&held).map_err(|e| bad(&e.to_string()))?;
    Ok(Validated { path: real, stamp, _held: held })
}

/// Largest ROI file an import reads (the engine's own bound on what it reads from one).
pub const MAX_ROI_FILE_BYTES: u64 = 1 << 30;

/// An ROI file the person chose, checked and held open (shared for reading
/// only: it cannot be changed, renamed or deleted until this is dropped).
#[derive(Debug)]
pub struct ValidatedFile {
    /// Its real path (`C:\...`), the one the engine is given.
    pub path: PathBuf,
    _held: File,
}

/// `path` if an import may read it: a plain `X:\...` path (never a share,
/// device or `\?\` path) of an `.roi` or `.zip` regular file, at most
/// [`MAX_ROI_FILE_BYTES`], with no link, junction or other reparse point on
/// its way and reached at its real location; on a fixed local drive, or
/// inside one of `allowed` (the experiment's own folders, wherever they are).
pub fn validate_roi_file(path: &Path, allowed: &[PathBuf], probes: &dyn Probes) -> Result<ValidatedFile, EditorError> {
    let bad = |why: &str| EditorError::Invalid(format!("{} cannot be imported: {why}", path.display()));
    let plain = plain_disk_path(path).map_err(|e| bad(&e))?;
    let ext = plain.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    if ext != "roi" && ext != "zip" {
        return Err(bad("choose an ImageJ .roi file or a RoiSet .zip"));
    }
    let root = PathBuf::from(format!("{}\\", plain.components().next().unwrap().as_os_str().to_string_lossy()));
    let names: Vec<_> = plain.components().skip(2).collect();
    let mut walk = root.clone();
    for (i, part) in names.iter().enumerate() {
        walk.push(part.as_os_str());
        let meta = std::fs::symlink_metadata(&walk).map_err(|_| EditorError::NotFound(format!("{} was not found", path.display())))?;
        if meta.file_type().is_symlink() || is_reparse_point(&meta) {
            return Err(bad("a link, junction or other reparse point is on its path; choose the file at its real location"));
        }
        if i + 1 == names.len() && !meta.is_file() {
            return Err(bad("it is not a regular file"));
        }
    }
    let held = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(&plain)
        .map_err(|e| bad(&format!("it cannot be opened ({e})")))?;
    let meta = held.metadata().map_err(|e| bad(&e.to_string()))?;
    if !meta.is_file() {
        return Err(bad("it is not a regular file"));
    }
    if meta.len() > MAX_ROI_FILE_BYTES {
        return Err(bad(&format!("it is larger than {} MB", MAX_ROI_FILE_BYTES >> 20)));
    }
    let real = probes.final_path(&held, &plain).map_err(|e| bad(&format!("its real location cannot be read ({e})")))?;
    let real = final_as_plain(&real).map_err(|e| bad(&e))?;
    if lower(&real) != lower(&plain) {
        return Err(bad("it is reached through a link, junction or substituted drive; choose the file at its real location"));
    }
    let inside_experiment = allowed.iter().any(|dir| is_within(&real, &real_dir(dir)));
    if !inside_experiment && probes.drive_type(&root) != DRIVE_FIXED {
        return Err(bad("it is not on a fixed local drive or in the experiment's folders (copy it there first)"));
    }
    Ok(ValidatedFile { path: real, _held: held })
}

/// The kept choice: the program and its [`Stamp`] when it was chosen.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FijiChoice {
    pub version: u32,
    pub exe: PathBuf,
    #[serde(flatten)]
    pub stamp: Stamp,
    /// `"chosen"` (the native dialog) or `"found"` (a well-known folder).
    pub how: String,
}

impl FijiChoice {
    pub fn of(v: &Validated, how: &str) -> FijiChoice {
        FijiChoice { version: SETTINGS_VERSION, exe: v.path.clone(), stamp: v.stamp.clone(), how: how.into() }
    }
}

/// The kept choice in `path`, if there is a valid one (a plain, small file).
pub fn load_choice(path: &Path) -> Option<FijiChoice> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || is_reparse_point(&meta) || !meta.is_file() || meta.len() > MAX_SETTINGS_BYTES {
        return None;
    }
    let text = std::fs::read(path).ok()?;
    let choice: FijiChoice = serde_json::from_slice(&text).ok()?;
    (choice.version == SETTINGS_VERSION).then_some(choice)
}

/// Keep `choice` in `path`: written beside it, then renamed over it.
pub fn store_choice(path: &Path, choice: &FijiChoice) -> Result<(), EditorError> {
    use std::io::Write;
    let dir = path.parent().ok_or_else(|| EditorError::Io("the settings file has no folder".into()))?;
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".{SETTINGS_FILE}.{:016x}.tmp", rand::random::<u64>()));
    let write = || -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        f.write_all(&serde_json::to_vec_pretty(choice).map_err(std::io::Error::other)?)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    };
    write().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        EditorError::Io(format!("the choice of Fiji could not be kept in {}: {e}", path.display()))
    })
}

/// The environment Fiji is started with: the variables Windows programs and
/// Java need to find the user's folders, and a `PATH` of system folders only.
/// Nothing of CellQuant's own (`CELLQUANT_*`, the engine token) or that
/// changes how Java starts (`JAVA_TOOL_OPTIONS`, `CLASSPATH`, ...).
pub fn minimal_env(vars: impl IntoIterator<Item = (OsString, OsString)>) -> Vec<(OsString, OsString)> {
    const KEEP: &[&str] = &[
        "SystemRoot", "windir", "SystemDrive", "TEMP", "TMP", "USERPROFILE", "USERNAME", "USERDOMAIN", "HOMEDRIVE", "HOMEPATH",
        "APPDATA", "LOCALAPPDATA", "ProgramData", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "CommonProgramFiles",
        "PUBLIC", "ALLUSERSPROFILE", "COMPUTERNAME", "OS", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS", "PATHEXT",
    ];
    let mut out: Vec<(OsString, OsString)> = Vec::new();
    let mut system_root: Option<OsString> = None;
    for (k, v) in vars {
        let key = k.to_string_lossy();
        if let Some(keep) = KEEP.iter().find(|n| n.eq_ignore_ascii_case(&key)) {
            if keep.eq_ignore_ascii_case("SystemRoot") {
                system_root = Some(v.clone());
            }
            out.push((OsString::from(*keep), v));
        }
    }
    let root = system_root.map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    let path = [root.join("System32"), root.clone(), root.join("System32").join("Wbem")]
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(";");
    out.push((OsString::from("PATH"), OsString::from(path)));
    out
}

/// A launch argument: a plain `X:\...` path of an existing regular file
/// inside `dir`, never anything that could read as an option. Returns its real path.
pub fn launch_arg(path: &Path, dir: &Path, what: &str) -> Result<PathBuf, EditorError> {
    let bad = |why: &str| EditorError::Invalid(format!("the {what} {} cannot be given to Fiji: {why}", path.display()));
    if path.to_string_lossy().starts_with('-') {
        return Err(bad("it reads as an option"));
    }
    let plain = plain_disk_path(path).map_err(|e| bad(&e))?;
    let meta = std::fs::symlink_metadata(&plain).map_err(|_| EditorError::NotFound(format!("the {what} {} does not exist", path.display())))?;
    if meta.file_type().is_symlink() || is_reparse_point(&meta) || !meta.is_file() {
        return Err(bad("it is a link, not a file"));
    }
    let real = std::fs::canonicalize(&plain).map_err(|e| bad(&e.to_string()))?;
    let real = final_as_plain(&real).map_err(|e| bad(&e))?;
    if !is_within(&real, &real_dir(dir)) {
        return Err(bad("it is not in the experiment's folders"));
    }
    if real.to_string_lossy().starts_with('-') {
        return Err(bad("it reads as an option"));
    }
    Ok(real)
}

/// The real launcher: `exe args...` with exactly `env`, in `cwd`, no shell,
/// no console, not waited for.
pub fn system_launcher() -> Launcher {
    Arc::new(|spec: &LaunchSpec| {
        use std::os::windows::process::CommandExt;
        use std::process::{Command, Stdio};
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        Command::new(&spec.exe)
            .args(&spec.args)
            .env_clear()
            .envs(spec.env.iter().map(|(k, v)| (k, v)))
            .current_dir(&spec.cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP)
            .spawn()
            .map(drop)
    })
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
    fn candidates_are_absolute_fiji_names() {
        let roots = search_roots_from(None);
        for p in candidates(&roots) {
            assert!(p.is_absolute() && is_fiji_name(p.file_name().unwrap().to_str().unwrap()), "{}", p.display());
        }
        assert!(search_roots_from(Some("".into())).is_empty(), "an empty override: look nowhere");
        assert_eq!(search_roots_from(Some(r"C:\A b;relative; D:\c ".into())), vec![PathBuf::from(r"C:\A b"), PathBuf::from(r"D:\c")]);
    }

    #[test]
    fn plain_disk_paths_only() {
        assert_eq!(plain_disk_path(Path::new(r"C:\Fiji b\fiji.exe")).unwrap(), PathBuf::from(r"C:\Fiji b\fiji.exe"));
        assert_eq!(plain_disk_path(Path::new(r"C:/Fiji/./fiji.exe")).unwrap(), PathBuf::from(r"C:\Fiji\fiji.exe"));
        for bad in [
            r"\\server\share\Fiji\fiji.exe",
            r"\\?\UNC\server\share\fiji.exe",
            r"\\?\C:\Fiji\fiji.exe",
            r"\\.\C:\Fiji\fiji.exe",
            r"\\?\GLOBALROOT\Device\HarddiskVolume3\fiji.exe",
            r"C:Fiji\fiji.exe",
            r"\Fiji\fiji.exe",
            r"fiji.exe",
            r"C:\Fiji\..\Windows\fiji.exe",
            r"C:\",
        ] {
            assert!(plain_disk_path(Path::new(bad)).is_err(), "{bad}");
        }
        assert_eq!(final_as_plain(Path::new(r"\\?\C:\A\fiji.exe")).unwrap(), PathBuf::from(r"C:\A\fiji.exe"));
        assert!(final_as_plain(Path::new(r"\\?\UNC\srv\s\fiji.exe")).is_err());
        assert!(final_as_plain(Path::new(r"\\?\Volume{0b1c}\fiji.exe")).is_err());
    }

    #[test]
    fn within_is_by_whole_names_and_ignores_case() {
        assert!(is_within(Path::new(r"C:\Data\Plate\x.exe"), Path::new(r"c:\data")));
        assert!(!is_within(Path::new(r"C:\Data2\x.exe"), Path::new(r"C:\Data")));
        assert!(!is_within(Path::new(r"C:\x.exe"), Path::new("")));
    }

    #[test]
    fn settings_live_per_user() {
        assert_eq!(settings_path_from(None, Some(r"C:\Users\Saini Lab\AppData\Local".into())).unwrap(),
                   PathBuf::from(r"C:\Users\Saini Lab\AppData\Local\CellQuant\fiji.json"));
        assert_eq!(settings_path_from(Some(r"D:\t s".into()), Some(r"C:\L".into())).unwrap(), PathBuf::from(r"D:\t s\fiji.json"));
        assert_eq!(settings_path_from(Some("".into()), None), None);
        assert_eq!(settings_path_from(Some("relative".into()), Some("also".into())), None);
    }

    #[test]
    fn minimal_env_keeps_only_the_user_folders_and_a_system_path() {
        let vars = [
            ("SystemRoot", r"C:\Windows"),
            ("USERPROFILE", r"C:\Users\Saini Lab"),
            ("temp", r"C:\T"),
            ("CELLQUANT_LAUNCH_TOKEN", "secret"),
            ("JAVA_TOOL_OPTIONS", "-javaagent:evil.jar"),
            ("_JAVA_OPTIONS", "-Xmx1m"),
            ("CLASSPATH", r"C:\evil"),
            ("PATH", r"C:\evil;C:\Windows\System32"),
            ("PYTHONPATH", r"C:\x"),
        ]
        .map(|(k, v)| (OsString::from(k), OsString::from(v)));
        let env = minimal_env(vars);
        let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.to_string_lossy().into_owned());
        assert_eq!(get("USERPROFILE").as_deref(), Some(r"C:\Users\Saini Lab"));
        assert_eq!(get("TEMP").as_deref(), Some(r"C:\T"), "names take their usual spelling");
        assert_eq!(get("PATH").as_deref(), Some(r"C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem"));
        for gone in ["CELLQUANT_LAUNCH_TOKEN", "JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS", "CLASSPATH", "PYTHONPATH"] {
            assert!(get(gone).is_none(), "{gone}");
        }
        assert_eq!(env.iter().filter(|(k, _)| k == "PATH").count(), 1);
    }

    #[test]
    fn the_real_probes_answer_for_this_machine() {
        let dir = tempfile::Builder::new().prefix("cq probe ").tempdir().unwrap();
        let p = dir.path().join("fiji.exe");
        std::fs::write(&p, b"MZ").unwrap();
        let f = File::open(&p).unwrap();
        let real = SystemProbes.final_path(&f, &p).unwrap();
        assert!(is_within(&final_as_plain(&real).unwrap(), &real_dir(dir.path())), "{}", real.display());
        let root = PathBuf::from(format!("{}\\", plain_disk_path(&real_dir(dir.path())).unwrap().components().next().unwrap().as_os_str().to_string_lossy()));
        assert_eq!(SystemProbes.drive_type(&root), DRIVE_FIXED, "{}", root.display());
        assert_eq!(SystemProbes.signature(&p), "Authenticode: not a program Windows can check");
        // A real, unsigned program: this test binary.
        let unsigned = dir.path().join("unsigned.exe");
        std::fs::copy(std::env::current_exe().unwrap(), &unsigned).unwrap();
        assert_eq!(SystemProbes.signature(&unsigned), "Authenticode: not signed");
    }

    #[test]
    fn a_held_program_cannot_be_changed_or_renamed() {
        let dir = tempfile::Builder::new().prefix("cq hold ").tempdir().unwrap();
        let p = dir.path().join("Fiji.app").join("fiji-windows-x64.exe");
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b"MZ fiji").unwrap();
        let v = validate_exe(&p, &[], &SystemProbes).unwrap();
        assert_eq!(v.stamp.size, 7);
        assert!(std::fs::OpenOptions::new().write(true).open(&p).is_err(), "no writer while held");
        assert!(std::fs::rename(&p, p.with_extension("old")).is_err(), "no rename while held");
        assert!(std::fs::remove_file(&p).is_err(), "no delete while held");
        assert!(std::fs::read(&p).is_ok(), "readers are fine");
        drop(v);
        std::fs::write(&p, b"MZ other").unwrap();
    }
}

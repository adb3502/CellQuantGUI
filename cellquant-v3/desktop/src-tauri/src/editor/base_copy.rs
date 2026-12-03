//! A copy of the mask file a store's edits are based on, so that the edits
//! can still be written out in full after the file was replaced underneath
//! the editor ("Keep my edits (overwrite)").
//!
//! The store holds only the tiles it has read; every other tile exists only
//! in its base file. When that file is replaced (a re-segmentation, another
//! window), those pixels would be gone, and writing them from the new file
//! would make a mixed mask. So when a store first gets an edit on a base
//! (after opening, or after a save moved its base), a background thread
//! copies the base file to the per-user staged folder:
//!
//! - never in the project folder, and never for a read-only, view-only or
//!   preview store (they never edit);
//! - off the edit path: an edit only starts the thread;
//! - band by band, each band a checked read of the base (fingerprint and
//!   header before and after, see [`MaskSource::read`]), so the file is not
//!   held open (the engine's replace must not be blocked) and a copy of a
//!   file that changed while copying is thrown away (the next edit tries
//!   again);
//! - skipped silently when the folder lacks room for it (twice its size plus
//!   256 MB must be free); saving then works as without it.
//!
//! The copy is `cq-base-<pid>-<16 hex>.npy`, created exclusively. It is
//! deleted when it stops being the base (a save), on a discard, and when the
//! store goes; copies left by a process that is gone are swept the first time
//! an editable mask is opened from that staged folder.
//!
//! A copy the store's edit journal records ([`super::journal`]) is **kept**:
//! after a crash, replay needs the file the edits were made on when the mask
//! has been replaced since. A kept copy has a sidecar `<copy stem>.owner`
//! naming its journal; the sweep spares a dead process's copy while that
//! journal exists, and the journal deletes its copies when it is resolved
//! (a save, a discard, or the image closed with nothing unsaved).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::engine_api::Fingerprint;
use super::labels::{fingerprint, MaskSource};
use super::npy;
use super::save::{create_exclusive, pid_alive, pid_and_random, random_hex};
use super::EditorError;

/// Bytes copied per checked read.
const BAND: usize = 8 << 20;
/// Free space a copy must leave on the staged folder's drive.
const SPARE_BYTES: u64 = 256 << 20;

/// A complete copy of the base file `base`, readable like the mask itself.
/// Deleted from disk when dropped.
#[derive(Debug)]
pub struct BaseCopy {
    pub path: PathBuf,
    /// The fingerprint of the mask file this is a copy of.
    pub base: Fingerprint,
    /// The copy, with its own fingerprint and the mask's header.
    pub(crate) source: MaskSource,
    /// Recorded in a journal: the journal deletes it, not dropping it.
    kept: AtomicBool,
}

impl BaseCopy {
    /// The copy is the journal's to delete from now on ([`delete_kept`]).
    pub(crate) fn keep(&self) {
        self.kept.store(true, Ordering::SeqCst);
    }

    pub fn is_kept(&self) -> bool {
        self.kept.load(Ordering::SeqCst)
    }
}

impl Drop for BaseCopy {
    fn drop(&mut self) {
        if !self.is_kept() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// `<copy stem>.owner` beside the copy: the journal that keeps it.
pub fn owner_path(copy: &Path) -> PathBuf {
    copy.with_extension("owner")
}

/// Record that `journal` keeps the copy at `copy` (best effort: without the
/// sidecar, a later sweep may delete the copy, and recovery then falls back
/// to setting the journal aside).
pub(crate) fn write_owner(copy: &Path, journal: &Path) -> Result<(), EditorError> {
    let mut f = create_exclusive(&owner_path(copy))?;
    f.write_all(journal.as_os_str().to_string_lossy().as_bytes())?;
    f.sync_all()?;
    Ok(())
}

/// Delete a kept copy and its sidecar.
pub(crate) fn delete_kept(copy: &Path) {
    let _ = std::fs::remove_file(copy);
    let _ = std::fs::remove_file(owner_path(copy));
}

/// Where a store's copy stands.
#[derive(Default)]
pub(crate) enum CopyState {
    #[default]
    None,
    /// A thread is making one.
    Copying,
    Ready(Arc<BaseCopy>),
}

/// The pid in `file_name` if it is a base copy (`cq-base-<pid>-<16 hex>.npy`).
pub fn copy_pid(file_name: &str) -> Option<u32> {
    pid_and_random(file_name.strip_prefix("cq-base-")?.strip_suffix(".npy")?)
}

/// Delete base copies in `staged_dir` left by processes that are gone, unless
/// a journal that still exists keeps them (see the module doc). Best effort.
pub fn sweep_orphans(staged_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(staged_dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if let Some(stem) = name.strip_suffix(".owner") {
            // A sidecar whose copy is gone.
            let copy = staged_dir.join(format!("{stem}.npy"));
            if copy_pid(&format!("{stem}.npy")).is_some() && !copy.exists() && entry.file_type().is_ok_and(|t| t.is_file()) {
                let _ = std::fs::remove_file(entry.path());
            }
            continue;
        }
        let Some(pid) = copy_pid(name) else { continue };
        if pid_alive(pid) || !entry.file_type().is_ok_and(|t| t.is_file()) {
            continue;
        }
        if owner_journal(&entry.path()).is_some_and(|journal| journal.is_file()) {
            continue; // a journal recovery may still need it
        }
        delete_kept(&entry.path());
    }
}

/// The journal a kept copy's sidecar names, if it has a readable one.
fn owner_journal(copy: &Path) -> Option<PathBuf> {
    let bytes = std::fs::read(owner_path(copy)).ok()?;
    if bytes.is_empty() || bytes.len() > 4096 {
        return None;
    }
    Some(PathBuf::from(String::from_utf8(bytes).ok()?))
}

/// A copy a journal recorded as `name` in `staged_dir`, which must be exactly
/// `own` (its fingerprint) and a mask of `width`×`height`: the file the
/// journal's edits were made on (`base`). The copy is kept (the journal
/// deletes it). `None` if it is not there or not that file.
pub(crate) fn open_recorded(
    staged_dir: &Path,
    name: &str,
    base: Fingerprint,
    own: Fingerprint,
    width: u32,
    height: u32,
) -> Option<BaseCopy> {
    copy_pid(name)?;
    let path = staged_dir.join(name);
    let meta = std::fs::symlink_metadata(&path).ok()?;
    if !meta.file_type().is_file() || super::journal::is_link(&meta) {
        return None;
    }
    let source = MaskSource::current(path.clone(), Some(own), width, height).ok()?;
    let copy = BaseCopy { path, base, source, kept: AtomicBool::new(true) };
    Some(copy)
}

/// Bytes free to this user on the drive of `dir`.
fn free_bytes(dir: &Path) -> Option<u64> {
    use windows::core::HSTRING;
    use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let mut free = 0u64;
    // SAFETY: the path string and the out pointer outlive the call.
    unsafe { GetDiskFreeSpaceExW(&HSTRING::from(dir.as_os_str()), Some(&mut free), None, None) }.ok()?;
    Some(free)
}

/// Copy the mask `source` describes into `staged_dir`. Fails, leaving
/// nothing behind, if the file is not (or stops being) `source`'s, or there
/// is no room.
pub(crate) fn make_copy(source: &MaskSource, staged_dir: &Path) -> Result<BaseCopy, EditorError> {
    let (Some(header), Some(base)) = (source.header, source.fingerprint) else {
        return Err(EditorError::Invalid("there is no mask file to copy".into()));
    };
    std::fs::create_dir_all(staged_dir)?;
    match free_bytes(staged_dir) {
        Some(free) if free >= base.size.saturating_mul(2).saturating_add(SPARE_BYTES) => {}
        _ => return Err(EditorError::Io("not enough free space for a copy of the mask".into())),
    }
    let path = staged_dir.join(format!("cq-base-{}-{}.npy", std::process::id(), random_hex()));
    let file = create_exclusive(&path)?;
    let copied = (|| {
        let mut out = std::io::BufWriter::with_capacity(BAND, &file);
        let mut buf = vec![0u8; BAND];
        let mut offset = 0u64;
        while offset < base.size {
            let n = (base.size - offset).min(BAND as u64) as usize;
            source.read(|f, _| npy::read_exact_at(f, offset, &mut buf[..n]))?;
            out.write_all(&buf[..n])?;
            offset += n as u64;
        }
        out.flush()?;
        drop(out);
        Ok::<_, EditorError>(fingerprint(&file.metadata()?))
    })();
    drop(file);
    match copied {
        Ok(own) => Ok(BaseCopy {
            source: MaskSource { path: path.clone(), header: Some(header), fingerprint: Some(own) },
            path,
            base,
            kept: AtomicBool::new(false),
        }),
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            Err(e)
        }
    }
}

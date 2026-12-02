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
//! an editable mask is opened from that staged folder. Task 6's replay can
//! read the base from it the same way (`BaseCopy::source`).

use std::io::Write;
use std::path::{Path, PathBuf};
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
}

impl Drop for BaseCopy {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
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

/// Delete base copies in `staged_dir` left by processes that are gone. Best effort.
pub fn sweep_orphans(staged_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(staged_dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid) = name.to_str().and_then(copy_pid) else { continue };
        if !pid_alive(pid) && entry.file_type().is_ok_and(|t| t.is_file()) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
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
        }),
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            Err(e)
        }
    }
}

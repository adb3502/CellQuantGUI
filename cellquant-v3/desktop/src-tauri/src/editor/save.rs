//! Saving: the store writes its labels to a temp file beside the mask, and
//! the engine commits it (an atomic replace under the project's read-only
//! guard). Saves run on a [`StoreSnapshot`], so edits go on meanwhile.
//!
//! When a dirty store saves:
//! - 2 s after its last edit (autosave), at once when it is closed (leaving an
//!   image), on [`EditorHost::save`] (`Ctrl+S`), and on [`EditorHost::flush_all`]
//!   (window close);
//! - a failed save keeps the store dirty and is retried after 2, 4, 8 … 60 s;
//! - a `Conflict` (the mask changed outside the editor) stops the retries
//!   until the person chooses ([`EditorHost::resolve_conflict`]): keep their
//!   edits (overwrite) or discard them (reload from disk).
//!
//! A save is, in order: snapshot (counted as in flight on the store, so a
//! close keeps the store), write `.<mask>.cq-<pid>-<random>.tmp` (fsynced), commit
//! (the store's reads wait out the engine's replace, see
//! [`LabelStore::begin_commit`]), rebase onto the committed file, then mark
//! the snapshot's state saved ([`EditorHost::finish_save`]).
//!
//! Each change of a store's save state is sent as [`SAVE_EVENT`].

use std::ffi::OsString;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde::Serialize;

use super::base_copy::{self, CopyState};
use super::engine_api::{CommitRequest, Committed, Fingerprint};
use super::labels::{LabelStore, MaskSource};
use super::npy::{self, LabelDtype};
use super::pyramid::TILE;
use super::{EditorError, EditorHost, Store, StoreSnapshot};

/// Event fired on every change of a store's save state ([`SaveEvent`]).
pub const SAVE_EVENT: &str = "editor://save";

/// How long after its last edit a dirty store saves.
pub const AUTOSAVE_IDLE: Duration = Duration::from_secs(2);
/// The longest wait between retries of a failing save.
pub const MAX_RETRY: Duration = Duration::from_secs(60);

/// What the person is told when their edits cannot be written over a mask
/// that changed outside the editor.
pub const CANNOT_KEEP: &str = "Your edits cannot be kept: the mask they were made on has been replaced, \
     and the parts of it the editor did not load are gone. Discard them to load the new mask.";

/// Where a store's saving stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SaveState {
    /// Nothing to save: the store is the file it opened.
    Clean,
    /// Edits not in the file yet.
    Dirty,
    Saving,
    /// The last save succeeded and nothing is left to save.
    Saved,
    /// The last save failed; it is retried.
    Error,
    /// The mask changed outside the editor: nothing is saved until the person chooses.
    Conflict,
}

/// The [`SAVE_EVENT`] payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SaveEvent {
    pub handle: u32,
    pub state: SaveState,
    /// Why the last save failed (error and conflict).
    pub message: Option<String>,
    /// When the store last saved.
    pub saved_at: Option<String>,
    /// While saving: the percentage of the file written (100: written, the engine is committing it).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<u8>,
}

/// What [`EditorHost::save`] reports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SaveStatus {
    pub state: SaveState,
    pub saved_at: Option<String>,
    /// The mask file the store now reads, after its last save.
    pub fingerprint: Option<Fingerprint>,
}

/// What [`EditorHost::flush_all`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct FlushReport {
    /// Stores that had unsaved edits and saved them.
    pub saved: u32,
    /// `"<condition>/<base> (<kind>): <why>"` for each store that did not save.
    pub failed: Vec<String>,
}

/// The time autosave runs on (tests substitute a clock they move by hand).
pub trait Clock: Send + Sync {
    fn now(&self) -> Instant;
}

pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }
}

/// A store's saving state.
pub(crate) struct SaveSlot {
    state: SaveState,
    message: Option<String>,
    saved_at: Option<String>,
    fingerprint: Option<Fingerprint>,
    /// When the next automatic save is due; `None`: none is.
    due: Option<Instant>,
    /// Failed saves in a row (sets the retry delay).
    failures: u32,
    /// The mask changed outside the editor; set until the person chooses.
    conflict: bool,
}

impl SaveSlot {
    /// A save conflict waits for the person (overwrite or discard).
    pub(crate) fn in_conflict(&self) -> bool {
        self.conflict
    }

    pub(crate) fn new(fingerprint: Option<Fingerprint>) -> SaveSlot {
        SaveSlot {
            state: SaveState::Clean,
            message: None,
            saved_at: None,
            fingerprint,
            due: None,
            failures: 0,
            conflict: false,
        }
    }

    fn status(&self) -> SaveStatus {
        SaveStatus { state: self.state, saved_at: self.saved_at.clone(), fingerprint: self.fingerprint }
    }

    /// Nothing left to save.
    fn settle(&mut self) {
        self.due = None;
        self.failures = 0;
        self.message = None;
        self.state = if self.saved_at.is_some() { SaveState::Saved } else { SaveState::Clean };
    }
}

/// The delay before retry number `failures` (1-based): 2, 4, 8 … 60 s.
pub fn retry_delay(failures: u32) -> Duration {
    Duration::from_secs(1u64 << failures.clamp(1, 6)).min(MAX_RETRY)
}

/// Wakes the autosave thread when a due time changes.
#[derive(Default)]
pub(crate) struct Wake {
    pending: Mutex<bool>,
    cv: Condvar,
}

impl Wake {
    pub(crate) fn notify(&self) {
        *self.pending.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.cv.notify_all();
    }

    /// Wait until notified or until `until` (real time).
    fn wait(&self, until: Option<Instant>) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if !*pending {
            pending = match until {
                Some(t) => {
                    let left = t.saturating_duration_since(Instant::now());
                    self.cv.wait_timeout(pending, left).unwrap_or_else(|e| e.into_inner()).0
                }
                None => self.cv.wait(pending).unwrap_or_else(|e| e.into_inner()),
            };
        }
        *pending = false;
    }
}

// ── the temp file ────────────────────────────────────────

/// `.<mask file name>.cq-<pid>-<16 random hex>.tmp` beside `mask`: the file
/// a save writes. A new random part on every call: nobody can plant a file at
/// the name in advance.
pub fn tmp_path(mask: &Path) -> PathBuf {
    let mut name = OsString::from(".");
    name.push(mask.file_name().unwrap_or_default());
    name.push(format!(".cq-{}-{}.tmp", std::process::id(), random_hex()));
    mask.with_file_name(name)
}

/// 16 random lowercase hex digits: the part of a temp name nobody can predict.
pub(crate) fn random_hex() -> String {
    format!("{:016x}", rand::random::<u64>())
}

/// `<pid>-<16 hex digits>`: the pid, if `s` is exactly that.
pub(crate) fn pid_and_random(s: &str) -> Option<u32> {
    let (pid, random) = s.split_once('-')?;
    let hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
    if pid.is_empty() || !pid.bytes().all(|b| b.is_ascii_digit()) || random.len() != 16 || !random.bytes().all(hex) {
        return None;
    }
    pid.parse().ok()
}

/// The pid in `file_name` if it is a save's temp file for the mask named
/// `mask_name`: `.<mask_name>.cq-<pid>-<16 hex>.tmp`.
pub(crate) fn tmp_pid(file_name: &str, mask_name: &str) -> Option<u32> {
    let rest = file_name.strip_prefix('.')?.strip_prefix(mask_name)?.strip_prefix(".cq-")?;
    pid_and_random(rest.strip_suffix(".tmp")?)
}

/// Create `path` as a new, empty file, never writing through whatever was
/// there: an existing entry (a file, a hard link, a symbolic link or a
/// junction) is removed first (the link itself, not its target), and the file
/// is then created exclusively without following a reparse point. If
/// something appears at the path in between, this fails.
pub fn create_exclusive(path: &Path) -> Result<File, EditorError> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            let attrs = meta.file_attributes();
            let reparse = attrs & FILE_ATTRIBUTE_REPARSE_POINT != 0;
            if attrs & FILE_ATTRIBUTE_DIRECTORY != 0 {
                if !reparse {
                    return Err(EditorError::Io(format!("a folder is in the way of {}", path.display())));
                }
                std::fs::remove_dir(path)?; // a junction or directory link: removes the link only
            } else {
                std::fs::remove_file(path)?; // a file, hard link or file link: removes this name only
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::AlreadyExists => {
                EditorError::Io(format!("{} was created by something else while saving", path.display()))
            }
            _ => e.into(),
        })
}

/// Whether process `pid` is running (or might be: one we may not inspect is alive).
pub fn pid_alive(pid: u32) -> bool {
    use windows::Win32::Foundation::{CloseHandle, E_ACCESSDENIED, STILL_ACTIVE};
    use windows::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    if pid == std::process::id() {
        return true;
    }
    // SAFETY: plain Win32 calls on a handle this function owns and closes.
    unsafe {
        match OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
            Ok(handle) => {
                let mut code = 0u32;
                let alive = GetExitCodeProcess(handle, &mut code).is_err() || code == STILL_ACTIVE.0 as u32;
                let _ = CloseHandle(handle);
                alive
            }
            Err(e) => e.code() == E_ACCESSDENIED,
        }
    }
}

/// Delete the temp files that saves of `mask` by processes no longer running
/// left behind (a crash between write and commit). Best effort.
pub fn remove_stale_tmps(mask: &Path) {
    let (Some(dir), Some(name)) = (mask.parent(), mask.file_name().and_then(|n| n.to_str())) else { return };
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(pid) = file_name.to_str().and_then(|f| tmp_pid(f, name)) else { continue };
        if !pid_alive(pid) && entry.file_type().is_ok_and(|t| t.is_file()) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

// ── writing a .npy ───────────────────────────────────────

/// The dtype a save writes: the mask's own if `max_id` fits in it, else
/// `<i4`, or `<u4` above `i32::MAX`. A store that started empty writes `<i4`.
pub fn output_dtype(source: Option<LabelDtype>, max_id: u32) -> LabelDtype {
    let widened = if max_id <= i32::MAX as u32 { LabelDtype::I32 } else { LabelDtype::U32 };
    match source {
        Some(d) if max_id as u64 <= max_value(d) => d,
        _ => widened,
    }
}

fn max_value(d: LabelDtype) -> u64 {
    match d {
        LabelDtype::U8 => u8::MAX as u64,
        LabelDtype::U16 => u16::MAX as u64,
        LabelDtype::I16 => i16::MAX as u64,
        LabelDtype::I32 => i32::MAX as u64,
        LabelDtype::U32 | LabelDtype::I64 | LabelDtype::U64 => u32::MAX as u64,
    }
}

fn descr(d: LabelDtype) -> &'static str {
    match d {
        LabelDtype::U8 => "|u1",
        LabelDtype::U16 => "<u2",
        LabelDtype::I16 => "<i2",
        LabelDtype::I32 => "<i4",
        LabelDtype::U32 => "<u4",
        LabelDtype::I64 => "<i8",
        LabelDtype::U64 => "<u8",
    }
}

/// A version 1.0 `.npy` header for a C-order `height`×`width` array, padded
/// with spaces so the data starts at a multiple of 64 bytes (as NumPy does).
pub fn npy_header(dtype: LabelDtype, width: u32, height: u32) -> Vec<u8> {
    let dict = format!("{{'descr': '{}', 'fortran_order': False, 'shape': ({height}, {width}), }}", descr(dtype));
    let mut header = dict.into_bytes();
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat_n(b' ', pad));
    header.push(b'\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header);
    out
}

fn encode(dtype: LabelDtype, values: &[u32], out: &mut Vec<u8>) -> Result<(), EditorError> {
    let limit = max_value(dtype);
    if let Some(&v) = values.iter().find(|&&v| v as u64 > limit) {
        return Err(EditorError::Invalid(format!("label {v} does not fit the mask's type")));
    }
    out.clear();
    out.reserve(values.len() * dtype.size());
    match dtype {
        LabelDtype::U8 => out.extend(values.iter().map(|&v| v as u8)),
        LabelDtype::U16 => values.iter().for_each(|&v| out.extend((v as u16).to_le_bytes())),
        LabelDtype::I16 => values.iter().for_each(|&v| out.extend((v as i16).to_le_bytes())),
        LabelDtype::I32 => values.iter().for_each(|&v| out.extend((v as i32).to_le_bytes())),
        LabelDtype::U32 => values.iter().for_each(|&v| out.extend(v.to_le_bytes())),
        LabelDtype::I64 => values.iter().for_each(|&v| out.extend((v as i64).to_le_bytes())),
        LabelDtype::U64 => values.iter().for_each(|&v| out.extend((v as u64).to_le_bytes())),
    }
    Ok(())
}

/// Write `snapshot`'s labels to `path` as a C-order `.npy` (version 1.0) in
/// [`output_dtype`], one row band of tiles at a time, and `sync_all` it.
///
/// Tiles the snapshot holds are written from memory. The others are clean
/// tiles not in memory: they are read from the mask file, checked to be the
/// snapshot's `base` before and after each read, so the file written is never
/// part old mask, part new. If the mask changed, this fails with `Conflict`.
pub fn write_npy(snapshot: &StoreSnapshot, path: &Path) -> Result<(), EditorError> {
    write_npy_with(snapshot, path, &mut |_, _| {})
}

/// [`write_npy`], calling `progress(rows written, rows)` after each row of tiles.
pub fn write_npy_with(snapshot: &StoreSnapshot, path: &Path, progress: &mut dyn FnMut(u32, u32)) -> Result<(), EditorError> {
    let (width, height) = (snapshot.width, snapshot.height);
    let dtype = output_dtype(snapshot.dtype, snapshot.max_id);
    let file = create_exclusive(path)?;
    let mut out = BufWriter::with_capacity(1 << 20, &file);
    out.write_all(&npy_header(dtype, width, height))?;
    let mut band = vec![0u32; width as usize * TILE as usize];
    let mut region = Vec::new();
    let mut bytes = Vec::new();
    for ty in 0..snapshot.rows {
        let y0 = ty * TILE;
        let bh = (height - y0).min(TILE);
        let band = &mut band[..width as usize * bh as usize];
        let mut tx = 0;
        while tx < snapshot.cols {
            let x0 = tx * TILE;
            if let Some(tile) = &snapshot.tiles[(ty * snapshot.cols + tx) as usize] {
                let (w, stride) = (tile.w as usize, tile.w as usize + 2);
                for y in 0..bh as usize {
                    let src = (y + 1) * stride + 1;
                    let dst = y * width as usize + x0 as usize;
                    band[dst..dst + w].copy_from_slice(&tile.ids[src..src + w]);
                }
                tx += 1;
                continue;
            }
            // A run of tiles not in memory: one read of their rectangle.
            let first = tx;
            while tx < snapshot.cols && snapshot.tiles[(ty * snapshot.cols + tx) as usize].is_none() {
                tx += 1;
            }
            let rw = (tx * TILE).min(width) - first * TILE;
            region.clear();
            region.resize(rw as usize * bh as usize, 0);
            let mut read_from = |source: &MaskSource| {
                source.read(|f, header| npy::read_rect(f, header, x0, y0, rw, bh, &mut region))
            };
            // The mask replaced since the snapshot: its copy of the base, if the
            // store has one, holds exactly the same pixels.
            let read = match (read_from(&snapshot.source), &snapshot.base_copy) {
                (Err(EditorError::Conflict(_)), Some(copy)) => read_from(&copy.source)?,
                (result, _) => result?,
            };
            if read.is_none() {
                region.fill(0); // no file (a store opened empty): all background
            }
            for (y, row) in region.chunks_exact(rw as usize).enumerate() {
                let dst = y * width as usize + x0 as usize;
                band[dst..dst + rw as usize].copy_from_slice(row);
            }
        }
        encode(dtype, band, &mut bytes)?;
        out.write_all(&bytes)?;
        progress(ty + 1, snapshot.rows);
    }
    out.flush()?;
    drop(out);
    file.sync_all()?;
    Ok(())
}

// ── the host's saving ────────────────────────────────────

/// Ends a commit window on drop (see [`LabelStore::begin_commit`]).
struct CommitWindow<'a>(&'a LabelStore);

impl Drop for CommitWindow<'_> {
    fn drop(&mut self) {
        self.0.end_commit();
    }
}

pub(crate) fn message_of(e: &EditorError) -> String {
    match e {
        EditorError::ViewOnly(m)
        | EditorError::ReadOnly(m)
        | EditorError::Conflict(m)
        | EditorError::EngineUnavailable(m)
        | EditorError::NotFound(m)
        | EditorError::Invalid(m)
        | EditorError::Io(m) => m.clone(),
    }
}

impl Store {
    pub(crate) fn slot(&self) -> MutexGuard<'_, SaveSlot> {
        self.save.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn base_copy(&self) -> MutexGuard<'_, CopyState> {
        self.base_copy.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn event(&self, slot: &SaveSlot) -> serde_json::Value {
        serde_json::to_value(SaveEvent {
            handle: self.handle,
            state: slot.state,
            message: slot.message.clone(),
            saved_at: slot.saved_at.clone(),
            progress: None,
        })
        .expect("a save event serialises")
    }

    fn label(&self) -> String {
        format!("{}/{} ({})", self.key.1, self.key.2, self.key.3.as_str())
    }
}

impl EditorHost {
    fn emit_save(&self, store: &Store, slot: &SaveSlot) {
        (self.0.events)(SAVE_EVENT, store.event(slot));
    }

    /// How far the running save is (a large mask takes seconds): a saving event with `progress`.
    fn emit_progress(&self, store: &Store, percent: u8) {
        let slot = store.slot();
        if slot.state != SaveState::Saving {
            return;
        }
        let mut event = store.event(&slot);
        drop(slot);
        event["progress"] = percent.into();
        (self.0.events)(SAVE_EVENT, event);
    }

    fn now(&self) -> Instant {
        self.0.clock.now()
    }

    /// An edit, undo or redo changed `store`; `dirty` is whether it now
    /// differs from the file. Called under the store's history lock, so the
    /// state follows the edits' order.
    pub(crate) fn after_edit(&self, store: &Arc<Store>, dirty: bool) {
        let mut slot = store.slot();
        if slot.conflict {
            return; // nothing saves until the person chooses; the base is gone, so no copy either
        }
        if dirty {
            ensure_base_copy(store);
        }
        let before = slot.state;
        if !dirty {
            if slot.state != SaveState::Saving {
                slot.settle();
            }
        } else {
            if slot.state != SaveState::Error {
                slot.due = Some(self.now() + AUTOSAVE_IDLE);
            }
            if matches!(slot.state, SaveState::Clean | SaveState::Saved) {
                slot.state = SaveState::Dirty;
            }
        }
        if slot.state != before {
            self.emit_save(store, &slot);
        }
        drop(slot);
        self.0.wake.notify();
    }

    /// The path of `handle`'s complete base copy, if it has one.
    pub fn base_copy_path(&self, handle: u32) -> Option<PathBuf> {
        match &*self.store(handle).ok()?.base_copy() {
            CopyState::Ready(c) => Some(c.path.clone()),
            _ => None,
        }
    }

    /// Save `store` as soon as possible (it is being closed with unsaved edits).
    pub(crate) fn save_soon(&self, store: &Store) {
        let mut slot = store.slot();
        if !slot.conflict {
            slot.due = Some(self.now());
        }
        drop(slot);
        self.0.wake.notify();
    }

    /// Save the store now, unless it has nothing to save (`Ctrl+S`). Waits
    /// for a save already running. A failure is reported as `Err` and as a
    /// [`SAVE_EVENT`]; a conflict is not retried by this call.
    pub fn save(&self, handle: u32) -> Result<SaveStatus, EditorError> {
        let store = self.editable_store(handle)?;
        self.save_store(&store, false)
    }

    pub(crate) fn save_store(&self, store: &Arc<Store>, force: bool) -> Result<SaveStatus, EditorError> {
        if !store.editable() {
            return Err(EditorError::ViewOnly("this mask is not saved: it cannot be edited".into()));
        }
        let _serial = store.save_lock.lock().unwrap_or_else(|e| e.into_inner());
        {
            // History, then slot: the order edits take them in.
            let history = store.history();
            let mut slot = store.slot();
            if slot.conflict && !force {
                self.emit_save(store, &slot); // shows the choice again
                return Err(EditorError::Conflict(slot.message.clone().unwrap_or_default()));
            }
            if !force && !history.is_dirty() {
                // Nothing to save (undone back to the file, or saved meanwhile).
                if slot.due.is_some() || matches!(slot.state, SaveState::Dirty | SaveState::Error) {
                    slot.settle();
                    self.emit_save(store, &slot);
                }
                return Ok(slot.status());
            }
            slot.state = SaveState::Saving;
            slot.due = None;
            self.emit_save(store, &slot);
        }
        let snapshot = match store.snapshot() {
            Ok(s) => s,
            Err(e) => return Err(self.save_failed(store, e, None)),
        };
        match self.commit_snapshot(store, &snapshot, force) {
            Ok(committed) => {
                let status = self.saved(store, &snapshot, &committed);
                if store.closing.load(Ordering::SeqCst) {
                    self.close_if_done(store);
                }
                Ok(status)
            }
            Err(e) => {
                let e = self.save_failed(store, e, Some(&snapshot));
                // Undone back to the file while the save failed: a closing store can go.
                if store.closing.load(Ordering::SeqCst) {
                    self.close_if_done(store);
                }
                Err(e)
            }
        }
    }

    /// The save of `snapshot` is committed and the store rebased onto it: the
    /// tiles it wrote are unpinned, its history state is the saved one, and
    /// the save is no longer in flight. Edits made since stay dirty and are
    /// saved 2 s from now.
    pub(super) fn saved(&self, store: &Arc<Store>, snapshot: &StoreSnapshot, committed: &Committed) -> SaveStatus {
        let mut history = store.history();
        let _batch = store.batch.lock().unwrap_or_else(|e| e.into_inner());
        store.labels.unpin_saved(&snapshot.tiles);
        history.mark_saved_at(snapshot.point, Some(committed.fingerprint));
        store.in_flight.fetch_sub(1, Ordering::SeqCst);
        // The base moved: a copy of the old one is no use any more.
        let stale = matches!(&*store.base_copy(), CopyState::Ready(c) if c.base != committed.fingerprint);
        if stale {
            *store.base_copy() = CopyState::None;
        }
        // The journal keeps only what the file does not hold (and deletes the
        // copies of the old base it kept).
        if let Some(journal) = store.journal() {
            let live = super::journal::Live::new(store, &history);
            if let Err(e) = journal.committed(committed.fingerprint, snapshot.journal_pos, &live) {
                self.journal_failed(store, &journal, &e);
            }
        }
        if history.is_dirty() {
            ensure_base_copy(store);
        }
        let mut slot = store.slot();
        slot.failures = 0;
        slot.conflict = false;
        slot.message = None;
        slot.fingerprint = Some(committed.fingerprint);
        slot.saved_at = Some(committed.saved_at.clone());
        if history.is_dirty() {
            slot.state = SaveState::Dirty;
            slot.due = Some(self.now() + AUTOSAVE_IDLE);
        } else {
            slot.state = SaveState::Saved;
            slot.due = None;
        }
        self.emit_save(store, &slot);
        let status = slot.status();
        drop(slot);
        self.0.wake.notify();
        status
    }

    /// A save that took `snapshot` failed: it is no longer in flight.
    pub(super) fn abort_store_save(&self, store: &Store) {
        let _history = store.history();
        store.in_flight.fetch_sub(1, Ordering::SeqCst);
    }

    /// Record a failed save (after its snapshot, if it got one) and schedule
    /// the retry; a conflict stops retries.
    fn save_failed(&self, store: &Store, e: EditorError, snapshot: Option<&StoreSnapshot>) -> EditorError {
        if snapshot.is_some() {
            self.abort_store_save(store);
        }
        let mut slot = store.slot();
        slot.message = Some(message_of(&e));
        if slot.conflict && !matches!(e, EditorError::Conflict(_)) {
            // "Keep my edits" failed for another reason (the engine down, the
            // mask held open): the conflict stands, and the person is asked
            // again, with why. Nothing retries on its own.
            slot.message = Some(format!("Keep my edits did not work: {}", message_of(&e)));
            slot.state = SaveState::Conflict;
            slot.due = None;
        } else if matches!(e, EditorError::Conflict(_)) {
            slot.conflict = true;
            slot.state = SaveState::Conflict;
            slot.due = None;
        } else {
            slot.failures += 1;
            slot.state = SaveState::Error;
            slot.due = Some(self.now() + retry_delay(slot.failures));
        }
        self.emit_save(store, &slot);
        drop(slot);
        self.0.wake.notify();
        e
    }

    /// Write the temp file, have the engine commit it, and rebase the store
    /// onto the committed file. The temp file is removed if anything fails.
    fn commit_snapshot(&self, store: &Store, snapshot: &StoreSnapshot, force: bool) -> Result<Committed, EditorError> {
        let mask = store.labels.path();
        let tmp = tmp_path(&mask);
        let tmp_name = tmp
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| EditorError::Invalid("the mask's file name is not valid text".into()))?
            .to_string();
        let outcome = (|| {
            // Every 5 % written, and when the file is complete (the engine's commit follows).
            let mut shown = 0u8;
            let mut progress = |done: u32, rows: u32| {
                let percent = (u64::from(done) * 100 / u64::from(rows.max(1))) as u8;
                if percent >= shown.saturating_add(5) || done == rows {
                    shown = percent;
                    self.emit_progress(store, percent);
                }
            };
            write_npy_with(snapshot, &tmp, &mut progress).map_err(|e| match e {
                EditorError::Conflict(_) if force => EditorError::Conflict(CANNOT_KEEP.into()),
                e => e,
            })?;
            // What was written: `os.replace` keeps size and mtime, so the mask
            // has exactly this fingerprint if the engine committed it.
            let written = super::labels::fingerprint_of(&tmp)?;
            // A store given up (its session closed) never commits again: the
            // image's journal may be another session's by now.
            if store.closed.load(Ordering::SeqCst) {
                return Err(EditorError::NotFound("this image was closed".into()));
            }
            // If the app dies after the replace and before the journal is
            // rewritten, this tells recovery which records the mask holds.
            if let (Some(journal), Some(w)) = (store.journal(), written) {
                match journal.append_saving(w, snapshot.journal_pos) {
                    Err(EditorError::NotFound(m)) => return Err(EditorError::NotFound(m)), // given up meanwhile
                    Err(e) => self.journal_failed(store, &journal, &e),
                    Ok(()) => {}
                }
            }
            // Given up between the check above and the marker (`abandon` sets
            // `closed` before it takes the journal away): no commit. A marker
            // written for a file that never lands is ignored by recovery.
            if store.closed.load(Ordering::SeqCst) {
                return Err(EditorError::NotFound(super::journal::CLOSED_MID_SAVE.into()));
            }
            store.labels.begin_commit();
            let _window = CommitWindow(&store.labels);
            let (session_id, condition, base_name, kind) = store.key.clone();
            let committed = match self.0.engine.commit(&CommitRequest {
                session_id,
                condition,
                base_name,
                kind,
                tmp_name,
                base_fingerprint: snapshot.base,
                force,
            }) {
                Ok(c) => c,
                // The answer was lost (a timeout, the engine stopping), but the
                // replace happened: the temp file is gone and the mask is it.
                // Taking that as committed avoids a later 409 for our own write.
                Err(EditorError::EngineUnavailable(_))
                    if written.is_some() && !tmp.exists() && super::labels::fingerprint_of(&mask).ok().flatten() == written =>
                {
                    Committed { fingerprint: written.unwrap(), n_cells: 0, saved_at: chrono::Utc::now().to_rfc3339() }
                }
                Err(e) => return Err(e),
            };
            // The fingerprint the engine answered, never one read afterwards:
            // a file changed after the commit is someone else's.
            store.labels.rebase(committed.fingerprint).map_err(|e| match e {
                EditorError::Conflict(_) => {
                    EditorError::Conflict("the mask changed on disk again just after it was saved".into())
                }
                e => e,
            })?;
            Ok(committed)
        })();
        if outcome.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        outcome
    }

    /// Run every save that is due now. Returns how many ran.
    pub fn autosave_tick(&self) -> usize {
        let now = self.now();
        let stores: Vec<Arc<Store>> = self.stores().by_handle.values().cloned().collect();
        let mut ran = 0;
        for store in stores {
            let due = {
                let slot = store.slot();
                !slot.conflict && slot.due.is_some_and(|d| d <= now)
            };
            if due && store.editable() {
                ran += 1;
                let _ = self.save_store(&store, false);
            }
        }
        ran
    }

    /// When the next automatic save is due, if any is.
    pub fn next_autosave(&self) -> Option<Instant> {
        let stores: Vec<Arc<Store>> = self.stores().by_handle.values().cloned().collect();
        stores.iter().filter_map(|s| s.slot().due).min()
    }

    /// Run autosave on a thread for the app's lifetime.
    pub fn start_autosave(&self) {
        let host = self.clone();
        let _ = std::thread::Builder::new().name("editor autosave".into()).spawn(move || loop {
            host.autosave_tick();
            host.0.wake.wait(host.next_autosave());
        });
    }

    /// Save every store with unsaved edits now, closing ones included (the
    /// window is closing).
    pub fn flush_all(&self) -> FlushReport {
        let stores: Vec<Arc<Store>> = self.stores().by_handle.values().cloned().collect();
        // First make every journal durable: the window may close before (or
        // while) the saves run, and the journals keep what they do not save.
        self.sync_journals();
        let mut report = FlushReport::default();
        for store in stores {
            if !store.editable() || !self.unsaved(&store) {
                continue;
            }
            // Twice at most: an edit can land during the first save.
            let mut result = self.save_store(&store, false);
            if result.is_ok() && store.is_dirty() {
                result = self.save_store(&store, false);
            }
            match result {
                Ok(_) if !store.is_dirty() => report.saved += 1,
                Ok(_) => report.failed.push(format!("{}: edited while saving", store.label())),
                Err(e) => report.failed.push(format!("{}: {}", store.label(), message_of(&e))),
            }
        }
        report
    }

    /// `sync_data` every store's journal now.
    pub fn sync_journals(&self) {
        let stores: Vec<Arc<Store>> = self.stores().by_handle.values().cloned().collect();
        for store in stores {
            if let Some(journal) = store.journal() {
                if let Err(e) = journal.sync() {
                    self.journal_failed(&store, &journal, &e);
                }
            }
        }
    }

    fn unsaved(&self, store: &Store) -> bool {
        let history = store.history();
        history.is_dirty() || store.in_flight.load(Ordering::SeqCst) > 0
    }

    /// Whether any store holds edits that are not in its mask file yet.
    pub fn has_unsaved(&self) -> bool {
        let stores: Vec<Arc<Store>> = self.stores().by_handle.values().cloned().collect();
        stores.iter().any(|s| s.editable() && self.unsaved(s))
    }

    /// The person's answer to a conflict: `"overwrite"` writes their edits
    /// over the changed mask (the history is kept, with the new file as its
    /// base); `"discard"` drops their edits and reloads the mask from disk.
    pub fn resolve_conflict(&self, handle: u32, choice: &str) -> Result<SaveStatus, EditorError> {
        let store = self.editable_store(handle)?;
        match choice {
            "overwrite" => self.save_store(&store, true),
            "discard" => self.discard(&store),
            other => Err(EditorError::Invalid(format!("unknown choice {other:?}: overwrite or discard"))),
        }
    }

    /// Throw away the store's edits and read the mask on disk now: the
    /// labels, the history (undo and redo, with the file as its base) and the
    /// cell index all start again from the file.
    pub(crate) fn discard(&self, store: &Arc<Store>) -> Result<SaveStatus, EditorError> {
        let _serial = store.save_lock.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut history = store.history();
            let _batch = store.batch.lock().unwrap_or_else(|e| e.into_inner());
            store.labels.reload()?;
            history.reset(store.labels.fingerprint());
            store.stats.rescan(&store.labels);
            *store.base_copy() = CopyState::None;
            if let Some(journal) = store.journal() {
                if let Err(e) = journal.reset(store.labels.fingerprint()) {
                    self.journal_failed(store, &journal, &e);
                }
            }
        }
        self.announce_cells(store.handle, &store.stats)?;
        let status = {
            let mut slot = store.slot();
            slot.conflict = false;
            slot.saved_at = None;
            slot.fingerprint = store.labels.fingerprint();
            slot.settle();
            self.emit_save(store, &slot);
            slot.status()
        };
        if store.closing.load(Ordering::SeqCst) {
            self.close_if_done(store);
        }
        Ok(status)
    }
}

impl EditorHost {
    /// A store is gone: its last save state must not keep saying "unsaved"
    /// (a store in conflict undone back to the file, then closed).
    pub(crate) fn forget_save_state(&self, store: &Store) {
        let mut slot = store.slot();
        if !matches!(slot.state, SaveState::Clean | SaveState::Saved) {
            slot.conflict = false;
            slot.settle();
            self.emit_save(store, &slot);
        }
    }
}

/// Start copying the store's base file in the background unless a copy of it
/// exists or is being made ([`base_copy`]). Never waits.
fn ensure_base_copy(store: &Arc<Store>) {
    if !store.editable() {
        return;
    }
    let mut state = store.base_copy();
    let source = store.labels.source();
    let Some(base) = source.fingerprint else { return }; // no file: nothing to keep
    match &*state {
        CopyState::Copying => return,
        CopyState::Ready(c) if c.base == base => return,
        _ => {}
    }
    *state = CopyState::Copying;
    drop(state);
    let copier = Arc::clone(store);
    let spawned = std::thread::Builder::new().name("editor base copy".into()).spawn(move || {
        let store = copier;
        let made = base_copy::make_copy(&source, &store.prepared.staged_dir);
        let mut state = store.base_copy();
        // Read under the copy's lock: a close sets `closed` before it takes this lock to drop the
        // copy and remove the journal, so a copy is either recorded before the journal goes or not
        // at all (recorded after, it would start a new journal for an image with nothing unsaved).
        let open = !store.closed.load(Ordering::SeqCst);
        let moved_on = match made {
            // Still the store's base, and the store still open: keep it.
            Ok(copy) if open && store.labels.fingerprint() == Some(copy.base) => {
                // Kept for crash recovery while the journal is on this base.
                if let Some(journal) = store.journal() {
                    journal.record_copy(&copy);
                }
                *state = CopyState::Ready(Arc::new(copy));
                false
            }
            // Copied a base the store has since saved past: copy the new one.
            Ok(_) => {
                *state = CopyState::None; // dropping the copy deletes it
                open
            }
            Err(_) => {
                *state = CopyState::None; // the next dirtying edit tries again
                false
            }
        };
        drop(state);
        if moved_on && store.is_dirty() {
            ensure_base_copy(&store);
        }
    });
    if spawned.is_err() {
        *store.base_copy() = CopyState::None; // not started: the next edit tries again
    }
}

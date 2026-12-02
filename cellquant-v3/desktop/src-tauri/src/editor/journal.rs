//! The edit journal: every edit, undo and redo of an editable store is
//! appended to a file beside the mask before the command returns, so edits
//! not yet saved survive a crash, a kill or a closed window. Opening the
//! image again replays them ([`recover`]).
//!
//! # Where
//!
//! `prepare` names `<mask dir>/.edits/<mask file>.cqj`. Each CellQuant login
//! has its own file there, `<mask file>.<login tag>.cqj` ([`journal_file`]):
//! a journal is only ever replayed, rewritten or deleted by the login that
//! wrote it. Previews, view-only and read-only stores have none.
//!
//! # Format
//!
//! `CQJ1`, `[u32 header_len]`, a JSON [`Header`], then records, each
//! `[u32 len][u32 crc32(payload)][payload]` (little-endian). A payload is
//! `[u64 edit_id][u8 op]` and then:
//! - op 1 apply, 2 undo, 3 redo: `[u32 n]` and n forward tile diffs
//!   (`[u32 tx][u32 ty][u16 x][u16 y][u16 w][u16 h]`, then the old and the new
//!   values, each `[u32 runs]` and that many `[u32 id][u32 count]`). One
//!   record per user action. Undo and redo carry the diffs of the edit they
//!   undo or redo, so each record can be replayed on its own.
//! - op 6 stroke segment: as op 1, the diffs of one later segment of a brush
//!   stroke. A stroke is one undo entry but one record per segment, so a
//!   crash mid-stroke loses at most the segments not yet written; replay
//!   applies the segment and folds it into the entry the record before it
//!   made ([`super::ops::replay_segment`]).
//! - op 4 saving (`edit_id` 0): `[u64 size][i64 mtime_ns]` of the temp file a
//!   save is about to commit, and `[u64 covered]`, the number of records
//!   before the save's snapshot. If the app dies after the engine replaced the
//!   mask but before the journal was rewritten, the mask is that file, and
//!   only the records from `covered` on are not in it.
//! - op 5 base copy (`edit_id` 0): `[u64 size][i64 mtime_ns]` of the mask the
//!   journal's edits are based on, the same for the copy of it, and
//!   `[u16 len]` + the copy's file name in the staged folder
//!   ([`super::base_copy`]). Replay uses the copy when the mask has been
//!   replaced since.
//!
//! # Writing
//!
//! A record is written with `write_all` before the edit returns (an app
//! crash loses nothing); a background thread calls `sync_data` at most every
//! [`SYNC_INTERVAL`] (a power cut can lose the last 100 ms). Every journal is
//! synced at the start of a window close ([`super::EditorHost::flush_all`]).
//! After a commit the journal is rewritten with the new fingerprint and the
//! records made since the save's snapshot (none: empty); after a discard it
//! is rewritten empty; when the image is closed with nothing unsaved it is
//! deleted. A rewrite is a new file created exclusively and renamed over the
//! journal: nothing is ever written into a file this process did not create.
//!
//! # Reading
//!
//! The folder holding the journal can be written by other Windows accounts,
//! so a journal is untrusted input: every length, id, tile coordinate and
//! fingerprint is checked before use, and a link or reparse point is never
//! read. A journal that cannot be used is renamed aside
//! (`<file>.orphaned-<YYYYMMDD-HHMMSS>`), never deleted, and the person is
//! told where it is.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::base_copy::{self, BaseCopy};
use super::engine_api::Fingerprint;
use super::history::{History, HistoryEntry, TileDiff};
use super::pyramid::TILE;
use super::save::{create_exclusive, random_hex};
use super::{ops, EditorError, MaskKind, Store};

/// The first four bytes of a journal.
pub const MAGIC: &[u8; 4] = b"CQJ1";
pub const VERSION: u32 = 1;
/// The shortest time between two `sync_data` calls of the journal writer.
pub const SYNC_INTERVAL: Duration = Duration::from_millis(100);
/// Event fired when a store's journal stops working: `{handle, message}`.
pub const JOURNAL_EVENT: &str = "editor://journal";

/// Longest JSON header read.
const MAX_HEADER: usize = 64 << 10;
/// Longest record read.
const MAX_RECORD: usize = 256 << 20;
/// Largest journal read, whatever the image (see [`max_journal_bytes`]).
const MAX_JOURNAL: u64 = 1 << 30;
/// The largest label a journal may carry (`i32::MAX`, the widest type
/// segmentation writes; a journal is never the first to make a larger id).
pub const MAX_LABEL: u32 = i32::MAX as u32;
/// Most records a journal may hold.
pub const MAX_RECORDS: usize = 1 << 20;
/// A journal may change at most this many times the image's tile area in all
/// (`tiles x 512^2 x 256`: 256 rewrites of the whole image). Replay touches
/// every one of those pixels, so this bounds its work; memory is bounded per
/// record (no tile twice, so one record decodes at most the image's tile area).
pub const MAX_REWRITES: u64 = 256;
/// The longest login tag before it is shortened ([`login_tag`]).
const MAX_TAG: usize = 64;
/// Longest copy name in a base-copy record.
const MAX_NAME: usize = 255;

const OP_SAVING: u8 = 4;
const OP_BASE_COPY: u8 = 5;
const OP_EXTEND: u8 = EditKind::Extend as u8;

/// What a journalled user action did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditKind {
    Apply = 1,
    Undo = 2,
    Redo = 3,
    /// A later segment of a brush stroke, extending the last applied edit.
    Extend = 6,
}

/// The journal's JSON header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Header {
    pub version: u32,
    /// The mask file the records apply to; `None` when there was none.
    pub fingerprint: Option<Fingerprint>,
    pub width: u32,
    pub height: u32,
    pub kind: MaskKind,
    pub login: String,
    /// When this journal was started (RFC 3339, local time).
    pub created: String,
}

/// One journal record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Record {
    Edit { edit_id: u64, kind: EditKind, diffs: Vec<TileDiff> },
    Saving { written: Fingerprint, covered: u64 },
    BaseCopy { base: Fingerprint, copy: Fingerprint, name: String },
}

// ── names ────────────────────────────────────────────────

/// The login as a file-name part: `[a-z0-9_-]` as is, every other byte as
/// `%XX`. Distinct logins give distinct tags even on a case-insensitive file
/// system, and a tag has no `.`.
///
/// A tag longer than 64 characters (a long or non-ASCII login) is shortened
/// to its first escaped characters, `~`, and 16 hex digits of a hash of the
/// whole login, so the journal's path stays well inside the Windows limits.
/// `~` is never in an unshortened tag, so the two kinds cannot collide.
///
/// Logins are compared exactly, as the auth layer does (`username = ?` with
/// SQLite's default binary collation: `Bob` and `bob` are two accounts).
pub fn login_tag(login: &str) -> String {
    let parts: Vec<String> = login
        .bytes()
        .map(|b| {
            if b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-' {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect();
    let full: String = parts.concat();
    if full.len() <= MAX_TAG {
        return full;
    }
    let mut tag = String::new();
    for part in &parts {
        if tag.len() + part.len() > MAX_TAG - 17 {
            break;
        }
        tag.push_str(part);
    }
    // FNV-1a, 64 bits: stable across builds and platforms.
    let hash = login.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3));
    format!("{tag}~{hash:016x}")
}

/// This login's journal for the `journal_path` `prepare` named
/// (`<dir>/<mask file>.cqj` becomes `<dir>/<mask file>.<login tag>.cqj`).
pub fn journal_file(journal_path: &Path, login: &str) -> PathBuf {
    let name = journal_path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let stem = name.strip_suffix(".cqj").unwrap_or(name);
    journal_path.with_file_name(format!("{stem}.{}.cqj", login_tag(login)))
}

/// Whether file metadata (from `symlink_metadata`) is a link of any kind: a
/// symbolic link, a junction or another reparse point.
pub fn is_link(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
    meta.file_type().is_symlink() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

// ── encoding ─────────────────────────────────────────────

fn put_runs(out: &mut Vec<u8>, runs: &[(u32, u32)]) {
    out.extend((runs.len() as u32).to_le_bytes());
    for &(v, n) in runs {
        out.extend(v.to_le_bytes());
        out.extend(n.to_le_bytes());
    }
}

fn put_fp(out: &mut Vec<u8>, fp: Fingerprint) {
    out.extend(fp.size.to_le_bytes());
    out.extend(fp.mtime_ns.to_le_bytes());
}

/// `[len][crc][payload]` around `payload`.
fn frame(payload: Vec<u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 8);
    out.extend((payload.len() as u32).to_le_bytes());
    out.extend(crc32fast::hash(&payload).to_le_bytes());
    out.extend(payload);
    out
}

/// The framed record of a user action.
pub fn encode_edit(edit_id: u64, kind: EditKind, diffs: &[TileDiff]) -> Vec<u8> {
    let size: usize = diffs.iter().map(|d| 24 + 8 * (d.old.len() + d.new.len())).sum();
    let mut p = Vec::with_capacity(13 + size);
    p.extend(edit_id.to_le_bytes());
    p.push(kind as u8);
    p.extend((diffs.len() as u32).to_le_bytes());
    for d in diffs {
        p.extend(d.tx.to_le_bytes());
        p.extend(d.ty.to_le_bytes());
        for v in [d.x, d.y, d.w, d.h] {
            p.extend(v.to_le_bytes());
        }
        put_runs(&mut p, &d.old);
        put_runs(&mut p, &d.new);
    }
    frame(p)
}

/// Any record, framed.
pub fn encode_record(record: &Record) -> Vec<u8> {
    match record {
        Record::Edit { edit_id, kind, diffs } => encode_edit(*edit_id, *kind, diffs),
        Record::Saving { written, covered } => {
            let mut p = Vec::with_capacity(33);
            p.extend(0u64.to_le_bytes());
            p.push(OP_SAVING);
            put_fp(&mut p, *written);
            p.extend(covered.to_le_bytes());
            frame(p)
        }
        Record::BaseCopy { base, copy, name } => {
            let mut p = Vec::with_capacity(43 + name.len());
            p.extend(0u64.to_le_bytes());
            p.push(OP_BASE_COPY);
            put_fp(&mut p, *base);
            put_fp(&mut p, *copy);
            p.extend((name.len() as u16).to_le_bytes());
            p.extend(name.as_bytes());
            frame(p)
        }
    }
}

/// `CQJ1`, the header's length and the header.
pub fn encode_header(header: &Header) -> Vec<u8> {
    let json = serde_json::to_vec(header).expect("a journal header serialises");
    let mut out = Vec::with_capacity(8 + json.len());
    out.extend(MAGIC);
    out.extend((json.len() as u32).to_le_bytes());
    out.extend(json);
    out
}

/// The op byte of a framed record (0 if it is too short to have one).
fn frame_op(frame: &[u8]) -> u8 {
    frame.get(16).copied().unwrap_or(0)
}

fn is_edit_frame(frame: &[u8]) -> bool {
    matches!(frame_op(frame), 1..=3 | OP_EXTEND)
}

// ── decoding (untrusted input) ───────────────────────────

/// Reads little-endian values, failing (never panicking) past the end.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(n)?;
        let s = self.bytes.get(self.at..end)?;
        self.at = end;
        Some(s)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }
    fn u16(&mut self) -> Option<u16> {
        self.take(2).map(|b| u16::from_le_bytes(b.try_into().unwrap()))
    }
    fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    }
    fn u64(&mut self) -> Option<u64> {
        self.take(8).map(|b| u64::from_le_bytes(b.try_into().unwrap()))
    }
    fn fp(&mut self) -> Option<Fingerprint> {
        let size = self.u64()?;
        let mtime_ns = self.u64()? as i64;
        Some(Fingerprint { size, mtime_ns })
    }
    fn left(&self) -> usize {
        self.bytes.len() - self.at
    }
}

/// The header and where the records start, or why it cannot be read.
pub fn parse_header(bytes: &[u8]) -> Result<(Header, usize), String> {
    let mut c = Cursor { bytes, at: 0 };
    if c.take(4) != Some(&MAGIC[..]) {
        return Err("it is not an edit journal".into());
    }
    let len = c.u32().ok_or("its header is cut short")? as usize;
    if len > MAX_HEADER {
        return Err("its header is too long".into());
    }
    let json = c.take(len).ok_or("its header is cut short")?;
    let header: Header = serde_json::from_slice(json).map_err(|e| format!("its header is not valid ({e})"))?;
    if header.version != VERSION {
        return Err(format!("it has version {}, not {VERSION}", header.version));
    }
    if header.login.len() > 256 || header.created.len() > 64 {
        return Err("its header is not valid".into());
    }
    Ok((header, c.at))
}

/// How reading the records ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum End {
    /// Every byte was a whole, valid record.
    Clean,
    /// The last record is cut short or its checksum is wrong, and nothing
    /// follows it: a write the app did not finish. Dropped.
    Torn,
    /// A record that is not valid, with more bytes after it: damage, not an
    /// unfinished write. Reading stopped there.
    Corrupt(String),
    /// The journal holds more than any editing session can make
    /// ([`MAX_RECORDS`], [`MAX_REWRITES`]): it is not replayed at all.
    TooLarge(String),
}

/// The largest journal file read for a `width`x`height` image: 64 MB plus
/// 4 MB per tile, at most 1 GB. Its records are held in memory while it is
/// replayed, so this bounds what recovery reads.
pub fn max_journal_bytes(width: u32, height: u32) -> u64 {
    let tiles = width.div_ceil(TILE) as u64 * height.div_ceil(TILE) as u64;
    ((64u64 << 20) + tiles.saturating_mul(4 << 20)).min(MAX_JOURNAL)
}

/// The records of a journal (from `start`, after its header) for a
/// `width`×`height` mask, each with its framed bytes, up to the first record
/// that is short, fails its checksum or is not valid.
///
/// Nothing is decoded here: run counts are summed, so a record's pixels are
/// known before any of them is allocated. A journal over [`MAX_RECORDS`] or
/// over [`MAX_REWRITES`] times the image's tile area ends [`End::TooLarge`].
pub fn parse_records(bytes: &[u8], start: usize, width: u32, height: u32) -> (Vec<(Record, Vec<u8>)>, End) {
    let mut out = Vec::new();
    let mut at = start;
    let tiles = width.div_ceil(TILE) as u64 * height.div_ceil(TILE) as u64;
    let budget = tiles * (TILE as u64 * TILE as u64) * MAX_REWRITES;
    let mut pixels = 0u64;
    while at < bytes.len() {
        if out.len() == MAX_RECORDS {
            return (Vec::new(), End::TooLarge(format!("it holds more than {MAX_RECORDS} records")));
        }
        let rest = &bytes[at..];
        if rest.len() < 8 {
            return (out, End::Torn);
        }
        let len = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
        let crc = u32::from_le_bytes(rest[4..8].try_into().unwrap());
        if len > MAX_RECORD {
            return (out, End::Corrupt(format!("a record claims {len} bytes")));
        }
        let Some(payload) = rest.get(8..8 + len) else { return (out, End::Torn) };
        let last = 8 + len == rest.len();
        if crc32fast::hash(payload) != crc {
            return (out, if last { End::Torn } else { End::Corrupt("a record's checksum is wrong".into()) });
        }
        match decode_payload(payload, width, height) {
            Ok(r) => {
                if let Record::Edit { diffs, .. } = &r {
                    pixels += diffs.iter().map(|d| d.w as u64 * d.h as u64).sum::<u64>();
                    if pixels > budget {
                        let why = format!("it changes more pixels than {MAX_REWRITES} rewrites of the whole image");
                        return (Vec::new(), End::TooLarge(why));
                    }
                }
                out.push((r, rest[..8 + len].to_vec()))
            }
            Err(why) => return (out, End::Corrupt(why)),
        }
        at += 8 + len;
    }
    (out, End::Clean)
}

fn decode_payload(payload: &[u8], width: u32, height: u32) -> Result<Record, String> {
    let bad = |what: &str| format!("a record is not valid: {what}");
    let mut c = Cursor { bytes: payload, at: 0 };
    let edit_id = c.u64().ok_or_else(|| bad("too short"))?;
    let op = c.u8().ok_or_else(|| bad("too short"))?;
    let record = match op {
        1..=3 | OP_EXTEND => {
            let kind = match op {
                1 => EditKind::Apply,
                2 => EditKind::Undo,
                3 => EditKind::Redo,
                _ => EditKind::Extend,
            };
            let n = c.u32().ok_or_else(|| bad("too short"))? as usize;
            let (cols, rows) = (width.div_ceil(TILE), height.div_ceil(TILE));
            // Each diff takes at least 24 bytes (no allocation beyond the
            // record) and has a tile of its own (at most every tile once).
            if n == 0 || n > c.left() / 24 || n as u64 > cols as u64 * rows as u64 {
                return Err(bad("wrong number of tile diffs"));
            }
            let mut diffs = Vec::with_capacity(n);
            for _ in 0..n {
                let (tx, ty) = (c.u32().ok_or_else(|| bad("too short"))?, c.u32().ok_or_else(|| bad("too short"))?);
                let mut v = [0u16; 4];
                for x in &mut v {
                    *x = c.u16().ok_or_else(|| bad("too short"))?;
                }
                let [x, y, w, h] = v;
                if tx >= cols || ty >= rows {
                    return Err(bad("a tile outside the image"));
                }
                let (tw, th) = ((width - tx * TILE).min(TILE), (height - ty * TILE).min(TILE));
                if w == 0 || h == 0 || x as u32 + w as u32 > tw || y as u32 + h as u32 > th {
                    return Err(bad("a rectangle outside its tile"));
                }
                let pixels = w as u64 * h as u64;
                let old = runs(&mut c, pixels).ok_or_else(|| bad("wrong pixel runs"))?;
                let new = runs(&mut c, pixels).ok_or_else(|| bad("wrong pixel runs"))?;
                diffs.push(TileDiff { tx, ty, x, y, w, h, old, new });
            }
            let mut seen: Vec<(u32, u32)> = diffs.iter().map(|d| (d.tx, d.ty)).collect();
            seen.sort_unstable();
            seen.dedup();
            if seen.len() != diffs.len() {
                return Err(bad("the same tile twice"));
            }
            Record::Edit { edit_id, kind, diffs }
        }
        OP_SAVING => {
            let written = c.fp().ok_or_else(|| bad("too short"))?;
            let covered = c.u64().ok_or_else(|| bad("too short"))?;
            Record::Saving { written, covered }
        }
        OP_BASE_COPY => {
            let base = c.fp().ok_or_else(|| bad("too short"))?;
            let copy = c.fp().ok_or_else(|| bad("too short"))?;
            let len = c.u16().ok_or_else(|| bad("too short"))? as usize;
            if len > MAX_NAME {
                return Err(bad("a name too long"));
            }
            let name = c.take(len).ok_or_else(|| bad("too short"))?;
            let name = std::str::from_utf8(name).map_err(|_| bad("a name that is not text"))?.to_string();
            Record::BaseCopy { base, copy, name }
        }
        other => return Err(bad(&format!("unknown kind {other}"))),
    };
    if c.left() != 0 {
        return Err(bad("bytes left over"));
    }
    Ok(record)
}

/// `[u32 n]` runs covering exactly `pixels` values, each count at least 1
/// and each label at most [`MAX_LABEL`].
fn runs(c: &mut Cursor<'_>, pixels: u64) -> Option<Vec<(u32, u32)>> {
    let n = c.u32()? as usize;
    if n == 0 || n > c.left() / 8 || n as u64 > pixels {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    let mut total = 0u64;
    for _ in 0..n {
        let (v, count) = (c.u32()?, c.u32()?);
        if count == 0 || v > MAX_LABEL {
            return None;
        }
        total += count as u64;
        out.push((v, count));
    }
    (total == pixels).then_some(out)
}

// ── the writer ───────────────────────────────────────────

/// Syncs journals in the background, at most every [`SYNC_INTERVAL`].
struct Syncer {
    pending: Mutex<Vec<Weak<File>>>,
    cv: Condvar,
}

fn syncer() -> &'static Syncer {
    static SYNCER: OnceLock<&'static Syncer> = OnceLock::new();
    SYNCER.get_or_init(|| {
        let s: &'static Syncer = Box::leak(Box::new(Syncer { pending: Mutex::default(), cv: Condvar::new() }));
        let _ = std::thread::Builder::new().name("editor journal sync".into()).spawn(move || loop {
            let batch = {
                let mut pending = s.pending.lock().unwrap_or_else(|e| e.into_inner());
                while pending.is_empty() {
                    pending = s.cv.wait(pending).unwrap_or_else(|e| e.into_inner());
                }
                std::mem::take(&mut *pending)
            };
            let started = Instant::now();
            for file in batch.iter().filter_map(Weak::upgrade) {
                let _ = file.sync_data();
            }
            std::thread::sleep(SYNC_INTERVAL.saturating_sub(started.elapsed()));
        });
        s
    })
}

fn schedule_sync(file: &Arc<File>) {
    let s = syncer();
    let mut pending = s.pending.lock().unwrap_or_else(|e| e.into_inner());
    if !pending.iter().any(|w| std::ptr::eq(w.as_ptr(), Arc::as_ptr(file))) {
        pending.push(Arc::downgrade(file));
        s.cv.notify_one();
    }
}

struct Inner {
    /// The fingerprint in the header: the file the records apply to.
    base: Option<Fingerprint>,
    created: String,
    /// The journal file this process created; `None` until the first record.
    file: Option<Arc<File>>,
    /// Every record in the file, framed, in order.
    frames: Vec<Vec<u8>>,
    /// Base copies recorded in the file (kept for replay; deleted with it).
    copies: Vec<PathBuf>,
    /// Why the journal stopped working; nothing is written after that.
    failed: Option<String>,
    /// The file at the journal's path is one this process wrote.
    ours: bool,
}

/// One store's journal.
pub struct Journal {
    path: PathBuf,
    width: u32,
    height: u32,
    kind: MaskKind,
    login: String,
    inner: Mutex<Inner>,
    /// The failure was reported to the webview ([`JOURNAL_EVENT`]).
    pub(crate) reported: AtomicBool,
}

fn now_local() -> String {
    chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, false)
}

impl Journal {
    /// A journal at `path` (this login's file) whose records apply to the
    /// mask file `base`. Nothing is written until the first record.
    pub fn new(path: PathBuf, width: u32, height: u32, kind: MaskKind, login: String, base: Option<Fingerprint>) -> Journal {
        Journal {
            path,
            width,
            height,
            kind,
            login,
            inner: Mutex::new(Inner { base, created: now_local(), file: None, frames: Vec::new(), copies: Vec::new(), failed: None, ours: false }),
            reported: AtomicBool::new(false),
        }
    }

    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The mask file the records apply to.
    pub fn base(&self) -> Option<Fingerprint> {
        self.inner().base
    }

    /// Records in the file now: a save's snapshot notes it, so the records
    /// after it can be kept when the save commits.
    pub fn position(&self) -> usize {
        self.inner().frames.len()
    }

    /// Bytes of records in the file now (the header not counted). Every
    /// record goes through `append_frame`, the one place a writer-side cap
    /// or compaction would check this before writing.
    pub fn bytes_written(&self) -> u64 {
        self.inner().frames.iter().map(|f| f.len() as u64).sum()
    }

    /// Why the journal stopped working, if it did.
    pub fn failure(&self) -> Option<String> {
        self.inner().failed.clone()
    }

    /// Base copies the journal keeps.
    pub fn kept_copies(&self) -> Vec<PathBuf> {
        self.inner().copies.clone()
    }

    fn header(&self, inner: &Inner) -> Header {
        Header {
            version: VERSION,
            fingerprint: inner.base,
            width: self.width,
            height: self.height,
            kind: self.kind,
            login: self.login.clone(),
            created: inner.created.clone(),
        }
    }

    /// Append a user action. Fails (and the journal stops) if the write fails.
    pub fn append_edit(&self, edit_id: u64, kind: EditKind, diffs: &[TileDiff]) -> Result<(), EditorError> {
        self.append_frame(encode_edit(edit_id, kind, diffs))
    }

    /// A save is about to commit the temp file `written`; the records before
    /// `covered` are in it. Synced before it returns.
    pub(crate) fn append_saving(&self, written: Fingerprint, covered: usize) -> Result<(), EditorError> {
        self.append_frame(encode_record(&Record::Saving { written, covered: covered as u64 }))?;
        self.sync()
    }

    fn append_frame(&self, frame: Vec<u8>) -> Result<(), EditorError> {
        let mut inner = self.inner();
        if let Some(why) = &inner.failed {
            return Err(EditorError::Io(why.clone()));
        }
        let written = match inner.file.clone() {
            Some(file) => (&*file).write_all(&frame).map_err(EditorError::from),
            None => {
                // The first record: the file starts now.
                let mut frames = std::mem::take(&mut inner.frames);
                frames.push(frame.clone());
                let result = self.rewrite(&mut inner, frames);
                if result.is_ok() {
                    return Ok(());
                }
                result
            }
        };
        match written {
            Ok(()) => {
                inner.frames.push(frame);
                if let Some(file) = &inner.file {
                    schedule_sync(file);
                }
                Ok(())
            }
            Err(e) => Err(self.fail(&mut inner, e)),
        }
    }

    fn fail(&self, inner: &mut Inner, e: EditorError) -> EditorError {
        let why = format!("the edit journal {} cannot be written: {}", self.path.display(), super::save::message_of(&e));
        inner.failed = Some(why.clone());
        inner.file = None;
        EditorError::Io(why)
    }

    /// `sync_data` the file now.
    pub fn sync(&self) -> Result<(), EditorError> {
        let file = self.inner().file.clone();
        match file {
            Some(f) => f.sync_data().map_err(EditorError::from),
            None => Ok(()),
        }
    }

    /// Keep `copy` (of the journal's base) for replay: record it, with a
    /// sidecar naming this journal. Returns whether it is now kept.
    pub(crate) fn record_copy(&self, copy: &BaseCopy) -> bool {
        let base = self.inner().base;
        if base != Some(copy.base) || copy.is_kept() {
            return false;
        }
        let Some(name) = copy.path.file_name().and_then(|n| n.to_str()).map(str::to_string) else { return false };
        let Some(own) = copy.source.fingerprint else { return false };
        if base_copy::write_owner(&copy.path, &self.path).is_err() {
            return false;
        }
        match self.append_frame(encode_record(&Record::BaseCopy { base: copy.base, copy: own, name })) {
            Ok(()) => {
                copy.keep();
                self.inner().copies.push(copy.path.clone());
                true
            }
            Err(_) => {
                let _ = std::fs::remove_file(base_copy::owner_path(&copy.path));
                false
            }
        }
    }

    /// A save committed: the mask is now `base`, and the records before
    /// `covered` are in it. The journal is rewritten with `base` and the
    /// user actions recorded since (empty if none), and the copies of the
    /// old base it kept are deleted.
    pub(crate) fn committed(&self, base: Fingerprint, covered: usize) -> Result<(), EditorError> {
        self.restart(Some(base), Some(covered))
    }

    /// The edits were discarded: the journal is rewritten empty on `base`.
    pub(crate) fn reset(&self, base: Option<Fingerprint>) -> Result<(), EditorError> {
        self.restart(base, None)
    }

    fn restart(&self, base: Option<Fingerprint>, covered: Option<usize>) -> Result<(), EditorError> {
        let mut inner = self.inner();
        if inner.failed.is_some() {
            // The file it left (if any) is out of date: the save holds its
            // edits, and a later replay of it would only mislead.
            if std::mem::take(&mut inner.ours) {
                let _ = std::fs::remove_file(&self.path);
            }
            return Ok(());
        }
        let frames: Vec<Vec<u8>> = match covered {
            Some(c) => inner.frames.iter().skip(c).filter(|f| is_edit_frame(f)).cloned().collect(),
            None => Vec::new(),
        };
        inner.base = base;
        inner.created = now_local();
        let copies = std::mem::take(&mut inner.copies);
        if inner.file.is_none() && frames.is_empty() {
            inner.frames.clear();
        } else if let Err(e) = self.rewrite(&mut inner, frames) {
            inner.copies = copies; // still recorded in the old file
            return Err(self.fail(&mut inner, e));
        }
        drop(inner);
        copies.iter().for_each(|c| base_copy::delete_kept(c));
        Ok(())
    }

    /// The image closed with nothing unsaved: delete the journal and the
    /// copies it kept.
    pub(crate) fn remove(&self) {
        let mut inner = self.inner();
        inner.file = None;
        inner.frames.clear();
        let copies = std::mem::take(&mut inner.copies);
        if std::mem::take(&mut inner.ours) {
            let _ = std::fs::remove_file(&self.path);
        }
        drop(inner);
        copies.iter().for_each(|c| base_copy::delete_kept(c));
    }

    /// Write the header and `frames` to a new file and rename it over the
    /// journal. The journal's handle is the new file's from then on.
    fn rewrite(&self, inner: &mut Inner, frames: Vec<Vec<u8>>) -> Result<(), EditorError> {
        let dir = self.path.parent().ok_or_else(|| EditorError::Invalid("the journal has no folder".into()))?;
        // Held until the rename: the folder cannot be swapped for a link meanwhile.
        let pin = pin_plain_dir(dir)?;
        let name = self.path.file_name().and_then(|n| n.to_str()).unwrap_or("journal");
        let tmp = dir.join(format!(".{name}.tmp-{}-{}", std::process::id(), random_hex()));
        let file = create_exclusive(&tmp)?;
        if let Err(e) = pin.holds(&file) {
            drop(file);
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        let written = (|| {
            let mut out = std::io::BufWriter::new(&file);
            out.write_all(&encode_header(&self.header(inner)))?;
            for f in &frames {
                out.write_all(f)?;
            }
            out.flush()?;
            drop(out);
            file.sync_all()?;
            // Our old handle must not hold the name being replaced.
            inner.file = None;
            rename_over(&tmp, &self.path)
        })();
        if let Err(e) = written {
            drop(file);
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        inner.file = Some(Arc::new(file));
        inner.frames = frames;
        inner.ours = true;
        Ok(())
    }

    /// The journal's file now holds exactly `frames` on `base`, keeping
    /// `copies` (recovery).
    fn adopt(&self, base: Option<Fingerprint>, created: String, frames: Vec<Vec<u8>>, copies: Vec<PathBuf>) -> Result<(), EditorError> {
        let mut inner = self.inner();
        inner.base = base;
        inner.created = created;
        inner.copies = copies;
        self.rewrite(&mut inner, frames).map_err(|e| self.fail(&mut inner, e))
    }
}

/// `dir` exists as a plain folder (created if missing), not a link.
///
/// The folder can be written by other Windows accounts. It is opened without
/// following a reparse point and held open without delete sharing
/// ([`DirPin`]): while the pin lives, nobody can rename, delete or replace it
/// (Windows refuses to rename a folder with such a handle open on it), so a
/// path through it reaches this folder. [`DirPin::holds`] checks a file
/// created through the path landed in it.
pub fn pin_plain_dir(dir: &Path) -> Result<DirPin, EditorError> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Storage::FileSystem::{GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION};
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    // FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES: a handle with only attribute
    // access takes no part in sharing checks, so it would not pin anything.
    const DIR_ACCESS: u32 = 0x1 | 0x80;
    const FILE_SHARE_READ_WRITE: u32 = 0x1 | 0x2; // no FILE_SHARE_DELETE
    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
    match std::fs::symlink_metadata(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => std::fs::create_dir_all(dir)?,
        Err(e) => return Err(e.into()),
        Ok(_) => {}
    }
    let not_plain = || EditorError::Io(format!("{} is not a plain folder", dir.display()));
    let handle = std::fs::OpenOptions::new()
        .access_mode(DIR_ACCESS)
        .share_mode(FILE_SHARE_READ_WRITE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(dir)?;
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the handle is open for the call; `info` is a plain out struct.
    unsafe { GetFileInformationByHandle(HANDLE(handle.as_raw_handle()), &mut info) }.map_err(|e| EditorError::Io(e.message()))?;
    if info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY == 0 || info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(not_plain());
    }
    let path = final_path(&handle)?;
    Ok(DirPin { _handle: handle, path })
}

/// A plain folder held open so that it cannot be renamed or replaced
/// ([`pin_plain_dir`]). Released on drop.
pub struct DirPin {
    _handle: File,
    /// The folder's own path, as Windows resolves its handle.
    path: PathBuf,
}

impl DirPin {
    /// `file` (just created through a path in the pinned folder) is in it.
    pub fn holds(&self, file: &File) -> Result<(), EditorError> {
        match final_path(file)?.parent() {
            Some(parent) if parent == self.path => Ok(()),
            _ => Err(EditorError::Io(format!("{} was replaced while the journal was written", self.path.display()))),
        }
    }
}

/// The path Windows resolves an open handle to (links followed, normalised).
fn final_path(file: &File) -> Result<PathBuf, EditorError> {
    use std::os::windows::ffi::OsStringExt;
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Storage::FileSystem::{GetFinalPathNameByHandleW, FILE_NAME_NORMALIZED};
    let mut buf = vec![0u16; 1024];
    loop {
        // SAFETY: the handle is open and the buffer outlives the call.
        let n = unsafe { GetFinalPathNameByHandleW(HANDLE(file.as_raw_handle()), &mut buf, FILE_NAME_NORMALIZED) } as usize;
        if n == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        if n < buf.len() {
            return Ok(PathBuf::from(std::ffi::OsString::from_wide(&buf[..n])));
        }
        if buf.len() >= 1 << 16 {
            return Err(EditorError::Io("a path too long to check".into()));
        }
        buf.resize(n + 1, 0);
    }
}

/// Rename `from` over `to` (replacing it), retrying briefly while a handle
/// (the sync thread's) still holds `to`.
fn rename_over(from: &Path, to: &Path) -> Result<(), EditorError> {
    let mut tries = 0;
    loop {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied && tries < 25 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(e.into()),
        }
    }
}

/// Rename `path` aside to `<file name>.orphaned-<YYYYMMDD-HHMMSS>` (never
/// replacing anything). Returns the new path.
pub fn set_aside(path: &Path) -> Result<PathBuf, EditorError> {
    use windows::core::HSTRING;
    use windows::Win32::Storage::FileSystem::{MoveFileExW, MOVE_FILE_FLAGS};
    // The folder stays itself while the name moves within it.
    let _pin = match path.parent() {
        Some(dir) => Some(pin_plain_dir(dir)?),
        None => None,
    };
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("journal");
    let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
    let mut last = None;
    for n in 0..10 {
        let suffix = if n == 0 { String::new() } else { format!("-{}", n + 1) };
        let to = path.with_file_name(format!("{name}.orphaned-{stamp}{suffix}"));
        // SAFETY: both strings outlive the call. No flags: never replaces.
        match unsafe { MoveFileExW(&HSTRING::from(path.as_os_str()), &HSTRING::from(to.as_os_str()), MOVE_FILE_FLAGS(0)) } {
            Ok(()) => return Ok(to),
            Err(e) => last = Some(e),
        }
    }
    Err(EditorError::Io(format!("could not set {} aside: {}", path.display(), last.map(|e| e.message()).unwrap_or_default())))
}

// ── reading a journal file ───────────────────────────────

/// Why a journal file was not read.
enum Unreadable {
    /// It is a link, a reparse point, a folder or has several names.
    Link,
    Other(String),
}

/// The bytes of the journal at `path`, `None` if there is none. Never
/// follows a link or reparse point, and refuses a file with other names
/// (a hard link) or larger than [`MAX_JOURNAL`].
fn read_file(path: &Path, limit: u64) -> Result<Option<Vec<u8>>, Unreadable> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Storage::FileSystem::{GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION};
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Unreadable::Other(e.to_string())),
        Ok(meta) if !meta.file_type().is_file() || is_link(&meta) => return Err(Unreadable::Link),
        Ok(_) => {}
    }
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(|e| Unreadable::Other(e.to_string()))?;
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the handle is open for the call; `info` is a plain out struct.
    unsafe { GetFileInformationByHandle(HANDLE(file.as_raw_handle()), &mut info) }
        .map_err(|e| Unreadable::Other(e.message()))?;
    if info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY) != 0 || info.nNumberOfLinks != 1 {
        return Err(Unreadable::Link);
    }
    let size = ((info.nFileSizeHigh as u64) << 32) | info.nFileSizeLow as u64;
    if size > limit {
        return Err(Unreadable::Other(format!("it is larger than {} MB", limit >> 20)));
    }
    let mut bytes = Vec::with_capacity(size as usize);
    file.take(limit + 1).read_to_end(&mut bytes).map_err(|e| Unreadable::Other(e.to_string()))?;
    if bytes.len() as u64 > limit {
        return Err(Unreadable::Other("it grew while being read".into()));
    }
    Ok(Some(bytes))
}

/// Text from a journal shown to the person: no control characters, short.
fn shown(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).take(64).collect()
}

/// `created` as `YYYY-MM-DD HH:MM`, or as written if it is not a time.
fn shown_time(created: &str) -> String {
    chrono::DateTime::parse_from_rfc3339(created)
        .map(|t| t.format("%Y-%m-%d %H:%M").to_string())
        .unwrap_or_else(|_| shown(created))
}

// ── recovery ─────────────────────────────────────────────

/// What opening an editable store found in its journal.
pub(crate) struct Recovered {
    /// The store's journal from now on (`None`: the store has none).
    pub journal: Option<Arc<Journal>>,
    /// User actions replayed into the store.
    pub replayed: u32,
    /// What the person must be told (`OpenInfo.journal_notice`).
    pub notice: Option<String>,
    /// A kept copy of the store's base to use as its base copy.
    pub copy: Option<Arc<BaseCopy>>,
    /// The store now reads a copy of the base (its cell index was rebuilt).
    pub rescanned: bool,
}

/// Where the records are replayed onto.
enum Onto {
    /// The mask file the store opened, from record `start` on.
    Mask { start: usize },
    /// A kept copy of the file the edits were made on (the mask was replaced).
    Copy(BaseCopy),
}

/// Open the journal of a store just opened (or just upgraded from a
/// preview) for editing, replaying the edits it holds. The caller holds the
/// store's history lock (`history`) and nobody has edited the store.
pub(crate) fn recover(store: &Store, history: &mut History) -> Recovered {
    let p = &store.prepared;
    let mut out = Recovered { journal: None, replayed: 0, notice: None, copy: None, rescanned: false };
    let Some(journal_path) = &p.journal_path else { return out };
    let (width, height, kind) = (p.width, p.height, store.key.3);
    let path = journal_file(journal_path, &p.login);
    let mut notices = Vec::new();
    let mask_fp = store.labels.fingerprint();
    let fresh = |base| Arc::new(Journal::new(path.clone(), width, height, kind, p.login.clone(), base));

    if let Some(dir) = path.parent() {
        if std::fs::symlink_metadata(dir).is_ok_and(|m| is_link(&m) || !m.is_dir()) {
            // Nothing is read or written through a linked folder.
            out.notice = Some(format!(
                "Edits to this image are not protected against a crash: {} is a link, not a folder.",
                dir.display()
            ));
            return out;
        }
    }
    notices.extend(others(journal_path, &path));

    let finish = |mut out: Recovered, notices: Vec<String>| {
        out.notice = (!notices.is_empty()).then(|| notices.join(" "));
        out
    };
    let aside = |notices: &mut Vec<String>, why: &str| match set_aside(&path) {
        Ok(to) => notices.push(format!("An edit journal for this image {why}. It was kept in {}.", to.display())),
        Err(e) => notices.push(format!("An edit journal for this image {why}, and it could not be set aside: {e}.")),
    };

    let bytes = match read_file(&path, max_journal_bytes(width, height)) {
        Ok(None) => {
            out.journal = Some(fresh(mask_fp));
            return finish(out, notices);
        }
        Ok(Some(b)) => b,
        Err(Unreadable::Link) => {
            aside(&mut notices, "was not read because it is a link");
            out.journal = Some(fresh(mask_fp));
            return finish(out, notices);
        }
        Err(Unreadable::Other(why)) => {
            aside(&mut notices, &format!("could not be read ({why})"));
            out.journal = Some(fresh(mask_fp));
            return finish(out, notices);
        }
    };
    let (header, start) = match parse_header(&bytes) {
        Ok(h) if h.0.width == width && h.0.height == height && h.0.kind == kind && h.0.login == p.login => h,
        Ok((h, _)) if h.login != p.login => {
            // Only when two logins share a tag (a hash collision): theirs, left alone.
            notices.push(format!(
                "The edit journal {} belongs to {}; it was left alone, and edits to this image are not protected against a crash.",
                path.display(),
                shown(&h.login)
            ));
            return finish(out, notices);
        }
        Ok(_) => {
            aside(&mut notices, "belongs to another image");
            out.journal = Some(fresh(mask_fp));
            return finish(out, notices);
        }
        Err(why) => {
            aside(&mut notices, &format!("could not be read: {why}"));
            out.journal = Some(fresh(mask_fp));
            return finish(out, notices);
        }
    };
    let (records, end) = parse_records(&bytes, start, width, height);
    if let End::TooLarge(why) = &end {
        aside(&mut notices, &format!("cannot be recovered: {why}"));
        out.journal = Some(fresh(mask_fp));
        return finish(out, notices);
    }
    let corrupt = match &end {
        End::Corrupt(why) => Some(why.clone()),
        _ => None,
    };
    let edits = records.iter().filter(|(r, _)| matches!(r, Record::Edit { .. })).count();
    let recorded_copies: Vec<(Fingerprint, Fingerprint, String)> = records
        .iter()
        .filter_map(|(r, _)| match r {
            Record::BaseCopy { base, copy, name } if base_copy::copy_pid(name).is_some() => Some((*base, *copy, name.clone())),
            _ => None,
        })
        .collect();
    let delete_recorded = |copies: &[(Fingerprint, Fingerprint, String)]| {
        for (_, _, name) in copies {
            base_copy::delete_kept(&p.staged_dir.join(name));
        }
    };

    if edits == 0 && corrupt.is_none() {
        // Nothing unsaved (a save emptied it, or the app stopped before an edit).
        let _ = std::fs::remove_file(&path);
        delete_recorded(&recorded_copies);
        out.journal = Some(fresh(mask_fp));
        return finish(out, notices);
    }

    // What the records apply to.
    let marker = records.iter().enumerate().rev().find_map(|(i, (r, _))| match r {
        Record::Saving { written, covered } if mask_fp == Some(*written) && *covered as usize <= i => Some(*covered as usize),
        _ => None,
    });
    let onto = if header.fingerprint == mask_fp {
        Onto::Mask { start: 0 }
    } else if let Some(covered) = marker {
        Onto::Mask { start: covered }
    } else if let Some(copy) = header.fingerprint.and_then(|base| {
        recorded_copies.iter().rev().filter(|(b, _, _)| *b == base).find_map(|(_, own, name)| {
            base_copy::open_recorded(&p.staged_dir, name, *own, *own, width, height)
        })
    }) {
        Onto::Copy(copy)
    } else {
        match set_aside(&path) {
            Ok(to) => notices.push(format!(
                "Unsaved edits made by {} on {} could not be applied because the mask has changed since. They were kept in {}.",
                shown(&header.login),
                shown_time(&header.created),
                to.display()
            )),
            Err(e) => notices.push(format!(
                "Unsaved edits made by {} on {} could not be applied because the mask has changed since, and their journal could not be set aside: {e}.",
                shown(&header.login),
                shown_time(&header.created)
            )),
        }
        out.journal = Some(fresh(mask_fp));
        return finish(out, notices);
    };

    // Replay.
    let (journal_base, from) = match &onto {
        Onto::Mask { start: 0 } => (header.fingerprint, 0),
        Onto::Mask { start } => (mask_fp, *start),
        Onto::Copy(_) => (header.fingerprint, 0),
    };
    if let Onto::Copy(copy) = &onto {
        if let Err(e) = store.labels.read_copy(copy.source.clone()) {
            notices.push(format!("Unsaved edits on this image could not be recovered now ({e}); they stay in {}.", path.display()));
            return finish(out, notices); // no journal: the file is left as it is
        }
        store.stats.rescan(&store.labels);
        out.rescanned = true;
    }
    if let Err(e) = store.stats.wait_ready() {
        if out.rescanned {
            let _ = store.labels.reload();
            store.stats.rescan(&store.labels);
        }
        notices.push(format!("Unsaved edits on this image could not be recovered now ({e}); they stay in {}.", path.display()));
        return finish(out, notices); // no journal, no edits: the file is left as it is
    }
    *history = History::new(store.labels.fingerprint());
    let _batch = store.batch.lock().unwrap_or_else(|e| e.into_inner());
    let mut kept = Vec::new();
    let mut failed = None;
    let mut total = 0u32;
    for (i, (record, frame)) in records.iter().enumerate() {
        let Record::Edit { kind, diffs, .. } = record else { continue };
        if i < from {
            continue;
        }
        // A stroke's later segment is part of the action its first one began.
        let action = *kind != EditKind::Extend;
        total += u32::from(action);
        if failed.is_some() {
            continue;
        }
        match replay_one(store, history, *kind, diffs) {
            Ok(own) => {
                out.replayed += u32::from(action || own);
                total += u32::from(!action && own);
                kept.push(frame.clone());
            }
            Err(e) => {
                total += u32::from(!action);
                failed = Some(super::save::message_of(&e));
            }
        }
    }
    drop(_batch);
    if out.replayed > 0 {
        history.mark_unsaved();
    }

    // Copies kept by the new journal: the one replayed onto, or one of the mask.
    let mut keep: Vec<(Fingerprint, Fingerprint, String)> = Vec::new();
    match &onto {
        Onto::Copy(copy) => {
            let name = copy.path.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
            let own = copy.source.fingerprint.expect("an opened copy has a fingerprint");
            keep.push((header.fingerprint.expect("a copy is of a file"), own, name));
        }
        Onto::Mask { start: 0 } => {
            if let Some(base) = mask_fp {
                if let Some((b, own, name)) = recorded_copies.iter().rev().find(|(b, own, name)| {
                    *b == base && base_copy::open_recorded(&p.staged_dir, name, base, *own, width, height).is_some()
                }) {
                    keep.push((*b, *own, name.clone()));
                    out.copy = base_copy::open_recorded(&p.staged_dir, name, base, *own, width, height).map(Arc::new);
                }
            }
        }
        Onto::Mask { .. } => {}
    }
    let unused: Vec<_> = recorded_copies.iter().filter(|c| !keep.iter().any(|k| k.2 == c.2)).cloned().collect();

    // The original is kept aside when some of it could not be used.
    let lost = total - out.replayed;
    if failed.is_some() || corrupt.is_some() {
        let why = failed.clone().or(corrupt.clone()).unwrap_or_default();
        let what = if lost > 0 {
            format!("{lost} unsaved edit(s) on this image could not be applied ({why})")
        } else {
            format!("part of this image's edit journal could not be read ({why})")
        };
        match set_aside(&path) {
            Ok(to) => notices.push(format!("{what}. The journal was kept in {}.", to.display())),
            Err(e) => notices.push(format!("{what}, and the journal could not be set aside: {e}.")),
        }
    }

    let journal = fresh(journal_base);
    let mut frames: Vec<Vec<u8>> = keep
        .iter()
        .map(|(base, copy, name)| encode_record(&Record::BaseCopy { base: *base, copy: *copy, name: name.clone() }))
        .collect();
    frames.extend(kept);
    let copies: Vec<PathBuf> = keep.iter().map(|k| p.staged_dir.join(&k.2)).collect();
    if out.replayed == 0 {
        // Nothing to keep: start afresh on the mask.
        let _ = std::fs::remove_file(&path);
        delete_recorded(&recorded_copies);
        out.copy = None;
        if out.rescanned {
            let _ = store.labels.reload();
            store.stats.rescan(&store.labels);
            *history = History::new(store.labels.fingerprint());
        }
        out.journal = Some(fresh(store.labels.fingerprint()));
        return finish(out, notices);
    }
    if let Err(e) = journal.adopt(journal_base, header.created.clone(), frames, copies) {
        notices.push(format!("Edits to this image are not protected against a crash: {}.", super::save::message_of(&e)));
    }
    delete_recorded(&unused);
    if let Onto::Copy(copy) = onto {
        // The store reads it: its base copy, under the copy's own fingerprint.
        out.copy = Some(Arc::new(copy));
    }
    out.journal = Some(journal);
    finish(out, notices)
}

/// Replay one record into the store and its history. Returns whether it
/// made a history entry of its own (a stroke segment is folded into the
/// entry before it when there is one).
fn replay_one(store: &Store, history: &mut History, kind: EditKind, diffs: &[TileDiff]) -> Result<bool, EditorError> {
    let entry = HistoryEntry::new("Recovered edit".into(), diffs.to_vec());
    match kind {
        EditKind::Extend => return ops::replay_segment(store, history, diffs).map(|folded| !folded),
        EditKind::Apply => {
            ops::replay_entry(store, &entry, false)?;
            history.push(entry);
        }
        EditKind::Undo => {
            if history.last_undo().is_some_and(|e| e.diffs == entry.diffs) {
                let e = history.pop_undo().expect("checked");
                if let Err(err) = ops::replay_entry(store, &e, true) {
                    history.push_back_undo(e);
                    return Err(err);
                }
                history.undone(e);
            } else {
                // Its edit is in the file (saved before the journal restarted).
                ops::replay_entry(store, &entry, true)?;
                history.undone(entry);
            }
        }
        EditKind::Redo => {
            if history.last_redo().is_some_and(|e| e.diffs == entry.diffs) {
                let e = history.pop_redo().expect("checked");
                if let Err(err) = ops::replay_entry(store, &e, false) {
                    history.push_back_redo(e);
                    return Err(err);
                }
                history.redone(e);
            } else {
                ops::replay_entry(store, &entry, false)?;
                history.redone(entry);
            }
        }
    }
    Ok(true)
}

/// Other logins' journals for the same mask: what the person is told about them.
fn others(journal_path: &Path, own: &Path) -> Vec<String> {
    let (Some(dir), Some(name)) = (journal_path.parent(), journal_path.file_name().and_then(|n| n.to_str())) else {
        return Vec::new();
    };
    let stem = name.strip_suffix(".cqj").unwrap_or(name);
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out = Vec::new();
    for entry in entries.flatten().take(10_000) {
        let path = entry.path();
        if path == own {
            continue;
        }
        let file_name = entry.file_name();
        let Some(tag) = file_name.to_str().and_then(|n| n.strip_prefix(stem)).and_then(|n| n.strip_prefix('.')).and_then(|n| n.strip_suffix(".cqj")) else {
            continue;
        };
        if tag.is_empty() || tag.contains('.') {
            continue;
        }
        let Ok(Some(bytes)) = read_head(&path) else { continue };
        let Ok((header, _)) = parse_header(&bytes) else { continue };
        if login_tag(&header.login) != tag {
            continue;
        }
        out.push(format!(
            "Unsaved edits made by {} on {} are kept for them in {}; only {} can recover them.",
            shown(&header.login),
            shown_time(&header.created),
            path.display(),
            shown(&header.login)
        ));
        if out.len() == 8 {
            break;
        }
    }
    out
}

/// The first bytes of a journal (enough for its header), not following links.
fn read_head(path: &Path) -> Result<Option<Vec<u8>>, ()> {
    let meta = std::fs::symlink_metadata(path).map_err(drop)?;
    if !meta.file_type().is_file() || is_link(&meta) {
        return Err(());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path).map_err(drop)?.take((MAX_HEADER + 8) as u64).read_to_end(&mut bytes).map_err(drop)?;
    Ok(Some(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn login_tags_are_distinct_file_name_parts() {
        assert_eq!(login_tag("bob"), "bob");
        assert_eq!(login_tag("Bob"), "%42ob");
        assert_eq!(login_tag("Saini Lab"), "%53aini%20%4Cab");
        assert_eq!(login_tag("a.b\\c"), "a%2Eb%5Cc");
        let p = journal_file(Path::new(r"C:\p q\.edits\A1_masks.npy.cqj"), "Saini Lab");
        assert_eq!(p, Path::new(r"C:\p q\.edits\A1_masks.npy.%53aini%20%4Cab.cqj"));
        // Long logins are shortened, stay distinct, and never look like an unshortened tag.
        let long = "\u{d6}".repeat(40);
        let (a, b) = (login_tag(&long), login_tag(&format!("{long}x")));
        assert!(a.len() <= 64 && b.len() <= 64 && a != b, "{a} {b}");
        assert!(a.contains('~') && !a.contains('.'));
        assert_eq!(login_tag(&long), a, "stable");
        assert_eq!(login_tag(&"a".repeat(64)), "a".repeat(64));
        assert!(login_tag(&"a".repeat(65)).contains('~'));
    }
}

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

use std::collections::BTreeSet;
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
use super::labels::{LabelTile, MaskSource};
use super::pyramid::TILE;
use super::save::{create_exclusive, random_hex};
use super::{npy, ops, rle, EditorError, MaskKind, Store};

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
/// Why "Undo recovered edits" was refused.
pub const NOTHING_RECOVERED: &str =
    "There are no recovered edits to undo: nothing was recovered, or the image was edited since it was opened";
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

/// The most pixels the records of a journal for a `width`x`height` image may
/// change in all ([`MAX_REWRITES`] rewrites of its tile area).
pub fn pixel_budget(width: u32, height: u32) -> u64 {
    let tiles = width.div_ceil(TILE) as u64 * height.div_ceil(TILE) as u64;
    tiles * (TILE as u64 * TILE as u64) * MAX_REWRITES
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
    let budget = pixel_budget(width, height);
    let mut pixels = 0u64;
    while at < bytes.len() {
        if out.len() == MAX_RECORDS {
            return (Vec::new(), End::TooLarge(format!("it holds more than {MAX_RECORDS} records")));
        }
        let rest = &bytes[at..];
        // Zeros to the end (a zero frame, len 0 and CRC 0, included): the
        // file's new length reached the disk and its data did not, as after
        // a power cut. An unfinished write, not damage.
        if rest.iter().all(|&b| b == 0) {
            return (out, End::Torn);
        }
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

/// One record in the journal file.
struct Frame {
    /// Its place among the journal's appends ([`Journal::position`]). The
    /// records a compaction writes all carry the place of the last append
    /// it merged.
    seq: u64,
    /// `[len][crc][payload]`.
    bytes: Vec<u8>,
    /// Its replay work in pixels ([`charge`]: its diffs, plus the
    /// rectangles a continuation folds; 0 for a record that is not a user
    /// action). At least what the reader counts.
    pixels: u64,
}

/// What the writer keeps the file within, in the reader's terms: bytes on
/// disk, records, pixels changed ([`max_journal_bytes`], [`MAX_RECORDS`],
/// [`pixel_budget`]).
type Bounds = [u64; 3];

struct Inner {
    /// The fingerprint in the header: the file the records apply to.
    base: Option<Fingerprint>,
    created: String,
    /// The journal file this process created; `None` until the first record.
    file: Option<Arc<File>>,
    /// Every record in the file, in order.
    frames: Vec<Frame>,
    /// The place the next append takes.
    next_seq: u64,
    /// Appends before this place were merged by a compaction.
    merged_upto: u64,
    /// The file's size and its replay work (records: `frames.len()`).
    bytes: u64,
    pixels: u64,
    /// What a continuation appended now would fold into ([`charge`]).
    fold: FoldRects,
    /// A compaction runs before an append would pass any of these.
    soft: Bounds,
    /// Base copies recorded in the file (kept for replay; deleted with it).
    copies: Vec<PathBuf>,
    /// Why the journal stopped working; nothing is written after that.
    failed: Option<String>,
    /// Even compacted, the edits since `base` do not fit the bounds the
    /// reader accepts: nothing more is written until the next commit or
    /// discard restarts the journal. The file keeps a state the image had.
    unprotected: bool,
    /// Its store was given up (its session closed, or the image reopened in
    /// another session, which owns the file now): nothing is ever written,
    /// renamed or deleted again.
    abandoned: bool,
    /// The file at the journal's path is one this process wrote.
    ours: bool,
    /// Tests: tighter bounds than the reader's ([`Journal::set_limits`]).
    limits: Option<Bounds>,
}

/// User actions replayed when the image was opened: how many, each record
/// replayed (in order), for "Undo recovered edits", and whether they were
/// replayed onto the mask file the store opened (not a kept copy of an
/// earlier one): taking them all back then leaves the labels equal to it.
pub(crate) type RecoveredActions = (u32, Vec<(EditKind, Vec<TileDiff>)>, bool);

/// Why a save of a store given up mid-save stops before it commits.
pub(crate) const CLOSED_MID_SAVE: &str = "this image was closed";

/// One store's journal.
pub struct Journal {
    path: PathBuf,
    width: u32,
    height: u32,
    kind: MaskKind,
    login: String,
    inner: Mutex<Inner>,
    /// What recovery replayed, until the person's next edit.
    recovered: Mutex<Option<RecoveredActions>>,
    /// The failure was reported to the webview ([`JOURNAL_EVENT`]).
    pub(crate) reported: AtomicBool,
    /// Tests: syncs fail ([`Journal::fail_syncs`]).
    sync_fails: AtomicBool,
}

/// What [`JOURNAL_EVENT`] says when the edits do not fit the journal even
/// compacted. Cleared by the next save.
pub const UNPROTECTED: &str = "there are too many unsaved edits for the edit journal; they are protected again once they are saved";

fn now_local() -> String {
    chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, false)
}

/// The replay work of each framed record in order ([`charge`]; 0 for one
/// that is not a user action), and the fold state after them.
fn recount(frames: &mut [Frame], width: u32, height: u32) -> FoldRects {
    let mut fold = FoldRects::new();
    for f in frames {
        f.pixels = match f.bytes.get(8..).map(|p| decode_payload(p, width, height)) {
            Some(Ok(Record::Edit { kind, diffs, .. })) => charge(&mut fold, kind, &diffs),
            _ => 0,
        };
    }
    fold
}

/// The most record bytes held in memory before a compaction is due, whatever
/// the file bound (the frames are kept for the post-save rewrite).
const MEMORY_SOFT: u64 = 32 << 20;

/// Three quarters of each bound: where a compaction is due (sooner for
/// bytes, which are also held in memory).
fn soft_of(hard: Bounds) -> Bounds {
    let mut soft = hard.map(|b| b / 4 * 3);
    soft[0] = soft[0].min(MEMORY_SOFT);
    soft
}

/// A level-0 tile's own pixels (no apron), row-major.
pub(crate) fn interior(tile: &LabelTile) -> Vec<u32> {
    let (w, stride) = (tile.w as usize, tile.w as usize + 2);
    (0..tile.h as usize).flat_map(|y| tile.ids[(y + 1) * stride + 1..(y + 1) * stride + 1 + w].iter().copied()).collect()
}

/// The change from `old` to `new` (one tile's `w`-wide pixels) as one diff
/// over the rectangle of the pixels that differ; `None` if none does.
pub(crate) fn tile_change(tx: u32, ty: u32, w: u32, old: &[u32], new: &[u32]) -> Option<TileDiff> {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (i, (o, n)) in old.iter().zip(new).enumerate() {
        if o != n {
            let (x, y) = (i as u32 % w, i as u32 / w);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
        }
    }
    if x0 >= x1 {
        return None;
    }
    let pick = |v: &[u32]| -> Vec<u32> {
        (y0..y1).flat_map(|y| v[(y * w + x0) as usize..(y * w + x1) as usize].iter().copied()).collect()
    };
    Some(TileDiff {
        tx,
        ty,
        x: x0 as u16,
        y: y0 as u16,
        w: (x1 - x0) as u16,
        h: (y1 - y0) as u16,
        old: rle::encode(&pick(old)),
        new: rle::encode(&pick(new)),
    })
}

/// The store a journal append comes from, as it is right after the action
/// (taken under its history lock): what a compaction reads.
pub(crate) struct Live<'a> {
    store: &'a Store,
    /// The open brush stroke's history entry (its segments so far), if a
    /// stroke is open: a compaction keeps it a record of its own, so later
    /// segments still fold into one undo entry on replay.
    stroke: Option<&'a [TileDiff]>,
    /// The store's complete copy of its base file: (that file, the copy).
    copy: Option<(Fingerprint, MaskSource)>,
}

impl<'a> Live<'a> {
    /// Call with the store's history lock held, never the journal's.
    pub(crate) fn new(store: &'a Store, history: &'a History) -> Live<'a> {
        let serial = (*store.stroke.lock().unwrap_or_else(|e| e.into_inner())).and_then(|o| o.serial());
        let stroke = history
            .last_undo()
            .filter(|e| serial == Some(e.serial) && history.redo_len() == 0)
            .map(|e| &e.diffs[..]);
        let copy = match &*store.base_copy() {
            base_copy::CopyState::Ready(c) => Some((c.base, c.source.clone())),
            _ => None,
        };
        Live { store, stroke, copy }
    }
}

impl Journal {
    /// A journal at `path` (this login's file) whose records apply to the
    /// mask file `base`. Nothing is written until the first record.
    pub fn new(path: PathBuf, width: u32, height: u32, kind: MaskKind, login: String, base: Option<Fingerprint>) -> Journal {
        let journal = Journal {
            path,
            width,
            height,
            kind,
            login,
            inner: Mutex::new(Inner {
                base,
                created: now_local(),
                file: None,
                frames: Vec::new(),
                next_seq: 0,
                merged_upto: 0,
                bytes: 0,
                pixels: 0,
                fold: FoldRects::new(),
                soft: [0; 3],
                copies: Vec::new(),
                failed: None,
                unprotected: false,
                abandoned: false,
                ours: false,
                limits: None,
            }),
            recovered: Mutex::new(None),
            reported: AtomicBool::new(false),
            sync_fails: AtomicBool::new(false),
        };
        {
            let mut inner = journal.inner();
            inner.soft = soft_of(journal.bounds(&inner));
        }
        journal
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

    /// Where the journal stands among its appends: a save's snapshot notes
    /// it, so the user actions made after it can be kept when it commits.
    pub fn position(&self) -> usize {
        self.inner().next_seq as usize
    }

    /// Bytes of records in the file now (the header not counted). Every
    /// record goes through `append_locked`, where the writer's bounds and
    /// compaction are checked before writing.
    pub fn bytes_written(&self) -> u64 {
        self.inner().frames.iter().map(|f| f.bytes.len() as u64).sum()
    }

    /// Why the journal stopped working, if it did.
    pub fn failure(&self) -> Option<String> {
        self.inner().failed.clone()
    }

    /// Records in the file now.
    pub fn records(&self) -> usize {
        self.inner().frames.len()
    }

    /// The file's size as written.
    pub fn bytes(&self) -> u64 {
        self.inner().bytes
    }

    /// The unsaved edits do not fit the journal even compacted ([`UNPROTECTED`]).
    pub fn unprotected(&self) -> bool {
        self.inner().unprotected
    }

    /// Tests only, in effect: hold the file to tighter bounds than the
    /// reader's (each the smaller of the two), so compaction and the stop at
    /// the bound are reached without writing gigabytes.
    #[doc(hidden)]
    pub fn set_limits(&self, bytes: u64, records: u64, pixels: u64) {
        let mut inner = self.inner();
        inner.limits = Some([bytes, records, pixels]);
        inner.soft = soft_of(self.bounds(&inner));
    }

    /// The reader's bounds for this image ([`parse_records`], [`read_file`]),
    /// or a test's tighter ones. The writer never crosses them.
    fn bounds(&self, inner: &Inner) -> Bounds {
        let reader = [max_journal_bytes(self.width, self.height), MAX_RECORDS as u64, pixel_budget(self.width, self.height)];
        match inner.limits {
            Some(l) => [reader[0].min(l[0]), reader[1].min(l[1]), reader[2].min(l[2])],
            None => reader,
        }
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

    /// Append a user action, never past the reader's bounds (past them the
    /// journal stops, [`Journal::unprotected`]). Fails (and the journal
    /// stops) if the write fails. Ends "Undo recovered edits".
    pub fn append_edit(&self, edit_id: u64, kind: EditKind, diffs: &[TileDiff]) -> Result<(), EditorError> {
        self.append_action(edit_id, kind, diffs, None)
    }

    /// [`Journal::append_edit`] for an action just applied to `live`'s
    /// store: when the file would pass three quarters of a bound, it is
    /// compacted instead (the store already holds this action). If even
    /// that does not fit, the journal stops until the next save.
    pub(crate) fn append_live(&self, edit_id: u64, kind: EditKind, diffs: &[TileDiff], live: &Live<'_>) -> Result<(), EditorError> {
        self.append_action(edit_id, kind, diffs, Some(live))
    }

    fn append_action(&self, edit_id: u64, kind: EditKind, diffs: &[TileDiff], live: Option<&Live<'_>>) -> Result<(), EditorError> {
        self.take_recovered();
        let mut inner = self.inner();
        let mut fold = inner.fold.clone();
        let cost = charge(&mut fold, kind, diffs);
        self.append_locked(&mut inner, encode_edit(edit_id, kind, diffs), cost, Some(fold), live)
    }

    /// A save is about to commit the temp file `written`; the appends before
    /// place `covered` are in it. Synced before it returns. Not written when
    /// a compaction merged actions on both sides of `covered` (none runs
    /// while a save is in flight) or the journal has stopped for size.
    /// A journal given up ([`Journal::abandon`]) refuses with `NotFound`: its
    /// store was closed mid-save, and the save must not commit without the
    /// marker (recovery would then replay every record onto the old base).
    pub(crate) fn append_saving(&self, written: Fingerprint, covered: usize) -> Result<(), EditorError> {
        {
            let mut inner = self.inner();
            if inner.abandoned {
                return Err(EditorError::NotFound(CLOSED_MID_SAVE.into()));
            }
            if inner.unprotected || (covered as u64) < inner.merged_upto {
                return Ok(());
            }
            // The reader counts records in the file.
            let index = inner.frames.iter().filter(|f| f.seq < covered as u64).count() as u64;
            self.append_locked(&mut inner, encode_record(&Record::Saving { written, covered: index }), 0, None, None)?;
        }
        self.sync()
    }

    /// Append one framed record whose replay work is `pixels`; `fold` is the
    /// fold state after it (a user action).
    fn append_locked(
        &self,
        inner: &mut Inner,
        frame: Vec<u8>,
        pixels: u64,
        fold: Option<FoldRects>,
        live: Option<&Live<'_>>,
    ) -> Result<(), EditorError> {
        if inner.abandoned {
            return Ok(());
        }
        if let Some(why) = &inner.failed {
            return Err(EditorError::Io(why.clone()));
        }
        if inner.unprotected {
            return Err(EditorError::Io(UNPROTECTED.into()));
        }
        let seq = inner.next_seq;
        inner.next_seq += 1;
        let header = if inner.file.is_none() { encode_header(&self.header(inner)).len() as u64 } else { 0 };
        let after = [inner.bytes + header + frame.len() as u64, inner.frames.len() as u64 + 1, inner.pixels + pixels];
        if let Some(live) = live {
            // Never while a save is in flight: its snapshot's place must
            // still split the records exactly when it commits.
            let saving = live.store.in_flight.load(std::sync::atomic::Ordering::SeqCst) > 0;
            if !saving && (0..3).any(|i| after[i] > inner.soft[i]) {
                match self.compact(inner, live) {
                    Ok(true) => return Ok(()), // the compacted file holds this action too
                    Ok(false) => return Err(self.unprotect(inner)),
                    Err(e) if inner.failed.is_some() => return Err(e),
                    Err(_) => {} // the base cannot be read now: append while it fits
                }
            }
        }
        let hard = self.bounds(inner);
        if (0..3).any(|i| after[i] > hard[i]) || frame.len() > MAX_RECORD + 8 {
            return Err(self.unprotect(inner));
        }
        let frame = Frame { seq, bytes: frame, pixels };
        let written = match inner.file.clone() {
            Some(file) => (&*file).write_all(&frame.bytes).map_err(EditorError::from),
            None => {
                // The first record: the file starts now.
                let mut frames = std::mem::take(&mut inner.frames);
                frames.push(frame);
                return self.rewrite(inner, frames).map_err(|e| self.fail(inner, e));
            }
        };
        match written {
            Ok(()) => {
                inner.bytes += frame.bytes.len() as u64;
                inner.pixels += frame.pixels;
                inner.frames.push(frame);
                if let Some(fold) = fold {
                    inner.fold = fold;
                }
                if let Some(file) = &inner.file {
                    schedule_sync(file);
                }
                Ok(())
            }
            Err(e) => Err(self.fail(inner, e)),
        }
    }

    /// The journal stops at the bound: the file keeps what it has (a state
    /// the image had), and nothing more is written until a save restarts it.
    fn unprotect(&self, inner: &mut Inner) -> EditorError {
        inner.unprotected = true;
        EditorError::Io(UNPROTECTED.into())
    }

    /// Where the bytes of the journal's base file can be read: the file the
    /// store reads, if it is that file (or the kept copy recovery replayed
    /// onto), then the store's complete copy of it.
    fn base_sources(&self, inner: &Inner, live: &Live<'_>) -> Vec<MaskSource> {
        let mut out = Vec::new();
        let source = live.store.labels.source();
        if source.fingerprint == inner.base || inner.copies.contains(&source.path) {
            out.push(source);
        }
        if let Some((base, copy)) = &live.copy {
            if Some(*base) == inner.base {
                out.push(copy.clone());
            }
        }
        out
    }

    /// Rewrite the journal as the net change since its base, whatever the
    /// number of actions: one record per tile that differs from the base
    /// file (an apply, then continuations, so replay makes one undo entry of
    /// them), the open brush stroke's entry as one record of its own (its
    /// later segments still fold into it), and the base-copy records. Read
    /// from the store as it is now, so every action so far is in it. Same
    /// discipline as every rewrite ([`Journal::rewrite`]). `Ok(false)`: it
    /// would not fit the bounds, and nothing was written. `Err`: the base
    /// cannot be read now (or the write failed: then the journal stopped).
    fn compact(&self, inner: &mut Inner, live: &Live<'_>) -> Result<bool, EditorError> {
        let sources = self.base_sources(inner, live);
        if sources.is_empty() {
            return Err(EditorError::Conflict("the journal's base file cannot be read".into()));
        }
        let labels = &live.store.labels;
        let mut tiles: BTreeSet<(u32, u32)> = labels.dirty_tiles().into_iter().collect();
        if let Some(stroke) = live.stroke {
            // A stroke tile saved and untouched since is clean, but its state
            // before the stroke is not the base.
            tiles.extend(stroke.iter().map(|d| (d.tx, d.ty)));
        }
        let seq = inner.next_seq.saturating_sub(1);
        let mut frames: Vec<Frame> = inner
            .frames
            .iter()
            .filter(|f| frame_op(&f.bytes) == OP_BASE_COPY)
            .map(|f| Frame { seq, bytes: f.bytes.clone(), pixels: 0 })
            .collect();
        let mut net = Vec::new();
        let mut base = Vec::new();
        for (tx, ty) in tiles {
            let tile = labels.tile(0, tx, ty)?;
            let (tw, th) = (tile.w as u32, tile.h as u32);
            // The tile as it was before the open stroke began.
            let mut before = interior(&tile);
            for d in live.stroke.unwrap_or_default().iter().filter(|d| (d.tx, d.ty) == (tx, ty)) {
                let old = rle::decode(&d.old);
                for (j, row) in old.chunks_exact(d.w as usize).enumerate() {
                    let at = (d.y as usize + j) * tw as usize + d.x as usize;
                    before[at..at + row.len()].copy_from_slice(row);
                }
            }
            base.clear();
            base.resize((tw * th) as usize, 0);
            read_base(&sources, tx * TILE, ty * TILE, tw, th, &mut base)?;
            net.extend(tile_change(tx, ty, tw, &base, &before));
        }
        for (i, d) in net.iter().enumerate() {
            let kind = if i == 0 { EditKind::Apply } else { EditKind::Extend };
            frames.push(Frame { seq, bytes: encode_edit(0, kind, std::slice::from_ref(d)), pixels: 0 });
        }
        if let Some(stroke) = live.stroke {
            frames.push(Frame { seq, bytes: encode_edit(0, EditKind::Apply, stroke), pixels: 0 });
        }
        recount(&mut frames, self.width, self.height);
        let total = [
            encode_header(&self.header(inner)).len() as u64 + frames.iter().map(|f| f.bytes.len() as u64).sum::<u64>(),
            frames.len() as u64,
            frames.iter().map(|f| f.pixels).sum(),
        ];
        let hard = self.bounds(inner);
        if (0..3).any(|i| total[i] > hard[i]) || frames.iter().any(|f| f.bytes.len() > MAX_RECORD + 8) {
            return Ok(false);
        }
        self.rewrite(inner, frames).map_err(|e| self.fail(inner, e))?;
        inner.merged_upto = inner.next_seq;
        // The next one when the file has grown by half of what is left.
        let soft = soft_of(hard);
        inner.soft = std::array::from_fn(|i| soft[i].max(total[i] + (hard[i] - total[i]) / 2));
        Ok(true)
    }

    fn fail(&self, inner: &mut Inner, e: EditorError) -> EditorError {
        let why = format!("the edit journal {} cannot be written: {}", self.path.display(), super::save::message_of(&e));
        inner.failed = Some(why.clone());
        inner.file = None;
        EditorError::Io(why)
    }

    /// Tests only: make every later [`Journal::sync`] fail (as a disk error would).
    #[doc(hidden)]
    pub fn fail_syncs(&self) {
        self.sync_fails.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// `sync_data` the file now.
    pub fn sync(&self) -> Result<(), EditorError> {
        if self.sync_fails.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(EditorError::Io("the disk did not confirm the write".into()));
        }
        let file = self.inner().file.clone();
        match file {
            Some(f) => f.sync_data().map_err(EditorError::from),
            None => Ok(()),
        }
    }

    /// Give the journal up (its store's session closed, or the image was
    /// reopened in another session, which owns the file from now on): the
    /// file and the copies it keeps stay as they are, and nothing is ever
    /// written, renamed or deleted through this journal again.
    pub(crate) fn abandon(&self) {
        let mut inner = self.inner();
        inner.abandoned = true;
        inner.file = None;
        drop(inner);
        self.take_recovered();
    }

    /// Keep `copy` (of the journal's base) for replay: record it, with a
    /// sidecar naming this journal. Returns whether it is now kept. The base
    /// is checked and the record appended under one lock.
    pub(crate) fn record_copy(&self, copy: &BaseCopy) -> bool {
        let mut inner = self.inner();
        if inner.abandoned || inner.unprotected || inner.failed.is_some() || inner.base != Some(copy.base) || copy.is_kept() {
            return false;
        }
        let Some(name) = copy.path.file_name().and_then(|n| n.to_str()).map(str::to_string) else { return false };
        let Some(own) = copy.source.fingerprint else { return false };
        if base_copy::write_owner(&copy.path, &self.path).is_err() {
            return false;
        }
        let frame = encode_record(&Record::BaseCopy { base: copy.base, copy: own, name });
        match self.append_locked(&mut inner, frame, 0, None, None) {
            Ok(()) => {
                copy.keep();
                inner.copies.push(copy.path.clone());
                true
            }
            Err(_) => {
                let _ = std::fs::remove_file(base_copy::owner_path(&copy.path));
                false
            }
        }
    }

    /// A save committed: the mask is now `base`, and the appends before
    /// place `covered` are in it. The journal is rewritten with `base` and
    /// the user actions recorded since (empty if none); if the journal had
    /// stopped for size (or a compaction merged actions on both sides of
    /// `covered`), it is rebuilt as the net change since `base`, read from
    /// `live`. The copies of the old base it kept are deleted.
    pub(crate) fn committed(&self, base: Fingerprint, covered: usize, live: &Live<'_>) -> Result<(), EditorError> {
        self.restart(Some(base), Some((covered as u64, live)))
    }

    /// The edits were discarded: the journal is rewritten empty on `base`.
    pub(crate) fn reset(&self, base: Option<Fingerprint>) -> Result<(), EditorError> {
        self.take_recovered();
        self.restart(base, None)
    }

    fn restart(&self, base: Option<Fingerprint>, covered: Option<(u64, &Live<'_>)>) -> Result<(), EditorError> {
        let mut inner = self.inner();
        if inner.abandoned {
            return Ok(());
        }
        if inner.failed.is_some() {
            // The file it left (if any) is out of date: the save holds its
            // edits, and a later replay of it would only mislead.
            if std::mem::take(&mut inner.ours) {
                let _ = std::fs::remove_file(&self.path);
            }
            return Ok(());
        }
        inner.base = base;
        inner.created = now_local();
        let copies = std::mem::take(&mut inner.copies);
        inner.soft = soft_of(self.bounds(&inner));
        let rebuilt = match covered {
            Some((c, live)) if c < inner.merged_upto || inner.unprotected => {
                // The net change since the committed file, read from the store.
                inner.frames.clear();
                inner.unprotected = false;
                match self.compact(&mut inner, live) {
                    Ok(true) => Ok(()),
                    Err(e) if inner.failed.is_some() => Err(e),
                    _ => {
                        // Still too many (or unreadable): the old file is about
                        // the old base and would mislead a replay.
                        inner.unprotected = true;
                        inner.file = None;
                        if std::mem::take(&mut inner.ours) {
                            let _ = std::fs::remove_file(&self.path);
                        }
                        (inner.bytes, inner.pixels) = (0, 0);
                    inner.fold.clear();
                        Ok(())
                    }
                }
            }
            _ => {
                let frames: Vec<Frame> = match covered {
                    Some((c, _)) => inner.frames.drain(..).filter(|f| f.seq >= c && is_edit_frame(&f.bytes)).collect(),
                    None => {
                        inner.unprotected = false;
                        Vec::new()
                    }
                };
                if inner.file.is_none() && frames.is_empty() {
                    inner.frames.clear();
                    (inner.bytes, inner.pixels) = (0, 0);
                    inner.fold.clear();
                    Ok(())
                } else {
                    self.rewrite(&mut inner, frames)
                }
            }
        };
        if let Err(e) = rebuilt {
            inner.copies = copies; // still recorded in the old file
            return Err(self.fail(&mut inner, e));
        }
        if !inner.unprotected {
            // Protected again: a new failure is told again.
            self.reported.store(false, std::sync::atomic::Ordering::SeqCst);
        }
        drop(inner);
        copies.iter().for_each(|c| base_copy::delete_kept(c));
        Ok(())
    }

    /// The image closed with nothing unsaved: delete the journal and the
    /// copies it kept.
    pub(crate) fn remove(&self) {
        self.take_recovered();
        let mut inner = self.inner();
        if inner.abandoned {
            return;
        }
        inner.file = None;
        inner.frames.clear();
        (inner.bytes, inner.pixels) = (0, 0);
                    inner.fold.clear();
        let copies = std::mem::take(&mut inner.copies);
        if std::mem::take(&mut inner.ours) {
            let _ = std::fs::remove_file(&self.path);
        }
        drop(inner);
        copies.iter().for_each(|c| base_copy::delete_kept(c));
    }

    /// Write the header and `frames` to a new file and rename it over the
    /// journal. The journal's handle is the new file's from then on.
    fn rewrite(&self, inner: &mut Inner, frames: Vec<Frame>) -> Result<(), EditorError> {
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
        let header = encode_header(&self.header(inner));
        let written = (|| {
            let mut out = std::io::BufWriter::new(&file);
            out.write_all(&header)?;
            for f in &frames {
                out.write_all(&f.bytes)?;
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
        inner.bytes = header.len() as u64 + frames.iter().map(|f| f.bytes.len() as u64).sum::<u64>();
        let mut frames = frames;
        inner.fold = recount(&mut frames, self.width, self.height);
        inner.pixels = frames.iter().map(|f| f.pixels).sum();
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
        let frames: Vec<Frame> = frames
            .into_iter()
            .enumerate()
            .map(|(i, bytes)| Frame { seq: i as u64, pixels: 0, bytes })
            .collect();
        inner.next_seq = frames.len() as u64;
        self.rewrite(&mut inner, frames).map_err(|e| self.fail(&mut inner, e))
    }

    /// What recovery replayed, taken (so "Undo recovered edits" happens once).
    pub(crate) fn take_recovered(&self) -> Option<RecoveredActions> {
        self.recovered.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    pub(crate) fn set_recovered(&self, actions: Option<RecoveredActions>) {
        *self.recovered.lock().unwrap_or_else(|e| e.into_inner()) = actions;
    }

    /// "Undo recovered edits" is still possible (nothing edited since the open).
    pub fn can_undo_recovery(&self) -> bool {
        self.recovered.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }
}

/// Read `[x0, x0 + w) x [y0, y0 + h)` of the base file from the first of
/// `sources` that is still that file (no file: all background).
fn read_base(sources: &[MaskSource], x0: u32, y0: u32, w: u32, h: u32, out: &mut [u32]) -> Result<(), EditorError> {
    let mut last = None;
    for source in sources {
        match source.read(|f, header| npy::read_rect(f, header, x0, y0, w, h, out)) {
            Ok(Some(())) => return Ok(()),
            Ok(None) => {
                out.fill(0);
                return Ok(());
            }
            Err(e) => last = Some(e),
        }
    }
    Err(last.unwrap_or_else(|| EditorError::Conflict("the journal's base file cannot be read".into())))
}

/// Copy `bytes` (a journal just read at `path`) to a new
/// `<file name>.orphaned-<YYYYMMDD-HHMMSS>` beside it, created exclusively,
/// never through a link, and synced. The original stays at its name until
/// the caller replaces it, so a kill in between leaves it there and the
/// next open recovers again.
fn keep_copy_aside(path: &Path, bytes: &[u8]) -> Result<PathBuf, EditorError> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    let dir = path.parent().ok_or_else(|| EditorError::Invalid("the journal has no folder".into()))?;
    let pin = pin_plain_dir(dir)?;
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("journal");
    let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
    for n in 0..10 {
        let suffix = if n == 0 { String::new() } else { format!("-{}", n + 1) };
        let to = path.with_file_name(format!("{name}.orphaned-{stamp}{suffix}"));
        // A new file only: a name taken (even by a link) is never replaced or followed.
        let mut file = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(&to)
        {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        };
        let kept = (|| {
            pin.holds(&file)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            Ok::<(), EditorError>(())
        })();
        if let Err(e) = kept {
            drop(file);
            let _ = std::fs::remove_file(&to);
            return Err(e);
        }
        return Ok(to);
    }
    Err(EditorError::Io(format!("every name to keep a copy of {} beside it is taken", path.display())))
}

/// Journals of `path` set aside earlier (newest first, at most three).
fn kept_aside(path: &Path) -> Vec<PathBuf> {
    let (Some(dir), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) else { return Vec::new() };
    let prefix = format!("{name}.orphaned-");
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out: Vec<PathBuf> = entries
        .flatten()
        .take(10_000)
        .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(&prefix)))
        .map(|e| e.path())
        .collect();
    out.sort();
    out.into_iter().rev().take(3).collect()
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
    if NO_FINAL_PATH.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|p| dir.starts_with(p)) {
        // As on a redirector that cannot name its open files (tests).
        return Err(EditorError::Io(format!("Windows cannot name the open folder {}", dir.display())));
    }
    let path = final_path(&handle)?;
    Ok(DirPin { _handle: handle, path })
}

/// Folders under which [`pin_plain_dir`] fails as if `GetFinalPathNameByHandleW`
/// had failed there (a test hook).
static NO_FINAL_PATH: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// Tests only: make the journal folder pin fail under `dir`, as on a network
/// redirector or file system where Windows cannot name an open file.
#[doc(hidden)]
pub fn fail_folder_pins_under(dir: &Path) {
    NO_FINAL_PATH.lock().unwrap_or_else(|e| e.into_inner()).push(dir.to_path_buf());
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
    // Whether it was moved aside. If not, it stays where it is and the store
    // gets no journal: nothing is ever written over it.
    let aside = |notices: &mut Vec<String>, why: &str| match set_aside(&path) {
        Ok(to) => {
            notices.push(format!("An edit journal for this image {why}. It was kept in {}.", to.display()));
            true
        }
        Err(e) => {
            notices.push(format!(
                "An edit journal for this image {why}, and it could not be set aside ({}). It was left where it is, \
                 and edits to this image are not protected against a crash.",
                super::save::message_of(&e)
            ));
            false
        }
    };

    let bytes = match read_file(&path, max_journal_bytes(width, height)) {
        Ok(None) => {
            // A journal set aside just before the app stopped (the person may
            // never have been told): say where it is.
            let earlier = kept_aside(&path);
            if !earlier.is_empty() {
                let names: Vec<String> = earlier.iter().map(|p| p.display().to_string()).collect();
                notices.push(format!(
                    "Unsaved edits to this image that could not be recovered earlier are kept in {}.",
                    names.join(", ")
                ));
            }
            out.journal = Some(fresh(mask_fp));
            return finish(out, notices);
        }
        Ok(Some(b)) => b,
        Err(Unreadable::Link) => {
            if aside(&mut notices, "was not read because it is a link") {
                out.journal = Some(fresh(mask_fp));
            }
            return finish(out, notices);
        }
        Err(Unreadable::Other(why)) => {
            if aside(&mut notices, &format!("could not be read ({why})")) {
                out.journal = Some(fresh(mask_fp));
            }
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
            if aside(&mut notices, "belongs to another image") {
                out.journal = Some(fresh(mask_fp));
            }
            return finish(out, notices);
        }
        Err(why) => {
            if aside(&mut notices, &format!("could not be read: {why}")) {
                out.journal = Some(fresh(mask_fp));
            }
            return finish(out, notices);
        }
    };
    let (records, end) = parse_records(&bytes, start, width, height);
    if let End::TooLarge(why) = &end {
        // Never written by this app (the writer stays within the bounds).
        if aside(&mut notices, &format!("cannot be recovered: {why}")) {
            out.journal = Some(fresh(mask_fp));
        }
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
            Ok(to) => {
                notices.push(format!(
                    "Unsaved edits made by {} on {} could not be applied because the mask has changed since. They were kept in {}.",
                    shown(&header.login),
                    shown_time(&header.created),
                    to.display()
                ));
                out.journal = Some(fresh(mask_fp));
            }
            Err(e) => notices.push(format!(
                "Unsaved edits made by {} on {} could not be applied because the mask has changed since, and their journal \
                 could not be set aside ({}). It was left at {}, and edits to this image are not protected against a crash.",
                shown(&header.login),
                shown_time(&header.created),
                super::save::message_of(&e),
                path.display()
            )),
        }
        return finish(out, notices);
    };

    // Replay.
    let (journal_base, from) = match &onto {
        Onto::Mask { start: 0 } => (header.fingerprint, 0),
        Onto::Mask { start } => (mask_fp, *start),
        Onto::Copy(_) => (header.fingerprint, 0),
    };
    // Bounded work, decided before anything is replayed.
    let cost = replay_cost(records.iter().skip(from).map(|(r, _)| r));
    if cost > pixel_budget(width, height) {
        let why = format!("replaying it would rewrite more than {MAX_REWRITES} times the whole image");
        if aside(&mut notices, &format!("cannot be recovered: {why}")) {
            out.journal = Some(fresh(mask_fp));
        }
        return finish(out, notices);
    }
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
    let mut replayed = Vec::new();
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
                replayed.push((*kind, diffs.clone()));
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

    // The original is kept aside when some of it could not be used: as a
    // copy, first. The original stays at its name until the new journal
    // replaces it, so a kill in between runs this recovery again.
    let lost = total - out.replayed;
    if failed.is_some() || corrupt.is_some() {
        let why = failed.clone().or(corrupt.clone()).unwrap_or_default();
        let what = if lost > 0 {
            format!("{lost} unsaved edit(s) on this image could not be applied ({why})")
        } else {
            format!("part of this image's edit journal could not be read ({why})")
        };
        match keep_copy_aside(&path, &bytes) {
            Ok(to) => notices.push(format!("{what}. The journal was kept in {}.", to.display())),
            Err(e) => {
                // Never write over what could not be kept: take the replay
                // back, leave the journal as it is, and say so.
                let _ = store.labels.reload();
                store.stats.rescan(&store.labels);
                *history = History::new(store.labels.fingerprint());
                notices.push(format!(
                    "{what}, and a copy of the journal could not be kept ({}). Nothing was recovered; the journal was left at {}, \
                     and edits to this image are not protected against a crash.",
                    super::save::message_of(&e),
                    path.display()
                ));
                out.replayed = 0;
                out.copy = None;
                out.rescanned = true;
                return finish(out, notices);
            }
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
    journal.set_recovered(Some((out.replayed, replayed, matches!(onto, Onto::Mask { .. }))));
    delete_recorded(&unused);
    if let Onto::Copy(copy) = onto {
        // The store reads it: its base copy, under the copy's own fingerprint.
        out.copy = Some(Arc::new(copy));
    }
    out.journal = Some(journal);
    finish(out, notices)
}

/// The pixels replaying `records` decodes and writes, at most: each record's
/// own diffs, plus, for a stroke continuation (op 6), the union rectangle of
/// each tile it shares with the entry it may fold into (folding decodes,
/// combines and re-encodes that whole rectangle). The entry a continuation
/// folds into is taken to be the last record's (apply, undo, redo or
/// continuation), which covers every entry replay can fold into, so this
/// never counts less than the work done. Pure arithmetic over the counts: a
/// hostile journal of tiny continuations against a whole-tile entry is
/// refused before any of it is replayed.
pub fn replay_cost<'a>(records: impl Iterator<Item = &'a Record>) -> u64 {
    let mut entry = FoldRects::new();
    records
        .filter_map(|r| match r {
            Record::Edit { kind, diffs, .. } => Some(charge(&mut entry, *kind, diffs)),
            _ => None,
        })
        .fold(0u64, u64::saturating_add)
}

/// Per tile, the rectangle of the history entry a continuation may fold into
/// (as [`replay_cost`] models it).
pub(crate) type FoldRects = std::collections::BTreeMap<(u32, u32), [u32; 4]>;

/// The replay work of one user-action record ([`replay_cost`]), updating `entry`.
pub(crate) fn charge(entry: &mut FoldRects, kind: EditKind, diffs: &[TileDiff]) -> u64 {
    let rect = |d: &TileDiff| [d.x as u32, d.y as u32, d.x as u32 + d.w as u32, d.y as u32 + d.h as u32];
    let area = |r: [u32; 4]| (r[2] - r[0]) as u64 * (r[3] - r[1]) as u64;
    let mut cost: u64 = diffs.iter().map(|d| area(rect(d))).sum();
    if kind != EditKind::Extend {
        *entry = diffs.iter().map(|d| ((d.tx, d.ty), rect(d))).collect();
        return cost;
    }
    for d in diffs {
        let r = rect(d);
        let merged = match entry.get(&(d.tx, d.ty)) {
            Some(e) => {
                let u = [e[0].min(r[0]), e[1].min(r[1]), e[2].max(r[2]), e[3].max(r[3])];
                cost = cost.saturating_add(area(u));
                u
            }
            None => r,
        };
        entry.insert((d.tx, d.ty), merged);
    }
    cost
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
                // Its edit is not an entry of this history: it is in the file
                // (saved before the journal restarted), or merged into a
                // compacted record. Its reversal becomes an entry of its own,
                // so every entry still undoes on the labels it left.
                let reversed = diffs.iter().map(|d| TileDiff { old: d.new.clone(), new: d.old.clone(), ..d.clone() }).collect();
                let entry = HistoryEntry::new("Recovered edit".into(), reversed);
                ops::replay_entry(store, &entry, false)?;
                history.push(entry);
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
                // As above: a new entry.
                ops::replay_entry(store, &entry, false)?;
                history.push(entry);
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

    #[test]
    fn a_journal_given_up_refuses_the_saving_marker() {
        // Final review M-ED2: a store abandoned between its save's closed check and the marker must not
        // commit without it.
        let dir = tempfile::Builder::new().prefix("cq journal abandon marker ").tempdir().unwrap();
        let path = dir.path().join("A1_masks.npy.tester.cqj");
        let base = Some(Fingerprint { size: 1, mtime_ns: 1 });
        let journal = Journal::new(path.clone(), 600, 300, MaskKind::Cell, "tester".into(), base);
        let written = Fingerprint { size: 2, mtime_ns: 2 };
        assert!(journal.append_saving(written, 0).is_ok());
        let before = std::fs::read(&path).ok();
        journal.abandon();
        match journal.append_saving(written, 0) {
            Err(EditorError::NotFound(m)) => assert_eq!(m, CLOSED_MID_SAVE),
            other => panic!("{other:?}"),
        }
        assert_eq!(std::fs::read(&path).ok(), before, "nothing written through a journal given up");
    }
}

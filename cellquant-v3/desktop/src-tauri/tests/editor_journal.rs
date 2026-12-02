//! The edit journal and crash recovery: every edit, undo and redo is in the
//! journal before it returns; a "crash" (the host dropped without saving)
//! followed by a new host opening the image replays them. Also: what a save
//! and a discard do to the journal, a mask changed since (a kept base copy,
//! or the journal set aside), a cut or damaged journal, a hostile one, and
//! other logins' journals.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use cellquant_desktop_lib::editor::base_copy::sweep_orphans;
use cellquant_desktop_lib::editor::engine_api::{CommitRequest, Committed, EngineApi, Fingerprint, Prepared};
use cellquant_desktop_lib::editor::history::TileDiff;
use cellquant_desktop_lib::editor::journal::{
    encode_edit, encode_header, encode_record, journal_file, parse_header, parse_records, EditKind, End, Header, Journal,
    Record, MAX_LABEL, MAX_REWRITES,
};
use cellquant_desktop_lib::editor::labels::{fingerprint_of, MemBudget};
use cellquant_desktop_lib::editor::ops::EditOp;
use cellquant_desktop_lib::editor::save::{Clock, SAVE_EVENT};
use cellquant_desktop_lib::editor::{EditorError, EditorHost, EventSink, MaskKind, OpenInfo, OpenRequest};

const T: u32 = 512;
const LOGIN: &str = "tester";
const CHANGED_OUTSIDE: &str = "The mask was changed outside the editor since it was opened";

// ── files ────────────────────────────────────────────────

fn spaced_dir(prefix: &str) -> tempfile::TempDir {
    tempfile::Builder::new().prefix(prefix).tempdir().expect("create temp dir")
}

fn npy_bytes(h: usize, w: usize, data: &[u8]) -> Vec<u8> {
    let dict = format!("{{'descr': '<u2', 'fortran_order': False, 'shape': ({h}, {w}), }}");
    let mut header = dict.into_bytes();
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat_n(b' ', pad));
    header.push(b'\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header);
    out.extend(data);
    out
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct Labels {
    w: u32,
    h: u32,
    px: Vec<u32>,
}

impl Labels {
    fn new(w: u32, h: u32) -> Labels {
        Labels { w, h, px: vec![0; (w * h) as usize] }
    }

    fn rect(mut self, (x0, y0, x1, y1): (u32, u32, u32, u32), id: u32) -> Labels {
        for y in y0..y1 {
            for x in x0..x1 {
                self.px[(y * self.w + x) as usize] = id;
            }
        }
        self
    }

    fn delete(&mut self, id: u32) {
        self.px.iter_mut().filter(|v| **v == id).for_each(|v| *v = 0);
    }
}

fn write_mask(path: &Path, labels: &Labels) {
    let data: Vec<u8> = labels.px.iter().flat_map(|&v| u16::try_from(v).unwrap().to_le_bytes()).collect();
    std::fs::write(path, npy_bytes(labels.h as usize, labels.w as usize, &data)).unwrap();
}

/// Replace the mask the way a re-segmentation does: other labels, a new mtime.
fn rewrite(path: &Path, labels: &Labels) {
    std::thread::sleep(Duration::from_millis(20));
    write_mask(path, labels);
}

/// The mask on disk, read back from the `.npy` (`<u2`, C order, as written here or by a save).
fn on_disk(path: &Path) -> Labels {
    let bytes = std::fs::read(path).unwrap();
    let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + header_len]).unwrap();
    assert!(header.contains("'<u2'") && header.contains("False"), "{header}");
    let shape = header.split("'shape': (").nth(1).unwrap().split(')').next().unwrap();
    let mut dims = shape.split(',').map(|s| s.trim().parse::<u32>().unwrap());
    let (h, w) = (dims.next().unwrap(), dims.next().unwrap());
    let px = bytes[10 + header_len..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).collect();
    Labels { w, h, px }
}

/// 30 cells spread over the six tiles of a 1100×600 image (ids 1..=30), one
/// of them (id 2) across a tile seam.
fn many_cells() -> Labels {
    let mut l = Labels::new(1100, 600);
    for id in 1..=30u32 {
        let (gx, gy) = ((id - 1) % 10, (id - 1) / 10);
        let (x0, y0) = (15 + gx * 108, 20 + gy * 195);
        l = l.rect((x0, y0, x0 + 60, y0 + 70), id);
    }
    l.rect((490, 230, 540, 260), 2)
}

// ── the fake engine and clock ────────────────────────────

type CommitFn = dyn Fn(&CommitRequest) -> Result<Committed, EditorError> + Send + Sync;

struct Engine {
    mask: PathBuf,
    staged: PathBuf,
    size: (u32, u32),
    editable: bool,
    /// A view-only answer that still names a journal (the engine never does).
    journal_when_view_only: bool,
    login: Mutex<String>,
    commit: Mutex<Option<Arc<CommitFn>>>,
    commits: AtomicUsize,
}

impl EngineApi for Engine {
    fn prepare(&self, req: &OpenRequest) -> Result<Prepared, EditorError> {
        let (width, height) = self.size;
        Ok(Prepared {
            width,
            height,
            kind: req.kind,
            editable: self.editable,
            view_only_reason: (!self.editable).then(|| "this project is open in another CellQuant window (alice)".into()),
            available_kinds: vec!["cell".into()],
            login: self.login.lock().unwrap().clone(),
            mask_path: self.mask.clone(),
            mask_exists: self.mask.exists(),
            mask_fingerprint: fingerprint_of(&self.mask).unwrap(),
            // As the engine names it: only when editable.
            journal_path: (self.editable || self.journal_when_view_only).then(|| prepare_journal_path(&self.mask)),
            roiset_path: None,
            fiji_image_path: None,
            staged_dir: self.staged.clone(),
            channels: Vec::new(),
        })
    }

    fn commit(&self, req: &CommitRequest) -> Result<Committed, EditorError> {
        self.commits.fetch_add(1, Ordering::SeqCst);
        let custom = self.commit.lock().unwrap().clone();
        match custom {
            Some(f) => f(req),
            None => engine_commit(&self.mask, req),
        }
    }
}

fn prepare_journal_path(mask: &Path) -> PathBuf {
    mask.parent().unwrap().join(".edits").join(format!("{}.cqj", mask.file_name().unwrap().to_str().unwrap()))
}

fn engine_commit(mask: &Path, req: &CommitRequest) -> Result<Committed, EditorError> {
    let tmp = mask.with_file_name(&req.tmp_name);
    assert!(tmp.is_file(), "the temp file was written before the commit");
    if !req.force && fingerprint_of(mask).unwrap() != req.base_fingerprint {
        return Err(EditorError::Conflict(CHANGED_OUTSIDE.into()));
    }
    std::fs::rename(&tmp, mask).unwrap();
    Ok(Committed { fingerprint: fingerprint_of(mask).unwrap().unwrap(), n_cells: 0, saved_at: "2026-12-02T10:00:00+00:00".into() })
}

struct ManualClock(Mutex<Instant>);

impl Clock for ManualClock {
    fn now(&self) -> Instant {
        *self.0.lock().unwrap()
    }
}

/// A dataset folder (the mask, its `.edits` journal folder and a staged
/// folder) that outlives the hosts opened on it: dropping a host without
/// saving is the crash.
struct Dataset {
    dir: tempfile::TempDir,
    mask: PathBuf,
    staged: PathBuf,
    size: (u32, u32),
}

struct App {
    host: EditorHost,
    engine: Arc<Engine>,
    clock: Arc<ManualClock>,
    events: Arc<Mutex<Vec<(String, serde_json::Value)>>>,
    handle: u32,
    info: OpenInfo,
}

fn request(preview: bool) -> OpenRequest {
    OpenRequest { session_id: "s 1".into(), condition: "c1".into(), base_name: "A1".into(), kind: MaskKind::Cell, preview }
}

impl Dataset {
    /// Without base copies (no background copy thread races a test's crash).
    fn new(prefix: &str, labels: &Labels) -> Dataset {
        Self::with_staged(prefix, labels, false)
    }

    fn with_copies(prefix: &str, labels: &Labels) -> Dataset {
        Self::with_staged(prefix, labels, true)
    }

    /// `copies: false`: the staged folder cannot be made, so no store has a base copy.
    fn with_staged(prefix: &str, labels: &Labels, copies: bool) -> Dataset {
        let dir = spaced_dir(prefix);
        let mask = dir.path().join("A1_masks.npy");
        write_mask(&mask, labels);
        let staged = if copies { dir.path().join("staged") } else { mask.join("no copies") };
        Dataset { dir, mask, staged, size: (labels.w, labels.h) }
    }

    fn journal(&self) -> PathBuf {
        journal_file(&prepare_journal_path(&self.mask), LOGIN)
    }

    fn edits_dir(&self) -> PathBuf {
        self.dir.path().join(".edits")
    }

    fn engine(&self, editable: bool) -> Arc<Engine> {
        Arc::new(Engine {
            mask: self.mask.clone(),
            staged: self.staged.clone(),
            size: self.size,
            editable,
            journal_when_view_only: false,
            login: Mutex::new(LOGIN.into()),
            commit: Mutex::default(),
            commits: AtomicUsize::new(0),
        })
    }

    /// A new app (host) on this dataset, with the image opened (`preview` or not).
    fn launch(&self, preview: bool) -> App {
        self.launch_with(self.engine(true), preview)
    }

    fn launch_with(&self, engine: Arc<Engine>, preview: bool) -> App {
        let clock = Arc::new(ManualClock(Mutex::new(Instant::now())));
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let on_event: EventSink = Arc::new(move |name: &str, payload| sink.lock().unwrap().push((name.to_string(), payload)));
        let host = EditorHost::with_clock(
            Arc::clone(&engine) as Arc<dyn EngineApi>,
            Arc::new(MemBudget::new(1 << 30)),
            on_event,
            Arc::clone(&clock) as Arc<dyn Clock>,
        );
        let info = host.open(request(preview)).unwrap();
        host.store(info.handle).unwrap().stats.wait_ready().unwrap();
        App { host, engine, clock, events, handle: info.handle, info }
    }

    /// The journal file's header and records (`None`: there is no file).
    fn read_journal(&self) -> Option<(Header, Vec<Record>, End)> {
        let bytes = std::fs::read(self.journal()).ok()?;
        let (header, start) = parse_header(&bytes).expect("a readable journal");
        let (records, end) = parse_records(&bytes, start, self.size.0, self.size.1);
        Some((header, records.into_iter().map(|(r, _)| r).collect(), end))
    }

    fn edit_ops(&self) -> Vec<EditKind> {
        self.read_journal()
            .map(|(_, r, _)| r.into_iter().filter_map(|r| if let Record::Edit { kind, .. } = r { Some(kind) } else { None }).collect())
            .unwrap_or_default()
    }

    /// Files in `.edits` (names only).
    fn edits_files(&self) -> Vec<String> {
        match std::fs::read_dir(self.edits_dir()) {
            Ok(rd) => {
                let mut v: Vec<String> = rd.map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
                v.sort();
                v
            }
            Err(_) => Vec::new(),
        }
    }

    fn orphaned(&self) -> Vec<String> {
        self.edits_files().into_iter().filter(|n| n.contains(".orphaned-")).collect()
    }
}

impl App {
    fn delete(&self, id: u32) {
        let r = self.host.edit(self.handle, &EditOp::Delete { ids: vec![id] }).unwrap();
        assert!(r.meta.edit_id > 0, "deleted {id}");
    }

    fn set_commit(&self, f: impl Fn(&CommitRequest) -> Result<Committed, EditorError> + Send + Sync + 'static) {
        *self.engine.commit.lock().unwrap() = Some(Arc::new(f));
    }

    fn labels(&self) -> Labels {
        let store = self.host.store(self.handle).unwrap();
        let (w, h) = (store.labels.width(), store.labels.height());
        let mut out = Labels::new(w, h);
        for ty in 0..h.div_ceil(T) {
            for tx in 0..w.div_ceil(T) {
                let tile = store.labels.tile(0, tx, ty).unwrap();
                let stride = tile.w as usize + 2;
                for y in 0..tile.h as u32 {
                    let src = (y as usize + 1) * stride + 1;
                    let dst = ((ty * T + y) * w + tx * T) as usize;
                    out.px[dst..dst + tile.w as usize].copy_from_slice(&tile.ids[src..src + tile.w as usize]);
                }
            }
        }
        out
    }

    fn dirty(&self) -> bool {
        self.host.store(self.handle).unwrap().is_dirty()
    }

    fn tick_at(&self, after: Duration) -> usize {
        *self.clock.0.lock().unwrap() += after;
        self.host.autosave_tick()
    }

    fn last_save_state(&self) -> Option<String> {
        self.events.lock().unwrap().iter().rev().find(|(n, _)| n == SAVE_EVENT).map(|(_, e)| e["state"].as_str().unwrap().to_string())
    }

    fn undo_redo(&self) -> (usize, usize) {
        let store = self.host.store(self.handle).unwrap();
        let h = store.history();
        (h.undo_len(), h.redo_len())
    }

    /// Wait until the store's base copy exists and the journal keeps it.
    fn wait_for_kept_copy(&self) -> PathBuf {
        let journal = self.host.store(self.handle).unwrap().journal().unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(p) = journal.kept_copies().first() {
                return p.clone();
            }
            assert!(Instant::now() < until, "no base copy was kept");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

// ── the brief's tests ────────────────────────────────────

#[test]
fn replay_after_crash_restores_edits() {
    let mut model = many_cells();
    let ds = Dataset::new("cq journal replay ", &model);
    let app = ds.launch(false);
    for id in 1..=20 {
        app.delete(id);
        model.delete(id);
    }
    assert_eq!(app.labels(), model);
    assert_eq!(ds.edit_ops().len(), 20, "one record per action, before it returned");
    drop(app); // the crash: nothing saved

    assert_eq!(on_disk(&ds.mask), many_cells(), "nothing was saved");
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 20);
    assert_eq!(app.info.journal_notice, None);
    assert_eq!(app.labels(), model, "every edit is back");
    assert!(app.dirty(), "the recovered edits are unsaved");
    assert_eq!(app.undo_redo(), (20, 0), "the replayed edits are history entries");
    assert_eq!(app.last_save_state().as_deref(), Some("dirty"));
    // Autosave runs: the file gets them and the journal is emptied.
    assert_eq!(app.tick_at(Duration::from_secs(3)), 1);
    assert_eq!(on_disk(&ds.mask), model);
    assert!(!app.dirty());
    let (header, records, _) = ds.read_journal().unwrap();
    assert!(records.is_empty());
    assert_eq!(header.fingerprint, fingerprint_of(&ds.mask).unwrap());
    // Undo still works on the replayed entries.
    app.host.undo(app.handle).unwrap();
    model = many_cells();
    for id in 1..=19 {
        model.delete(id);
    }
    assert_eq!(app.labels(), model);
}

#[test]
fn engine_down_edits_survive() {
    let mut model = many_cells();
    let ds = Dataset::new("cq journal engine down ", &model);
    let app = ds.launch(false);
    app.set_commit(|_| Err(EditorError::EngineUnavailable("the engine is not running".into())));
    for id in [3, 7, 11] {
        app.delete(id);
        model.delete(id);
    }
    assert_eq!(app.tick_at(Duration::from_secs(3)), 1);
    assert_eq!(app.last_save_state().as_deref(), Some("error"));
    assert_eq!(ds.edit_ops().len(), 3, "the failed save left the edits in the journal");
    drop(app);

    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 3);
    assert_eq!(app.labels(), model);
    app.tick_at(Duration::from_secs(3));
    assert_eq!(on_disk(&ds.mask), model, "saved once the engine answers");
}

#[test]
fn torn_tail_record_is_ignored() {
    let mut model = many_cells();
    let ds = Dataset::new("cq journal torn ", &model);
    let app = ds.launch(false);
    for id in 1..=20 {
        app.delete(id);
    }
    drop(app);
    for id in 1..=19 {
        model.delete(id);
    }
    // The last record cut by 3 bytes: the write the crash interrupted.
    let bytes = std::fs::read(ds.journal()).unwrap();
    std::fs::write(ds.journal(), &bytes[..bytes.len() - 3]).unwrap();

    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 19);
    assert_eq!(app.info.journal_notice, None, "an unfinished write is not news");
    assert_eq!(app.labels(), model);
    let (_, records, end) = ds.read_journal().unwrap();
    assert_eq!((records.len(), end), (19, End::Clean), "the file was truncated at the torn record");
    assert!(ds.orphaned().is_empty());
}

#[test]
fn journal_emptied_after_commit() {
    let ds = Dataset::new("cq journal commit ", &many_cells());
    let app = ds.launch(false);
    app.delete(4);
    app.delete(5);
    assert_eq!(ds.edit_ops(), vec![EditKind::Apply, EditKind::Apply]);
    app.host.save(app.handle).unwrap();
    let (header, records, end) = ds.read_journal().unwrap();
    assert_eq!((records, end), (Vec::new(), End::Clean));
    assert_eq!(header.fingerprint, fingerprint_of(&ds.mask).unwrap(), "the new fingerprint");
    assert_eq!((header.login.as_str(), header.width, header.height, header.kind), (LOGIN, 1100, 600, MaskKind::Cell));
    // A crash now recovers nothing, and says nothing.
    drop(app);
    let app = ds.launch(false);
    assert_eq!((app.info.recovered_edits, app.info.journal_notice.clone()), (0, None));
    assert!(!app.dirty());
}

#[test]
fn discard_empties_journal() {
    let ds = Dataset::new("cq journal discard ", &many_cells());
    let app = ds.launch(false);
    app.delete(4);
    let theirs = many_cells().rect((0, 0, 40, 40), 31);
    rewrite(&ds.mask, &theirs);
    assert!(app.host.save(app.handle).is_err());
    assert_eq!(app.last_save_state().as_deref(), Some("conflict"));
    app.host.resolve_conflict(app.handle, "discard").unwrap();
    let (header, records, _) = ds.read_journal().unwrap();
    assert!(records.is_empty());
    assert_eq!(header.fingerprint, fingerprint_of(&ds.mask).unwrap());
    assert!(ds.edits_files().iter().all(|n| !n.contains(".tmp-")), "no temp file left: {:?}", ds.edits_files());
    drop(app);
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 0);
    assert_eq!(app.labels(), theirs);
}

#[test]
fn fingerprint_mismatch_orphans_journal() {
    let ds = Dataset::new("cq journal orphan ", &many_cells());
    let app = ds.launch(false);
    app.delete(4);
    app.delete(9);
    assert!(app.host.base_copy_path(app.handle).is_none(), "no copy to replay onto");
    drop(app);
    let journal_bytes = std::fs::read(ds.journal()).unwrap();
    let theirs = many_cells().rect((0, 0, 40, 40), 31);
    rewrite(&ds.mask, &theirs);

    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 0);
    let notice = app.info.journal_notice.clone().expect("the person is told");
    assert!(notice.starts_with(&format!("Unsaved edits made by {LOGIN} on ")), "{notice}");
    assert!(notice.contains("could not be applied because the mask has changed since. They were kept in "), "{notice}");
    let orphans = ds.orphaned();
    assert_eq!(orphans.len(), 1, "{:?}", ds.edits_files());
    let name = &orphans[0];
    let expected_prefix = format!("{}.orphaned-", ds.journal().file_name().unwrap().to_str().unwrap());
    assert!(name.starts_with(&expected_prefix) && name.len() == expected_prefix.len() + 15, "{name}");
    assert!(notice.contains(name.as_str()), "the notice names the file: {notice}");
    assert_eq!(std::fs::read(ds.edits_dir().join(name)).unwrap(), journal_bytes, "kept as it was");
    assert_eq!(app.labels(), theirs, "their mask, untouched");
    assert!(!app.dirty());
}

#[test]
fn undo_and_redo_are_journalled() {
    let ds = Dataset::new("cq journal undo ", &many_cells());
    let app = ds.launch(false);
    app.delete(1);
    app.delete(2);
    app.host.undo(app.handle).unwrap();
    app.host.undo(app.handle).unwrap();
    app.host.redo(app.handle).unwrap();
    assert_eq!(ds.edit_ops(), vec![EditKind::Apply, EditKind::Apply, EditKind::Undo, EditKind::Undo, EditKind::Redo]);
    let expected = app.labels();
    drop(app);

    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 5);
    assert_eq!(app.labels(), expected);
    let mut model = many_cells();
    model.delete(1);
    assert_eq!(app.labels(), model);
    assert_eq!(app.undo_redo(), (1, 1), "the stacks are rebuilt");
    app.host.redo(app.handle).unwrap();
    model.delete(2);
    assert_eq!(app.labels(), model, "the redo stack is the one before the crash");
}

#[test]
fn preview_open_does_not_replay_and_upgrade_does() {
    let mut model = many_cells();
    let ds = Dataset::new("cq journal preview ", &model);
    let app = ds.launch(false);
    app.delete(6);
    app.delete(8);
    model.delete(6);
    model.delete(8);
    drop(app);
    let before = std::fs::read(ds.journal()).unwrap();

    let app = ds.launch(true);
    assert_eq!((app.info.recovered_edits, app.info.journal_notice.clone()), (0, None));
    assert_eq!(app.labels(), many_cells(), "a preview shows the file");
    assert_eq!(std::fs::read(ds.journal()).unwrap(), before, "a preview leaves the journal alone");
    assert!(app.host.store(app.handle).unwrap().journal().is_none());

    let up = app.host.open(request(false)).unwrap();
    assert_eq!(up.handle, app.handle, "upgraded in place");
    assert_eq!(up.recovered_edits, 2);
    assert_eq!(app.labels(), model);
    assert!(app.dirty());
}

#[test]
fn read_only_store_writes_no_journal() {
    let ds = Dataset::new("cq journal read only ", &many_cells());
    let app = ds.launch_with(ds.engine(false), false);
    assert!(matches!(app.host.edit(app.handle, &EditOp::Delete { ids: vec![1] }), Err(EditorError::ViewOnly(_))));
    assert!(app.host.store(app.handle).unwrap().journal().is_none());
    assert!(!ds.edits_dir().exists(), "nothing written in the project");
    // An editable open that never edits writes nothing either.
    drop(app);
    let app = ds.launch(false);
    assert!(app.host.store(app.handle).unwrap().journal().is_some());
    assert!(!ds.edits_dir().exists(), "the journal starts with the first edit");
}

/// `cargo test --release --test editor_journal -- --ignored perf_ --nocapture`
#[test]
#[ignore]
fn perf_journal_append_brush_record() {
    let dir = spaced_dir("cq journal perf ");
    let path = dir.path().join(".edits").join("A1_masks.npy.tester.cqj");
    let journal = Journal::new(path, 2048, 2048, MaskKind::Cell, LOGIN.into(), None);
    // A brush segment: a 24×24 patch with a few runs per row.
    let mut old = Vec::new();
    let mut new = Vec::new();
    for _ in 0..24 {
        old.extend([(0u32, 8u32), (5, 8), (0, 8)]);
        new.extend([(0u32, 4u32), (7, 16), (0, 4)]);
    }
    let diffs = vec![TileDiff { tx: 1, ty: 2, x: 100, y: 200, w: 24, h: 24, old, new }];
    journal.append_edit(1, EditKind::Apply, &diffs).unwrap(); // creates the file
    let mut times = Vec::new();
    for i in 0..2000u64 {
        let t = Instant::now();
        journal.append_edit(i + 2, EditKind::Apply, &diffs).unwrap();
        times.push(t.elapsed());
    }
    times.sort();
    let p95 = times[times.len() * 95 / 100];
    eprintln!("perf_journal_append_brush_record: p95 {p95:?}, max {:?}", times.last().unwrap());
    assert!(p95 <= Duration::from_micros(500), "p95 {p95:?} (budget 0.5 ms)");
}

// ── crash injection ──────────────────────────────────────

/// Twenty deletes journalled, then the app stopped.
fn crashed_with_twenty(prefix: &str) -> (Dataset, Vec<u8>) {
    let ds = Dataset::new(prefix, &many_cells());
    let app = ds.launch(false);
    for id in 1..=20 {
        app.delete(id);
    }
    drop(app);
    let bytes = std::fs::read(ds.journal()).unwrap();
    (ds, bytes)
}

fn model_without(ids: impl IntoIterator<Item = u32>) -> Labels {
    let mut m = many_cells();
    ids.into_iter().for_each(|id| m.delete(id));
    m
}

/// Byte offsets where each record starts, and where the header ends.
fn record_offsets(bytes: &[u8]) -> Vec<usize> {
    let (_, mut at) = parse_header(bytes).unwrap();
    let mut out = Vec::new();
    while at < bytes.len() {
        out.push(at);
        at += 8 + u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    }
    out
}

#[test]
fn a_crash_at_every_write_boundary_recovers_what_was_written() {
    let (ds, full) = crashed_with_twenty("cq journal boundaries ");
    let offsets = record_offsets(&full);
    let edit_offsets: Vec<usize> = offsets.iter().copied().filter(|&o| full[o + 16] <= 3).collect();
    assert_eq!(edit_offsets.len(), 20);
    let header_end = offsets[0];
    // Cut inside each record's length, its checksum, its payload, and right
    // after it (the boundaries a crash can leave).
    for (k, &start) in edit_offsets.iter().enumerate().step_by(4) {
        let end = edit_offsets.get(k + 1).copied().unwrap_or(full.len());
        for cut in [start + 2, start + 6, start + 20, end - 1, end] {
            std::fs::write(ds.journal(), &full[..cut]).unwrap();
            let app = ds.launch(false);
            let whole = if cut == end { k + 1 } else { k };
            assert_eq!(app.info.recovered_edits as usize, whole, "cut at {cut} (record {k})");
            assert_eq!(app.info.journal_notice, None, "cut at {cut}");
            assert_eq!(app.labels(), model_without(1..=whole as u32), "cut at {cut}");
            drop(app); // the next cut writes the journal again
        }
    }
    // A torn header: the journal is set aside, the person told, nothing replayed.
    for cut in [2, 6, header_end - 1] {
        let _ = std::fs::remove_dir_all(ds.edits_dir());
        std::fs::create_dir_all(ds.edits_dir()).unwrap();
        std::fs::write(ds.journal(), &full[..cut]).unwrap();
        let app = ds.launch(false);
        assert_eq!(app.info.recovered_edits, 0, "header cut at {cut}");
        let notice = app.info.journal_notice.clone().unwrap_or_default();
        assert!(notice.contains("could not be read") && notice.contains(".orphaned-"), "header cut at {cut}: {notice}");
        assert_eq!(ds.orphaned().len(), 1);
        assert_eq!(app.labels(), many_cells());
    }
}

#[test]
fn a_last_record_whose_bytes_never_reached_the_disk_is_dropped_quietly() {
    // A power cut can leave the file's new length with zeros for its data.
    let (ds, mut full) = crashed_with_twenty("cq journal zeroed ");
    let last = *record_offsets(&full).last().unwrap();
    full[last + 8..].fill(0);
    std::fs::write(ds.journal(), &full).unwrap();
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 19);
    assert_eq!(app.info.journal_notice, None, "an unfinished write is not damage");
    assert_eq!(app.labels(), model_without(1..=19));
    assert!(ds.orphaned().is_empty());
}

#[test]
fn records_written_but_never_synced_are_recovered() {
    // An app crash (not a power cut) keeps what `write_all` handed the OS:
    // this host is dropped before the 100 ms sync could run.
    let ds = Dataset::new("cq journal unsynced ", &many_cells());
    let app = ds.launch(false);
    app.delete(12);
    let len = std::fs::metadata(ds.journal()).unwrap().len();
    drop(app);
    assert_eq!(std::fs::metadata(ds.journal()).unwrap().len(), len);
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 1);
    assert_eq!(app.labels(), model_without([12]));
}

#[test]
fn a_damaged_record_with_more_after_it_keeps_the_original_aside() {
    let (ds, mut full) = crashed_with_twenty("cq journal damaged ");
    let offsets = record_offsets(&full);
    // Flip a payload byte of record 10: its checksum fails, and records follow.
    full[offsets[10] + 12] ^= 0x55;
    std::fs::write(ds.journal(), &full).unwrap();
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 10, "the records before the damage");
    assert_eq!(app.labels(), model_without(1..=10));
    let notice = app.info.journal_notice.clone().unwrap();
    assert!(notice.contains("could not be read") && notice.contains("checksum"), "{notice}");
    let orphans = ds.orphaned();
    assert_eq!(orphans.len(), 1);
    assert_eq!(std::fs::read(ds.edits_dir().join(&orphans[0])).unwrap(), full, "the damaged original is kept");
    let (_, records, end) = ds.read_journal().unwrap();
    assert_eq!((records.len(), end), (10, End::Clean), "the new journal holds what was replayed");
}

#[test]
fn replay_is_idempotent_across_repeated_crashes() {
    let (ds, _) = crashed_with_twenty("cq journal idempotent ");
    let model = model_without(1..=20);
    for round in 0..3 {
        let app = ds.launch(false);
        assert_eq!(app.info.recovered_edits, 20, "round {round}");
        assert_eq!(app.labels(), model, "round {round}");
        assert_eq!(app.info.journal_notice, None);
        assert_eq!(on_disk(&ds.mask), many_cells(), "nothing saved");
        drop(app); // crash again before any save
    }
    // And with one more edit between two crashes.
    let app = ds.launch(false);
    app.delete(21);
    drop(app);
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 21);
    assert_eq!(app.labels(), model_without(1..=21));
}

#[test]
fn replay_onto_a_mask_changed_since_uses_the_kept_base_copy() {
    let mut mine = many_cells();
    let ds = Dataset::with_copies("cq journal onto copy ", &mine);
    let app = ds.launch(false);
    app.delete(4);
    mine.delete(4);
    let copy = app.wait_for_kept_copy();
    app.delete(14); // a second edit after the copy is kept
    mine.delete(14);
    drop(app);
    assert!(copy.exists(), "a recorded copy outlives the crash");
    // Someone replaces the mask (a re-segmentation) before the image is opened again.
    let theirs = many_cells().rect((0, 0, 40, 40), 31);
    rewrite(&ds.mask, &theirs);
    // The next app's sweep spares the copy: its journal still exists.
    sweep_orphans(&ds.staged);
    assert!(copy.exists());

    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 2);
    assert_eq!(app.info.journal_notice, None);
    assert_eq!(app.labels(), mine, "the edits on the file they were made on");
    // Saving meets the changed mask: the person chooses.
    assert_eq!(app.tick_at(Duration::from_secs(3)), 1);
    assert_eq!(app.last_save_state().as_deref(), Some("conflict"));
    assert_eq!(on_disk(&ds.mask), theirs, "their file is not overwritten silently");
    // A second crash while undecided: still recoverable.
    drop(app);
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 2);
    assert_eq!(app.labels(), mine);
    app.tick_at(Duration::from_secs(3));
    assert_eq!(app.last_save_state().as_deref(), Some("conflict"));
    // Keep my edits: the full labels, read from the copy, replace the mask.
    app.host.resolve_conflict(app.handle, "overwrite").unwrap();
    assert_eq!(on_disk(&ds.mask), mine);
    assert!(!copy.exists(), "the copy is deleted once the journal is resolved");
    let (header, records, _) = ds.read_journal().unwrap();
    assert!(records.is_empty());
    assert_eq!(header.fingerprint, fingerprint_of(&ds.mask).unwrap());
}

#[test]
fn discarding_recovered_edits_deletes_the_kept_copy() {
    let ds = Dataset::with_copies("cq journal copy discard ", &many_cells());
    let app = ds.launch(false);
    app.delete(4);
    let copy = app.wait_for_kept_copy();
    drop(app);
    let theirs = many_cells().rect((0, 0, 40, 40), 31);
    rewrite(&ds.mask, &theirs);
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 1);
    app.host.resolve_conflict(app.handle, "discard").unwrap();
    assert_eq!(app.labels(), theirs);
    assert!(!copy.exists());
    assert!(ds.read_journal().unwrap().1.is_empty());
}

#[test]
fn a_crash_between_the_replace_and_the_journal_rewrite_replays_only_later_edits() {
    // The engine replaces the mask; an edit lands during the commit; then the
    // app dies before it learns the answer (so the journal still names the old mask).
    let ds = Dataset::new("cq journal commit crash ", &many_cells());
    let app = ds.launch(false);
    let host_cell: Arc<OnceLock<(EditorHost, u32)>> = Arc::new(OnceLock::new());
    host_cell.set((app.host.clone(), app.handle)).ok().unwrap();
    let journal_at_crash = Arc::new(Mutex::new(Vec::new()));
    let (mask, journal, cell, saved) = (ds.mask.clone(), ds.journal(), Arc::clone(&host_cell), Arc::clone(&journal_at_crash));
    app.set_commit(move |req| {
        let answer = engine_commit(&mask, req)?;
        let (host, handle) = cell.get().unwrap();
        host.edit(*handle, &EditOp::Delete { ids: vec![9] }).unwrap();
        *saved.lock().unwrap() = std::fs::read(&journal).unwrap(); // what a crash here leaves
        Ok(answer)
    });
    app.delete(1);
    app.delete(2);
    app.host.save(app.handle).unwrap();
    drop(app);
    drop(host_cell);
    let committed = on_disk(&ds.mask);
    assert_eq!(committed, model_without([1, 2]));
    std::fs::write(ds.journal(), &*journal_at_crash.lock().unwrap()).unwrap();
    let (header, records, _) = ds.read_journal().unwrap();
    assert_ne!(header.fingerprint, fingerprint_of(&ds.mask).unwrap(), "the journal names the old mask");
    assert!(records.iter().any(|r| matches!(r, Record::Saving { .. })));

    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 1, "only the edit made after the snapshot");
    assert_eq!(app.info.journal_notice, None, "our own save is not a change by someone else");
    assert_eq!(app.labels(), model_without([1, 2, 9]));
    app.tick_at(Duration::from_secs(3));
    assert_eq!(app.last_save_state().as_deref(), Some("saved"));
    assert_eq!(on_disk(&ds.mask), model_without([1, 2, 9]));
}

#[test]
fn edits_made_during_a_save_stay_in_the_journal_after_it() {
    let ds = Dataset::new("cq journal during save ", &many_cells());
    let app = ds.launch(false);
    let cell: Arc<OnceLock<(EditorHost, u32)>> = Arc::new(OnceLock::new());
    cell.set((app.host.clone(), app.handle)).ok().unwrap();
    let (mask, c) = (ds.mask.clone(), Arc::clone(&cell));
    app.set_commit(move |req| {
        let (host, handle) = c.get().unwrap();
        host.edit(*handle, &EditOp::Delete { ids: vec![7] }).unwrap(); // before the replace
        engine_commit(&mask, req)
    });
    app.delete(3);
    app.host.save(app.handle).unwrap();
    assert_eq!(on_disk(&ds.mask), model_without([3]));
    assert_eq!(ds.edit_ops(), vec![EditKind::Apply], "the edit made during the save is kept");
    drop(app);
    drop(cell);
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 1);
    assert_eq!(app.labels(), model_without([3, 7]));
}

#[test]
fn closing_a_clean_image_deletes_its_journal_and_a_dirty_one_keeps_it() {
    let ds = Dataset::new("cq journal close ", &many_cells());
    let app = ds.launch(false);
    app.delete(5);
    app.host.undo(app.handle).unwrap(); // back to the file
    assert!(ds.journal().exists());
    app.host.close(app.handle).unwrap();
    assert!(!ds.journal().exists(), "nothing unsaved: no journal");

    let app = ds.launch(false);
    app.set_commit(|_| Err(EditorError::EngineUnavailable("down".into())));
    app.delete(5);
    app.host.close(app.handle).unwrap(); // kept: it cannot save
    app.tick_at(Duration::from_secs(1));
    assert!(ds.journal().exists());
    drop(app);
    assert_eq!(ds.launch(false).info.recovered_edits, 1);
}

#[test]
fn flush_all_syncs_every_journal_first() {
    let ds = Dataset::new("cq journal flush ", &many_cells());
    let app = ds.launch(false);
    app.set_commit(|_| Err(EditorError::EngineUnavailable("down".into())));
    app.delete(5);
    let report = app.host.flush_all();
    assert_eq!(report.failed.len(), 1, "the save failed: {report:?}");
    drop(app);
    assert_eq!(ds.launch(false).info.recovered_edits, 1, "the journal still has it");
}

// ── untrusted journals ───────────────────────────────────

#[test]
fn a_corrupt_or_hostile_journal_fails_recovery_cleanly() {
    let (ds, full) = crashed_with_twenty("cq journal hostile ");
    let offsets = record_offsets(&full);
    let header_end = offsets[0];
    let base = fingerprint_of(&ds.mask).unwrap().unwrap();
    let header = |h: Header| encode_header(&h);
    let good_header = parse_header(&full).unwrap().0;
    let diff = |tx, ty, x, y, w, h, n: u32| TileDiff { tx, ty, x, y, w, h, old: vec![(0, n)], new: vec![(5, n)] };
    let edit = |diffs| encode_record(&Record::Edit { edit_id: 1, kind: EditKind::Apply, diffs });
    let mut cases: Vec<(&str, Vec<u8>)> = vec![
        ("a huge record length", [&full[..header_end], &u32::MAX.to_le_bytes()[..], &[0u8; 64][..]].concat()),
        ("a huge header length", [&b"CQJ1"[..], &u32::MAX.to_le_bytes()[..], &[b'{'; 32][..]].concat()),
        ("not a journal", b"PK\x03\x04 not a journal at all".to_vec()),
        ("a header of another size", header(Header { width: 2048, ..good_header.clone() })),
        ("a header of another login", header(Header { login: "mallory".into(), ..good_header.clone() })),
        ("a header of another version", header(Header { version: 2, ..good_header.clone() })),
        ("a tile outside the image", [header(good_header.clone()), edit(vec![diff(9, 0, 0, 0, 4, 4, 16)])].concat()),
        ("a rectangle past its tile", [header(good_header.clone()), edit(vec![diff(2, 1, 70, 80, 10, 10, 100)])].concat()),
        ("runs that do not cover the rectangle", [header(good_header.clone()), edit(vec![diff(0, 0, 0, 0, 4, 4, 15)])].concat()),
        ("an empty rectangle", [header(good_header.clone()), edit(vec![diff(0, 0, 0, 0, 0, 4, 0)])].concat()),
        ("old values that are not the labels", [header(good_header.clone()), edit(vec![diff(0, 0, 20, 25, 4, 4, 16)])].concat()),
        (
            "a base copy outside the staged folder",
            [
                header(Header { fingerprint: Some(Fingerprint { size: 1, mtime_ns: 1 }), ..good_header.clone() }),
                encode_record(&Record::BaseCopy { base: Fingerprint { size: 1, mtime_ns: 1 }, copy: base, name: r"..\A1_masks.npy".into() }),
                full[header_end..].to_vec(),
            ]
            .concat(),
        ),
    ];
    // Random damage, deterministic.
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..60 {
        let mut b = full.clone();
        for _ in 0..1 + next() % 4 {
            let at = (next() as usize) % b.len();
            b[at] = next() as u8;
        }
        if next() % 3 == 0 {
            b.truncate((next() as usize) % b.len());
        }
        cases.push(("random damage", b));
    }
    for (what, bytes) in cases {
        let _ = std::fs::remove_dir_all(ds.edits_dir());
        std::fs::create_dir_all(ds.edits_dir()).unwrap();
        std::fs::write(ds.journal(), &bytes).unwrap();
        let app = ds.launch(false);
        let n = app.info.recovered_edits;
        assert!(n <= 20, "{what}");
        // Whatever was replayed is a prefix of the real edits, never anything else.
        let labels = app.labels();
        let model = model_without(1..=n);
        if bytes == full {
            assert_eq!(n, 20);
        }
        assert!(labels == model, "{what}: {n} replayed, labels are not that prefix");
        // Nothing outside the store was touched.
        assert_eq!(on_disk(&ds.mask), many_cells(), "{what}");
        // A journal that could not be used whole is kept aside, never deleted.
        if n < 20 && bytes.len() > header_end && bytes[..header_end] == full[..header_end] {
            let notice = app.info.journal_notice.clone();
            let kept = ds.orphaned();
            assert!(notice.is_some() || kept.is_empty(), "{what}");
        }
        drop(app);
    }
}

#[test]
fn a_journal_that_is_a_link_is_never_read_or_written_through() {
    let (ds, full) = crashed_with_twenty("cq journal link ");
    // A hard link to someone's file at the journal's name.
    let victim = ds.dir.path().join("victim file.cqj");
    std::fs::write(&victim, &full).unwrap();
    std::fs::remove_file(ds.journal()).unwrap();
    std::fs::hard_link(&victim, ds.journal()).unwrap();
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 0, "a hard link is not read");
    let notice = app.info.journal_notice.clone().unwrap();
    assert!(notice.contains("was not read because it is a link"), "{notice}");
    app.delete(1); // a new journal is created, not written through the link
    drop(app);
    assert_eq!(std::fs::read(&victim).unwrap(), full, "the linked file is untouched");

    // A junction to someone's folder at the journal's name.
    let victim_dir = ds.dir.path().join("victim folder");
    std::fs::create_dir(&victim_dir).unwrap();
    std::fs::remove_file(ds.journal()).unwrap();
    let made = std::process::Command::new("cmd").args(["/c", "mklink", "/J"]).arg(ds.journal()).arg(&victim_dir).output().unwrap();
    assert!(made.status.success(), "mklink /J: {}", String::from_utf8_lossy(&made.stdout));
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 0);
    assert!(app.info.journal_notice.clone().unwrap().contains("it is a link"));
    app.delete(1);
    drop(app);
    assert_eq!(std::fs::read_dir(&victim_dir).unwrap().count(), 0, "nothing written into the folder");
    assert!(std::fs::symlink_metadata(ds.journal()).unwrap().is_file(), "a plain journal replaced the link");
}

#[test]
fn another_logins_journal_is_never_replayed_or_deleted() {
    let ds = Dataset::new("cq journal other login ", &many_cells());
    // alice's crash left her journal.
    let alice_engine = ds.engine(true);
    *alice_engine.login.lock().unwrap() = "Alice Smith".into();
    let app = ds.launch_with(alice_engine, false);
    app.delete(1);
    drop(app);
    let alice = journal_file(&prepare_journal_path(&ds.mask), "Alice Smith");
    let alice_bytes = std::fs::read(&alice).unwrap();

    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 0, "not ours to replay");
    assert_eq!(app.labels(), many_cells());
    let notice = app.info.journal_notice.clone().unwrap();
    assert!(notice.contains("Unsaved edits made by Alice Smith on ") && notice.contains("only Alice Smith can recover them"), "{notice}");
    app.delete(2);
    app.host.save(app.handle).unwrap();
    app.host.close(app.handle).unwrap();
    drop(app);
    assert_eq!(std::fs::read(&alice).unwrap(), alice_bytes, "hers is untouched");
    assert!(!ds.journal().exists(), "ours is gone once saved and closed");
}

#[test]
fn the_sweep_spares_copies_of_live_journals_only() {
    let ds = Dataset::with_copies("cq journal sweep ", &many_cells());
    std::fs::create_dir_all(&ds.staged).unwrap();
    let mut child = std::process::Command::new("cmd").args(["/c", "exit"]).spawn().unwrap();
    let dead = child.id();
    child.wait().unwrap();
    let kept = ds.staged.join(format!("cq-base-{dead}-0123456789abcdef.npy"));
    let gone = ds.staged.join(format!("cq-base-{dead}-fedcba9876543210.npy"));
    let lone = ds.staged.join(format!("cq-base-{dead}-00000000000000aa.npy"));
    let journal = ds.dir.path().join("some journal.cqj");
    std::fs::write(&journal, b"CQJ1").unwrap();
    for p in [&kept, &gone, &lone] {
        std::fs::write(p, b"x").unwrap();
    }
    std::fs::write(kept.with_extension("owner"), journal.to_str().unwrap()).unwrap();
    std::fs::write(gone.with_extension("owner"), ds.dir.path().join("deleted.cqj").to_str().unwrap()).unwrap();
    sweep_orphans(&ds.staged);
    assert!(kept.exists() && kept.with_extension("owner").exists(), "its journal exists");
    assert!(!gone.exists() && !gone.with_extension("owner").exists(), "its journal is gone");
    assert!(!lone.exists(), "no journal keeps it");
    std::fs::remove_file(&journal).unwrap();
    sweep_orphans(&ds.staged);
    assert!(!kept.exists() && !kept.with_extension("owner").exists());
}

#[test]
fn a_store_whose_journal_cannot_be_written_says_so_once() {
    let ds = Dataset::new("cq journal unwritable ", &many_cells());
    // A file where the journal folder should be, at open: the person is told at once.
    std::fs::write(ds.edits_dir(), b"in the way").unwrap();
    let app = ds.launch(false);
    let notice = app.info.journal_notice.clone().unwrap();
    assert!(notice.starts_with("Edits to this image are not protected against a crash"), "{notice}");
    drop(app);
    // In the way only after the open: the first edit cannot be journalled.
    std::fs::remove_file(ds.edits_dir()).unwrap();
    let app = ds.launch(false);
    assert_eq!(app.info.journal_notice, None);
    std::fs::write(ds.edits_dir(), b"in the way").unwrap();
    app.delete(1);
    app.delete(2);
    let journal_events: Vec<serde_json::Value> = app
        .events
        .lock()
        .unwrap()
        .iter()
        .filter(|(n, _)| n == "editor://journal")
        .map(|(_, e)| e.clone())
        .collect();
    assert_eq!(journal_events.len(), 1, "{journal_events:?}");
    assert_eq!(journal_events[0]["handle"], app.handle);
    assert!(journal_events[0]["message"].as_str().unwrap().starts_with("Edits to this image are not protected against a crash"));
    // The edits themselves worked and save as usual.
    app.host.save(app.handle).unwrap();
    assert_eq!(on_disk(&ds.mask), model_without([1, 2]));
    assert_eq!(app.last_save_state().as_deref(), Some("saved"));
}

// ── bounds on what a journal can make the app decode ─────

/// A journal body (after its header) of `records` for the 1100x600 dataset.
fn parsed(records: &[Vec<u8>]) -> End {
    let header = encode_header(&Header {
        version: 1,
        fingerprint: None,
        width: 1100,
        height: 600,
        kind: MaskKind::Cell,
        login: LOGIN.into(),
        created: "2026-12-02T10:00:00+01:00".into(),
    });
    let bytes = [header, records.concat()].concat();
    let (_, start) = parse_header(&bytes).unwrap();
    parse_records(&bytes, start, 1100, 600).1
}

fn diff(tx: u32, ty: u32, w: u16, h: u16, old: Vec<(u32, u32)>, new: Vec<(u32, u32)>) -> TileDiff {
    TileDiff { tx, ty, x: 0, y: 0, w, h, old, new }
}

/// Each crafted record is a few dozen bytes that would decode to gigabytes,
/// or names what is not there: each fails while parsing, from the counts
/// alone, before any pixel is allocated (and the test stays fast).
#[test]
fn a_small_record_cannot_declare_a_huge_decode() {
    let full = |w: u16, h: u16| vec![(0u32, w as u32 * h as u32)];
    let cases: Vec<(&str, Vec<u8>, &str)> = vec![
        (
            "huge declared w x h",
            encode_edit(1, EditKind::Apply, &[diff(0, 0, 65535, 65535, full(65535, 65535), full(65535, 65535))]),
            "a rectangle outside its tile",
        ),
        (
            "the same tile twice",
            encode_edit(1, EditKind::Apply, &vec![diff(1, 0, 512, 512, full(512, 512), full(512, 512)); 2]),
            "the same tile twice",
        ),
        (
            "more diffs than tiles",
            encode_edit(1, EditKind::Apply, &vec![diff(0, 0, 1, 1, full(1, 1), full(1, 1)); 7]),
            "wrong number of tile diffs",
        ),
        (
            "runs longer than w x h",
            encode_edit(1, EditKind::Apply, &[diff(0, 0, 4, 4, vec![(0, 17)], full(4, 4))]),
            "wrong pixel runs",
        ),
        (
            "runs shorter than w x h",
            encode_edit(1, EditKind::Apply, &[diff(0, 0, 4, 4, full(4, 4), vec![(0, 15)])]),
            "wrong pixel runs",
        ),
        (
            "a tile outside the grid",
            encode_edit(1, EditKind::Apply, &[diff(3, 0, 4, 4, full(4, 4), full(4, 4))]),
            "a tile outside the image",
        ),
        (
            "a label past the largest",
            encode_edit(1, EditKind::Apply, &[diff(0, 0, 4, 4, full(4, 4), vec![(MAX_LABEL + 1, 16)])]),
            "wrong pixel runs",
        ),
    ];
    let ok = encode_edit(1, EditKind::Apply, &[diff(0, 0, 4, 4, full(4, 4), vec![(MAX_LABEL, 16)])]);
    for (what, record, why) in cases {
        assert!(record.len() < 400, "{what}: a small record ({} bytes)", record.len());
        // With a valid record after it, so the failure is damage, not a torn tail.
        match parsed(&[record, ok.clone()]) {
            End::Corrupt(e) => assert!(e.contains(why), "{what}: {e}"),
            other => panic!("{what}: {other:?}"),
        }
    }
    assert_eq!(parsed(&[ok]), End::Clean, "the largest label is accepted");
}

/// Valid records, each a whole tile, past `MAX_REWRITES` rewrites of the
/// image: the journal is refused before replay and kept aside.
#[test]
fn a_journal_past_the_decode_bound_is_kept_aside_unreplayed() {
    let ds = Dataset::new("cq journal decode bound ", &many_cells());
    let tile = |tx| diff(tx, 1, 512, 88, vec![(0, 512 * 88)], vec![(0, 512 * 88)]);
    // Six tiles of 512 x 512 (the last row is 88 high, so whole-row tiles
    // are smaller): records of the bottom row, enough to pass the bound.
    let per_record: u64 = 2 * 512 * 88;
    let bound = 6 * 512 * 512 * MAX_REWRITES;
    let n = (bound / per_record + 2) as usize;
    let record = encode_edit(1, EditKind::Apply, &[tile(0), tile(1)]);
    let records = vec![record; n];
    match parsed(&records) {
        End::TooLarge(why) => assert!(why.contains("rewrites of the whole image"), "{why}"),
        other => panic!("{other:?}"),
    }
    let header = encode_header(&Header {
        version: 1,
        fingerprint: fingerprint_of(&ds.mask).unwrap(),
        width: 1100,
        height: 600,
        kind: MaskKind::Cell,
        login: LOGIN.into(),
        created: "2026-12-02T10:00:00+01:00".into(),
    });
    std::fs::create_dir_all(ds.edits_dir()).unwrap();
    let bytes = [header, records.concat()].concat();
    std::fs::write(ds.journal(), &bytes).unwrap();
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 0);
    let notice = app.info.journal_notice.clone().unwrap();
    assert!(notice.contains("cannot be recovered") && notice.contains(".orphaned-"), "{notice}");
    assert_eq!(std::fs::read(ds.edits_dir().join(&ds.orphaned()[0])).unwrap(), bytes, "kept as it was");
    assert_eq!(app.labels(), many_cells());
}

// ── view-only stores and shared logins ───────────────────

#[test]
fn a_view_only_store_never_creates_replays_or_deletes_a_journal() {
    let (ds, full) = crashed_with_twenty("cq journal view only ");
    for named in [false, true] {
        // The project is open in another window (the lock): view-only. `named`:
        // even if prepare named a journal anyway.
        let engine = ds.engine(false);
        let engine = Arc::new(Engine { journal_when_view_only: named, ..Arc::try_unwrap(engine).ok().unwrap() });
        let app = ds.launch_with(engine, false);
        assert_eq!((app.info.recovered_edits, app.info.journal_notice.clone()), (0, None), "named={named}");
        assert_eq!(app.labels(), many_cells(), "nothing replayed");
        assert!(app.host.store(app.handle).unwrap().journal().is_none());
        assert!(app.host.edit(app.handle, &EditOp::Delete { ids: vec![25] }).is_err());
        app.host.close(app.handle).unwrap();
        drop(app);
        assert_eq!(std::fs::read(ds.journal()).unwrap(), full, "named={named}: untouched");
        assert_eq!(ds.edits_files(), vec![ds.journal().file_name().unwrap().to_string_lossy().into_owned()]);
    }
    // The owner still recovers it.
    assert_eq!(ds.launch(false).info.recovered_edits, 20);
}

#[test]
fn a_journal_of_another_login_under_our_name_is_left_alone() {
    // Only a hash collision of two long logins could do this: theirs is not ours to touch.
    let (ds, full) = crashed_with_twenty("cq journal tag clash ");
    let (header, start) = parse_header(&full).unwrap();
    let theirs = [encode_header(&Header { login: "someone else".into(), ..header }), full[start..].to_vec()].concat();
    std::fs::write(ds.journal(), &theirs).unwrap();
    let app = ds.launch(false);
    assert_eq!(app.info.recovered_edits, 0);
    let notice = app.info.journal_notice.clone().unwrap();
    assert!(notice.contains("belongs to someone else; it was left alone"), "{notice}");
    assert!(app.host.store(app.handle).unwrap().journal().is_none());
    app.delete(25);
    drop(app);
    assert_eq!(std::fs::read(ds.journal()).unwrap(), theirs);
    assert!(ds.orphaned().is_empty());
}

// ── the journal folder cannot be swapped while it is written ──

#[test]
fn the_journal_folder_is_pinned_while_written_and_a_linked_one_refused() {
    use cellquant_desktop_lib::editor::journal::pin_plain_dir;
    let dir = spaced_dir("cq journal pin ");
    let edits = dir.path().join(".edits");
    let pin = pin_plain_dir(&edits).expect("created and pinned");
    // Nobody can move it aside (to put a junction in its place) while pinned.
    assert!(std::fs::rename(&edits, dir.path().join("moved")).is_err(), "renamed while pinned");
    let file = std::fs::File::create(edits.join("x")).unwrap();
    pin.holds(&file).expect("a file created in it is in it");
    drop(file);
    drop(pin);
    std::fs::rename(&edits, dir.path().join("moved")).expect("free once released");

    // A junction where the folder should be is refused, and nothing is written through it.
    let victim = dir.path().join("victim folder");
    std::fs::create_dir(&victim).unwrap();
    let made = std::process::Command::new("cmd").args(["/c", "mklink", "/J"]).arg(&edits).arg(&victim).output().unwrap();
    assert!(made.status.success());
    assert!(pin_plain_dir(&edits).is_err());
    // A file created through the junction is not in a pinned folder of another path.
    let other = pin_plain_dir(&dir.path().join("moved")).unwrap();
    let through = std::fs::File::create(edits.join("y")).unwrap();
    assert!(other.holds(&through).is_err());
}

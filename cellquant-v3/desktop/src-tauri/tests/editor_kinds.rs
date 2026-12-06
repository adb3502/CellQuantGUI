//! Mask kinds in the editor core (Task 11): each kind of an image is its own
//! file with its own fingerprint, base, journal and store; tracked
//! time-lapse masks are view-only through the one gate whatever the engine
//! says; and the engine may not hand one kind's mask for another.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cellquant_desktop_lib::editor::engine_api::{
    CommitRequest, Committed, EngineApi, OpRequest, Prepared, Staged,
};
use cellquant_desktop_lib::editor::journal::journal_file;
use cellquant_desktop_lib::editor::labels::{fingerprint_of, MemBudget};
use cellquant_desktop_lib::editor::ops::EditOp;
use cellquant_desktop_lib::editor::save::Clock;
use cellquant_desktop_lib::editor::{
    EditorError, EditorHost, EventSink, MaskKind, MenuOp, MenuOpKind, OpenInfo, OpenRequest, TRACKED_VIEW_ONLY,
};

const LOGIN: &str = "tester";
const W: u32 = 700;
const H: u32 = 300;

// ── files ────────────────────────────────────────────────

fn npy(labels: &[u32]) -> Vec<u8> {
    let dict = format!("{{'descr': '<u2', 'fortran_order': False, 'shape': ({H}, {W}), }}");
    let mut header = dict.into_bytes();
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat_n(b' ', pad));
    header.push(b'\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header);
    out.extend(labels.iter().flat_map(|&v| u16::try_from(v).unwrap().to_le_bytes()));
    out
}

fn read_npy(path: &Path) -> Vec<u32> {
    let bytes = std::fs::read(path).unwrap();
    let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + header_len]).unwrap();
    assert!(header.contains("'<u2'"), "{header}");
    bytes[10 + header_len..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).collect()
}

/// `n` cells in a row starting at id `first`, across both tiles of the 700-wide image.
fn cells(first: u32, n: u32) -> Vec<u32> {
    let mut px = vec![0u32; (W * H) as usize];
    for k in 0..n {
        let (x0, y0) = (10 + k * 60, 40 + (k % 3) * 70);
        for y in y0..y0 + 50 {
            for x in x0..x0 + 40 {
                px[(y * W + x) as usize] = first + k;
            }
        }
    }
    px
}

fn without(mut px: Vec<u32>, ids: &[u32]) -> Vec<u32> {
    px.iter_mut().filter(|v| ids.contains(v)).for_each(|v| *v = 0);
    px
}

fn journal_path(mask: &Path) -> PathBuf {
    mask.parent().unwrap().join(".edits").join(format!("{}.cqj", mask.file_name().unwrap().to_str().unwrap()))
}

// ── the fake engine ──────────────────────────────────────

/// One mask file per kind, as the engine names them; `editable` is what it
/// answers for every kind (also for tracked, to test the core's own gate);
/// `answer_kind` overrides the kind it reports.
struct Engine {
    masks: HashMap<MaskKind, PathBuf>,
    staged: PathBuf,
    editable: bool,
    answer_kind: Option<MaskKind>,
    /// The view-only reason it gives when `editable` is false.
    reason: Option<&'static str>,
    commits: AtomicUsize,
    ops: AtomicUsize,
}

impl EngineApi for Engine {
    fn prepare(&self, req: &OpenRequest) -> Result<Prepared, EditorError> {
        let mask = self.masks.get(&req.kind).cloned().ok_or_else(|| EditorError::NotFound("no such kind".into()))?;
        Ok(Prepared {
            width: W,
            height: H,
            kind: self.answer_kind.unwrap_or(req.kind),
            editable: self.editable,
            view_only_reason: if self.editable { None } else { self.reason.map(String::from) },
            available_kinds: vec!["cell".into(), "nuclear".into(), "tracked".into()],
            login: LOGIN.into(),
            mask_exists: mask.exists(),
            mask_fingerprint: fingerprint_of(&mask).unwrap(),
            journal_path: self.editable.then(|| journal_path(&mask)),
            roiset_path: None,
            fiji_image_path: None,
            staged_dir: self.staged.clone(),
            channels: Vec::new(),
            mask_path: mask,
        })
    }

    fn commit(&self, req: &CommitRequest) -> Result<Committed, EditorError> {
        self.commits.fetch_add(1, Ordering::SeqCst);
        assert_ne!(req.kind, MaskKind::Tracked, "a tracked mask reached the engine's commit");
        let mask = &self.masks[&req.kind];
        let tmp = mask.with_file_name(&req.tmp_name);
        assert!(tmp.is_file());
        if !req.force && fingerprint_of(mask).unwrap() != req.base_fingerprint {
            return Err(EditorError::Conflict("changed".into()));
        }
        std::fs::rename(&tmp, mask).unwrap();
        Ok(Committed { fingerprint: fingerprint_of(mask).unwrap().unwrap(), n_cells: 0, saved_at: "now".into() })
    }

    fn op(&self, _req: &OpRequest) -> Result<Staged, EditorError> {
        self.ops.fetch_add(1, Ordering::SeqCst);
        Err(EditorError::Invalid("a tracked mask reached the engine's op".into()))
    }
}

struct ManualClock(Mutex<Instant>);

impl Clock for ManualClock {
    fn now(&self) -> Instant {
        *self.0.lock().unwrap()
    }
}

/// An image folder with a cell mask (ids 1..=8), a nuclear mask (ids
/// 101..=108) and a tracked frame staged elsewhere (ids 201..=208).
struct Dataset {
    dir: tempfile::TempDir,
    masks: HashMap<MaskKind, PathBuf>,
}

impl Dataset {
    fn new(prefix: &str) -> Dataset {
        let dir = tempfile::Builder::new().prefix(prefix).tempdir().unwrap();
        let folder = dir.path().join("masks c1");
        let cache = dir.path().join("local cache").join("tracked");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::create_dir_all(&cache).unwrap();
        let masks = HashMap::from([
            (MaskKind::Cell, folder.join("A1_masks.npy")),
            (MaskKind::Nuclear, folder.join("A1_nuclear_masks.npy")),
            (MaskKind::Tracked, cache.join("0123abcd.npy")),
        ]);
        std::fs::write(&masks[&MaskKind::Cell], npy(&cells(1, 8))).unwrap();
        std::fs::write(&masks[&MaskKind::Nuclear], npy(&cells(101, 8))).unwrap();
        std::fs::write(&masks[&MaskKind::Tracked], npy(&cells(201, 8))).unwrap();
        Dataset { dir, masks }
    }

    fn engine(&self, editable: bool, answer_kind: Option<MaskKind>) -> Arc<Engine> {
        Arc::new(Engine {
            masks: self.masks.clone(),
            staged: self.dir.path().join("staged"),
            editable,
            answer_kind,
            reason: None,
            commits: AtomicUsize::new(0),
            ops: AtomicUsize::new(0),
        })
    }

    fn launch(&self, engine: Arc<Engine>) -> App {
        let clock = Arc::new(ManualClock(Mutex::new(Instant::now())));
        let events: EventSink = Arc::new(|_: &str, _| {});
        let host = EditorHost::with_clock(
            Arc::clone(&engine) as Arc<dyn EngineApi>,
            Arc::new(MemBudget::new(1 << 30)),
            events,
            Arc::clone(&clock) as Arc<dyn Clock>,
        );
        App { host, engine, clock }
    }

    fn journal(&self, kind: MaskKind) -> PathBuf {
        journal_file(&journal_path(&self.masks[&kind]), LOGIN)
    }
}

struct App {
    host: EditorHost,
    engine: Arc<Engine>,
    clock: Arc<ManualClock>,
}

fn request(kind: MaskKind) -> OpenRequest {
    OpenRequest { session_id: "s 1".into(), condition: "c1".into(), base_name: "A1".into(), kind, preview: false }
}

impl App {
    /// Wait until the store's background base copy is made and its journal records it. A real crash
    /// stops every thread with the process; dropping the host does not stop the copier, which would
    /// append its record to the journal after the "crash". Waiting first makes the journal on disk
    /// the one a crash at this point leaves (in the app, a store's journal is never written once the
    /// store is abandoned or closed: `record_copy` checks that under the journal's lock).
    fn settle_journal(&self, handle: u32) {
        let journal = self.host.store(handle).unwrap().journal().unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        while journal.kept_copies().is_empty() {
            assert!(Instant::now() < until, "no base copy was kept");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn open(&self, kind: MaskKind) -> OpenInfo {
        let info = self.host.open(request(kind)).unwrap();
        self.host.store(info.handle).unwrap().stats.wait_ready().unwrap();
        info
    }

    fn delete(&self, handle: u32, id: u32) {
        let r = self.host.edit(handle, &EditOp::Delete { ids: vec![id] }).unwrap();
        assert!(r.meta.edit_id > 0, "deleted {id}");
    }

    fn labels(&self, handle: u32) -> Vec<u32> {
        let store = self.host.store(handle).unwrap();
        let mut out = vec![0u32; (W * H) as usize];
        for ty in 0..H.div_ceil(512) {
            for tx in 0..W.div_ceil(512) {
                let tile = store.labels.tile(0, tx, ty).unwrap();
                let stride = tile.w as usize + 2;
                for y in 0..tile.h as u32 {
                    let src = (y as usize + 1) * stride + 1;
                    let dst = ((ty * 512 + y) * W + tx * 512) as usize;
                    out[dst..dst + tile.w as usize].copy_from_slice(&tile.ids[src..src + tile.w as usize]);
                }
            }
        }
        out
    }

    fn tick_at(&self, after: Duration) -> usize {
        *self.clock.0.lock().unwrap() += after;
        self.host.autosave_tick()
    }
}

fn is_view_only<T: std::fmt::Debug>(r: Result<T, EditorError>, what: &str) {
    match r {
        Err(EditorError::ViewOnly(m)) => assert_eq!(m, TRACKED_VIEW_ONLY, "{what}"),
        other => panic!("{what}: expected ViewOnly, got {other:?}"),
    }
}

// ── tracked: view only through the one gate ──────────────

#[test]
fn a_tracked_mask_is_view_only_even_when_the_engine_says_editable() {
    let ds = Dataset::new("cq kinds tracked ");
    let tracked = ds.masks[&MaskKind::Tracked].clone();
    let before = std::fs::read(&tracked).unwrap();
    let app = ds.launch(ds.engine(true, None));
    let info = app.open(MaskKind::Tracked);
    assert!(!info.editable);
    assert_eq!(info.view_only_reason.as_deref(), Some(TRACKED_VIEW_ONLY));
    assert_eq!(info.kind, MaskKind::Tracked);
    let h = info.handle;

    is_view_only(app.host.edit(h, &EditOp::Delete { ids: vec![201] }), "delete");
    is_view_only(app.host.undo(h), "undo");
    is_view_only(app.host.redo(h), "redo");
    let dilate = MenuOp { op: MenuOpKind::Dilate, cell_ids: vec![], iterations: 1, sigma: 1.0, max_hole_size: None, min_size: 50 };
    is_view_only(app.host.run_op(h, &dilate), "menu op");
    is_view_only(app.host.save(h), "save");
    is_view_only(app.host.end_stroke(h, 1), "end stroke");

    assert!(!app.host.has_unsaved());
    assert_eq!(app.tick_at(Duration::from_secs(120)), 0, "nothing to autosave");
    assert_eq!(app.host.flush_all().saved, 0);
    assert!(app.host.store(h).unwrap().journal().is_none(), "no journal for a tracked mask");
    app.host.close(h).unwrap();
    assert_eq!((app.engine.commits.load(Ordering::SeqCst), app.engine.ops.load(Ordering::SeqCst)), (0, 0));
    assert_eq!(std::fs::read(&tracked).unwrap(), before);
    assert!(!tracked.parent().unwrap().join(".edits").exists(), "nothing written beside the tracked frame");
    // The labels are still readable (view only, not blank).
    let app = ds.launch(ds.engine(true, None));
    let info = app.open(MaskKind::Tracked);
    assert_eq!(app.labels(info.handle), cells(201, 8));
}

#[test]
fn a_tracked_mask_gives_the_tracked_reason_first() {
    let ds = Dataset::new("cq kinds tracked ro ");
    // The engine named no reason: the core gives the tracked one.
    let app = ds.launch(ds.engine(false, None));
    let info = app.open(MaskKind::Tracked);
    assert_eq!(info.view_only_reason.as_deref(), Some(TRACKED_VIEW_ONLY));
    assert!(!info.editable);

    // The engine named another (a read-only project): the tracked reason
    // still comes first, at open and at every refused edit.
    let mut engine = Arc::into_inner(ds.engine(false, None)).unwrap();
    engine.reason = Some("Project is open read-only");
    let app = ds.launch(Arc::new(engine));
    let info = app.open(MaskKind::Tracked);
    assert_eq!(info.view_only_reason.as_deref(), Some(TRACKED_VIEW_ONLY));
    is_view_only(app.host.edit(info.handle, &EditOp::Delete { ids: vec![201] }), "delete");
    // A cell mask keeps the engine's reason.
    let cell = app.open(MaskKind::Cell);
    assert_eq!(cell.view_only_reason.as_deref(), Some("Project is open read-only"));

    // Opened as a preview (stepping preloads), it says tracked, not preview.
    let app = ds.launch(ds.engine(true, None));
    let preview = app.host.open(OpenRequest { preview: true, ..request(MaskKind::Tracked) }).unwrap();
    is_view_only(app.host.edit(preview.handle, &EditOp::Delete { ids: vec![201] }), "preview delete");
}

#[test]
fn the_engine_may_not_answer_another_kind() {
    let ds = Dataset::new("cq kinds mismatch ");
    let app = ds.launch(ds.engine(true, Some(MaskKind::Cell)));
    match app.host.open(request(MaskKind::Nuclear)) {
        Err(EditorError::Invalid(m)) => assert!(m.contains("cell mask for a nuclear request"), "{m}"),
        other => panic!("expected Invalid, got {other:?}"),
    }
    assert!(!ds.journal(MaskKind::Cell).exists());
}

// ── one file, one journal per kind ───────────────────────

#[test]
fn cell_and_nuclear_edits_of_one_image_recover_independently() {
    let ds = Dataset::new("cq kinds two journals ");
    let app = ds.launch(ds.engine(true, None));
    let cell = app.open(MaskKind::Cell).handle;
    let nuc = app.open(MaskKind::Nuclear).handle;
    assert_ne!(cell, nuc, "one store per kind");
    for id in [1, 4] {
        app.delete(cell, id);
    }
    for id in [102, 103, 107] {
        app.delete(nuc, id);
    }
    assert_ne!(ds.journal(MaskKind::Cell), ds.journal(MaskKind::Nuclear));
    assert!(ds.journal(MaskKind::Cell).is_file() && ds.journal(MaskKind::Nuclear).is_file());
    drop(app); // the crash

    assert_eq!(read_npy(&ds.masks[&MaskKind::Cell]), cells(1, 8));
    assert_eq!(read_npy(&ds.masks[&MaskKind::Nuclear]), cells(101, 8));
    let app = ds.launch(ds.engine(true, None));
    let nuc = app.open(MaskKind::Nuclear);
    assert_eq!((nuc.recovered_edits, nuc.journal_notice.as_deref()), (3, None));
    assert_eq!(app.labels(nuc.handle), without(cells(101, 8), &[102, 103, 107]));
    let cell = app.open(MaskKind::Cell);
    assert_eq!((cell.recovered_edits, cell.journal_notice.as_deref()), (2, None));
    assert_eq!(app.labels(cell.handle), without(cells(1, 8), &[1, 4]));

    // Each saves to its own file only.
    assert_eq!(app.tick_at(Duration::from_secs(3)), 2);
    assert_eq!(read_npy(&ds.masks[&MaskKind::Cell]), without(cells(1, 8), &[1, 4]));
    assert_eq!(read_npy(&ds.masks[&MaskKind::Nuclear]), without(cells(101, 8), &[102, 103, 107]));
    assert_eq!(read_npy(&ds.masks[&MaskKind::Tracked]), cells(201, 8));
}

#[test]
fn a_journal_of_one_kind_is_never_replayed_into_another() {
    let ds = Dataset::new("cq kinds foreign journal ");
    // The nuclear mask is a byte copy of the cell mask with the same mtime: its
    // fingerprint and shape match, so only the journal's kind tells them apart.
    let (cell_mask, nuc_mask) = (ds.masks[&MaskKind::Cell].clone(), ds.masks[&MaskKind::Nuclear].clone());
    std::fs::copy(&cell_mask, &nuc_mask).unwrap();
    let mtime = std::fs::metadata(&cell_mask).unwrap().modified().unwrap();
    std::fs::File::options().write(true).open(&nuc_mask).unwrap().set_modified(mtime).unwrap();
    assert_eq!(fingerprint_of(&cell_mask).unwrap(), fingerprint_of(&nuc_mask).unwrap());

    let app = ds.launch(ds.engine(true, None));
    let cell = app.open(MaskKind::Cell).handle;
    app.delete(cell, 5);
    app.settle_journal(cell);
    drop(app); // the crash: the cell journal holds one edit
    let cell_journal = std::fs::read(ds.journal(MaskKind::Cell)).unwrap();
    std::fs::write(ds.journal(MaskKind::Nuclear), &cell_journal).unwrap();

    let app = ds.launch(ds.engine(true, None));
    let nuc = app.open(MaskKind::Nuclear);
    assert_eq!(nuc.recovered_edits, 0, "a cell journal is not replayed into the nuclear mask");
    assert_eq!(app.labels(nuc.handle), cells(1, 8));
    let notice = nuc.journal_notice.expect("the person is told");
    assert!(notice.contains("belongs to another image"), "{notice}");
    assert_eq!(std::fs::read(ds.journal(MaskKind::Cell)).unwrap(), cell_journal, "the cell journal is untouched");
    // The cell mask still gets its own edit back.
    let cell = app.open(MaskKind::Cell);
    assert_eq!(cell.recovered_edits, 1);
    assert_eq!(app.labels(cell.handle), without(cells(1, 8), &[5]));
}

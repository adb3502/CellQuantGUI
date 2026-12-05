//! Mask-menu operations through the engine: `EditorHost::run_op` saves the
//! store, asks the engine for the result of an operation on the committed
//! mask, validates the staged file it names and diffs it into the store as one
//! undoable, journalled edit. The engine is a fake that does what the real
//! one does to the files (a checked fingerprint, a read of the mask, a
//! staged `<uuid>.npy`) with a transformation the test chooses.
//!
//! Every test holds [`serial`]: some change the batch and patch limits that
//! large images would reach, which are process-wide.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use cellquant_desktop_lib::editor::engine_api::{CommitRequest, Committed, EngineApi, OpRequest, Prepared, Staged};
use cellquant_desktop_lib::editor::labels::{fingerprint_of, MemBudget};
use cellquant_desktop_lib::editor::npy;
use cellquant_desktop_lib::editor::ops::{EditOp, STAGE_BATCH_PX, STAGE_PATCH_PX, TOO_BIG};
use cellquant_desktop_lib::editor::{EditorError, EditorHost, EventSink, MaskKind, MenuOp, MenuOpKind, OpenRequest};

const T: u32 = 512;
const CHANGED_OUTSIDE: &str = "The mask was changed outside the editor since it was opened";

fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    STAGE_BATCH_PX.store(4 << 20, Ordering::Relaxed);
    STAGE_PATCH_PX.store(4 << 20, Ordering::Relaxed);
    guard
}

// ── files ────────────────────────────────────────────────

fn npy_bytes(descr: &str, shape: &str, data: &[u8]) -> Vec<u8> {
    let dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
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

    fn at(&self, x: u32, y: u32) -> u32 {
        self.px[(y * self.w + x) as usize]
    }

    fn count(&self, id: u32) -> usize {
        self.px.iter().filter(|&&v| v == id).count()
    }

    /// Every cell grown by one pixel (4-neighbourhood) into background; only `ids` when non-empty.
    fn dilated(&self, ids: &[u32]) -> Labels {
        let mut out = self.clone();
        for y in 0..self.h {
            for x in 0..self.w {
                if self.at(x, y) != 0 {
                    continue;
                }
                let around = [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)];
                let found = around.iter().filter(|&&(nx, ny)| nx < self.w && ny < self.h).map(|&(nx, ny)| self.at(nx, ny)).find(|&v| v != 0);
                if let Some(v) = found {
                    if ids.is_empty() || ids.contains(&v) {
                        out.px[(y * self.w + x) as usize] = v;
                    }
                }
            }
        }
        out
    }
}

fn write_mask(path: &Path, l: &Labels) {
    let data: Vec<u8> = l.px.iter().flat_map(|&v| (v as u16).to_le_bytes()).collect();
    std::fs::write(path, npy_bytes("<u2", &format!("({}, {})", l.h, l.w), &data)).unwrap();
}

fn read_mask(path: &Path) -> Labels {
    let f = File::open(path).unwrap();
    let hdr = npy::read_header(&f).unwrap();
    let mut px = vec![0u32; (hdr.width * hdr.height) as usize];
    npy::read_rect(&f, &hdr, 0, 0, hdr.width, hdr.height, &mut px).unwrap();
    Labels { w: hdr.width, h: hdr.height, px }
}

// ── the fake engine ──────────────────────────────────────

type OpFn = dyn Fn(&Engine, &OpRequest) -> Result<Staged, EditorError> + Send + Sync;

struct Engine {
    mask: PathBuf,
    staged: PathBuf,
    size: (u32, u32),
    editable: bool,
    journal: Option<PathBuf>,
    op_fn: Mutex<Option<Arc<OpFn>>>,
    op_requests: Mutex<Vec<OpRequest>>,
    commits: AtomicUsize,
    commit_error: Mutex<Option<EditorError>>,
}

impl EngineApi for Engine {
    fn prepare(&self, req: &OpenRequest) -> Result<Prepared, EditorError> {
        Ok(Prepared {
            width: self.size.0,
            height: self.size.1,
            kind: req.kind,
            editable: self.editable,
            view_only_reason: (!self.editable).then(|| "this project is open in another CellQuant window (alice)".into()),
            available_kinds: vec!["cell".into()],
            login: "tester".into(),
            mask_path: self.mask.clone(),
            mask_exists: self.mask.exists(),
            mask_fingerprint: fingerprint_of(&self.mask).unwrap(),
            journal_path: self.journal.clone(),
            roiset_path: None,
            fiji_image_path: None,
            staged_dir: self.staged.clone(),
            channels: Vec::new(),
        })
    }

    fn commit(&self, req: &CommitRequest) -> Result<Committed, EditorError> {
        self.commits.fetch_add(1, Ordering::SeqCst);
        if let Some(e) = self.commit_error.lock().unwrap().clone() {
            return Err(e);
        }
        let tmp = self.mask.with_file_name(&req.tmp_name);
        if !req.force && fingerprint_of(&self.mask).unwrap() != req.base_fingerprint {
            return Err(EditorError::Conflict(CHANGED_OUTSIDE.into()));
        }
        std::fs::rename(&tmp, &self.mask).unwrap();
        Ok(Committed { fingerprint: fingerprint_of(&self.mask).unwrap().unwrap(), n_cells: 0, saved_at: "2026-12-02T10:00:00+00:00".into() })
    }

    fn op(&self, req: &OpRequest) -> Result<Staged, EditorError> {
        self.op_requests.lock().unwrap().push(req.clone());
        let f = self.op_fn.lock().unwrap().clone().expect("this test set no op behaviour");
        f(self, req)
    }
}

impl Engine {
    /// A staged `<uuid>.npy` (u16) holding `labels`.
    fn stage(&self, labels: &Labels) -> Staged {
        std::fs::create_dir_all(&self.staged).unwrap();
        let path = self.staged.join(format!("{:032x}.npy", rand_name()));
        write_mask(&path, labels);
        Staged { staged_path: path }
    }

    /// What the real engine does: refuse a mask that is not `fingerprint`,
    /// read the committed mask, transform it, stage the result.
    fn committed_then(&self, req: &OpRequest, transform: impl Fn(&Labels) -> Labels) -> Result<Staged, EditorError> {
        let current = fingerprint_of(&self.mask).unwrap();
        if current != Some(req.fingerprint) {
            return Err(EditorError::Conflict(CHANGED_OUTSIDE.into()));
        }
        Ok(self.stage(&transform(&read_mask(&self.mask))))
    }

    fn requests(&self) -> Vec<OpRequest> {
        self.op_requests.lock().unwrap().clone()
    }

    fn staged_files(&self) -> Vec<PathBuf> {
        match std::fs::read_dir(&self.staged) {
            // Not the store's own base copy (`cq-base-*`), which an unsaved edit makes.
            Ok(entries) => entries
                .map(|e| e.unwrap().path())
                .filter(|p| !p.file_name().unwrap().to_string_lossy().starts_with("cq-base-"))
                .collect(),
            Err(_) => Vec::new(),
        }
    }
}

fn rand_name() -> u128 {
    static N: AtomicUsize = AtomicUsize::new(1);
    (N.fetch_add(1, Ordering::SeqCst) as u128) << 64 | std::process::id() as u128
}

struct Fixture {
    host: EditorHost,
    engine: Arc<Engine>,
    mask: PathBuf,
    handle: u32,
    _dir: tempfile::TempDir,
}

fn request() -> OpenRequest {
    OpenRequest { session_id: "s 1".into(), condition: "c1".into(), base_name: "A1".into(), kind: MaskKind::Cell, preview: false }
}

fn fixture(labels: &Labels) -> Fixture {
    fixture_opts(labels, true, false)
}

fn fixture_opts(labels: &Labels, editable: bool, journal: bool) -> Fixture {
    fixture_budget(labels, editable, journal, Arc::new(MemBudget::new(1 << 30)))
}

fn fixture_budget(labels: &Labels, editable: bool, journal: bool, budget: Arc<MemBudget>) -> Fixture {
    let dir = tempfile::Builder::new().prefix("cq menu op ").tempdir().unwrap();
    let mask = dir.path().join("A1_masks.npy");
    write_mask(&mask, labels);
    let engine = Arc::new(Engine {
        mask: mask.clone(),
        staged: dir.path().join("staged"),
        size: (labels.w, labels.h),
        editable,
        journal: journal.then(|| dir.path().join(".edits").join("A1_masks.npy.cqj")),
        op_fn: Mutex::default(),
        op_requests: Mutex::default(),
        commits: AtomicUsize::new(0),
        commit_error: Mutex::default(),
    });
    std::fs::create_dir_all(&engine.staged).unwrap();
    let sink: EventSink = Arc::new(|_, _| {});
    let host = EditorHost::new(Arc::clone(&engine) as Arc<dyn EngineApi>, budget, sink);
    let handle = host.open(request()).unwrap().handle;
    host.store(handle).unwrap().stats.wait_ready().unwrap();
    Fixture { host, engine, mask, handle, _dir: dir }
}

impl Fixture {
    fn on_engine(&self, f: impl Fn(&Engine, &OpRequest) -> Result<Staged, EditorError> + Send + Sync + 'static) {
        *self.engine.op_fn.lock().unwrap() = Some(Arc::new(f));
    }

    /// The engine dilates whatever the committed mask is, honouring the selection.
    fn engine_dilates(&self) {
        self.on_engine(|e, req| e.committed_then(req, |m| m.dilated(&req.cell_ids)));
    }

    fn run(&self, op: MenuOpKind, cell_ids: &[u32]) -> Result<cellquant_desktop_lib::editor::ops::EditResult, EditorError> {
        self.host.run_op(self.handle, &menu(op, cell_ids))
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

    fn undo_len(&self) -> usize {
        self.host.store(self.handle).unwrap().history().undo_len()
    }

    fn cell_area(&self, id: u32) -> Option<u64> {
        self.host.store(self.handle).unwrap().stats.get(id).map(|c| c.area)
    }
}

fn menu(op: MenuOpKind, cell_ids: &[u32]) -> MenuOp {
    MenuOp { op, cell_ids: cell_ids.to_vec(), iterations: 1, sigma: 1.0, max_hole_size: None, min_size: 50 }
}

/// Four cells over a 1100x600 image of 3x2 tiles: 1 in (0, 0), 2 across (0, 0)
/// and (1, 0), 3 in (2, 1), 4 in (1, 1).
fn four_cells() -> Labels {
    Labels::new(1100, 600)
        .rect((10, 10, 60, 60), 1)
        .rect((480, 100, 560, 160), 2)
        .rect((1030, 540, 1090, 590), 3)
        .rect((600, 520, 700, 580), 4)
}

// ── the operation as one undoable edit ───────────────────

#[test]
fn run_op_applies_staged_diff_as_one_undo() {
    let _g = serial();
    let before = four_cells();
    let f = fixture(&before);
    f.engine_dilates();
    let result = f.run(MenuOpKind::Dilate, &[]).unwrap();
    assert!(result.meta.edit_id > 0 && result.meta.dirty, "{:?}", result.meta);
    assert_eq!(result.meta.label, "Dilate 1 px (all cells)");
    assert_eq!(f.labels(), before.dilated(&[]));
    assert_eq!(f.undo_len(), 1, "one entry for the whole operation");
    // Cell 2 grew across the seam between tiles (0,0) and (1,0): its area is exact.
    assert_eq!(f.cell_area(2), Some(before.dilated(&[]).count(2) as u64));
    let diffs = f.host.store(f.handle).unwrap().history().last_undo().unwrap().diffs.clone();
    let mut tiles: Vec<(u32, u32)> = diffs.iter().map(|d| (d.tx, d.ty)).collect();
    let n = tiles.len();
    tiles.sort_unstable();
    tiles.dedup();
    assert_eq!((tiles.len(), n), (4, 4), "one change per tile (tiles with cells: (0,0) (1,0) (1,1) (2,1))");

    let undone = f.host.undo(f.handle).unwrap();
    assert!(undone.meta.edit_id > 0);
    assert_eq!(f.labels(), before, "one undo takes the whole operation back");
    assert!(!undone.meta.dirty, "back to the file");
    assert_eq!(f.cell_area(2), Some(before.count(2) as u64));
    f.host.redo(f.handle).unwrap();
    assert_eq!(f.labels(), before.dilated(&[]));
}

#[test]
fn staged_file_is_deleted_after_the_operation() {
    let _g = serial();
    let f = fixture(&four_cells());
    f.engine_dilates();
    f.run(MenuOpKind::Dilate, &[]).unwrap();
    assert_eq!(f.engine.staged_files(), Vec::<PathBuf>::new());
}

#[test]
fn the_operation_runs_on_what_the_person_sees_not_on_the_file() {
    let _g = serial();
    let f = fixture(&four_cells());
    f.engine_dilates();
    // An unsaved edit: cell 1 deleted.
    f.host.edit(f.handle, &EditOp::Delete { ids: vec![1] }).unwrap();
    assert!(f.host.store(f.handle).unwrap().is_dirty());
    let on_disk_before = read_mask(&f.mask);
    assert_eq!(on_disk_before.count(1), 50 * 50);
    let result = f.run(MenuOpKind::Dilate, &[]).unwrap();
    assert!(result.meta.edit_id > 0);
    let after = f.labels();
    assert_eq!(after.count(1), 0, "the deleted cell did not come back: the engine saw the edit");
    assert_eq!(f.engine.commits.load(Ordering::SeqCst), 1, "the store was saved first");
    assert_eq!(f.engine.requests().len(), 1);
    assert_eq!(f.engine.requests()[0].fingerprint, fingerprint_of(&f.mask).unwrap().unwrap(), "the committed file, as the store reads it");
    // Two entries now: the delete and the operation; one undo takes back only the operation.
    assert_eq!(f.undo_len(), 2);
    f.host.undo(f.handle).unwrap();
    assert_eq!(f.labels().count(1), 0);
    assert_eq!(f.labels().count(2), 80 * 60);
}

#[test]
fn an_unchanged_store_is_not_saved_again() {
    let _g = serial();
    let f = fixture(&four_cells());
    f.engine_dilates();
    f.run(MenuOpKind::Dilate, &[]).unwrap();
    assert_eq!(f.engine.commits.load(Ordering::SeqCst), 0, "nothing was unsaved, so nothing was committed");
}

#[test]
fn an_operation_that_changes_nothing_is_a_no_op_with_a_message() {
    let _g = serial();
    let f = fixture(&four_cells());
    f.on_engine(|e, req| e.committed_then(req, |m| m.clone()));
    let result = f.run(MenuOpKind::FillHoles, &[]).unwrap();
    assert_eq!(result.meta.edit_id, 0);
    assert_eq!(result.meta.message.as_deref(), Some("Fill holes changed nothing"));
    assert_eq!(f.undo_len(), 0, "no undo entry");
    assert!(!f.host.store(f.handle).unwrap().is_dirty());
    assert_eq!(f.engine.staged_files(), Vec::<PathBuf>::new());
}

#[test]
fn the_request_carries_the_parameters_and_the_selected_cells_that_exist() {
    let _g = serial();
    let f = fixture(&four_cells());
    f.engine_dilates();
    let op = MenuOp { op: MenuOpKind::Dilate, cell_ids: vec![4, 2, 2, 99], iterations: 3, sigma: 2.5, max_hole_size: Some(12), min_size: 7 };
    let result = f.host.run_op(f.handle, &op).unwrap();
    assert_eq!(result.meta.label, "Dilate 3 px (2 cells)");
    let req = f.engine.requests().pop().unwrap();
    assert_eq!(req.cell_ids, vec![2, 4], "sorted, no duplicates, the missing id dropped");
    assert_eq!((req.iterations, req.sigma, req.max_hole_size, req.min_size), (3, 2.5, Some(12), 7));
    assert_eq!((req.session_id.as_str(), req.condition.as_str(), req.base_name.as_str(), req.kind), ("s 1", "c1", "A1", MaskKind::Cell));
}

#[test]
fn a_selection_of_cells_that_are_gone_is_not_every_cell() {
    let _g = serial();
    let f = fixture(&four_cells());
    f.engine_dilates();
    let result = f.run(MenuOpKind::Dilate, &[99, 100]).unwrap();
    assert_eq!(result.meta.edit_id, 0);
    assert!(result.meta.message.unwrap().contains("none of the selected cells"));
    assert!(f.engine.requests().is_empty(), "the engine was not asked (an empty selection would mean all cells)");
}

#[test]
fn an_image_with_no_cells_is_a_no_op() {
    let _g = serial();
    let f = fixture(&Labels::new(600, 300));
    f.engine_dilates();
    let result = f.run(MenuOpKind::CleanSmall, &[]).unwrap();
    assert_eq!(result.meta.edit_id, 0);
    assert!(result.meta.message.unwrap().contains("no cells"));
    assert!(f.engine.requests().is_empty());
}

#[test]
fn bad_parameters_are_refused_before_anything_runs() {
    let _g = serial();
    let f = fixture(&four_cells());
    f.engine_dilates();
    for bad in [
        MenuOp { iterations: 0, ..menu(MenuOpKind::Dilate, &[]) },
        MenuOp { iterations: 101, ..menu(MenuOpKind::Dilate, &[]) },
        MenuOp { sigma: 0.0, ..menu(MenuOpKind::Smooth, &[]) },
        MenuOp { sigma: f64::NAN, ..menu(MenuOpKind::Smooth, &[]) },
        MenuOp { sigma: 51.0, ..menu(MenuOpKind::Smooth, &[]) },
        menu(MenuOpKind::Dilate, &[0]),
    ] {
        assert!(matches!(f.host.run_op(f.handle, &bad), Err(EditorError::Invalid(_))), "{bad:?}");
    }
    assert!(f.engine.requests().is_empty());
}

// ── what refuses ─────────────────────────────────────────

#[test]
fn view_only_refuses_run_op() {
    let _g = serial();
    let f = fixture_opts(&four_cells(), false, false);
    f.engine_dilates();
    let err = f.run(MenuOpKind::Dilate, &[]).unwrap_err();
    assert!(matches!(err, EditorError::ViewOnly(_)), "{err:?}");
    assert!(f.engine.requests().is_empty(), "the engine was never asked");
    assert_eq!(f.engine.commits.load(Ordering::SeqCst), 0);
}

#[test]
fn a_preview_refuses_run_op() {
    let _g = serial();
    let f = fixture(&four_cells());
    f.host.close(f.handle).unwrap();
    let preview = f.host.open(OpenRequest { preview: true, ..request() }).unwrap();
    f.engine_dilates();
    assert!(matches!(f.host.run_op(preview.handle, &menu(MenuOpKind::Dilate, &[])), Err(EditorError::ViewOnly(_))));
    assert!(f.engine.requests().is_empty());
}

#[test]
fn a_store_in_conflict_refuses_and_the_engine_is_not_asked() {
    let _g = serial();
    let f = fixture(&four_cells());
    f.engine_dilates();
    f.host.edit(f.handle, &EditOp::Delete { ids: vec![1] }).unwrap();
    // The mask is replaced outside the editor: the next save is a conflict.
    std::thread::sleep(Duration::from_millis(20));
    write_mask(&f.mask, &Labels::new(1100, 600).rect((5, 5, 9, 9), 8));
    let err = f.run(MenuOpKind::Dilate, &[]).unwrap_err();
    assert!(matches!(err, EditorError::Conflict(_)), "{err:?}");
    assert!(f.engine.requests().is_empty());
    // And it stays refused until the person chooses.
    assert!(matches!(f.run(MenuOpKind::Dilate, &[]), Err(EditorError::Conflict(_))));
    assert!(f.engine.requests().is_empty());
}

#[test]
fn a_failed_save_refuses_the_operation() {
    let _g = serial();
    let f = fixture(&four_cells());
    f.engine_dilates();
    f.host.edit(f.handle, &EditOp::Delete { ids: vec![1] }).unwrap();
    *f.engine.commit_error.lock().unwrap() = Some(EditorError::ReadOnly("Project is open read-only".into()));
    assert!(matches!(f.run(MenuOpKind::Dilate, &[]), Err(EditorError::ReadOnly(_))));
    assert!(f.engine.requests().is_empty(), "never computed from a mask the person's edits are not in");
}

#[test]
fn engine_answers_become_errors_and_change_nothing() {
    let _g = serial();
    let f = fixture(&four_cells());
    for error in [
        EditorError::Conflict(CHANGED_OUTSIDE.into()),
        EditorError::ReadOnly("Project is open read-only".into()),
        EditorError::NotFound("This image has no mask yet".into()),
        EditorError::EngineUnavailable("the engine did not answer".into()),
    ] {
        let e = error.clone();
        f.on_engine(move |_, _| Err(e.clone()));
        assert_eq!(f.run(MenuOpKind::Dilate, &[]).unwrap_err(), error);
        assert_eq!(f.labels(), four_cells());
        assert_eq!(f.undo_len(), 0);
    }
    // The flag was released each time: a second operation is not "already running".
    f.engine_dilates();
    assert!(f.run(MenuOpKind::Dilate, &[]).is_ok());
}

#[test]
fn a_second_operation_on_the_same_image_is_refused_while_one_runs() {
    let _g = serial();
    let f = Arc::new(fixture(&four_cells()));
    let (started_tx, started_rx) = std::sync::mpsc::channel::<()>();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let (started_tx, go_rx) = (Mutex::new(started_tx), Mutex::new(go_rx));
    f.on_engine(move |e, req| {
        started_tx.lock().unwrap().send(()).unwrap();
        go_rx.lock().unwrap().recv().unwrap();
        e.committed_then(req, |m| m.dilated(&[]))
    });
    let first = {
        let f = Arc::clone(&f);
        std::thread::spawn(move || f.run(MenuOpKind::Dilate, &[]))
    };
    started_rx.recv().unwrap();
    let err = f.run(MenuOpKind::Erode, &[]).unwrap_err();
    assert!(matches!(&err, EditorError::Invalid(m) if m.contains("already running")), "{err:?}");
    // Panning (tile reads) and the cell list are not held up by the running operation.
    assert!(f.host.tiles(f.handle, &[cellquant_desktop_lib::editor::TileReq { layer: 0, level: 0, tx: 0, ty: 0 }]).is_ok());
    go_tx.send(()).unwrap();
    assert!(first.join().unwrap().is_ok());
    assert_eq!(f.engine.requests().len(), 1, "the refused one never reached the engine");
    // Released now.
    f.on_engine(|e, req| e.committed_then(req, |m| m.dilated(&[])));
    assert!(f.run(MenuOpKind::Dilate, &[]).is_ok());
}

/// The edit gate's "an operation is running" step: an edit, undo or redo
/// asked for while the engine works is refused with [`OP_RUNNING`] and changes
/// nothing; the operation's own result then applies. (An edit that passed the
/// gate just before the operation started is the race covered by the crate's
/// `an_edit_that_passed_the_gate_before_an_operation_refuses_its_result`.)
#[test]
fn an_edit_asked_for_while_the_operation_runs_is_refused() {
    use cellquant_desktop_lib::editor::OP_RUNNING;
    let _g = serial();
    let f = Arc::new(fixture(&four_cells()));
    f.host.edit(f.handle, &EditOp::Delete { ids: vec![4] }).unwrap();
    f.host.undo(f.handle).unwrap(); // something to redo
    let host = f.host.clone();
    let handle = f.handle;
    let refused = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&refused);
    f.on_engine(move |e, req| {
        let staged = e.committed_then(req, |m| m.dilated(&[]))?;
        // The person edits while the engine works.
        let mut seen = seen.lock().unwrap();
        seen.push(host.edit(handle, &EditOp::Delete { ids: vec![3] }).map(drop));
        seen.push(host.undo(handle).map(drop));
        seen.push(host.redo(handle).map(drop));
        Ok(staged)
    });
    let result = f.run(MenuOpKind::Dilate, &[]).unwrap();
    assert!(result.meta.edit_id > 0, "the operation's result applied");
    for r in refused.lock().unwrap().iter() {
        assert!(matches!(r, Err(EditorError::Invalid(m)) if m == OP_RUNNING), "{r:?}");
    }
    assert_eq!(refused.lock().unwrap().len(), 3);
    assert!(f.labels().count(3) > 0, "the refused delete changed nothing");
    assert_eq!(f.undo_len(), 1, "only the operation is on the undo list");
    assert_eq!(f.engine.staged_files(), Vec::<PathBuf>::new());
    // Once it ended, editing works again.
    f.host.edit(f.handle, &EditOp::Delete { ids: vec![3] }).unwrap();
}

// ── the staged file is untrusted ─────────────────────────

#[test]
fn staged_path_outside_staged_dir_is_rejected() {
    let _g = serial();
    let f = fixture(&four_cells());
    let elsewhere = tempfile::Builder::new().prefix("cq elsewhere ").tempdir().unwrap();
    let outside = elsewhere.path().join("result.npy");
    write_mask(&outside, &four_cells().dilated(&[]));
    let path = outside.clone();
    f.on_engine(move |_, _| Ok(Staged { staged_path: path.clone() }));
    let err = f.run(MenuOpKind::Dilate, &[]).unwrap_err();
    assert!(matches!(&err, EditorError::Invalid(m) if m.contains("outside the staged directory")), "{err:?}");
    assert_eq!(f.labels(), four_cells());
    assert_eq!(f.undo_len(), 0);
    assert!(outside.exists(), "a file outside the staged folder is never deleted");
}

#[test]
fn a_path_that_climbs_out_of_the_staged_dir_is_rejected() {
    let _g = serial();
    let f = fixture(&four_cells());
    let victim = f.mask.parent().unwrap().join("victim.npy");
    write_mask(&victim, &four_cells());
    let sneaky = f.engine.staged.join("..").join("victim.npy");
    f.on_engine(move |_, _| Ok(Staged { staged_path: sneaky.clone() }));
    let err = f.run(MenuOpKind::Dilate, &[]).unwrap_err();
    assert!(matches!(err, EditorError::Invalid(_)), "{err:?}");
    assert!(victim.exists());
    assert!(f.mask.exists());
}

#[test]
fn a_relative_staged_path_and_a_missing_one_are_rejected() {
    let _g = serial();
    let f = fixture(&four_cells());
    for path in [PathBuf::from("result.npy"), f.engine.staged.join("0123456789abcdef0123456789abcdef.npy")] {
        f.on_engine(move |_, _| Ok(Staged { staged_path: path.clone() }));
        assert!(matches!(f.run(MenuOpKind::Dilate, &[]), Err(EditorError::Invalid(_))));
    }
}

#[test]
fn a_directory_named_like_a_staged_file_is_rejected() {
    let _g = serial();
    let f = fixture(&four_cells());
    let dir = f.engine.staged.join("0123456789abcdef0123456789abcdef.npy");
    std::fs::create_dir_all(&dir).unwrap();
    f.on_engine(move |_, _| Ok(Staged { staged_path: dir.clone() }));
    assert!(matches!(f.run(MenuOpKind::Dilate, &[]), Err(EditorError::Invalid(_))));
}

#[test]
fn staged_files_that_are_not_the_images_mask_are_rejected_and_deleted() {
    let _g = serial();
    let f = fixture(&four_cells());
    let wrong_size = Labels::new(600, 300);
    let truncated = {
        let mut bytes = std::fs::read(&f.mask).unwrap();
        bytes.truncate(bytes.len() - 10);
        bytes
    };
    let too_long = {
        let mut bytes = std::fs::read(&f.mask).unwrap();
        bytes.extend([0u8; 4]);
        bytes
    };
    let floats = npy_bytes("<f4", "(600, 1100)", &vec![0u8; 600 * 1100 * 4]);
    let three_d = npy_bytes("<u2", "(2, 600, 550)", &vec![0u8; 600 * 1100 * 2]);
    let not_npy = b"this is not an array".to_vec();
    let negative = npy_bytes("<i2", "(600, 1100)", &vec![0xffu8; 600 * 1100 * 2]);
    let huge_id = npy_bytes("<u4", "(600, 1100)", &vec![0xffu8; 600 * 1100 * 4]);
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("another size", {
            let p = f.engine.staged.join("x.npy");
            write_mask(&p, &wrong_size);
            std::fs::read(p).unwrap()
        }),
        ("truncated", truncated),
        ("too long", too_long),
        ("floats", floats),
        ("3-D", three_d),
        ("not npy", not_npy),
        ("negative labels", negative),
        ("an id beyond i32", huge_id),
    ];
    for (what, bytes) in cases {
        let path = f.engine.staged.join("0123456789abcdef0123456789abcdef.npy");
        std::fs::write(&path, &bytes).unwrap();
        let p = path.clone();
        f.on_engine(move |_, _| Ok(Staged { staged_path: p.clone() }));
        let err = f.run(MenuOpKind::Dilate, &[]).unwrap_err();
        assert!(matches!(err, EditorError::Invalid(_)), "{what}: {err:?}");
        assert!(!path.exists(), "{what}: the staged file was not deleted");
        assert_eq!(f.labels(), four_cells(), "{what}: the store changed");
        assert_eq!(f.undo_len(), 0, "{what}");
        let _ = std::fs::remove_file(f.engine.staged.join("x.npy"));
    }
}

#[test]
fn a_link_in_the_staged_dir_is_not_followed() {
    let _g = serial();
    let f = fixture(&four_cells());
    let target = f.mask.parent().unwrap().join("real.npy");
    write_mask(&target, &four_cells().dilated(&[]));
    let link = f.engine.staged.join("0123456789abcdef0123456789abcdef.npy");
    // Needs the symlink privilege (developer mode); a junction cannot be a file, so only this form exists.
    if std::os::windows::fs::symlink_file(&target, &link).is_err() {
        eprintln!("skipped: this account may not create symbolic links");
        return;
    }
    let l = link.clone();
    f.on_engine(move |_, _| Ok(Staged { staged_path: l.clone() }));
    let err = f.run(MenuOpKind::Dilate, &[]).unwrap_err();
    assert!(matches!(&err, EditorError::Invalid(m) if m.contains("link")), "{err:?}");
    assert!(target.exists(), "the file the link pointed at is untouched");
    assert_eq!(f.labels(), four_cells());
}

// ── large results: batches, rollback, resync ─────────────

/// A mask whose cells sit in different tiles, so a one-pixel batch makes each tile its own.
fn spread_cells() -> Labels {
    four_cells().rect((300, 300, 340, 340), 5).rect((800, 50, 860, 90), 6)
}

#[test]
fn batched_application_equals_one_batch_and_is_one_undo() {
    let _g = serial();
    let want = spread_cells().dilated(&[]);
    let single = fixture(&spread_cells());
    single.engine_dilates();
    single.run(MenuOpKind::Dilate, &[]).unwrap();

    STAGE_BATCH_PX.store(1, Ordering::Relaxed);
    let many = fixture(&spread_cells());
    many.engine_dilates();
    let result = many.run(MenuOpKind::Dilate, &[]).unwrap();
    assert_eq!(many.labels(), want);
    assert_eq!(many.labels(), single.labels());
    assert_eq!(many.undo_len(), 1);
    for id in 1..=6 {
        assert_eq!(many.cell_area(id), single.cell_area(id), "cell {id}");
    }
    let mut changed: Vec<u32> = result.meta.changed.iter().map(|c| c.id).collect();
    changed.sort_unstable();
    assert_eq!(changed, vec![1, 2, 3, 4, 5, 6]);
    many.host.undo(many.handle).unwrap();
    assert_eq!(many.labels(), spread_cells());
}

#[test]
fn ids_that_move_between_batches_end_up_exact() {
    // Cell 7 (tile (0,0)) is removed and cell 8 (tile (1,0)) takes id 7: id 7 is "removed" in one
    // batch and gained in the next. The cell index and the result must agree with the labels.
    let _g = serial();
    let before = Labels::new(1100, 600).rect((10, 10, 40, 40), 7).rect((600, 10, 640, 50), 8);
    let after = Labels::new(1100, 600).rect((600, 10, 640, 50), 7);
    STAGE_BATCH_PX.store(1, Ordering::Relaxed);
    let f = fixture(&before);
    let want = after.clone();
    f.on_engine(move |e, _| Ok(e.stage(&want)));
    let result = f.run(MenuOpKind::CleanSmall, &[]).unwrap();
    assert_eq!(f.labels(), after);
    assert_eq!(f.cell_area(7), Some(40 * 40));
    assert_eq!(f.cell_area(8), None);
    assert!(result.meta.removed.contains(&8) && !result.meta.removed.contains(&7), "{:?}", result.meta);
    assert!(result.meta.changed.iter().any(|c| c.id == 7 && c.area == 40 * 40));
    f.host.undo(f.handle).unwrap();
    assert_eq!(f.labels(), before);
    assert_eq!((f.cell_area(7), f.cell_area(8)), (Some(900), Some(1600)));
}

#[test]
fn a_failure_part_way_takes_the_written_batches_back() {
    let _g = serial();
    let before = spread_cells();
    // The first tile is fine; a later one (tile (1,0)) holds an id the editor cannot keep.
    let grown = before.dilated(&[]);
    let poked = (60 * grown.w + 830) as usize;
    let f = fixture(&before);
    let staged_dir = f.engine.staged.clone();
    f.on_engine(move |_, _| {
        let mut data: Vec<u8> = Vec::new();
        for (i, &v) in grown.px.iter().enumerate() {
            data.extend(if i == poked { 3_000_000_000u32 } else { v }.to_le_bytes());
        }
        let path = staged_dir.join("fedcba9876543210fedcba9876543210.npy");
        std::fs::write(&path, npy_bytes("<u4", &format!("({}, {})", grown.h, grown.w), &data)).unwrap();
        Ok(Staged { staged_path: path })
    });
    STAGE_BATCH_PX.store(1, Ordering::Relaxed);
    let err = f.run(MenuOpKind::Dilate, &[]).unwrap_err();
    assert!(matches!(&err, EditorError::Invalid(m) if m.contains("cell id")), "{err:?}");
    assert_eq!(f.labels(), before, "the tiles written before the bad one were taken back");
    assert_eq!(f.undo_len(), 0);
    for (id, want) in [(1, 2500), (2, 4800), (5, 1600), (6, 2400)] {
        assert_eq!(f.cell_area(id), Some(want), "cell {id}'s area is as it was");
    }
    assert_eq!(f.engine.staged_files(), Vec::<PathBuf>::new());
}

#[test]
fn a_result_that_would_pin_more_than_the_memory_cap_is_refused_whole() {
    // spread_cells' dilation changes four tiles; two full tiles (514 x 514 x 4 bytes each, apron
    // included) are more than a 2 MiB cap. Batches of one tile: the first is written, then taken back.
    let _g = serial();
    let before = spread_cells();
    let budget = Arc::new(MemBudget::new(2 << 20));
    let f = fixture_budget(&before, true, true, Arc::clone(&budget));
    f.engine_dilates();
    STAGE_BATCH_PX.store(1, Ordering::Relaxed);
    let err = f.run(MenuOpKind::Dilate, &[]).unwrap_err();
    let EditorError::Invalid(message) = &err else { panic!("{err:?}") };
    assert!(message.contains(TOO_BIG) && message.contains("nothing was changed"), "{message}");
    assert!(message.contains("more than 2 MB"), "{message}");
    assert!(message.contains("nothing was changed. Select the cells"), "one space between sentences: {message}");
    assert_eq!(f.labels(), before, "nothing changed");
    assert_eq!(f.undo_len(), 0);
    assert_eq!(budget.dirty_bytes(), 0, "the tiles written and taken back are no longer pinned");
    assert!(f.host.store(f.handle).unwrap().labels.dirty_tiles().is_empty());
    assert_eq!(f.engine.staged_files(), Vec::<PathBuf>::new());
    // The person's next edits still work, and the same operation on one cell fits.
    let one = f.run(MenuOpKind::Dilate, &[5]).unwrap();
    assert!(one.meta.edit_id > 0);
    assert_eq!(f.labels(), before.dilated(&[5]));
}

#[test]
fn the_undo_record_of_a_result_counts_against_the_memory_cap() {
    // One full tile relabelled: its pin (514 x 514 x 4 bytes, about 1 MB) fits a 2 MiB cap, but the
    // undo record holds the tile's old and new pixels too (512 x 512 x 8 bytes, 2 MB). Counting only
    // the pins let a refused 16k Dilate reach 3.2 GB of memory before it was refused.
    let _g = serial();
    let before = Labels::new(1100, 600).rect((0, 0, 512, 512), 7).rect((600, 520, 700, 580), 4);
    let budget = Arc::new(MemBudget::new(2 << 20));
    let f = fixture_budget(&before, true, false, Arc::clone(&budget));
    f.on_engine(|e, req| {
        e.committed_then(req, |m| {
            let mut out = m.clone();
            out.px.iter_mut().filter(|p| **p == 7).for_each(|p| *p = 8);
            out
        })
    });
    let err = f.run(MenuOpKind::Dilate, &[]).unwrap_err();
    let EditorError::Invalid(message) = &err else { panic!("{err:?}") };
    assert!(message.contains(TOO_BIG), "{message}");
    assert_eq!(f.labels(), before, "nothing changed");
    assert_eq!(budget.dirty_bytes(), 0);
}

#[test]
fn a_result_within_the_memory_cap_applies() {
    let _g = serial();
    let before = spread_cells();
    let f = fixture_budget(&before, true, false, Arc::new(MemBudget::new(8 << 20)));
    f.engine_dilates();
    f.run(MenuOpKind::Dilate, &[]).unwrap();
    assert_eq!(f.labels(), before.dilated(&[]));
}

#[test]
fn a_result_too_big_for_patches_says_resync_and_carries_none() {
    let _g = serial();
    STAGE_PATCH_PX.store(10, Ordering::Relaxed);
    let before = four_cells();
    let f = fixture(&before);
    f.engine_dilates();
    let result = f.run(MenuOpKind::Dilate, &[]).unwrap();
    assert!(result.patches.is_empty(), "no patches over the limit");
    assert!(serde_json::to_value(&result.meta).unwrap()["resync"].as_bool().unwrap());
    assert_eq!(f.labels(), before.dilated(&[]), "the store is right; the webview refetches");
    assert!(!result.meta.changed.is_empty() && !result.meta.coarse_invalid.is_empty());
    // Within the limit: patches, and no flag in the JSON.
    STAGE_PATCH_PX.store(4 << 20, Ordering::Relaxed);
    f.host.undo(f.handle).unwrap();
    let small = f.run(MenuOpKind::Dilate, &[]).unwrap();
    assert!(!small.patches.is_empty());
    assert!(serde_json::to_value(&small.meta).unwrap().get("resync").is_none());
}

// ── the journal ──────────────────────────────────────────

#[test]
fn the_operation_is_one_journal_record() {
    let _g = serial();
    let f = fixture_opts(&four_cells(), true, true);
    f.engine_dilates();
    let journal = f.host.store(f.handle).unwrap().journal().expect("an editable store has a journal");
    let before = journal.position();
    f.run(MenuOpKind::Dilate, &[]).unwrap();
    assert_eq!(journal.position(), before + 1, "one record for the whole operation, whatever the tiles");
    assert!(journal.failure().is_none());
    // And a no-op writes nothing.
    f.on_engine(|e, req| e.committed_then(req, |m| m.clone()));
    f.host.undo(f.handle).unwrap();
    let after_undo = journal.position();
    f.run(MenuOpKind::Smooth, &[]).unwrap();
    assert_eq!(journal.position(), after_undo);
}

#[test]
fn menu_op_json_names_the_operation_in_snake_case() {
    let op: MenuOp = serde_json::from_str(r#"{"op": "fill_holes", "cell_ids": [3]}"#).unwrap();
    assert_eq!(op, MenuOp { op: MenuOpKind::FillHoles, cell_ids: vec![3], iterations: 1, sigma: 1.0, max_hole_size: None, min_size: 50 });
    let op: MenuOp = serde_json::from_str(r#"{"op": "clean_small", "min_size": 9, "max_hole_size": 4, "iterations": 2, "sigma": 3}"#).unwrap();
    assert_eq!((op.op, op.min_size, op.max_hole_size, op.iterations, op.sigma), (MenuOpKind::CleanSmall, 9, Some(4), 2, 3.0));
    assert!(serde_json::from_str::<MenuOp>(r#"{"op": "sharpen"}"#).is_err());
}

#[test]
fn a_path_through_a_junction_in_the_staged_dir_is_rejected() {
    let _g = serial();
    let f = fixture(&four_cells());
    let elsewhere = tempfile::Builder::new().prefix("cq junction target ").tempdir().unwrap();
    let real = elsewhere.path().join("result.npy");
    write_mask(&real, &four_cells().dilated(&[]));
    let junction = f.engine.staged.join("hop");
    let made = std::process::Command::new("cmd").args(["/C", "mklink", "/J"]).arg(&junction).arg(elsewhere.path()).output().unwrap();
    assert!(made.status.success(), "mklink /J: {}", String::from_utf8_lossy(&made.stdout));
    let through = junction.join("result.npy");
    assert!(through.is_file());
    f.on_engine(move |_, _| Ok(Staged { staged_path: through.clone() }));
    let err = f.run(MenuOpKind::Dilate, &[]).unwrap_err();
    assert!(matches!(&err, EditorError::Invalid(m) if m.contains("outside the staged directory")), "{err:?}");
    assert!(real.exists(), "never deleted");
    assert_eq!(f.labels(), four_cells());
    // Remove the junction itself, not what it points at (the tempdir cleanup would follow it otherwise).
    std::fs::remove_dir(&junction).unwrap();
}

#[test]
fn a_crash_after_the_operation_recovers_it_as_one_undoable_edit() {
    let _g = serial();
    let before = spread_cells();
    let f = fixture_opts(&before, true, true);
    f.engine_dilates();
    f.run(MenuOpKind::Dilate, &[]).unwrap();
    let after = f.labels();
    assert_eq!(after, before.dilated(&[]));
    assert_eq!(read_mask(&f.mask), before, "nothing was saved");
    // The crash: the app goes away with the edit only in its journal.
    let Fixture { host, engine, handle: _, mask, _dir } = f;
    drop(host);
    let sink: EventSink = Arc::new(|_, _| {});
    let host = EditorHost::new(Arc::clone(&engine) as Arc<dyn EngineApi>, Arc::new(MemBudget::new(1 << 30)), sink);
    let info = host.open(request()).unwrap();
    assert_eq!(info.recovered_edits, 1, "the whole operation is one recovered action");
    assert_eq!(info.journal_notice, None);
    let f = Fixture { host, engine, mask, handle: info.handle, _dir };
    f.host.store(f.handle).unwrap().stats.wait_ready().unwrap();
    assert_eq!(f.labels(), after);
    assert_eq!(f.undo_len(), 1);
    f.host.undo(f.handle).unwrap();
    assert_eq!(f.labels(), before, "one undo takes the recovered operation back");
}

/// `cargo test --release --test editor_menu_ops perf_whole_image_op -- --ignored --nocapture`
/// with `CQ_PERF_SIDE=16384` (default 4096): a whole-image result applied to a large mask, timed.
/// The engine's own time is not in it (the staged file is made here, a pixel loop).
#[test]
#[ignore = "a perf measurement, not a check"]
fn perf_whole_image_op() {
    let _g = serial();
    let side: u32 = std::env::var("CQ_PERF_SIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    // Discs of radius 40 on a 100 px grid; the "operation" grows every cell by one pixel in x (a shift of the boundary).
    let mut before = Labels::new(side, side);
    let mut id = 0u32;
    for cy in (50..side).step_by(100) {
        for cx in (50..side).step_by(100) {
            id += 1;
            for y in cy.saturating_sub(40)..(cy + 40).min(side) {
                for x in cx.saturating_sub(40)..(cx + 40).min(side) {
                    if (x as i64 - cx as i64).pow(2) + (y as i64 - cy as i64).pow(2) <= 1600 {
                        before.px[(y * side + x) as usize] = id % 60_000 + 1;
                    }
                }
            }
        }
    }
    let after = before.dilated(&[]);
    let f = fixture(&before);
    f.on_engine(move |e, _| Ok(e.stage(&after)));
    let started = std::time::Instant::now();
    let result = f.run(MenuOpKind::Dilate, &[]).unwrap();
    let took = started.elapsed();
    let stats = f.host.mem_stats();
    eprintln!(
        "{side}x{side}: {} cells changed, {} diffs, {:.1} s; label bytes {} MB, dirty {} MB, patches {} (resync {})",
        result.meta.changed.len(),
        f.host.store(f.handle).unwrap().history().last_undo().unwrap().diffs.len(),
        took.as_secs_f64(),
        stats.label_bytes >> 20,
        stats.dirty_bytes >> 20,
        result.patches.len(),
        result.meta.resync
    );
}

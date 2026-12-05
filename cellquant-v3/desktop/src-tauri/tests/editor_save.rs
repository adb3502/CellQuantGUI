//! Saving: the temp `.npy` a save writes, the engine commit, autosave and its
//! retries, conflicts (overwrite or discard), closing with unsaved edits, and
//! reads during the commit window. Driven through `EditorHost` with a fake
//! engine whose commit does what the real one does to the file (a checked
//! fingerprint, then a replace), and a clock the tests move by hand.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cellquant_desktop_lib::editor::engine_api::{CommitRequest, Committed, EngineApi, Fingerprint, Prepared};
use cellquant_desktop_lib::editor::labels::{fingerprint_of, MemBudget};
use cellquant_desktop_lib::editor::npy::LabelDtype;
use cellquant_desktop_lib::editor::ops::EditOp;
use cellquant_desktop_lib::editor::save::{
    output_dtype, retry_delay, tmp_path, write_npy, Clock, SaveState, CANNOT_KEEP, SAVE_EVENT,
};
use cellquant_desktop_lib::editor::{EditorError, EditorHost, EventSink, MaskKind, OpenRequest, TileReq, CELLS_EVENT};

const T: u32 = 512;
const CHANGED_OUTSIDE: &str = "The mask was changed outside the editor since it was opened";

// ── files ────────────────────────────────────────────────

fn spaced_dir(prefix: &str) -> tempfile::TempDir {
    tempfile::Builder::new().prefix(prefix).tempdir().expect("create temp dir")
}

/// A `.npy` (v1.0) built by hand from the format spec.
fn npy_bytes(descr: &str, fortran: bool, h: usize, w: usize, data: &[u8]) -> Vec<u8> {
    let order = if fortran { "True" } else { "False" };
    let dict = format!("{{'descr': '{descr}', 'fortran_order': {order}, 'shape': ({h}, {w}), }}");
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

/// The labels, row-major `w`×`h`.
#[derive(Clone, PartialEq, Eq)]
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

    fn merge(&mut self, ids: &[u32]) {
        let target = *ids.iter().min().unwrap();
        self.px.iter_mut().filter(|v| ids.contains(&**v)).for_each(|v| *v = target);
    }

    fn ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self.px.iter().copied().filter(|&v| v != 0).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

/// Write `labels` as a mask of dtype `descr`, C order unless `fortran`.
fn write_mask_as(path: &Path, descr: &str, fortran: bool, labels: &Labels) {
    let order: Vec<u32> = if fortran {
        (0..labels.w).flat_map(|x| (0..labels.h).map(move |y| (x, y))).map(|(x, y)| labels.px[(y * labels.w + x) as usize]).collect()
    } else {
        labels.px.clone()
    };
    let mut data = Vec::new();
    for v in order {
        match descr {
            "<u2" => data.extend(u16::try_from(v).unwrap().to_le_bytes()),
            "<i4" => data.extend(i32::try_from(v).unwrap().to_le_bytes()),
            "<u4" => data.extend(v.to_le_bytes()),
            "<i8" => data.extend((v as i64).to_le_bytes()),
            other => panic!("no encoder for {other}"),
        }
    }
    std::fs::write(path, npy_bytes(descr, fortran, labels.h as usize, labels.w as usize, &data)).unwrap();
}

fn write_mask(path: &Path, labels: &Labels) {
    write_mask_as(path, "<u2", false, labels);
}

/// Replace the mask the way a re-segmentation does: other labels, a new mtime.
fn rewrite(path: &Path, labels: &Labels) {
    std::thread::sleep(Duration::from_millis(20));
    write_mask(path, labels);
}

/// What `np.load` gives for `path`: `(dtype str, labels)`.
fn python_load(path: &Path) -> (String, Labels) {
    let python = match std::env::var_os("CELLQUANT_TEST_PYTHON") {
        Some(p) if !p.is_empty() => PathBuf::from(p),
        _ => panic!("CELLQUANT_TEST_PYTHON is not set: point it at a Python 3 interpreter"),
    };
    let raw = path.with_extension("raw-u32");
    let script = "import sys, numpy as np\n\
                  a = np.load(sys.argv[1])\n\
                  assert a.ndim == 2 and a.flags.c_contiguous\n\
                  a.astype('<u4').tofile(sys.argv[2])\n\
                  print(a.dtype.str, a.shape[1], a.shape[0])";
    let out = std::process::Command::new(python).args(["-c", script]).arg(path).arg(&raw).output().unwrap();
    assert!(out.status.success(), "np.load failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    let mut parts = text.split_whitespace();
    let dtype = parts.next().unwrap().to_string();
    let (w, h): (u32, u32) = (parts.next().unwrap().parse().unwrap(), parts.next().unwrap().parse().unwrap());
    let bytes = std::fs::read(&raw).unwrap();
    std::fs::remove_file(&raw).unwrap();
    let px = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    (dtype, Labels { w, h, px })
}

/// No save temp file is left beside `mask`.
fn no_tmp(mask: &Path) -> bool {
    let name = mask.file_name().unwrap().to_str().unwrap();
    !std::fs::read_dir(mask.parent().unwrap())
        .unwrap()
        .any(|e| e.unwrap().file_name().to_str().is_some_and(|n| n.starts_with(&format!(".{name}.cq-")) && n.ends_with(".tmp")))
}

/// Every file under `dir` with its size.
fn files(dir: &Path) -> BTreeMap<PathBuf, u64> {
    std::fs::read_dir(dir).unwrap().map(|e| e.unwrap()).map(|e| (e.path(), e.metadata().unwrap().len())).collect()
}

// ── the fake engine and clock ────────────────────────────

type CommitFn = dyn Fn(&CommitRequest) -> Result<Committed, EditorError> + Send + Sync;

struct Engine {
    mask: PathBuf,
    /// The per-user staged folder `prepare` names (base copies go there).
    staged: PathBuf,
    size: (u32, u32),
    editable: bool,
    /// What the next commits do; the default is [`engine_commit`].
    commit: Mutex<Option<Arc<CommitFn>>>,
    commits: AtomicUsize,
    requests: Mutex<Vec<CommitRequest>>,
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
            login: "tester".into(),
            mask_path: self.mask.clone(),
            mask_exists: self.mask.exists(),
            mask_fingerprint: fingerprint_of(&self.mask).unwrap(),
            journal_path: None,
            roiset_path: None,
            fiji_image_path: None,
            staged_dir: self.staged.clone(),
            channels: Vec::new(),
        })
    }

    fn commit(&self, req: &CommitRequest) -> Result<Committed, EditorError> {
        self.commits.fetch_add(1, Ordering::SeqCst);
        self.requests.lock().unwrap().push(req.clone());
        let custom = self.commit.lock().unwrap().clone();
        match custom {
            Some(f) => f(req),
            None => engine_commit(&self.mask, req),
        }
    }
}

/// What the engine does: refuse a mask that is not `base_fingerprint` any
/// more (unless forced), then replace it with the temp file.
fn engine_commit(mask: &Path, req: &CommitRequest) -> Result<Committed, EditorError> {
    let prefix = format!(".{}.cq-{}-", mask.file_name().unwrap().to_str().unwrap(), std::process::id());
    let random = req.tmp_name.strip_prefix(&prefix).and_then(|r| r.strip_suffix(".tmp")).expect("the editor's temp name");
    assert!(random.len() == 16 && random.bytes().all(|b| b.is_ascii_hexdigit()), "{}", req.tmp_name);
    let tmp = mask.with_file_name(&req.tmp_name);
    assert!(tmp.is_file(), "the temp file was written before the commit");
    if !req.force && fingerprint_of(mask).unwrap() != req.base_fingerprint {
        return Err(EditorError::Conflict(CHANGED_OUTSIDE.into()));
    }
    std::fs::rename(&tmp, mask).unwrap(); // MoveFileEx with REPLACE_EXISTING, like os.replace
    Ok(Committed { fingerprint: fingerprint_of(mask).unwrap().unwrap(), n_cells: 0, saved_at: "2026-12-02T10:00:00+00:00".into() })
}

struct ManualClock(Mutex<Instant>);

impl ManualClock {
    fn advance(&self, d: Duration) {
        *self.0.lock().unwrap() += d;
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Instant {
        *self.0.lock().unwrap()
    }
}

struct Fixture {
    host: EditorHost,
    engine: Arc<Engine>,
    clock: Arc<ManualClock>,
    events: Arc<Mutex<Vec<(String, serde_json::Value)>>>,
    mask: PathBuf,
    handle: u32,
    _dir: tempfile::TempDir,
}

fn request(preview: bool) -> OpenRequest {
    OpenRequest { session_id: "s 1".into(), condition: "c1".into(), base_name: "A1".into(), kind: MaskKind::Cell, preview }
}

/// A host over `labels` written as `A1_masks.npy` (`descr`), opened, its cell index ready.
fn fixture_with(prefix: &str, descr: &str, labels: &Labels, editable: bool) -> Fixture {
    fixture_opts(prefix, descr, labels, editable, true)
}

/// `copies: false` names a staged folder that cannot be made (under the
/// mask file), so the store never has a base copy.
fn fixture_opts(prefix: &str, descr: &str, labels: &Labels, editable: bool, copies: bool) -> Fixture {
    let dir = spaced_dir(prefix);
    let mask = dir.path().join("A1_masks.npy");
    write_mask_as(&mask, descr, false, labels);
    let engine = Arc::new(Engine {
        mask: mask.clone(),
        staged: if copies { dir.path().join("staged") } else { mask.join("no copies") },
        size: (labels.w, labels.h),
        editable,
        commit: Mutex::default(),
        commits: AtomicUsize::new(0),
        requests: Mutex::default(),
    });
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
    let handle = host.open(request(false)).unwrap().handle;
    host.store(handle).unwrap().stats.wait_ready().unwrap();
    Fixture { host, engine, clock, events, mask, handle, _dir: dir }
}

fn fixture(prefix: &str, labels: &Labels) -> Fixture {
    fixture_with(prefix, "<u2", labels, true)
}

fn fixture_without_copy(prefix: &str, labels: &Labels) -> Fixture {
    fixture_opts(prefix, "<u2", labels, true, false)
}

impl Fixture {
    fn delete(&self, id: u32) {
        let r = self.host.edit(self.handle, &EditOp::Delete { ids: vec![id] }).unwrap();
        assert!(r.meta.edit_id > 0, "deleted {id}");
    }

    fn set_commit(&self, f: impl Fn(&CommitRequest) -> Result<Committed, EditorError> + Send + Sync + 'static) {
        *self.engine.commit.lock().unwrap() = Some(Arc::new(f));
    }

    fn commits(&self) -> usize {
        self.engine.commits.load(Ordering::SeqCst)
    }

    /// The save states reported so far, in order.
    fn states(&self) -> Vec<String> {
        self.events
            .lock()
            .unwrap()
            .iter()
            .filter(|(name, e)| name == SAVE_EVENT && e.get("progress").is_none())
            .map(|(_, e)| e["state"].as_str().unwrap().to_string())
            .collect()
    }

    /// The progress (percent written) of the saving events, in order.
    fn progress(&self) -> Vec<u64> {
        self.events
            .lock()
            .unwrap()
            .iter()
            .filter(|(name, e)| name == SAVE_EVENT && e.get("progress").is_some())
            .inspect(|(_, e)| assert_eq!(e["state"], "saving"))
            .map(|(_, e)| e["progress"].as_u64().unwrap())
            .collect()
    }

    fn last_save_event(&self) -> serde_json::Value {
        self.events.lock().unwrap().iter().rev().find(|(name, _)| name == SAVE_EVENT).unwrap().1.clone()
    }

    fn clear_events(&self) {
        self.events.lock().unwrap().clear();
    }

    /// The store's level-0 labels, read through the store.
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

    fn on_disk(&self) -> Labels {
        python_load(&self.mask).1
    }

    fn dirty(&self) -> bool {
        self.host.store(self.handle).unwrap().is_dirty()
    }

    fn tick_at(&self, after: Duration) -> usize {
        self.clock.advance(after);
        self.host.autosave_tick()
    }
}

/// Four cells over three tiles of a 1100×600 image: 1 in (0, 0), 2 across
/// (0, 0) and (1, 0), 3 in (2, 1), 4 in (1, 1).
fn four_cells() -> Labels {
    Labels::new(1100, 600)
        .rect((10, 10, 60, 60), 1)
        .rect((480, 100, 560, 160), 2)
        .rect((1030, 540, 1090, 590), 3)
        .rect((600, 520, 700, 580), 4)
}

// ── the temp file ────────────────────────────────────────

#[test]
fn written_npy_loads_in_python_with_source_dtype() {
    for (descr, fortran) in [("<u2", false), ("<i4", false), ("<i8", false), ("<i4", true)] {
        let mut model = four_cells().rect((100, 300, 140, 340), 70);
        let dir = spaced_dir("cq save dtype ");
        let mask = dir.path().join("A1_masks.npy");
        write_mask_as(&mask, descr, fortran, &model);
        let engine = Arc::new(Engine {
            mask: mask.clone(),
            staged: mask.parent().unwrap().join("staged"),
            size: (1100, 600),
            editable: true,
            commit: Mutex::default(),
            commits: AtomicUsize::new(0),
            requests: Mutex::default(),
        });
        let host = EditorHost::new(engine, Arc::new(MemBudget::new(1 << 30)), Arc::new(|_: &str, _| {}));
        let h = host.open(request(false)).unwrap().handle;
        host.store(h).unwrap().stats.wait_ready().unwrap();
        // One tile resident and edited, one resident and clean, the rest only on disk.
        host.edit(h, &EditOp::Delete { ids: vec![1] }).unwrap();
        host.tiles(h, &[TileReq { layer: 0, level: 0, tx: 2, ty: 1 }]).unwrap();
        model.delete(1);

        let snapshot = host.snapshot(h).unwrap();
        assert!(snapshot.tiles.iter().any(|t| t.is_none()), "some tiles come from the file");
        let tmp = tmp_path(&mask);
        write_npy(&snapshot, &tmp).unwrap();
        host.abort_save(h).unwrap();
        let (dtype, written) = python_load(&tmp);
        assert_eq!(dtype, descr, "{descr} fortran={fortran}");
        assert!(written == model, "{descr} fortran={fortran}: np.load equals the store");
        let bytes = std::fs::read(&tmp).unwrap();
        let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!((10 + header_len) % 64, 0, "the data starts on a 64-byte boundary");
    }
}

#[test]
fn u16_source_widens_when_new_id_exceeds_65535() {
    // Delete and merge make no new ids, so no edit can widen a mask yet
    // (drawing a cell can, in Task 7): the rule itself is pinned here.
    assert_eq!(output_dtype(Some(LabelDtype::U16), 65_535), LabelDtype::U16);
    assert_eq!(output_dtype(Some(LabelDtype::U16), 65_536), LabelDtype::I32);
    assert_eq!(output_dtype(Some(LabelDtype::U8), 256), LabelDtype::I32);
    assert_eq!(output_dtype(Some(LabelDtype::I16), 32_768), LabelDtype::I32);
    assert_eq!(output_dtype(Some(LabelDtype::I32), i32::MAX as u32), LabelDtype::I32);
    assert_eq!(output_dtype(Some(LabelDtype::I32), i32::MAX as u32 + 1), LabelDtype::U32);
    assert_eq!(output_dtype(Some(LabelDtype::U16), 3_000_000_000), LabelDtype::U32);
    assert_eq!(output_dtype(Some(LabelDtype::I64), u32::MAX), LabelDtype::I64);
    // A store that started empty.
    assert_eq!(output_dtype(None, 0), LabelDtype::I32);
    assert_eq!(output_dtype(None, u32::MAX), LabelDtype::U32);
}

#[test]
fn a_store_opened_without_a_file_saves_an_i4_mask() {
    let dir = spaced_dir("cq save empty ");
    let mask = dir.path().join("A1_nuclear_masks.npy");
    let engine = Arc::new(Engine {
        mask: mask.clone(),
        staged: mask.parent().unwrap().join("staged"),
        size: (700, 300),
        editable: true,
        commit: Mutex::default(),
        commits: AtomicUsize::new(0),
        requests: Mutex::default(),
    });
    let host = EditorHost::new(engine.clone(), Arc::new(MemBudget::new(1 << 30)), Arc::new(|_: &str, _| {}));
    let h = host.open(request(false)).unwrap().handle;
    let snapshot = host.snapshot(h).unwrap();
    assert_eq!((snapshot.dtype, snapshot.base), (None, None));
    let tmp = tmp_path(&mask);
    write_npy(&snapshot, &tmp).unwrap();
    host.abort_save(h).unwrap();
    let (dtype, written) = python_load(&tmp);
    assert_eq!(dtype, "<i4");
    assert!(written == Labels::new(700, 300));
}

#[test]
fn save_during_edit_writes_a_consistent_snapshot() {
    let mut model = four_cells();
    let f = fixture("cq save during ", &model);
    f.delete(1); // tile (0, 0)
    f.delete(3); // tile (2, 1)
    let mut saved = model.clone();
    saved.delete(1);
    saved.delete(3);

    // While the engine commits, the person deletes 2 (in a tile the save
    // wrote) and 4 (in another): edits go on during a save.
    let host = f.host.clone();
    let (handle, mask) = (f.handle, f.mask.clone());
    f.set_commit(move |req| {
        let r = host.edit(handle, &EditOp::Delete { ids: vec![2, 4] }).unwrap();
        assert!(r.meta.dirty && r.meta.edit_id > 0);
        engine_commit(&mask, req)
    });
    let status = f.host.save(f.handle).unwrap();
    assert_eq!(status.state, SaveState::Dirty, "2 and 4 are not in the file");
    assert!(f.on_disk() == saved, "the file is exactly the snapshot");
    assert_eq!(status.fingerprint, fingerprint_of(&f.mask).unwrap());
    model.delete(1);
    model.delete(3);
    model.delete(2);
    model.delete(4);
    assert!(f.labels() == model, "nothing done during the save was lost");
    assert!(f.dirty());

    // The next save writes the rest.
    *f.engine.commit.lock().unwrap() = None;
    assert_eq!(f.host.save(f.handle).unwrap().state, SaveState::Saved);
    assert!(f.on_disk() == model && !f.dirty());
    assert_eq!(f.host.mem_stats().dirty_bytes, 0);
    assert!(no_tmp(&f.mask));
}

// ── autosave, retries, conflicts ─────────────────────────

#[test]
fn a_save_reports_how_much_of_the_file_is_written() {
    // 1100 x 1100: three rows of tiles, so 33 %, 66 % and 100 % (written; the commit follows).
    let mut model = Labels::new(1100, 1100);
    for (k, y) in [10u32, 600, 1050].into_iter().enumerate() {
        model = model.rect((10, y, 40, y + 30), k as u32 + 1);
    }
    let f = fixture("cq save progress ", &model);
    f.delete(1);
    f.host.save(f.handle).unwrap();
    assert_eq!(f.progress(), [33, 66, 100]);
    assert_eq!(f.states(), ["dirty", "saving", "saved"]);
    // The saved event carries no progress: the indicator says "Saved".
    assert!(f.last_save_event().get("progress").is_none());
}

#[test]
fn autosave_after_two_seconds_idle() {
    let mut model = four_cells();
    let f = fixture("cq save idle ", &model);
    f.delete(1);
    assert_eq!(f.states(), ["dirty"]);
    assert_eq!(f.tick_at(Duration::from_millis(1500)), 0);
    f.delete(2); // another edit restarts the wait
    assert_eq!(f.tick_at(Duration::from_millis(1900)), 0, "1.9 s after the last edit");
    assert_eq!(f.commits(), 0);
    assert_eq!(f.tick_at(Duration::from_millis(100)), 1, "2 s after the last edit");
    assert_eq!(f.commits(), 1);
    assert_eq!(f.states(), ["dirty", "saving", "saved"]);
    model.delete(1);
    model.delete(2);
    assert!(f.on_disk() == model && !f.dirty());
    assert!(f.last_save_event()["saved_at"].is_string());
    assert_eq!(f.tick_at(Duration::from_secs(10)), 0, "nothing more to save");
    assert_eq!(f.host.next_autosave(), None);
}

#[test]
fn undoing_back_to_the_file_cancels_the_autosave() {
    let f = fixture("cq save undo ", &four_cells());
    f.delete(1);
    f.host.undo(f.handle).unwrap();
    assert_eq!(f.states(), ["dirty", "clean"]);
    assert_eq!(f.tick_at(Duration::from_secs(5)), 0);
    assert_eq!(f.commits(), 0);
}

#[test]
fn failed_commit_keeps_dirty_and_retries() {
    let mut model = four_cells();
    let f = fixture("cq save retry ", &model);
    let failures = Arc::new(AtomicUsize::new(1));
    let (mask, left) = (f.mask.clone(), Arc::clone(&failures));
    f.set_commit(move |req| {
        if left.load(Ordering::SeqCst) > 0 {
            left.fetch_sub(1, Ordering::SeqCst);
            return Err(EditorError::EngineUnavailable("the engine did not answer".into()));
        }
        engine_commit(&mask, req)
    });
    f.delete(1);
    assert_eq!(f.tick_at(Duration::from_secs(2)), 1);
    let event = f.last_save_event();
    assert_eq!((event["state"].as_str(), event["message"].as_str()), (Some("error"), Some("the engine did not answer")));
    assert!(f.dirty() && no_tmp(&f.mask), "kept dirty; the temp file removed");
    assert!(f.on_disk() == model);

    // Retried 2 s later, not before.
    assert_eq!(f.tick_at(Duration::from_millis(1900)), 0);
    assert_eq!(f.tick_at(Duration::from_millis(100)), 1);
    assert_eq!(f.commits(), 2);
    model.delete(1);
    assert!(f.on_disk() == model && !f.dirty());
    assert_eq!(f.states(), ["dirty", "saving", "error", "saving", "saved"]);

    // The delays double up to a minute.
    let delays: Vec<u64> = (1..=8).map(|n| retry_delay(n).as_secs()).collect();
    assert_eq!(delays, [2, 4, 8, 16, 32, 60, 60, 60]);
}

#[test]
fn retries_back_off_while_the_engine_stays_down() {
    let f = fixture("cq save backoff ", &four_cells());
    f.set_commit(|_| Err(EditorError::EngineUnavailable("the engine is not running".into())));
    f.delete(1);
    let mut at = Vec::new();
    let mut elapsed = 0u64;
    for _ in 0..200 {
        elapsed += 1;
        if f.tick_at(Duration::from_secs(1)) > 0 {
            at.push(elapsed);
        }
    }
    // First save 2 s after the edit, then +2, +4, +8, +16, +32, +60, +60.
    assert_eq!(&at[..8], [2, 4, 8, 16, 32, 64, 124, 184]);
    assert!(f.dirty());
}

#[test]
fn conflict_stops_retries_and_reports() {
    let model = four_cells();
    let f = fixture_without_copy("cq save conflict ", &model);
    f.delete(1);
    let mut other = model.clone();
    other.merge(&[2, 4]);
    rewrite(&f.mask, &other);
    // A tile the store never read, and no copy of the base: the write itself notices the change.
    assert_eq!(f.tick_at(Duration::from_secs(2)), 1);
    assert_eq!(f.commits(), 0, "the temp file could not be built, so nothing was committed");
    let event = f.last_save_event();
    assert_eq!(event["state"], "conflict");
    assert!(no_tmp(&f.mask));

    // Every tile resident: the engine's 409 says it.
    let g = fixture("cq save conflict 409 ", &model);
    let all: Vec<TileReq> = (0..2).flat_map(|ty| (0..3).map(move |tx| TileReq { layer: 0, level: 0, tx, ty })).collect();
    g.host.tiles(g.handle, &all).unwrap();
    g.delete(1);
    rewrite(&g.mask, &other);
    assert_eq!(g.tick_at(Duration::from_secs(2)), 1);
    assert_eq!(g.commits(), 1);
    let event = g.last_save_event();
    assert_eq!((event["state"].as_str(), event["message"].as_str()), (Some("conflict"), Some(CHANGED_OUTSIDE)));
    assert!(g.on_disk() == other, "the other side is kept");
    assert!(no_tmp(&g.mask));

    // No further calls: not by autosave, not by more edits, not by Ctrl+S.
    for _ in 0..5 {
        assert_eq!(g.tick_at(Duration::from_secs(60)), 0);
    }
    // An edit is refused while the conflict waits for the person.
    assert!(matches!(g.host.edit(g.handle, &EditOp::Delete { ids: vec![2] }), Err(EditorError::ViewOnly(_))));
    assert_eq!(g.tick_at(Duration::from_secs(60)), 0);
    assert!(matches!(g.host.save(g.handle), Err(EditorError::Conflict(_))));
    assert_eq!(g.commits(), 1);
    assert_eq!(g.last_save_event()["state"], "conflict");
    assert!(g.host.has_unsaved());
    let report = g.host.flush_all();
    assert_eq!(report.saved, 0);
    assert_eq!(report.failed, vec![format!("c1/A1 (cell): {CHANGED_OUTSIDE}")]);
    assert_eq!(g.commits(), 1);
}

/// A conflict with every tile of `model` in memory, so the store holds all
/// of the person's labels: `f` is in conflict with `other` on disk.
fn conflicted(prefix: &str, model: &Labels, other: &Labels) -> Fixture {
    let f = fixture(prefix, model);
    let all: Vec<TileReq> = (0..2).flat_map(|ty| (0..3).map(move |tx| TileReq { layer: 0, level: 0, tx, ty })).collect();
    f.host.tiles(f.handle, &all).unwrap();
    f.delete(1);
    f.delete(3);
    rewrite(&f.mask, other);
    assert!(f.host.save(f.handle).is_err());
    assert_eq!(f.last_save_event()["state"], "conflict");
    f
}

#[test]
fn overwrite_keeps_history_with_new_base() {
    let model = four_cells();
    let mut other = model.clone();
    other.merge(&[2, 4]);
    let f = conflicted("cq save overwrite ", &model, &other);
    let mut mine = model.clone();
    mine.delete(1);
    mine.delete(3);

    let status = f.host.resolve_conflict(f.handle, "overwrite").unwrap();
    assert_eq!(status.state, SaveState::Saved);
    assert!(f.engine.requests.lock().unwrap().last().unwrap().force);
    assert!(f.on_disk() == mine, "the person's labels replaced the other side");
    let fp = fingerprint_of(&f.mask).unwrap();
    assert_eq!(status.fingerprint, fp);
    let store = f.host.store(f.handle).unwrap();
    assert_eq!(store.history().base, fp, "the history's base is the new file");
    assert_eq!(store.labels.fingerprint(), fp);
    drop(store);

    // The history is kept: undo brings 3 back, and autosave works again.
    let undo = f.host.undo(f.handle).unwrap();
    assert!(undo.meta.edit_id > 0 && undo.meta.dirty);
    assert_eq!(f.tick_at(Duration::from_secs(2)), 1);
    let mut undone = mine.clone();
    undone = undone.rect((1030, 540, 1090, 590), 3);
    assert!(f.on_disk() == undone && !f.dirty());
}

#[test]
fn overwrite_refuses_when_the_edits_were_made_on_tiles_that_are_gone() {
    let model = four_cells();
    let f = fixture_without_copy("cq save overwrite gone ", &model);
    f.delete(1); // reads tile (0, 0) only: the others exist only in the old file
    let mut other = model.clone();
    other.merge(&[2, 4]);
    rewrite(&f.mask, &other);
    assert!(f.host.save(f.handle).is_err());

    let refused = f.host.resolve_conflict(f.handle, "overwrite");
    assert_eq!(refused.err(), Some(EditorError::Conflict(CANNOT_KEEP.into())));
    assert!(f.on_disk() == other, "nothing was written");
    assert!(no_tmp(&f.mask));
    assert_eq!(f.last_save_event()["message"], CANNOT_KEEP);
    assert!(f.dirty(), "the edits are still there to discard");
}

#[test]
fn discard_clears_history_and_reloads() {
    let model = four_cells();
    let mut other = model.clone();
    other.merge(&[2, 4]);
    other.delete(3);
    let f = conflicted("cq save discard ", &model, &other);
    f.clear_events();

    let status = f.host.resolve_conflict(f.handle, "discard").unwrap();
    assert_eq!(status.state, SaveState::Clean);
    assert_eq!(status.fingerprint, fingerprint_of(&f.mask).unwrap());
    assert!(f.labels() == other, "labels == disk");
    assert!(!f.dirty());
    assert_eq!(f.host.mem_stats().dirty_bytes, 0);
    assert!(f.host.store(f.handle).unwrap().labels.dirty_tiles().is_empty());
    assert_eq!(f.host.undo(f.handle).unwrap().meta.edit_id, 0, "nothing to undo");
    assert_eq!(f.host.redo(f.handle).unwrap().meta.edit_id, 0, "nothing to redo");
    assert_eq!(f.host.store(f.handle).unwrap().history().base, fingerprint_of(&f.mask).unwrap());

    // The cell index is rebuilt from the file, and announced.
    f.host.store(f.handle).unwrap().stats.wait_ready().unwrap();
    let cells = f.host.cells(f.handle).unwrap();
    assert!(cells.ready);
    assert_eq!(cells.cells.iter().map(|c| c.id).collect::<Vec<_>>(), other.ids());
    assert_eq!(cells.max_id, 2);
    let announced = || f.events.lock().unwrap().iter().any(|(name, e)| name == CELLS_EVENT && e["handle"] == f.handle && e["ready"] == true);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !announced() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(announced(), "editor://cells fired for the rescan");
    assert_eq!(f.last_save_event()["state"], "clean");

    // Edits and saves work again, on the new file.
    f.delete(1);
    assert_eq!(f.tick_at(Duration::from_secs(2)), 1);
    let mut next = other.clone();
    next.delete(1);
    assert!(f.on_disk() == next);
}

// ── closing ──────────────────────────────────────────────

#[test]
fn close_returns_immediately_and_dirty_store_saves_later() {
    let mut model = four_cells();
    let f = fixture("cq save close ", &model);
    f.delete(2);
    let started = Instant::now();
    f.host.close(f.handle).unwrap();
    assert!(started.elapsed() < Duration::from_millis(500));
    assert_eq!(f.commits(), 0, "close does not save on its own thread");
    assert!(f.host.store(f.handle).is_ok(), "kept alive with its edits");
    assert!(f.host.has_unsaved());

    // Leaving an image saves at once, not 2 s later.
    assert_eq!(f.tick_at(Duration::ZERO), 1);
    model.delete(2);
    assert!(f.on_disk() == model);
    assert!(f.host.store(f.handle).is_err(), "removed once saved");
    assert!(!f.host.has_unsaved());
    assert_eq!(f.host.mem_stats().open_stores, 0);
}

#[test]
fn a_closing_store_that_cannot_save_stays_until_it_can() {
    let mut model = four_cells();
    let f = fixture("cq save close retry ", &model);
    let down = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let (mask, engine_down) = (f.mask.clone(), Arc::clone(&down));
    f.set_commit(move |req| {
        if engine_down.load(Ordering::SeqCst) {
            return Err(EditorError::EngineUnavailable("the engine is not running".into()));
        }
        engine_commit(&mask, req)
    });
    f.delete(2);
    f.host.close(f.handle).unwrap();
    assert_eq!(f.tick_at(Duration::ZERO), 1);
    assert!(f.host.store(f.handle).is_ok() && f.host.has_unsaved());

    // Reopening meanwhile gets the same store, with the edit.
    assert_eq!(f.host.open(request(false)).unwrap().handle, f.handle);
    f.host.close(f.handle).unwrap();
    down.store(false, Ordering::SeqCst);
    let report = f.host.flush_all();
    assert_eq!((report.saved, report.failed.len()), (1, 0));
    model.delete(2);
    assert!(f.on_disk() == model);
    assert!(f.host.store(f.handle).is_err());
}

/// N1: a save in flight keeps the store, and when the person undoes
/// everything and leaves during the commit, the file, `dirty`, the base and
/// the history agree afterwards.
#[test]
fn undo_all_and_close_during_the_commit_window() {
    let original = four_cells();
    let f = fixture("cq save undo close ", &original);
    f.delete(2);
    let host = f.host.clone();
    let (handle, mask) = (f.handle, f.mask.clone());
    let once = Arc::new(AtomicUsize::new(0));
    f.set_commit(move |req| {
        if once.fetch_add(1, Ordering::SeqCst) == 0 {
            // During the commit: undo everything, then leave the image.
            let undo = host.undo(handle).unwrap();
            assert!(undo.meta.edit_id > 0 && !undo.meta.dirty);
            host.close(handle).unwrap();
            assert!(host.store(handle).is_ok(), "a save in flight keeps the store");
        }
        engine_commit(&mask, req)
    });
    f.host.save(f.handle).unwrap();

    // The file holds the delete the person undid; the store does not.
    let mut deleted = original.clone();
    deleted.delete(2);
    assert!(f.on_disk() == deleted);
    let store = f.host.store(f.handle).expect("still open: its labels differ from the file");
    assert!(store.is_dirty());
    let history = store.history();
    assert_eq!(history.base, fingerprint_of(&f.mask).unwrap());
    assert_eq!((history.undo_len(), history.redo_len()), (0, 1));
    drop(history);
    drop(store);
    assert!(f.labels() == original);

    // It saves the undo at once (it is closing), then goes.
    assert_eq!(f.tick_at(Duration::ZERO), 1);
    assert!(f.on_disk() == original);
    assert!(f.host.store(f.handle).is_err(), "removed once the file is its labels");

    // Reopening: the history still matches the file and can redo.
    let h2 = f.host.open(request(false)).unwrap().handle;
    f.host.store(h2).unwrap().stats.wait_ready().unwrap();
    assert!(!f.host.store(h2).unwrap().is_dirty());
    let redo = f.host.redo(h2).unwrap();
    assert_eq!((redo.meta.edit_id > 0, redo.meta.dirty, redo.meta.removed.clone()), (true, true, vec![2]));
}

// ── reads while the engine replaces the file ─────────────

/// Between the engine's replace and the rebase, the file is not the one the
/// store has: reads of tiles not in memory wait for the commit instead of
/// failing (no error flash, no lost frame), then read the committed file.
#[test]
fn reads_during_the_commit_window_wait_for_it() {
    let mut model = four_cells();
    let f = fixture("cq save window ", &model);
    f.delete(1); // tile (0, 0) only; (1, 1) and (2, 1) are not in memory
    model.delete(1);
    let host = f.host.clone();
    let (handle, mask) = (f.handle, f.mask.clone());
    let readers = Arc::new(Mutex::new(Vec::new()));
    let started = Arc::clone(&readers);
    f.set_commit(move |req| {
        let committed = engine_commit(&mask, req)?; // replaced: the store is not rebased yet
        for kind in 0..3 {
            let host = host.clone();
            started.lock().unwrap().push(std::thread::spawn(move || match kind {
                0 => host.tiles(handle, &[TileReq { layer: 0, level: 0, tx: 2, ty: 1 }]).map(|_| 0),
                1 => host.pick(handle, 1050, 560),
                _ => host.edit(handle, &EditOp::Delete { ids: vec![4] }).map(|r| r.meta.removed.len() as u32),
            }));
        }
        std::thread::sleep(Duration::from_millis(200));
        assert!(started.lock().unwrap().iter().all(|t| !t.is_finished()), "the reads wait for the commit");
        Ok(committed)
    });
    f.host.save(f.handle).unwrap();
    let results: Vec<_> = readers.lock().unwrap().drain(..).map(|t| t.join().unwrap()).collect();
    assert_eq!(results, vec![Ok(0), Ok(3), Ok(1)], "each read succeeded, from the committed file");
    assert!(f.on_disk() == model, "the file is the snapshot (1 deleted)");
    assert!(f.dirty(), "4 was deleted during the commit");

    // A change nobody committed is still a conflict (tile (0, 1) was never read).
    let mut other = model.clone();
    other.delete(3);
    rewrite(&f.mask, &other);
    assert_eq!(
        f.host.pick(f.handle, 100, 550).err(),
        Some(EditorError::Conflict("the mask file changed on disk".into()))
    );
    model.delete(4);
    let store = f.host.store(f.handle).unwrap();
    assert_eq!(store.labels.resident(1, 1).unwrap().ids[(560 - 512 + 1) * 514 + (650 - 512 + 1)], 0, "4 is deleted in memory");
}

// ── the rest ─────────────────────────────────────────────

#[test]
fn snapshot_waits_for_the_cell_scan() {
    let dir = spaced_dir("cq save scan ");
    let mask = dir.path().join("A1_masks.npy");
    const SIDE: u64 = 12_000;
    let header = npy_bytes("<i4", false, SIDE as usize, SIDE as usize, &[]);
    std::fs::write(&mask, &header).unwrap();
    let sparse = std::process::Command::new("fsutil").args(["sparse", "setflag"]).arg(&mask).output().unwrap();
    assert!(sparse.status.success());
    let file = OpenOptions::new().write(true).open(&mask).unwrap();
    file.set_len(header.len() as u64 + SIDE * SIDE * 4).unwrap();
    file.seek_write(&70_000i32.to_le_bytes(), header.len() as u64 + (SIDE * SIDE - 1) * 4).unwrap();
    drop(file);
    let engine = Arc::new(Engine {
        mask: mask.clone(),
        staged: mask.parent().unwrap().join("staged"),
        size: (SIDE as u32, SIDE as u32),
        editable: true,
        commit: Mutex::default(),
        commits: AtomicUsize::new(0),
        requests: Mutex::default(),
    });
    let host = EditorHost::new(engine, Arc::new(MemBudget::new(1 << 30)), Arc::new(|_: &str, _| {}));
    let info = host.open(request(false)).unwrap();
    assert!(!info.cells_ready);
    let snapshot = host.snapshot(info.handle).unwrap();
    assert_eq!(snapshot.max_id, 70_000, "never 0 because the scan was not done");
    assert_eq!(output_dtype(snapshot.dtype, snapshot.max_id), LabelDtype::I32);
    host.abort_save(info.handle).unwrap();
}

#[test]
fn stale_tmp_from_dead_pid_removed_on_open() {
    let dir = spaced_dir("cq save stale ");
    let mask = dir.path().join("A1_masks.npy");
    write_mask(&mask, &four_cells());
    // A process that has ended: its pid is dead.
    let mut child = std::process::Command::new("cmd").args(["/c", "exit"]).spawn().unwrap();
    let dead = child.id();
    child.wait().unwrap();
    // One that is running.
    let mut alive_child = std::process::Command::new("ping").args(["-n", "30", "127.0.0.1"]).stdout(std::process::Stdio::null()).spawn().unwrap();
    let name = |pid: u32| dir.path().join(format!(".A1_masks.npy.cq-{pid}-0123456789abcdef.tmp"));
    for path in [name(dead), name(alive_child.id()), name(std::process::id())] {
        std::fs::write(&path, b"partial").unwrap();
    }
    let unrelated = [
        dir.path().join(format!(".A2_masks.npy.cq-{dead}-0123456789abcdef.tmp")),
        dir.path().join(format!(".A1_masks.npy.cq-{dead}-0123456789abcdef.tmp.bak")),
        dir.path().join(format!(".A1_masks.npy.cq-{dead}-0123456789abcdeg.tmp")),
        dir.path().join(format!(".A1_masks.npy.cq-{dead}-0123.tmp")),
        dir.path().join(format!(".A1_masks.npy.cq-{dead}.tmp")),
        dir.path().join(".A1_masks.npy.cq-x1-0123456789abcdef.tmp"),
    ];
    for path in &unrelated {
        std::fs::write(path, b"other").unwrap();
    }
    let engine = Arc::new(Engine {
        mask: mask.clone(),
        staged: mask.parent().unwrap().join("staged"),
        size: (1100, 600),
        editable: true,
        commit: Mutex::default(),
        commits: AtomicUsize::new(0),
        requests: Mutex::default(),
    });
    let host = EditorHost::new(engine, Arc::new(MemBudget::new(1 << 30)), Arc::new(|_: &str, _| {}));

    // A preview touches nothing.
    let preview = host.open(request(true)).unwrap().handle;
    assert!(name(dead).exists());
    // Opening it for real cleans up.
    assert_eq!(host.open(request(false)).unwrap().handle, preview);
    assert!(!name(dead).exists(), "the dead process's temp file is gone");
    assert!(name(alive_child.id()).exists() && name(std::process::id()).exists(), "live processes' files stay");
    assert!(unrelated.iter().all(|p| p.exists()), "files that are not this mask's temp files stay");
    host.store(preview).unwrap().stats.wait_ready().unwrap(); // not left scanning a deleted folder
    let _ = alive_child.kill();
    let _ = alive_child.wait();
}

#[test]
fn view_only_store_never_writes_tmp() {
    let f = fixture_with("cq save view only ", "<u2", &four_cells(), false);
    let staged = f._dir.path().join("staged");
    let before = files(f._dir.path());
    assert!(matches!(f.host.edit(f.handle, &EditOp::Delete { ids: vec![1] }), Err(EditorError::ViewOnly(_))));
    assert!(matches!(f.host.save(f.handle), Err(EditorError::ViewOnly(_))));
    assert!(matches!(f.host.resolve_conflict(f.handle, "overwrite"), Err(EditorError::ViewOnly(_))));
    assert!(matches!(f.host.snapshot(f.handle), Err(EditorError::ViewOnly(_))));
    assert_eq!(f.host.flush_all().saved, 0);
    assert_eq!(f.tick_at(Duration::from_secs(60)), 0);
    assert!(!f.host.has_unsaved());
    assert_eq!(f.commits(), 0);
    assert_eq!(files(f._dir.path()), before, "nothing written beside the mask");
    assert!(!staged.exists() || std::fs::read_dir(&staged).unwrap().next().is_none(), "no base copy");
    assert_eq!(f.host.base_copy_path(f.handle), None);
}

#[test]
fn ctrl_s_saves_now_and_a_clean_store_has_nothing_to_save() {
    let mut model = four_cells();
    let f = fixture("cq save now ", &model);
    let status = f.host.save(f.handle).unwrap();
    assert_eq!((status.state, f.commits()), (SaveState::Clean, 0));
    f.delete(3);
    let status = f.host.save(f.handle).unwrap();
    assert_eq!(status.state, SaveState::Saved);
    assert_eq!(status.saved_at.as_deref(), Some("2026-12-02T10:00:00+00:00"));
    assert_eq!(f.commits(), 1);
    model.delete(3);
    assert!(f.on_disk() == model);
    let req = f.engine.requests.lock().unwrap()[0].clone();
    assert_eq!((req.session_id.as_str(), req.condition.as_str(), req.base_name.as_str(), req.kind, req.force), ("s 1", "c1", "A1", MaskKind::Cell, false));
    assert_eq!(f.tick_at(Duration::from_secs(5)), 0, "the autosave was covered");
    assert!(matches!(f.host.resolve_conflict(f.handle, "maybe"), Err(EditorError::Invalid(_))));
}

#[test]
fn the_saved_base_survives_close_and_reopen() {
    let mut model = four_cells();
    let f = fixture("cq save reopen ", &model);
    f.delete(1);
    f.host.save(f.handle).unwrap();
    f.host.close(f.handle).unwrap();
    assert!(f.host.store(f.handle).is_err(), "saved, so closed for good");
    let h2 = f.host.open(request(false)).unwrap().handle;
    f.host.store(h2).unwrap().stats.wait_ready().unwrap();
    assert!(!f.host.store(h2).unwrap().is_dirty());
    // The history was kept for the committed file: undo restores 1, as unsaved.
    let undo = f.host.undo(h2).unwrap();
    assert!(undo.meta.edit_id > 0 && undo.meta.dirty);
    model.delete(1);
    assert!(f.on_disk() == model);
    let base: Option<Fingerprint> = f.host.store(h2).unwrap().history().base;
    assert_eq!(base, fingerprint_of(&f.mask).unwrap());
}

// ── the base copy ────────────────────────────────────────

/// Wait until the store has a complete base copy; its path.
fn wait_base_copy(f: &Fixture) -> PathBuf {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(path) = f.host.base_copy_path(f.handle) {
            return path;
        }
        assert!(Instant::now() < deadline, "no base copy was made");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn staged_files(f: &Fixture) -> Vec<String> {
    let staged = f._dir.path().join("staged");
    let mut names: Vec<String> = match std::fs::read_dir(&staged) {
        Ok(entries) => entries.map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect(),
        Err(_) => Vec::new(),
    };
    names.sort();
    names
}

/// A real conflict (the file on disk replaced, not a fake 409): Overwrite
/// writes the person's full labels, the old base plus their edits, including
/// every tile the store never read. No seam cuts, nothing of the other file.
#[test]
fn overwrite_after_a_real_replace_writes_the_full_labels() {
    let model = four_cells();
    let f = fixture("cq save overwrite real ", &model);
    let original = std::fs::read(&f.mask).unwrap();
    f.delete(1); // reads tile (0, 0) only
    let copy = wait_base_copy(&f);
    assert!(copy.starts_with(f._dir.path().join("staged")), "in the staged folder, not the project");
    assert!(copy.file_name().unwrap().to_str().unwrap().starts_with(&format!("cq-base-{}-", std::process::id())));
    assert_eq!(std::fs::read(&copy).unwrap(), original, "an exact copy of the base file");

    // Re-segmented underneath: other ids, other shapes.
    let other = Labels::new(1100, 600).rect((10, 10, 60, 60), 9).rect((480, 100, 560, 160), 8).rect((900, 300, 1000, 400), 7);
    rewrite(&f.mask, &other);
    assert!(f.host.save(f.handle).is_err());
    assert_eq!(f.last_save_event()["state"], "conflict");
    assert_eq!(f.commits(), 1, "the copy let the temp file be built; the engine said 409");
    assert!(f.on_disk() == other);

    let status = f.host.resolve_conflict(f.handle, "overwrite").unwrap();
    assert_eq!(status.state, SaveState::Saved);
    let mut mine = model.clone();
    mine.delete(1);
    assert!(f.on_disk() == mine, "the old base plus the edit, everywhere");
    assert!(no_tmp(&f.mask));
    assert!(!copy.exists(), "the copy of the old base is deleted once the base moved");
}

#[test]
fn base_copy_removed_after_save_discard_and_close() {
    let model = four_cells();
    let f = fixture("cq save copy life ", &model);
    assert_eq!(f.host.base_copy_path(f.handle), None, "no copy before an edit");

    f.delete(1);
    let first = wait_base_copy(&f);
    f.host.save(f.handle).unwrap();
    assert!(!first.exists() && f.host.base_copy_path(f.handle).is_none(), "removed after a save");
    assert!(staged_files(&f).is_empty());

    f.delete(2);
    let second = wait_base_copy(&f);
    assert_ne!(second, first);
    // Its base is the file the save committed.
    assert_eq!(std::fs::read(&second).unwrap(), std::fs::read(&f.mask).unwrap());
    f.host.resolve_conflict(f.handle, "discard").unwrap();
    assert!(!second.exists() && f.host.base_copy_path(f.handle).is_none(), "removed after a discard");

    f.host.store(f.handle).unwrap().stats.wait_ready().unwrap();
    f.delete(3);
    let third = wait_base_copy(&f);
    f.host.close(f.handle).unwrap();
    assert!(third.exists(), "kept while the closing store still has unsaved edits");
    assert_eq!(f.tick_at(Duration::ZERO), 1);
    assert!(f.host.store(f.handle).is_err());
    assert!(!third.exists(), "removed with the store");
    assert!(staged_files(&f).is_empty());
}

#[test]
fn orphaned_base_copies_are_swept_on_open() {
    let dir = spaced_dir("cq save sweep ");
    let mask = dir.path().join("A1_masks.npy");
    write_mask(&mask, &four_cells());
    let staged = dir.path().join("staged");
    std::fs::create_dir(&staged).unwrap();
    let mut child = std::process::Command::new("cmd").args(["/c", "exit"]).spawn().unwrap();
    let dead = child.id();
    child.wait().unwrap();
    let orphan = staged.join(format!("cq-base-{dead}-0123456789abcdef.npy"));
    let mine = staged.join(format!("cq-base-{}-0123456789abcdef.npy", std::process::id()));
    let other = staged.join("op-result-1.npy"); // a staged file of another kind
    for p in [&orphan, &mine, &other] {
        std::fs::write(p, b"x").unwrap();
    }
    let engine = Arc::new(Engine {
        mask: mask.clone(),
        staged: staged.clone(),
        size: (1100, 600),
        editable: true,
        commit: Mutex::default(),
        commits: AtomicUsize::new(0),
        requests: Mutex::default(),
    });
    let host = EditorHost::new(engine, Arc::new(MemBudget::new(1 << 30)), Arc::new(|_: &str, _| {}));
    host.open(request(true)).unwrap(); // a preview sweeps nothing
    assert!(orphan.exists());
    let h = host.open(request(false)).unwrap().handle;
    assert!(!orphan.exists(), "a dead process's copy is swept");
    assert!(mine.exists() && other.exists());
    host.store(h).unwrap().stats.wait_ready().unwrap(); // not left scanning a deleted folder
}

// ── the temp file is created, never written through ──────

/// What is at a temp file's name before a save (a file, a hard link to
/// someone's file, a junction to someone's folder) is replaced, and what it
/// pointed at is untouched.
#[test]
fn write_npy_replaces_what_is_at_the_temp_name_without_following_it() {
    let model = four_cells();
    let f = fixture("cq save no follow ", &model);
    f.delete(1);
    let mut mine = model.clone();
    mine.delete(1);
    let victim_dir = f._dir.path().join("victim folder");
    std::fs::create_dir(&victim_dir).unwrap();
    let victim = victim_dir.join("precious.txt");
    std::fs::write(&victim, b"do not touch").unwrap();

    type Plant<'a> = Box<dyn Fn(&Path) + 'a>;
    let planted: Vec<(&str, Plant)> = vec![
        ("a file", Box::new(|p: &Path| std::fs::write(p, b"stale").unwrap())),
        ("a hard link", Box::new(|p: &Path| std::fs::hard_link(&victim, p).unwrap())),
        (
            "a junction",
            Box::new(|p: &Path| {
                let made = std::process::Command::new("cmd").args(["/c", "mklink", "/J"]).arg(p).arg(&victim_dir).output().unwrap();
                assert!(made.status.success(), "mklink /J: {}", String::from_utf8_lossy(&made.stdout));
            }),
        ),
    ];
    for (what, plant) in planted {
        let tmp = tmp_path(&f.mask);
        plant(&tmp);
        let snapshot = f.host.snapshot(f.handle).unwrap();
        write_npy(&snapshot, &tmp).unwrap();
        f.host.abort_save(f.handle).unwrap();
        assert!(std::fs::symlink_metadata(&tmp).unwrap().is_file(), "{what}: a plain file now");
        assert!(python_load(&tmp).1 == mine, "{what}: the temp file holds the labels");
        assert_eq!(std::fs::read(&victim).unwrap(), b"do not touch", "{what}: its target is untouched");
        assert_eq!(std::fs::read_dir(&victim_dir).unwrap().count(), 1, "{what}: nothing written into the folder");
        std::fs::remove_file(&tmp).unwrap();
    }

    // A file symbolic link needs a privilege this account may lack.
    let tmp = tmp_path(&f.mask);
    match std::os::windows::fs::symlink_file(&victim, &tmp) {
        Ok(()) => {
            let snapshot = f.host.snapshot(f.handle).unwrap();
            write_npy(&snapshot, &tmp).unwrap();
            f.host.abort_save(f.handle).unwrap();
            assert!(!std::fs::symlink_metadata(&tmp).unwrap().file_type().is_symlink());
            assert_eq!(std::fs::read(&victim).unwrap(), b"do not touch");
            std::fs::remove_file(&tmp).unwrap();
        }
        Err(e) => eprintln!("SKIPPED (not a pass): the symbolic-link case needs SeCreateSymbolicLinkPrivilege: {e}"),
    }

    // A whole save still commits the right labels and leaves no temp file.
    assert_eq!(f.host.save(f.handle).unwrap().state, SaveState::Saved);
    assert!(f.on_disk() == mine && no_tmp(&f.mask));
}

#[test]
fn temp_names_carry_the_pid_and_a_random_part() {
    let mask = Path::new(r"C:\some dir\A1_masks.npy");
    let (a, b) = (tmp_path(mask), tmp_path(mask));
    assert_ne!(a, b, "unpredictable");
    let name = a.file_name().unwrap().to_str().unwrap();
    let prefix = format!(".A1_masks.npy.cq-{}-", std::process::id());
    assert!(name.starts_with(&prefix) && name.ends_with(".tmp") && name.len() == prefix.len() + 16 + 4, "{name}");
    assert_eq!(a.parent(), mask.parent());
}

// ── a commit whose answer was lost ───────────────────────

/// The engine replaced the mask but its answer never arrived (a timeout):
/// the save counts as done, and the next save is not a 409 for our own write.
#[test]
fn a_commit_whose_answer_was_lost_counts_when_the_file_is_ours() {
    let mut model = four_cells();
    let f = fixture("cq save lost answer ", &model);
    let mask = f.mask.clone();
    let lost = Arc::new(AtomicUsize::new(1));
    let left = Arc::clone(&lost);
    f.set_commit(move |req| {
        let committed = engine_commit(&mask, req)?;
        if left.load(Ordering::SeqCst) > 0 {
            left.fetch_sub(1, Ordering::SeqCst);
            return Err(EditorError::EngineUnavailable("the engine did not answer: timed out".into()));
        }
        Ok(committed)
    });
    f.delete(1);
    let status = f.host.save(f.handle).unwrap();
    assert_eq!(status.state, SaveState::Saved);
    assert_eq!(status.fingerprint, fingerprint_of(&f.mask).unwrap());
    model.delete(1);
    assert!(f.on_disk() == model && !f.dirty());

    // The next save goes through: no conflict with our own file.
    f.delete(2);
    assert_eq!(f.host.save(f.handle).unwrap().state, SaveState::Saved);
    model.delete(2);
    assert!(f.on_disk() == model);
    assert!(!f.states().contains(&"conflict".to_string()));
}

/// The answer was lost and nothing was replaced: still a failure, retried.
#[test]
fn a_lost_answer_without_a_replace_is_still_a_failure() {
    let model = four_cells();
    let f = fixture("cq save lost nothing ", &model);
    f.set_commit(|_| Err(EditorError::EngineUnavailable("the engine did not answer: timed out".into())));
    f.delete(1);
    assert!(matches!(f.host.save(f.handle), Err(EditorError::EngineUnavailable(_))));
    assert_eq!(f.last_save_event()["state"], "error");
    assert!(f.dirty() && f.on_disk() == model && no_tmp(&f.mask));
}

// ── fix round 1 ──────────────────────────────────────────

/// I3: "Keep my edits" that fails for a reason other than a conflict (the
/// mask held open, the engine down) leaves the store in conflict, with why,
/// so the choice is offered again and Discard is still reachable.
#[test]
fn an_overwrite_that_fails_otherwise_asks_again() {
    let model = four_cells();
    let mut other = model.clone();
    other.merge(&[2, 4]);
    let f = conflicted("cq save overwrite fails ", &model, &other);
    f.set_commit(|req| {
        assert!(req.force);
        Err(EditorError::EngineUnavailable("The mask file is in use by another program".into()))
    });
    let failed = f.host.resolve_conflict(f.handle, "overwrite");
    assert!(matches!(failed, Err(EditorError::EngineUnavailable(_))), "{failed:?}");
    let event = f.last_save_event();
    assert_eq!(event["state"], "conflict", "back to the choice, not a stranded error");
    assert_eq!(event["message"], "Keep my edits did not work: The mask file is in use by another program");
    assert_eq!(f.tick_at(Duration::from_secs(120)), 0, "nothing retries on its own");
    assert!(f.on_disk() == other && no_tmp(&f.mask));

    // Ctrl+S says so again (the dialog comes back) rather than nothing.
    f.clear_events();
    assert!(matches!(f.host.save(f.handle), Err(EditorError::Conflict(_))));
    assert_eq!(f.states(), ["conflict"]);

    // Both ways out still work.
    *f.engine.commit.lock().unwrap() = None;
    let mut mine = model.clone();
    mine.delete(1);
    mine.delete(3);
    assert_eq!(f.host.resolve_conflict(f.handle, "overwrite").unwrap().state, SaveState::Saved);
    assert!(f.on_disk() == mine);

    let g = conflicted("cq save overwrite fails discard ", &model, &other);
    g.set_commit(|_| Err(EditorError::EngineUnavailable("the engine is not running".into())));
    assert!(g.host.resolve_conflict(g.handle, "overwrite").is_err());
    assert_eq!(g.host.resolve_conflict(g.handle, "discard").unwrap().state, SaveState::Clean);
    assert!(g.labels() == other);
}

/// The store rebases onto the fingerprint the commit answered, never one
/// read afterwards: a file written by someone else right after the commit is
/// a conflict, not silently adopted.
#[test]
fn rebase_uses_the_commit_answer_not_a_fresh_look() {
    let mut model = four_cells();
    let f = fixture("cq save rebase answer ", &model);
    let mask = f.mask.clone();
    let mut theirs = model.clone();
    theirs.merge(&[2, 4]);
    let written_after = theirs.clone();
    f.set_commit(move |req| {
        let committed = engine_commit(&mask, req)?;
        rewrite(&mask, &written_after); // someone else, just after our replace
        Ok(committed)
    });
    f.delete(1);
    model.delete(1);
    let result = f.host.save(f.handle);
    assert_eq!(result.err(), Some(EditorError::Conflict("the mask changed on disk again just after it was saved".into())));
    assert_eq!(f.last_save_event()["state"], "conflict");
    assert!(f.on_disk() == theirs, "their file is not touched");
    // The store still has the person's labels, not theirs: 2 and 4 are distinct here.
    let store = f.host.store(f.handle).unwrap();
    assert_ne!(store.labels.fingerprint(), fingerprint_of(&f.mask).unwrap(), "not rebased onto their file");
    assert_eq!(store.labels.resident(0, 0).unwrap().ids[(30 + 1) * 514 + 30 + 1], 0, "1 is deleted in memory");
}

/// M4, under the later ruling that a store in conflict refuses every edit
/// (undo included): it cannot be undone back to the file meanwhile; once the
/// person discards, the closed store leaves no "unsaved" behind it.
#[test]
fn a_store_closed_in_conflict_after_undoing_everything_reports_clean() {
    let model = four_cells();
    let mut other = model.clone();
    other.merge(&[2, 4]);
    let f = conflicted("cq save conflict closed clean ", &model, &other);
    assert!(matches!(f.host.undo(f.handle), Err(EditorError::ViewOnly(_))), "refused in conflict");
    assert!(f.dirty());
    f.host.resolve_conflict(f.handle, "discard").unwrap();
    assert!(!f.dirty());
    f.host.close(f.handle).unwrap();
    assert!(f.host.store(f.handle).is_err());
    assert_eq!(f.last_save_event()["state"], "clean");
}

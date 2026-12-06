//! Tests that need the crate's test-only hooks (`set_edit_hook`); the rest
//! of the editor's tests are integration tests under `tests/`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::engine_api::{CommitRequest, Committed, EngineApi, OpRequest, Prepared, PreparedChannel, PyramidProgress, Staged};
use super::labels::{fingerprint_of, MemBudget};
use super::ops::EditOp;
use super::save::npy_header;
use super::npy::LabelDtype;
use super::{EditorError, EditorHost, EventSink, MaskKind, MenuOp, MenuOpKind, OpenRequest};

type OpFn = Box<dyn Fn() -> Result<Staged, EditorError> + Send + Sync>;

struct Fake {
    mask: PathBuf,
    prepares: AtomicUsize,
    /// What a menu operation answers (none: refused).
    op: Mutex<Option<OpFn>>,
    /// The image channels `prepare` answers, and the image size.
    channels: Vec<PreparedChannel>,
    size: (u32, u32),
    /// Pyramid folders the host asked to stop building.
    cancelled: Mutex<Vec<PathBuf>>,
}

impl Fake {
    fn new(mask: &Path) -> Fake {
        Fake { mask: mask.to_path_buf(), prepares: AtomicUsize::new(0), op: Mutex::new(None), channels: Vec::new(), size: (600, 300), cancelled: Mutex::default() }
    }
}

impl EngineApi for Fake {
    fn prepare(&self, _req: &OpenRequest) -> Result<Prepared, EditorError> {
        self.prepares.fetch_add(1, Ordering::SeqCst);
        Ok(Prepared {
            width: self.size.0,
            height: self.size.1,
            kind: MaskKind::Cell,
            editable: true,
            view_only_reason: None,
            available_kinds: vec!["cell".into()],
            login: "tester".into(),
            mask_path: self.mask.clone(),
            mask_exists: true,
            mask_fingerprint: fingerprint_of(&self.mask).unwrap(),
            journal_path: None,
            roiset_path: None,
            fiji_image_path: None,
            staged_dir: self.mask.parent().unwrap().to_path_buf(),
            channels: self.channels.clone(),
        })
    }

    fn commit(&self, _req: &CommitRequest) -> Result<Committed, EditorError> {
        Err(EditorError::EngineUnavailable("no engine in this test".into()))
    }

    fn op(&self, _req: &OpRequest) -> Result<Staged, EditorError> {
        match &*self.op.lock().unwrap() {
            Some(answer) => answer(),
            None => Err(EditorError::Invalid("this engine runs no menu operations".into())),
        }
    }

    /// Building, half done, until the folder has its meta.json.
    fn pyramid_progress(&self, dirs: &[PathBuf]) -> Result<Vec<PyramidProgress>, EditorError> {
        Ok(dirs
            .iter()
            .map(|d| {
                let complete = d.join("meta.json").exists();
                PyramidProgress {
                    dir: d.clone(),
                    ready_from: None,
                    done_bytes: if complete { 100 } else { 50 },
                    total_bytes: 100,
                    complete,
                    cancelled: false,
                    error: None,
                }
            })
            .collect())
    }

    fn cancel_pyramids(&self, dirs: &[PathBuf]) -> Result<(), EditorError> {
        self.cancelled.lock().unwrap().extend(dirs.iter().cloned());
        Ok(())
    }
}

/// A 600×300 `<u2` mask with three rectangles labelled 1..3.
fn three_cells() -> Vec<u32> {
    let mut px = vec![0u32; 600 * 300];
    for (id, (x0, y0, x1, y1)) in [(1, (10, 10, 60, 60)), (2, (200, 100, 260, 160)), (3, (500, 200, 590, 290))] {
        for y in y0..y1 {
            for x in x0..x1 {
                px[y * 600 + x] = id;
            }
        }
    }
    px
}

fn write_mask(path: &Path, px: &[u32]) {
    let mut bytes = npy_header(LabelDtype::U16, 600, 300);
    for &v in px {
        bytes.extend((v as u16).to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

fn labels(host: &EditorHost, handle: u32) -> Vec<u32> {
    let store = host.store(handle).unwrap();
    (0..300).flat_map(|y| (0..600).map(move |x| (x, y))).map(|(x, y)| store.labels.value_at(x, y).unwrap()).collect()
}

fn request() -> OpenRequest {
    OpenRequest { session_id: "s 1".into(), condition: "c1".into(), base_name: "A1".into(), kind: MaskKind::Cell, preview: false }
}

#[test]
fn close_during_edit_fails_the_edit_and_leaves_no_history() {
    let dir = tempfile::Builder::new().prefix("cq edit close race ").tempdir().unwrap();
    let mask = dir.path().join("A1_masks.npy");
    let original = three_cells();
    write_mask(&mask, &original);
    let engine = Arc::new(Fake::new(&mask));
    let events: EventSink = Arc::new(|_: &str, _| {});
    let host = EditorHost::new(Arc::clone(&engine) as Arc<dyn EngineApi>, Arc::new(MemBudget::new(1 << 30)), events);
    let h = host.open(request()).unwrap().handle;
    host.store(h).unwrap().stats.wait_ready().unwrap();

    // The close lands after the edit has its store, before it takes the
    // store's history lock: exactly the window of the race.
    let closer = host.clone();
    host.set_edit_hook(Some(Arc::new(move |handle| closer.close(handle).unwrap())));
    let refused = host.edit(h, &EditOp::Delete { ids: vec![2] });
    host.set_edit_hook(None);
    assert!(matches!(refused, Err(EditorError::NotFound(_))), "{refused:?}");
    assert!(host.store(h).is_err(), "the clean store was closed");

    // Nothing was applied to the history the next open of the image reuses.
    let h2 = host.open(request()).unwrap().handle;
    assert_eq!(engine.prepares.load(Ordering::SeqCst), 2);
    host.store(h2).unwrap().stats.wait_ready().unwrap();
    assert!(labels(&host, h2) == original);
    assert_eq!(host.undo(h2).unwrap().meta.edit_id, 0);
    assert_eq!(host.redo(h2).unwrap().meta.edit_id, 0);
}

/// The race the edit gate's "an operation is running" step cannot catch: an
/// edit passes the gate, a Mask-menu operation starts, and the edit is
/// applied while the engine works. The operation's result was computed from
/// the mask without that edit, so it is refused and the edit stands.
#[test]
fn an_edit_that_passed_the_gate_before_an_operation_refuses_its_result() {
    use std::sync::mpsc::channel;
    let dir = tempfile::Builder::new().prefix("cq op gate race ").tempdir().unwrap();
    let mask = dir.path().join("A1_masks.npy");
    write_mask(&mask, &three_cells());
    // The operation's answer: cell 1 gone (any result other than the labels).
    let staged = dir.path().join("0123456789abcdef0123456789abcdef.npy");
    let mut result = three_cells();
    result.iter_mut().filter(|v| **v == 1).for_each(|v| *v = 0);
    write_mask(&staged, &result);

    let engine = Arc::new(Fake::new(&mask));
    let events: EventSink = Arc::new(|_: &str, _| {});
    let host = EditorHost::new(Arc::clone(&engine) as Arc<dyn EngineApi>, Arc::new(MemBudget::new(1 << 30)), events);
    let h = host.open(request()).unwrap().handle;
    host.store(h).unwrap().stats.wait_ready().unwrap();

    // The edit waits just past the gate (the first edit only).
    let (passed_tx, passed_rx) = channel::<()>();
    let (go_tx, go_rx) = channel::<()>();
    let (passed_tx, go_rx) = (Mutex::new(passed_tx), Mutex::new(go_rx));
    let first = AtomicBool::new(true);
    host.set_edit_hook(Some(Arc::new(move |_| {
        if first.swap(false, Ordering::SeqCst) {
            passed_tx.lock().unwrap().send(()).unwrap();
            go_rx.lock().unwrap().recv().unwrap();
        }
    })));
    let editor = host.clone();
    let edit = std::thread::spawn(move || editor.edit(h, &EditOp::Delete { ids: vec![2] }));
    passed_rx.recv().unwrap();

    // The operation starts and the engine works until told to answer.
    let (running_tx, running_rx) = channel::<()>();
    let (answer_tx, answer_rx) = channel::<()>();
    let (running_tx, answer_rx) = (Mutex::new(running_tx), Mutex::new(answer_rx));
    let path = staged.clone();
    *engine.op.lock().unwrap() = Some(Box::new(move || {
        running_tx.lock().unwrap().send(()).unwrap();
        answer_rx.lock().unwrap().recv().unwrap();
        Ok(Staged { staged_path: path.clone() })
    }));
    let runner = host.clone();
    let dilate = MenuOp { op: MenuOpKind::Dilate, cell_ids: vec![], iterations: 1, sigma: 1.0, max_hole_size: None, min_size: 50 };
    let op = std::thread::spawn(move || runner.run_op(h, &dilate));
    running_rx.recv().unwrap();

    // The edit that passed the gate before the operation began is applied now.
    go_tx.send(()).unwrap();
    assert!(edit.join().unwrap().unwrap().meta.edit_id > 0);
    answer_tx.send(()).unwrap();
    let refused = op.join().unwrap();
    host.set_edit_hook(None);
    assert!(
        matches!(&refused, Err(EditorError::Invalid(m)) if m.contains("changed while the operation ran")),
        "{refused:?}"
    );
    let mut expected = three_cells();
    expected.iter_mut().filter(|v| **v == 2).for_each(|v| *v = 0);
    assert!(labels(&host, h) == expected, "the edit stands and the stale result was not applied");
    assert!(!staged.exists(), "the staged file is deleted on this path too");
}

#[test]
fn a_base_copy_is_exact_and_one_of_a_changed_file_is_thrown_away() {
    use super::base_copy::make_copy;
    use super::labels::LabelStore;
    let dir = tempfile::Builder::new().prefix("cq base copy ").tempdir().unwrap();
    let mask = dir.path().join("A1_masks.npy");
    write_mask(&mask, &three_cells());
    let staged = dir.path().join("staged dir");
    let store = LabelStore::open(mask.clone(), fingerprint_of(&mask).unwrap(), 600, 300, Arc::new(MemBudget::new(1 << 30))).unwrap();

    let copy = make_copy(&store.source(), &staged).unwrap();
    assert_eq!(std::fs::read(&copy.path).unwrap(), std::fs::read(&mask).unwrap());
    assert_eq!(Some(copy.base), fingerprint_of(&mask).unwrap());
    let path = copy.path.clone();
    drop(copy);
    assert!(!path.exists(), "a dropped copy is deleted");

    // The mask is replaced after the store opened it: no copy, nothing left.
    std::thread::sleep(std::time::Duration::from_millis(20));
    let mut other = three_cells();
    other.iter_mut().filter(|v| **v == 2).for_each(|v| *v = 0);
    write_mask(&mask, &other);
    assert!(matches!(make_copy(&store.source(), &staged), Err(EditorError::Conflict(_))));
    assert_eq!(std::fs::read_dir(&staged).unwrap().count(), 0);
}

/// A tile batch reads image channel tiles from disk without the lock edits
/// take: an edit sent while channel tiles streamed in waited for those reads
/// (a grow took 95 ms against its 2 ms in the perf run).
#[test]
fn channel_tiles_are_read_without_holding_the_edit_lock() {
    use std::sync::mpsc::channel;
    use std::time::Duration;
    use super::TileReq;

    let dir = tempfile::Builder::new().prefix("cq tiles lock ").tempdir().unwrap();
    let mask = dir.path().join("A1_masks.npy");
    // The fixture pyramid's size, one cell.
    let (w, h) = (1300, 700);
    let mut bytes = npy_header(LabelDtype::U16, w, h);
    for y in 0..h {
        for x in 0..w {
            bytes.extend(u16::from((10..40).contains(&x) && (10..40).contains(&y)).to_le_bytes());
        }
    }
    std::fs::write(&mask, bytes).unwrap();
    let mut fake = Fake::new(&mask);
    fake.size = (w, h);
    fake.channels = vec![PreparedChannel {
        name: "DAPI".into(),
        source_path: dir.path().join("A1 DAPI.tif"),
        dtype: "u16".into(),
        pyramid_dir: Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/editor/pyramid_small"),
        levels: 3,
        display_min: 0.0,
        display_max: 1.0,
        plane_min: 0.0,
        plane_max: 1.0,
        ready_from: 0,
    }];
    let events: EventSink = Arc::new(|_: &str, _| {});
    let host = EditorHost::new(Arc::new(fake) as Arc<dyn EngineApi>, Arc::new(MemBudget::new(1 << 30)), events);
    let h = host.open(request()).unwrap().handle;
    let store = host.store(h).unwrap();
    store.stats.wait_ready().unwrap();

    // An edit holds the lock; the channel-only batch still completes.
    let held = store.batch.lock().unwrap();
    let (tx, rx) = channel();
    let reader = host.clone();
    std::thread::spawn(move || {
        let _ = tx.send(reader.tiles(h, &[TileReq { layer: 1, level: 0, tx: 0, ty: 0 }]).map(|b| b.len()));
    });
    let got = rx.recv_timeout(Duration::from_secs(10));
    drop(held);
    let bytes = got.expect("a channel tile batch waited for the edit lock").unwrap();
    assert!(bytes > 256 * 188 * 2, "the tile came back ({bytes} bytes)");

    // Label tiles and channel tiles together still come back in the order asked.
    let both = host.tiles(h, &[TileReq { layer: 1, level: 0, tx: 0, ty: 0 }, TileReq { layer: 0, level: 0, tx: 0, ty: 0 }]).unwrap();
    assert_eq!(both[0], 1, "the channel tile first, as requested: {:?}", &both[..8]);
}


/// The 1300×700 fixture pyramid as a build in progress (levels 2 only), a
/// one-cell mask of that size, and a host whose engine reports progress.
fn partial_pyramid_host(
    events: EventSink,
) -> (tempfile::TempDir, Arc<Fake>, EditorHost, PathBuf) {
    let dir = tempfile::Builder::new().prefix("cq partial open ").tempdir().unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/editor/pyramid_small");
    let pyr = dir.path().join("pyramid");
    std::fs::create_dir(&pyr).unwrap();
    std::fs::copy(fixture.join("meta.json"), pyr.join("meta.partial.json")).unwrap();
    std::fs::copy(fixture.join("L2.bin"), pyr.join("L2.bin")).unwrap();
    let mask = dir.path().join("A1_masks.npy");
    let (w, h) = (1300, 700);
    let mut bytes = npy_header(LabelDtype::U16, w, h);
    for y in 0..h {
        for x in 0..w {
            bytes.extend(u16::from((10..40).contains(&x) && (10..40).contains(&y)).to_le_bytes());
        }
    }
    std::fs::write(&mask, bytes).unwrap();
    let mut fake = Fake::new(&mask);
    fake.size = (w, h);
    fake.channels = vec![PreparedChannel {
        name: "DAPI".into(),
        source_path: dir.path().join("A1 DAPI.tif"),
        dtype: "u16".into(),
        pyramid_dir: pyr.clone(),
        levels: 3,
        display_min: 0.0,
        display_max: 1.0,
        plane_min: 0.0,
        plane_max: 1.0,
        ready_from: 2,
    }];
    let fake = Arc::new(fake);
    let host = EditorHost::new(Arc::clone(&fake) as Arc<dyn EngineApi>, Arc::new(MemBudget::new(1 << 30)), events);
    (dir, fake, host, pyr)
}

/// A large image opens on its coarse levels: the open reports what can be
/// read, tiles of levels not written yet are left out of a batch, and
/// `editor://pyramid` reports each level as it lands, then completion.
#[test]
fn an_image_opens_on_its_coarse_levels_and_reports_the_rest_as_it_lands() {
    use std::sync::mpsc::channel;
    use std::time::Duration;
    use super::{TileReq, PYRAMID_EVENT};

    let (tx, rx) = channel::<serde_json::Value>();
    let tx = Mutex::new(tx);
    let events: EventSink = Arc::new(move |name: &str, payload| {
        if name == PYRAMID_EVENT {
            let _ = tx.lock().unwrap().send(payload);
        }
    });
    let (_dir, _fake, host, pyr) = partial_pyramid_host(events);
    let info = host.open(request()).unwrap();
    assert_eq!(info.channels[0].ready_from, 2);
    let h = info.handle;
    host.store(h).unwrap().stats.wait_ready().unwrap();

    // Level 0 is not there: the batch carries the level-2 tile only, and labels still load.
    let reqs = [TileReq { layer: 1, level: 0, tx: 0, ty: 0 }, TileReq { layer: 1, level: 2, tx: 0, ty: 0 }];
    let batch = host.tiles(h, &reqs).unwrap();
    let only_coarse = host.tiles(h, &reqs[1..]).unwrap();
    assert_eq!(batch, only_coarse, "the level-0 channel tile was left out, nothing else changed");
    assert!(host.tiles(h, &[TileReq { layer: 0, level: 0, tx: 0, ty: 0 }]).unwrap().len() > 512 * 188);

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/editor/pyramid_small");
    let next = |want: &dyn Fn(&serde_json::Value) -> bool| loop {
        let e = rx.recv_timeout(Duration::from_secs(10)).expect("no pyramid event");
        assert_eq!(e["handle"], h);
        if want(&e) {
            return e;
        }
    };
    let e = next(&|e| e["ready_from"][0] == 2);
    assert_eq!((e["percent"].as_u64(), e["complete"].as_bool()), (Some(50), Some(false)));
    std::fs::copy(fixture.join("L1.bin"), pyr.join("L1.bin")).unwrap();
    next(&|e| e["ready_from"][0] == 1);
    std::fs::copy(fixture.join("L0.bin"), pyr.join("L0.bin")).unwrap();
    std::fs::rename(pyr.join("meta.partial.json"), pyr.join("meta.json")).unwrap();
    let e = next(&|e| e["complete"] == true);
    assert_eq!((e["ready_from"][0].as_u64(), e["percent"].as_u64()), (Some(0), Some(100)));
    assert!(host.tiles(h, &reqs).unwrap().len() > batch.len(), "level 0 is read now");
    // Complete: the watch ends, and closing stops nothing.
    host.close(h).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    assert!(_fake.cancelled.lock().unwrap().is_empty());
}

/// Closing an image (or leaving it for another) while its pyramid is still
/// being built asks the engine to stop building it; the watch ends.
#[test]
fn closing_an_image_stops_the_build_of_its_pyramid() {
    use std::time::{Duration, Instant};
    let events: EventSink = Arc::new(|_: &str, _| {});
    let (_dir, fake, host, pyr) = partial_pyramid_host(events);
    let h = host.open(request()).unwrap().handle;
    let store = host.store(h).unwrap();
    store.stats.wait_ready().unwrap();
    let watched = Arc::downgrade(&store);
    drop(store);
    host.close(h).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while fake.cancelled.lock().unwrap().is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(*fake.cancelled.lock().unwrap(), vec![pyr]);
    // The watch thread lets the store go once it sees it closed.
    while watched.strong_count() > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(watched.strong_count(), 0, "the pyramid watch kept the closed store alive");
}

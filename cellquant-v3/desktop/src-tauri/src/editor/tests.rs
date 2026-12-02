//! Tests that need the crate's test-only hooks (`set_edit_hook`); the rest
//! of the editor's tests are integration tests under `tests/`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use super::engine_api::{CommitRequest, Committed, EngineApi, Prepared};
use super::labels::{fingerprint_of, MemBudget};
use super::ops::EditOp;
use super::save::npy_header;
use super::npy::LabelDtype;
use super::{EditorError, EditorHost, EventSink, MaskKind, OpenRequest};

struct Fake {
    mask: PathBuf,
    prepares: AtomicUsize,
}

impl EngineApi for Fake {
    fn prepare(&self, _req: &OpenRequest) -> Result<Prepared, EditorError> {
        self.prepares.fetch_add(1, Ordering::SeqCst);
        Ok(Prepared {
            width: 600,
            height: 300,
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
            channels: Vec::new(),
        })
    }

    fn commit(&self, _req: &CommitRequest) -> Result<Committed, EditorError> {
        Err(EditorError::EngineUnavailable("no engine in this test".into()))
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
    let engine = Arc::new(Fake { mask: mask.clone(), prepares: AtomicUsize::new(0) });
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

//! ImageJ / Fiji in the editor: `EditorHost::import_rois` stages an import
//! through the engine and applies it by the menu-operation path (one
//! undoable edit, `check_staged`); `EditorHost::open_in_fiji` saves, has the
//! engine write the RoiSet and starts Fiji through the launcher, which the
//! tests replace. The engine is a fake doing to the files what the real one
//! does (a checked fingerprint, a read of the committed mask, a staged
//! `<uuid>.npy`). Fiji is never started.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cellquant_desktop_lib::editor::engine_api::{
    CommitRequest, Committed, EngineApi, ImportRequest, Prepared, RoisetReport, RoisetRequest, StagedImport,
};
use cellquant_desktop_lib::editor::fiji::{self, find_fiji, validate_exe, ImportMode, Launcher};
use cellquant_desktop_lib::editor::labels::{fingerprint_of, MemBudget};
use cellquant_desktop_lib::editor::npy;
use cellquant_desktop_lib::editor::ops::{EditOp, EditResult};
use cellquant_desktop_lib::editor::{EditorError, EditorHost, EventSink, MaskKind, OpenRequest};

const T: u32 = 512;
const W: u32 = 600;
const H: u32 = 400;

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
    fn new() -> Labels {
        Labels { w: W, h: H, px: vec![0; (W * H) as usize] }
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

    fn max(&self) -> u32 {
        self.px.iter().copied().max().unwrap_or(0)
    }
}

fn write_mask(path: &Path, l: &Labels) {
    let data: Vec<u8> = l.px.iter().flat_map(|&v| v.to_le_bytes()).collect();
    std::fs::write(path, npy_bytes("<i4", &format!("({}, {})", l.h, l.w), &data)).unwrap();
}

fn read_mask(path: &Path) -> Labels {
    let f = File::open(path).unwrap();
    let hdr = npy::read_header(&f).unwrap();
    let mut px = vec![0u32; (hdr.width * hdr.height) as usize];
    npy::read_rect(&f, &hdr, 0, 0, hdr.width, hdr.height, &mut px).unwrap();
    Labels { w: hdr.width, h: hdr.height, px }
}

// ── the fake engine ──────────────────────────────────────

type ImportFn = dyn Fn(&Engine, &ImportRequest) -> Result<StagedImport, EditorError> + Send + Sync;

struct Engine {
    dir: PathBuf,
    mask: PathBuf,
    staged: PathBuf,
    image: PathBuf,
    roiset: PathBuf,
    editable: bool,
    import_fn: Mutex<Option<Arc<ImportFn>>>,
    imports: Mutex<Vec<ImportRequest>>,
    roisets: Mutex<Vec<RoisetRequest>>,
    commits: AtomicUsize,
}

impl EngineApi for Engine {
    fn prepare(&self, req: &OpenRequest) -> Result<Prepared, EditorError> {
        Ok(Prepared {
            width: W,
            height: H,
            kind: req.kind,
            editable: self.editable,
            view_only_reason: (!self.editable).then(|| "this project is open in another CellQuant window (alice)".into()),
            available_kinds: vec!["cell".into()],
            login: "tester".into(),
            mask_path: self.mask.clone(),
            mask_exists: self.mask.exists(),
            mask_fingerprint: fingerprint_of(&self.mask).unwrap(),
            journal_path: None,
            // As the real engine: no RoiSet path for a mask that may not be edited.
            roiset_path: self.editable.then(|| self.roiset.clone()),
            fiji_image_path: Some(self.image.clone()),
            staged_dir: self.staged.clone(),
            channels: Vec::new(),
        })
    }

    fn commit(&self, req: &CommitRequest) -> Result<Committed, EditorError> {
        self.commits.fetch_add(1, Ordering::SeqCst);
        let tmp = self.mask.with_file_name(&req.tmp_name);
        std::fs::rename(&tmp, &self.mask).unwrap();
        Ok(Committed { fingerprint: fingerprint_of(&self.mask).unwrap().unwrap(), n_cells: 0, saved_at: "2026-12-02T10:00:00+00:00".into() })
    }

    fn import_rois(&self, req: &ImportRequest) -> Result<StagedImport, EditorError> {
        self.imports.lock().unwrap().push(req.clone());
        let f = self.import_fn.lock().unwrap().clone().expect("this test set no import behaviour");
        f(self, req)
    }

    fn roiset(&self, req: &RoisetRequest) -> Result<RoisetReport, EditorError> {
        self.roisets.lock().unwrap().push(req.clone());
        std::fs::write(&self.roiset, b"PK\x05\x06").unwrap();
        Ok(RoisetReport { n_cells: 2, lossy_ids: vec![], reused: 0, written: true, roiset_path: self.roiset.clone() })
    }
}

impl Engine {
    fn stage(&self, labels: &Labels) -> PathBuf {
        static N: AtomicUsize = AtomicUsize::new(1);
        let path = self.staged.join(format!("{:032x}.npy", N.fetch_add(1, Ordering::SeqCst)));
        write_mask(&path, labels);
        path
    }

    /// What the real engine does with `rois` (already rasterised): check the
    /// fingerprint, read the committed mask, combine (`replace`, or `add`:
    /// ids above the largest, over existing pixels), stage.
    fn combine(&self, req: &ImportRequest, rois: &Labels, n_rois: u32) -> Result<StagedImport, EditorError> {
        if fingerprint_of(&self.mask).unwrap() != Some(req.fingerprint) {
            return Err(EditorError::Conflict("The mask was changed outside the editor since it was opened".into()));
        }
        let current = read_mask(&self.mask);
        let (out, overlapped) = if req.mode == "add" {
            let offset = current.max();
            let mut out = current.clone();
            let mut over = std::collections::BTreeSet::new();
            for (i, &v) in rois.px.iter().enumerate() {
                if v != 0 {
                    if current.px[i] != 0 {
                        over.insert(v);
                    }
                    out.px[i] = v + offset;
                }
            }
            (out, over.len() as u32)
        } else {
            (rois.clone(), 0)
        };
        Ok(StagedImport {
            staged_path: self.stage(&out),
            n_rois,
            skipped: vec!["l: a straight line, not an area".into()],
            clipped: vec![],
            overlapped,
        })
    }

    fn staged_files(&self) -> Vec<PathBuf> {
        std::fs::read_dir(&self.staged)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| !p.file_name().unwrap().to_string_lossy().starts_with("cq-base-"))
            .collect()
    }
}

struct Fixture {
    host: EditorHost,
    engine: Arc<Engine>,
    handle: u32,
    roi_file: PathBuf,
    launched: Arc<Mutex<Vec<(PathBuf, Vec<PathBuf>)>>>,
    _dir: tempfile::TempDir,
}

fn request() -> OpenRequest {
    OpenRequest { session_id: "s 1".into(), condition: "c1".into(), base_name: "A1".into(), kind: MaskKind::Cell, preview: false }
}

fn two_cells() -> Labels {
    Labels::new().rect((10, 10, 60, 60), 1).rect((300, 100, 360, 160), 2)
}

fn fixture(editable: bool) -> Fixture {
    let dir = tempfile::Builder::new().prefix("cq import ").tempdir().unwrap();
    let data = dir.path().join("plate 1");
    let out = dir.path().join("plate 1_output");
    let masks = out.join("masks").join("c1");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::create_dir_all(&masks).unwrap();
    let mask = masks.join("A1_masks.npy");
    write_mask(&mask, &two_cells());
    // In a condition folder of the dataset, as on real experiments.
    std::fs::create_dir_all(data.join("c1")).unwrap();
    let image = data.join("c1").join("A1_DAPI.tif");
    std::fs::write(&image, b"II*\0").unwrap();
    let roi_file = dir.path().join("from fiji").join("RoiSet.zip");
    std::fs::create_dir_all(roi_file.parent().unwrap()).unwrap();
    std::fs::write(&roi_file, b"PK\x05\x06").unwrap();
    let engine = Arc::new(Engine {
        dir: dir.path().to_path_buf(),
        mask: mask.clone(),
        staged: dir.path().join("staged"),
        image,
        roiset: masks.join("A1_RoiSet.zip"),
        editable,
        import_fn: Mutex::default(),
        imports: Mutex::default(),
        roisets: Mutex::default(),
        commits: AtomicUsize::new(0),
    });
    std::fs::create_dir_all(&engine.staged).unwrap();
    let sink: EventSink = Arc::new(|_, _| {});
    let host = EditorHost::new(Arc::clone(&engine) as Arc<dyn EngineApi>, Arc::new(MemBudget::new(1 << 30)), sink);
    let launched: Arc<Mutex<Vec<(PathBuf, Vec<PathBuf>)>>> = Arc::default();
    let record = Arc::clone(&launched);
    let launcher: Launcher = Arc::new(move |exe: &Path, args: &[PathBuf]| {
        record.lock().unwrap().push((exe.to_path_buf(), args.to_vec()));
        Ok(())
    });
    host.set_launcher(launcher);
    let handle = host.open(request()).unwrap().handle;
    host.store(handle).unwrap().stats.wait_ready().unwrap();
    Fixture { host, engine, handle, roi_file, launched, _dir: dir }
}

impl Fixture {
    fn on_import(&self, f: impl Fn(&Engine, &ImportRequest) -> Result<StagedImport, EditorError> + Send + Sync + 'static) {
        *self.engine.import_fn.lock().unwrap() = Some(Arc::new(f));
    }

    /// The engine imports `rois` (two ROIs) as the real one would.
    fn engine_imports(&self, rois: Labels) {
        self.on_import(move |e, req| e.combine(req, &rois, 2));
    }

    fn import(&self, mode: ImportMode) -> Result<EditResult, EditorError> {
        self.host.import_rois(self.handle, self.roi_file.to_str().unwrap(), mode)
    }

    fn labels(&self) -> Labels {
        let store = self.host.store(self.handle).unwrap();
        let mut out = Labels::new();
        for ty in 0..H.div_ceil(T) {
            for tx in 0..W.div_ceil(T) {
                let tile = store.labels.tile(0, tx, ty).unwrap();
                let stride = tile.w as usize + 2;
                for y in 0..tile.h as u32 {
                    let src = (y as usize + 1) * stride + 1;
                    let dst = ((ty * T + y) * W + tx * T) as usize;
                    out.px[dst..dst + tile.w as usize].copy_from_slice(&tile.ids[src..src + tile.w as usize]);
                }
            }
        }
        out
    }

    fn undo_len(&self) -> usize {
        self.host.store(self.handle).unwrap().history().undo_len()
    }

    /// A file named like Fiji, in `dir` under the test's temp folder.
    fn fake_fiji(&self, dir: &str, name: &str) -> PathBuf {
        let path = self.engine.dir.join(dir).join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"MZ").unwrap();
        path
    }
}

// ── import ───────────────────────────────────────────────

/// Two ROIs: 3 over cell 1 (and background), 17 on background.
fn imported() -> Labels {
    Labels::new().rect((40, 40, 90, 90), 3).rect((450, 300, 500, 350), 17)
}

#[test]
fn import_add_mode_last_wins_and_counts_overlaps() {
    let f = fixture(true);
    f.engine_imports(imported());
    let before = f.labels();
    let result = f.import(ImportMode::Add).unwrap();
    assert!(result.meta.edit_id > 0 && result.meta.dirty, "{:?}", result.meta);
    assert_eq!(result.meta.label, "Import 2 ROIs (add)");
    let message = result.meta.message.clone().unwrap();
    assert!(message.starts_with("Imported 2 ROIs; 1 overlapped existing cells"), "{message}");
    assert!(message.contains("Skipped 1: l: a straight line, not an area"), "{message}");
    let after = f.labels();
    assert_eq!(after.at(45, 45), 2 + 3, "the ROI wins over cell 1, with an id above the largest");
    assert_eq!(after.at(15, 15), 1, "the rest of cell 1 stays");
    assert_eq!(after.at(460, 310), 2 + 17);
    assert_eq!(after.at(310, 110), 2);
    assert_eq!(result.meta.max_id, 19);
    assert_eq!(f.undo_len(), 1, "one undoable edit");
    let req = f.engine.imports.lock().unwrap()[0].clone();
    assert_eq!((req.mode.as_str(), req.path.clone()), ("add", f.roi_file.clone()));
    assert_eq!(Some(req.fingerprint), fingerprint_of(&f.engine.mask).unwrap());
    f.host.undo(f.handle).unwrap();
    assert_eq!(f.labels(), before, "one undo takes the whole import back");
    assert!(f.engine.staged_files().is_empty(), "the staged file is deleted");
}

#[test]
fn import_replace_mode() {
    let f = fixture(true);
    f.engine_imports(imported());
    let result = f.import(ImportMode::Replace).unwrap();
    assert_eq!(f.labels(), imported(), "the store becomes the ROIs, ids as imported");
    assert_eq!(result.meta.label, "Import 2 ROIs (replace)");
    assert!(result.meta.removed.contains(&1) && result.meta.removed.contains(&2), "{:?}", result.meta.removed);
    assert_eq!(f.undo_len(), 1);
    f.host.undo(f.handle).unwrap();
    assert_eq!(f.labels(), two_cells());
}

#[test]
fn import_saves_unsaved_edits_first_and_imports_onto_them() {
    let f = fixture(true);
    f.host.edit(f.handle, &EditOp::Delete { ids: vec![2] }).unwrap();
    f.engine_imports(imported());
    f.import(ImportMode::Add).unwrap();
    assert!(f.engine.commits.load(Ordering::SeqCst) >= 1, "saved before the engine was asked");
    let after = f.labels();
    assert_eq!(after.at(310, 110), 0, "the deleted cell stays deleted");
    assert_eq!(after.at(45, 45), 1 + 3, "ids above the largest of what was saved");
}

#[test]
fn import_staged_path_checked() {
    let f = fixture(true);
    let elsewhere = tempfile::Builder::new().prefix("cq elsewhere ").tempdir().unwrap();
    let outside = elsewhere.path().join("result.npy");
    write_mask(&outside, &imported());
    let path = outside.clone();
    f.on_import(move |_, _| {
        Ok(StagedImport { staged_path: path.clone(), n_rois: 2, skipped: vec![], clipped: vec![], overlapped: 0 })
    });
    let err = f.import(ImportMode::Replace).unwrap_err();
    assert!(matches!(&err, EditorError::Invalid(m) if m.contains("outside the staged directory")), "{err:?}");
    assert_eq!(f.labels(), two_cells());
    assert_eq!(f.undo_len(), 0);
    assert!(outside.exists(), "a file outside the staged folder is never deleted");

    // A staged result of the wrong size is refused too (the menu-operation checks).
    f.on_import(|e, _| {
        let bad = e.staged.join("00000000000000000000000000000abc.npy");
        std::fs::write(&bad, npy_bytes("<i4", "(2, 2)", &[0u8; 16])).unwrap();
        Ok(StagedImport { staged_path: bad, n_rois: 1, skipped: vec![], clipped: vec![], overlapped: 0 })
    });
    assert!(matches!(f.import(ImportMode::Replace), Err(EditorError::Invalid(_))));
    assert_eq!(f.labels(), two_cells());
    assert!(f.engine.staged_files().is_empty());
}

#[test]
fn import_refused_for_view_only_preview_and_bad_paths() {
    let f = fixture(false);
    f.engine_imports(imported());
    assert!(matches!(f.import(ImportMode::Add), Err(EditorError::ViewOnly(_))));
    // The shared gate answers first, before the path is looked at.
    assert!(matches!(f.host.import_rois(f.handle, "relative.txt", ImportMode::Add), Err(EditorError::ViewOnly(_))));
    assert!(f.engine.imports.lock().unwrap().is_empty());

    let f = fixture(true);
    f.engine_imports(imported());
    f.host.close(f.handle).unwrap();
    let preview = f.host.open(OpenRequest { preview: true, ..request() }).unwrap();
    let path = f.roi_file.to_str().unwrap().to_string();
    assert!(matches!(f.host.import_rois(preview.handle, &path, ImportMode::Add), Err(EditorError::ViewOnly(_))));

    let f = fixture(true);
    f.engine_imports(imported());
    for bad in ["relative.zip", "C:\\nowhere at all\\set.zip"] {
        assert!(f.host.import_rois(f.handle, bad, ImportMode::Add).is_err(), "{bad}");
    }
    let txt = f.roi_file.with_extension("txt");
    std::fs::write(&txt, b"x").unwrap();
    assert!(matches!(f.host.import_rois(f.handle, txt.to_str().unwrap(), ImportMode::Add), Err(EditorError::Invalid(_))));
    assert!(f.engine.imports.lock().unwrap().is_empty(), "the engine is never asked");
    assert!(matches!(ImportMode::parse("merge"), Err(EditorError::Invalid(_))));
    assert_eq!(ImportMode::parse("add").unwrap(), ImportMode::Add);
}

#[test]
fn import_engine_refusal_changes_nothing() {
    let f = fixture(true);
    f.on_import(|_, _| Err(EditorError::Invalid("No ROI in set.zip could be imported".into())));
    assert!(matches!(f.import(ImportMode::Replace), Err(EditorError::Invalid(_))));
    assert_eq!(f.labels(), two_cells());
    assert_eq!(f.undo_len(), 0);
}

// ── Open in Fiji ─────────────────────────────────────────

#[test]
fn fiji_exe_name_is_validated() {
    let f = fixture(true);
    let none: Vec<PathBuf> = Vec::new();
    let good = f.fake_fiji("Fiji.app", "fiji-windows-x64.exe");
    assert_eq!(validate_exe(&good, &none).unwrap(), std::fs::canonicalize(&good).unwrap());
    let old = f.fake_fiji("Fiji.app", "ImageJ-win64.exe");
    assert!(validate_exe(&old, &none).is_ok());
    for name in ["cmd.exe", "fiji.bat", "notfiji.exe", "fiji-windows-x64.exe.lnk"] {
        let p = f.fake_fiji("Fiji.app", name);
        assert!(matches!(validate_exe(&p, &none), Err(EditorError::Invalid(_))), "{name}");
    }
    assert!(matches!(validate_exe(Path::new("fiji.exe"), &none), Err(EditorError::Invalid(_))), "relative");
    let missing = f.engine.dir.join("gone").join("Fiji.exe");
    assert!(matches!(validate_exe(&missing, &none), Err(EditorError::NotFound(_))));
    let dir_named_like_fiji = f.engine.dir.join("dirs").join("fiji.exe");
    std::fs::create_dir_all(&dir_named_like_fiji).unwrap();
    assert!(validate_exe(&dir_named_like_fiji, &none).is_err(), "a folder is not a program");

    // Inside the dataset or output folders: refused (anyone with the share can write there).
    let planted = f.fake_fiji("plate 1", "fiji.exe");
    let forbidden = vec![f.engine.dir.join("plate 1"), f.engine.dir.join("plate 1_output")];
    assert!(matches!(validate_exe(&planted, &forbidden), Err(EditorError::Invalid(m)) if m.contains("experiment")));
    let planted_out = f.fake_fiji("plate 1_output/masks", "ImageJ-win64.exe");
    assert!(validate_exe(&planted_out, &forbidden).is_err());

    // find_fiji: the explicit choice must be valid; else the first valid well-known place.
    assert!(find_fiji(planted.to_str().unwrap(), &forbidden, &[good.clone()]).is_err());
    assert_eq!(find_fiji("", &forbidden, &[missing.clone(), planted.clone(), old.clone()]).unwrap(),
               std::fs::canonicalize(&old).unwrap());
    let err = find_fiji("  ", &forbidden, &[missing]).unwrap_err();
    assert!(matches!(&err, EditorError::NotFound(m) if m.contains("Choose")), "{err:?}");
    assert!(fiji::is_fiji_name("fiji-windows-x64.exe"));
}

#[test]
fn open_in_fiji_saves_writes_the_roiset_and_launches_with_paths() {
    let f = fixture(true);
    f.host.edit(f.handle, &EditOp::Delete { ids: vec![2] }).unwrap();
    let exe = f.fake_fiji("Fiji.app", "fiji-windows-x64.exe");
    f.host.open_in_fiji(f.handle, exe.to_str().unwrap()).unwrap();
    assert!(f.engine.commits.load(Ordering::SeqCst) >= 1, "saved first");
    let roisets = f.engine.roisets.lock().unwrap().clone();
    assert_eq!(roisets.len(), 1);
    assert!(!roisets[0].auto, "on demand: written at any cell count");
    let launched = f.launched.lock().unwrap().clone();
    assert_eq!(launched.len(), 1);
    let (got_exe, args) = &launched[0];
    assert_eq!(got_exe, &std::fs::canonicalize(&exe).unwrap());
    assert_eq!(args, &vec![std::fs::canonicalize(&f.engine.image).unwrap(), std::fs::canonicalize(&f.engine.roiset).unwrap()]);
}

#[test]
fn open_in_fiji_refused_for_view_only() {
    let f = fixture(false);
    let exe = f.fake_fiji("Fiji.app", "fiji-windows-x64.exe");
    let err = f.host.open_in_fiji(f.handle, exe.to_str().unwrap()).unwrap_err();
    assert!(matches!(err, EditorError::ViewOnly(_)), "{err:?}");
    // The shared gate answers first, before anything else is looked at.
    let err = f.host.open_in_fiji(f.handle, "cmd.exe").unwrap_err();
    assert!(matches!(err, EditorError::ViewOnly(_)), "{err:?}");
    let preview = f.host.open(OpenRequest { preview: true, ..request() }).unwrap();
    assert!(matches!(f.host.open_in_fiji(preview.handle, "cmd.exe"), Err(EditorError::ViewOnly(_))));
    assert!(f.launched.lock().unwrap().is_empty());
    assert!(f.engine.roisets.lock().unwrap().is_empty());
}

#[test]
fn open_in_fiji_refuses_a_preview_of_an_editable_mask_first() {
    let f = fixture(true);
    f.host.close(f.handle).unwrap();
    let preview = f.host.open(OpenRequest { preview: true, ..request() }).unwrap();
    let exe = f.fake_fiji("Fiji.app", "fiji-windows-x64.exe");
    for choice in [exe.to_str().unwrap(), "cmd.exe"] {
        let err = f.host.open_in_fiji(preview.handle, choice).unwrap_err();
        assert!(matches!(err, EditorError::ViewOnly(_)), "{choice}: {err:?}");
    }
    assert!(f.launched.lock().unwrap().is_empty());
    assert!(f.engine.roisets.lock().unwrap().is_empty());
}

#[test]
fn open_in_fiji_refuses_an_exe_in_the_dataset_and_launches_nothing() {
    let f = fixture(true);
    // The dataset folder (the image is in its condition folder c1), the condition folder, the output folder.
    let planted = f.fake_fiji("plate 1", "fiji-windows-x64.exe");
    assert!(matches!(f.host.open_in_fiji(f.handle, planted.to_str().unwrap()), Err(EditorError::Invalid(_))));
    let planted = f.fake_fiji("plate 1/c1", "fiji-windows-x64.exe");
    assert!(matches!(f.host.open_in_fiji(f.handle, planted.to_str().unwrap()), Err(EditorError::Invalid(_))));
    let planted = f.fake_fiji("plate 1_output", "ImageJ-win64.exe");
    assert!(matches!(f.host.open_in_fiji(f.handle, planted.to_str().unwrap()), Err(EditorError::Invalid(_))));
    let wrong_name = f.fake_fiji("tools", "cmd.exe");
    assert!(f.host.open_in_fiji(f.handle, wrong_name.to_str().unwrap()).is_err());
    assert!(f.launched.lock().unwrap().is_empty());
    assert!(f.engine.roisets.lock().unwrap().is_empty(), "nothing is written for a refused exe");
}

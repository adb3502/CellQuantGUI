//! ImageJ / Fiji in the editor: `EditorHost::import_rois` stages an import
//! through the engine and applies it by the menu-operation path (one
//! undoable edit, `check_staged`); `EditorHost::open_in_fiji` saves, has the
//! engine write the RoiSet and starts Fiji through the launcher, which the
//! tests replace. The engine is a fake doing to the files what the real one
//! does (a checked fingerprint, a read of the committed mask, a staged
//! `<uuid>.npy`). Fiji is never started: the launcher, the native dialog and
//! (where a test needs another drive or a link) the system probes are fakes.

use std::fs::File;
use std::collections::VecDeque;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cellquant_desktop_lib::editor::engine_api::{
    CommitRequest, Committed, EngineApi, ImportRequest, Prepared, RoisetReport, RoisetRequest, StagedImport,
};
use cellquant_desktop_lib::editor::fiji::{self, ImportMode, CHOOSE_TITLE, CONFIRM_TITLE};
use cellquant_desktop_lib::editor::fiji_trust::{self,
    launch_arg, load_choice, validate_exe, DialogRequest, FijiEnv, LaunchSpec, Probes, SystemProbes, DRIVE_FIXED,
};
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
        // As the real engine: a mask replaced outside the editor is a conflict.
        if !req.force && fingerprint_of(&self.mask).unwrap() != req.base_fingerprint {
            return Err(EditorError::Conflict("The mask was changed outside the editor since it was opened".into()));
        }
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
        if fingerprint_of(&self.mask).unwrap() != req.fingerprint {
            return Err(EditorError::Conflict("The mask was changed outside the editor since it was opened".into()));
        }
        // No mask file yet: an empty mask of the image's size, as the real engine does.
        let current = match req.fingerprint {
            Some(_) => read_mask(&self.mask),
            None => Labels { w: req.width, h: req.height, px: vec![0; (req.width * req.height) as usize] },
        };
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
            // A preview stages nothing.
            staged_path: (!req.dry_run).then(|| self.stage(&out)),
            source_sha256: "0".repeat(64),
            n_rois,
            n_new: n_rois,
            new: vec!["a".into(), "b".into()],
            n_skipped: 1,
            skipped: vec!["l: a straight line, not an area".into()],
            overlapped,
            ..Default::default()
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
    launched: Arc<Mutex<Vec<LaunchSpec>>>,
    /// What the fake native dialog answers next (`None`: cancelled), and what it was asked.
    answers: Arc<Mutex<VecDeque<Option<PathBuf>>>>,
    asked: Arc<Mutex<Vec<DialogRequest>>>,
    probes: Arc<FakeProbes>,
    settings: PathBuf,
    _dir: tempfile::TempDir,
}

/// The real probes, except where a test says otherwise.
#[derive(Default)]
struct FakeProbes {
    drive: Mutex<Option<u32>>,
    final_path: Mutex<Option<PathBuf>>,
}

impl Probes for FakeProbes {
    fn drive_type(&self, root: &Path) -> u32 {
        self.drive.lock().unwrap().unwrap_or_else(|| SystemProbes.drive_type(root))
    }
    fn final_path(&self, file: &File, path: &Path) -> std::io::Result<PathBuf> {
        match self.final_path.lock().unwrap().clone() {
            Some(p) => Ok(p),
            None => SystemProbes.final_path(file, path),
        }
    }
    fn signature(&self, path: &Path) -> String {
        SystemProbes.signature(path)
    }
}

fn request() -> OpenRequest {
    OpenRequest { session_id: "s 1".into(), condition: "c1".into(), base_name: "A1".into(), kind: MaskKind::Cell, preview: false }
}

fn two_cells() -> Labels {
    Labels::new().rect((10, 10, 60, 60), 1).rect((300, 100, 360, 160), 2)
}

fn fixture(editable: bool) -> Fixture {
    fixture_with(editable, true)
}

fn fixture_with(editable: bool, with_mask: bool) -> Fixture {
    let dir = tempfile::Builder::new().prefix("cq import ").tempdir().unwrap();
    let data = dir.path().join("plate 1");
    let out = dir.path().join("plate 1_output");
    let masks = out.join("masks").join("c1");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::create_dir_all(&masks).unwrap();
    let mask = masks.join("A1_masks.npy");
    if with_mask {
        write_mask(&mask, &two_cells());
    }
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
    let launched: Arc<Mutex<Vec<LaunchSpec>>> = Arc::default();
    let answers: Arc<Mutex<VecDeque<Option<PathBuf>>>> = Arc::default();
    let asked: Arc<Mutex<Vec<DialogRequest>>> = Arc::default();
    let probes = Arc::new(FakeProbes::default());
    let settings = dir.path().join("user settings").join("fiji.json");
    let (record, queue, questions) = (Arc::clone(&launched), Arc::clone(&answers), Arc::clone(&asked));
    host.set_fiji_env(FijiEnv {
        settings: Some(settings.clone()),
        probes: Arc::clone(&probes) as Arc<dyn Probes>,
        dialog: Arc::new(move |req: &DialogRequest| {
            questions.lock().unwrap().push(req.clone());
            queue.lock().unwrap().pop_front().flatten()
        }),
        launcher: Arc::new(move |spec: &LaunchSpec| {
            record.lock().unwrap().push(spec.clone());
            Ok(())
        }),
        search_roots: vec![],
        // Stand-ins for the per-user CellQuant and temp folders.
        system_forbidden: vec![dir.path().join("AppData CellQuant"), dir.path().join("Temp")],
        log: Arc::new(|_| {}),
    });
    let handle = host.open(request()).unwrap().handle;
    host.store(handle).unwrap().stats.wait_ready().unwrap();
    Fixture { host, engine, handle, roi_file, launched, answers, asked, probes, settings, _dir: dir }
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
    assert!(message.starts_with("Imported. 2 ROIs become new cells (a, b)"), "{message}");
    assert!(message.contains("1 new ROIs cover pixels of existing cells"), "{message}");
    assert!(message.contains("1 ROIs are left out: l: a straight line, not an area"), "{message}");
    let after = f.labels();
    assert_eq!(after.at(45, 45), 2 + 3, "the ROI wins over cell 1, with an id above the largest");
    assert_eq!(after.at(15, 15), 1, "the rest of cell 1 stays");
    assert_eq!(after.at(460, 310), 2 + 17);
    assert_eq!(after.at(310, 110), 2);
    assert_eq!(result.meta.max_id, 19);
    assert_eq!(f.undo_len(), 1, "one undoable edit");
    let req = f.engine.imports.lock().unwrap()[0].clone();
    assert_eq!((req.mode.as_str(), req.path.clone()), ("add", f.roi_file.clone()));
    assert_eq!(req.fingerprint, fingerprint_of(&f.engine.mask).unwrap());
    assert!(req.fingerprint.is_some());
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
    f.on_import(move |_, req| {
        Ok(StagedImport { staged_path: (!req.dry_run).then(|| path.clone()), n_rois: 2, ..Default::default() })
    });
    let err = f.import(ImportMode::Replace).unwrap_err();
    assert!(matches!(&err, EditorError::Invalid(m) if m.contains("outside the staged directory")), "{err:?}");
    assert_eq!(f.labels(), two_cells());
    assert_eq!(f.undo_len(), 0);
    assert!(outside.exists(), "a file outside the staged folder is never deleted");

    // A staged result of the wrong size is refused too (the menu-operation checks).
    f.on_import(|e, req| {
        if req.dry_run {
            return Ok(StagedImport { n_rois: 1, ..Default::default() });
        }
        let bad = e.staged.join("00000000000000000000000000000abc.npy");
        std::fs::write(&bad, npy_bytes("<i4", "(2, 2)", &[0u8; 16])).unwrap();
        Ok(StagedImport { staged_path: Some(bad), n_rois: 1, ..Default::default() })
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


#[test]
fn import_into_an_image_without_a_mask_starts_from_an_empty_mask() {
    let f = fixture_with(true, false);
    assert!(!f.engine.mask.exists());
    f.engine_imports(imported());
    let result = f.import(ImportMode::Add).unwrap();
    let req = f.engine.imports.lock().unwrap()[0].clone();
    assert_eq!((req.fingerprint, req.width, req.height), (None, W, H), "no mask file: no fingerprint, the image's size");
    assert_eq!(f.labels(), imported(), "an empty mask plus the ROIs, ids as imported");
    assert_eq!(result.meta.max_id, 17);
    assert_eq!(f.undo_len(), 1);
    f.host.save(f.handle).unwrap();
    assert_eq!(read_mask(&f.engine.mask), imported(), "saving creates the mask file");
    f.host.undo(f.handle).unwrap();
    assert_eq!(f.labels(), Labels::new());
}

#[test]
fn import_without_a_mask_is_refused_when_one_appeared_meanwhile() {
    let f = fixture_with(true, false);
    // The engine sees a mask file that the store does not know: a conflict, nothing applied.
    f.on_import(|e, req| {
        write_mask(&e.mask, &two_cells());
        e.combine(req, &imported(), 2)
    });
    assert!(matches!(f.import(ImportMode::Add), Err(EditorError::Conflict(_))));
    assert_eq!(f.undo_len(), 0, "nothing applied");
    assert_eq!(read_mask(&f.engine.mask), two_cells(), "the mask that appeared is left as it is");
    // The store itself now sees a mask file it did not read: it reports the conflict too.
    assert!(matches!(f.host.store(f.handle).unwrap().labels.tile(0, 0, 0), Err(EditorError::Conflict(_))));
}

// ── Open in Fiji ─────────────────────────────────────────

impl Fixture {
    fn answer(&self, a: Option<&Path>) {
        self.answers.lock().unwrap().push_back(a.map(Path::to_path_buf));
    }

    fn questions(&self) -> Vec<String> {
        self.asked.lock().unwrap().iter().map(|q| q.title.clone()).collect()
    }

    /// The person picks `exe` in the native dialog; returns its real path.
    fn choose(&self, exe: &Path) -> PathBuf {
        self.answer(Some(exe));
        let status = self.host.choose_fiji().unwrap().expect("chosen");
        status.path.unwrap()
    }

    fn launches(&self) -> Vec<LaunchSpec> {
        self.launched.lock().unwrap().clone()
    }

    /// The fixture's Fiji environment, with other roots to look for Fiji in.
    fn search_in(&self, roots: Vec<PathBuf>) {
        let (record, queue, questions) = (Arc::clone(&self.launched), Arc::clone(&self.answers), Arc::clone(&self.asked));
        self.host.set_fiji_env(FijiEnv {
            settings: Some(self.settings.clone()),
            probes: Arc::clone(&self.probes) as Arc<dyn Probes>,
            dialog: Arc::new(move |req: &DialogRequest| {
                questions.lock().unwrap().push(req.clone());
                queue.lock().unwrap().pop_front().flatten()
            }),
            launcher: Arc::new(move |spec: &LaunchSpec| {
                record.lock().unwrap().push(spec.clone());
                Ok(())
            }),
            search_roots: roots,
            system_forbidden: vec![self.engine.dir.join("AppData CellQuant"), self.engine.dir.join("Temp")],
            log: Arc::new(|_| {}),
        });
    }
}

fn real(p: &Path) -> PathBuf {
    let c = std::fs::canonicalize(p).unwrap();
    PathBuf::from(c.to_string_lossy().trim_start_matches(r"\\?\"))
}

#[test]
fn no_path_ever_comes_from_the_webview() {
    // The commands take no program path (Tauri drops any extra argument the webview sends).
    let src = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/editor/mod.rs")).unwrap();
    let signature = |name: &str| {
        let at = src.find(&format!("pub async fn {name}(")).unwrap_or_else(|| panic!("{name} not found"));
        let rest = &src[at..];
        rest[..rest.find(')').unwrap()].to_string()
    };
    assert_eq!(signature("editor_open_in_fiji"), "pub async fn editor_open_in_fiji(host: State<'_, EditorHost>, handle: u32");
    assert_eq!(signature("editor_choose_fiji"), "pub async fn editor_choose_fiji(host: State<'_, EditorHost>");
    assert_eq!(signature("editor_fiji_status"), "pub async fn editor_fiji_status(host: State<'_, EditorHost>");
    // And the frontend no longer keeps or sends one.
    let front = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../frontend/src/lib");
    for rel in ["editor/core.ts", "editor/imagej.ts", "components/editor/ImageJMenu.svelte"] {
        let text = std::fs::read_to_string(front.join(rel)).unwrap();
        assert!(!text.contains("fijiExe") && !text.contains("FIJI_FILTERS"), "{rel} still passes a Fiji path");
    }
}

#[test]
fn choosing_fiji_keeps_the_program_with_its_stamp_per_user() {
    let f = fixture(true);
    assert_eq!(f.host.fiji_status().path, None);
    let exe = f.fake_fiji("Fiji b", "fiji-windows-x64.exe");
    assert_eq!(f.choose(&exe), real(&exe));
    assert_eq!(f.questions(), vec![CHOOSE_TITLE.to_string()]);
    let kept = load_choice(&f.settings).unwrap();
    assert_eq!((kept.exe.clone(), kept.how.as_str(), kept.stamp.size), (real(&exe), "chosen", 2));
    assert_eq!(kept.stamp.sha256.len(), 64);
    assert_eq!(f.host.fiji_status().path, Some(real(&exe)));
    // Cancelled: nothing changes; the dialog starts in the chosen program's folder.
    f.answer(None);
    assert_eq!(f.host.choose_fiji().unwrap(), None);
    assert_eq!(load_choice(&f.settings).unwrap(), kept);
    assert_eq!(f.asked.lock().unwrap()[1].start_dir.as_deref(), Some(real(&exe).parent().unwrap()));
    // A refused program is not kept.
    let bad = f.fake_fiji("Temp", "fiji-windows-x64.exe");
    f.answer(Some(&bad));
    assert!(matches!(f.host.choose_fiji(), Err(EditorError::Invalid(_))));
    assert_eq!(load_choice(&f.settings).unwrap(), kept);
    assert!(f.launches().is_empty(), "choosing never starts anything");
}

#[test]
fn open_in_fiji_starts_the_chosen_program_with_only_the_image_and_roiset() {
    let f = fixture(true);
    f.host.edit(f.handle, &EditOp::Delete { ids: vec![2] }).unwrap();
    let exe = f.fake_fiji("Fiji b/Fiji.app", "fiji-windows-x64.exe");
    f.choose(&exe);
    std::env::set_var("CELLQUANT_TEST_SECRET_FOR_FIJI", "do not pass on");
    f.host.open_in_fiji(f.handle).unwrap();
    assert!(f.engine.commits.load(Ordering::SeqCst) >= 1, "saved first");
    let roisets = f.engine.roisets.lock().unwrap().clone();
    assert_eq!(roisets.len(), 1);
    assert!(!roisets[0].auto, "on demand: written at any cell count");
    let launched = f.launches();
    assert_eq!(launched.len(), 1);
    let spec = &launched[0];
    assert_eq!(spec.exe, real(&exe));
    assert_eq!(spec.cwd, real(&exe).parent().unwrap(), "started in the Fiji folder");
    assert_eq!(spec.args, vec![real(&f.engine.image), real(&f.engine.roiset)]);
    let names: Vec<String> = spec.env.iter().map(|(k, _)| k.to_string_lossy().to_uppercase()).collect();
    assert!(names.iter().all(|n| !n.starts_with("CELLQUANT")), "{names:?}");
    assert!(!names.contains(&"JAVA_TOOL_OPTIONS".to_string()));
    let path = spec.env.iter().find(|(k, _)| k == &OsString::from("PATH")).unwrap().1.to_string_lossy().to_lowercase();
    assert!(path.split(';').all(|p| p.contains("windows")), "{path}");
    assert_eq!(f.questions(), vec![CHOOSE_TITLE.to_string()], "an unchanged program is not asked about again");
}

#[test]
fn open_in_fiji_finds_fiji_in_a_well_known_folder_and_keeps_it() {
    let f = fixture(true);
    assert!(matches!(f.host.open_in_fiji(f.handle), Err(EditorError::NotFound(m)) if m.contains("Choose Fiji")));
    assert!(f.launches().is_empty() && f.questions().is_empty(), "no dialog pops up by itself");
    let exe = f.fake_fiji("Program Files/Fiji.app", "ImageJ-win64.exe");
    f.search_in(vec![f.engine.dir.join("Program Files")]);
    f.host.open_in_fiji(f.handle).unwrap();
    assert_eq!(f.launches()[0].exe, real(&exe));
    let kept = load_choice(&f.settings).unwrap();
    assert_eq!((kept.exe, kept.how.as_str()), (real(&exe), "found"));
    // A Fiji in a well-known folder that is also a refused one is not taken.
    let f = fixture(true);
    f.fake_fiji("Temp/Fiji.app", "fiji-windows-x64.exe");
    f.search_in(vec![f.engine.dir.join("Temp")]);
    assert!(matches!(f.host.open_in_fiji(f.handle), Err(EditorError::NotFound(_))));
    assert!(f.launches().is_empty() && load_choice(&f.settings).is_none());
}

#[test]
fn a_changed_program_is_confirmed_again_in_the_dialog_before_it_starts() {
    let f = fixture(true);
    let exe = f.fake_fiji("Fiji b", "fiji-windows-x64.exe");
    f.choose(&exe);
    let before = load_choice(&f.settings).unwrap();
    // Same size, other bytes (another program put in its place).
    std::fs::write(&exe, b"XX").unwrap();
    f.answer(None);
    let err = f.host.open_in_fiji(f.handle).unwrap_err();
    assert!(matches!(&err, EditorError::Invalid(m) if m.contains("changed since you chose it")), "{err:?}");
    assert_eq!(f.questions(), vec![CHOOSE_TITLE.to_string(), CONFIRM_TITLE.to_string()]);
    assert_eq!(f.asked.lock().unwrap()[1].start_dir.as_deref(), Some(real(&exe).parent().unwrap()));
    assert!(f.launches().is_empty(), "not started without the person's confirmation");
    assert!(f.engine.roisets.lock().unwrap().is_empty());
    assert_eq!(load_choice(&f.settings).unwrap(), before, "the kept stamp is unchanged");

    // Confirmed by choosing it again: started, and the new stamp kept.
    f.answer(Some(&exe));
    f.host.open_in_fiji(f.handle).unwrap();
    assert_eq!(f.launches().len(), 1);
    let after = load_choice(&f.settings).unwrap();
    assert_ne!(after.stamp.sha256, before.stamp.sha256);
    f.host.open_in_fiji(f.handle).unwrap();
    assert_eq!(f.launches().len(), 2);
    assert_eq!(f.questions().len(), 3, "confirmed once, not asked again");

    // Only the modification time changed: asked again too.
    let file = std::fs::OpenOptions::new().write(true).open(&exe).unwrap();
    file.set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(3600)).unwrap();
    drop(file);
    f.answer(None);
    assert!(f.host.open_in_fiji(f.handle).is_err());
    assert_eq!(f.launches().len(), 2);
    // Whatever is picked at the confirmation must be valid too.
    std::fs::write(&exe, b"YY").unwrap();
    f.answer(Some(&f.engine.image.clone()));
    assert!(matches!(f.host.open_in_fiji(f.handle), Err(EditorError::Invalid(_))));
    assert_eq!(f.launches().len(), 2);
}

#[test]
fn every_refused_location_is_refused() {
    let f = fixture(true);
    let probes = SystemProbes;
    let none: Vec<PathBuf> = Vec::new();
    let good = f.fake_fiji("Fiji.app", "fiji-windows-x64.exe");
    assert_eq!(validate_exe(&good, &none, &probes).unwrap().path, real(&good));
    let invalid = |p: &Path, forbidden: &[PathBuf], probes: &dyn Probes| matches!(validate_exe(p, forbidden, probes), Err(EditorError::Invalid(_)));
    // Names and kinds.
    for name in ["cmd.exe", "fiji.bat", "notfiji.exe", "fiji-windows-x64.exe.lnk"] {
        assert!(invalid(&f.fake_fiji("Fiji.app", name), &none, &probes), "{name}");
    }
    let folder = f.engine.dir.join("dirs").join("fiji.exe");
    std::fs::create_dir_all(&folder).unwrap();
    assert!(invalid(&folder, &none, &probes), "a folder is not a program");
    assert!(matches!(validate_exe(&f.engine.dir.join("gone").join("Fiji.exe"), &none, &probes), Err(EditorError::NotFound(_))));
    // Paths that are not plain local paths.
    let s = good.to_string_lossy().to_string();
    for p in [
        r"\\server\share\Fiji.app\fiji-windows-x64.exe".to_string(),
        r"\\?\UNC\server\share\Fiji.app\fiji-windows-x64.exe".to_string(),
        format!(r"\\?\{s}"),
        format!(r"\\.\{s}"),
        "fiji-windows-x64.exe".to_string(),
        s.replace(r"\Fiji.app\", r"\Fiji.app\..\Fiji.app\"),
    ] {
        assert!(invalid(Path::new(&p), &none, &probes), "{p}");
    }
    // Network, removable, CD and RAM drives, and unknown ones (as GetDriveTypeW reports them).
    for drive in [0u32, 1, 2, 4, 5, 6] {
        *f.probes.drive.lock().unwrap() = Some(drive);
        let err = validate_exe(&good, &none, &*f.probes).unwrap_err();
        assert!(matches!(&err, EditorError::Invalid(m) if m.contains("fixed local drive")), "{drive}: {err:?}");
    }
    *f.probes.drive.lock().unwrap() = Some(DRIVE_FIXED);
    assert!(validate_exe(&good, &none, &*f.probes).is_ok());
    // Its real path is elsewhere (a substituted drive, a link the walk could not see) or on a share.
    for elsewhere in [r"\\?\D:\Other\fiji-windows-x64.exe", r"\\?\UNC\server\share\fiji-windows-x64.exe"] {
        *f.probes.final_path.lock().unwrap() = Some(PathBuf::from(elsewhere));
        assert!(invalid(&good, &none, &*f.probes), "{elsewhere}");
    }
    *f.probes.final_path.lock().unwrap() = None;
    // A junction anywhere on the path (mklink /J needs no privilege).
    let target = f.engine.dir.join("real fiji");
    std::fs::create_dir_all(&target).unwrap();
    std::fs::write(target.join("fiji-windows-x64.exe"), b"MZ").unwrap();
    let junction = f.engine.dir.join("linked fiji");
    let made = std::process::Command::new("cmd").args(["/C", "mklink", "/J"]).arg(&junction).arg(&target).output().unwrap();
    assert!(made.status.success(), "mklink /J failed: {}", String::from_utf8_lossy(&made.stderr));
    let through = junction.join("fiji-windows-x64.exe");
    let err = validate_exe(&through, &none, &probes).unwrap_err();
    assert!(matches!(&err, EditorError::Invalid(m) if m.contains("reparse point")), "{err:?}");
    assert!(validate_exe(&target.join("fiji-windows-x64.exe"), &none, &probes).is_ok(), "the real location is fine");
    // The experiment's folders, the staged folder, the per-user CellQuant folders, temp folders.
    let forbidden = vec![
        f.engine.dir.join("plate 1"),
        f.engine.dir.join("plate 1_output"),
        f.engine.staged.clone(),
        f.engine.dir.join("AppData CellQuant"),
        f.engine.dir.join("Temp"),
    ];
    for dir in ["plate 1", "plate 1/c1", "plate 1_output/masks", "staged", "AppData CellQuant/cache", "Temp"] {
        let p = f.fake_fiji(dir, "fiji-windows-x64.exe");
        let err = validate_exe(&p, &forbidden, &probes).unwrap_err();
        assert!(matches!(&err, EditorError::Invalid(m) if m.contains("never started from")), "{dir}: {err:?}");
    }
    assert!(validate_exe(&good, &forbidden, &probes).is_ok());
}

#[test]
fn a_kept_program_in_a_refused_place_is_never_started() {
    let f = fixture(true);
    // Chosen while it passed the checks that need no session; at launch the
    // session's own folders (dataset, output, staged) refuse it.
    for (dir, name) in [("plate 1", "fiji-windows-x64.exe"), ("plate 1_output", "ImageJ-win64.exe"), ("staged", "ImageJ-win64.exe")] {
        let planted = f.fake_fiji(dir, name);
        f.choose(&planted);
        let err = f.host.open_in_fiji(f.handle).unwrap_err();
        assert!(matches!(&err, EditorError::Invalid(m) if m.contains("never started from")), "{dir}: {err:?}");
    }
    assert!(f.launches().is_empty());
    assert!(f.engine.roisets.lock().unwrap().is_empty(), "nothing is written for a refused program");
}

#[test]
fn launch_arguments_are_only_files_of_the_experiment() {
    let f = fixture(true);
    let masks = f.engine.roiset.parent().unwrap().to_path_buf();
    std::fs::write(&f.engine.roiset, b"PK").unwrap();
    assert_eq!(launch_arg(&f.engine.roiset, &masks, "RoiSet").unwrap(), real(&f.engine.roiset));
    for bad in ["-Dpython.home=x", "-batch", "--headless", "-macro evil.ijm"] {
        let err = launch_arg(Path::new(bad), &masks, "image").unwrap_err();
        assert!(matches!(&err, EditorError::Invalid(m) if m.contains("option")), "{bad}: {err:?}");
    }
    let outside = f.engine.dir.join("from fiji").join("RoiSet.zip");
    assert!(matches!(launch_arg(&outside, &masks, "RoiSet"), Err(EditorError::Invalid(_))));
    assert!(launch_arg(Path::new(r"\\server\share\x.tif"), &masks, "image").is_err());
    assert!(launch_arg(&masks.join("missing.zip"), &masks, "RoiSet").is_err());

    // The image file gone: nothing is started.
    let f = fixture(true);
    let exe = f.fake_fiji("Fiji b", "fiji-windows-x64.exe");
    f.choose(&exe);
    std::fs::remove_file(&f.engine.image).unwrap();
    assert!(f.host.open_in_fiji(f.handle).is_err(), "the image must exist");
    assert!(f.launches().is_empty());
}

#[test]
fn open_in_fiji_refused_for_view_only() {
    let f = fixture(false);
    let exe = f.fake_fiji("Fiji.app", "fiji-windows-x64.exe");
    f.choose(&exe);
    let err = f.host.open_in_fiji(f.handle).unwrap_err();
    assert!(matches!(err, EditorError::ViewOnly(_)), "{err:?}");
    let preview = f.host.open(OpenRequest { preview: true, ..request() }).unwrap();
    assert!(matches!(f.host.open_in_fiji(preview.handle), Err(EditorError::ViewOnly(_))));
    assert!(f.launches().is_empty());
    assert!(f.engine.roisets.lock().unwrap().is_empty());
    assert_eq!(f.questions(), vec![CHOOSE_TITLE.to_string()], "the shared gate answers before Fiji is looked for");
}

#[test]
fn open_in_fiji_refuses_a_preview_of_an_editable_mask_first() {
    let f = fixture(true);
    f.host.close(f.handle).unwrap();
    let preview = f.host.open(OpenRequest { preview: true, ..request() }).unwrap();
    let exe = f.fake_fiji("Fiji.app", "fiji-windows-x64.exe");
    f.choose(&exe);
    assert!(matches!(f.host.open_in_fiji(preview.handle), Err(EditorError::ViewOnly(_))));
    assert!(f.launches().is_empty());
    assert!(f.engine.roisets.lock().unwrap().is_empty());
}

#[test]
fn fiji_names_are_checked() {
    assert!(fiji::is_fiji_name("fiji-windows-x64.exe") && fiji::is_fiji_name("ImageJ-win64.exe"));
    assert!(!fiji::is_fiji_name("cmd.exe"));
}

// ── the one edit gate (integration of Task 12 with the editor fixes) ──

/// While an import runs on the image (it holds the image's operation flag),
/// the edit gate refuses everything else that changes the mask or writes its
/// RoiSet: an edit, an undo, a second import and Open in Fiji (which would
/// write the RoiSet from the mask without the import). Nothing is launched.
#[test]
fn while_an_import_runs_edits_a_second_import_and_open_in_fiji_are_refused() {
    use cellquant_desktop_lib::editor::OP_RUNNING;
    let f = fixture(true);
    let exe = f.fake_fiji("Fiji.app", "fiji-windows-x64.exe");
    f.choose(&exe);
    f.host.edit(f.handle, &EditOp::Delete { ids: vec![2] }).unwrap();
    let (host, handle, roi) = (f.host.clone(), f.handle, f.roi_file.to_str().unwrap().to_string());
    let seen: Arc<Mutex<Vec<(&'static str, Result<(), EditorError>)>>> = Arc::default();
    let record = Arc::clone(&seen);
    let rois = imported();
    f.on_import(move |e, req| {
        let mut r = record.lock().unwrap();
        r.push(("fiji", host.open_in_fiji(handle)));
        r.push(("edit", host.edit(handle, &EditOp::Delete { ids: vec![1] }).map(drop)));
        r.push(("undo", host.undo(handle).map(drop)));
        r.push(("import", host.import_rois(handle, &roi, ImportMode::Add).map(drop)));
        drop(r);
        e.combine(req, &rois, 2)
    });
    let result = f.import(ImportMode::Add).unwrap();
    assert!(result.meta.edit_id > 0, "the import itself applied");
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 8, "asked while the preview ran and again while the import was applied");
    for (what, r) in seen.iter() {
        assert!(matches!(r, Err(EditorError::Invalid(m)) if m == OP_RUNNING), "{what}: {r:?}");
    }
    assert!(f.launches().is_empty(), "Fiji was not started");
    assert!(f.engine.roisets.lock().unwrap().is_empty(), "no RoiSet was written");
    let asked = f.engine.imports.lock().unwrap().iter().map(|r| r.dry_run).collect::<Vec<_>>();
    assert_eq!(asked, vec![true, false], "the preview and the apply; the second import never reached the engine");
    assert_eq!(f.labels().at(15, 15), 1, "the refused delete changed nothing");
    // Undo takes back the import, then the delete made before it.
    f.host.undo(f.handle).unwrap();
    assert_eq!(f.labels().at(15, 15), 1);
    assert_eq!(f.labels().at(310, 110), 0);
}

/// A save conflict waiting for the person: Open in Fiji is refused with the
/// gate's reason before Fiji is looked for (no dialog, no RoiSet, no launch),
/// and an import is refused without the engine being asked.
#[test]
fn a_store_in_conflict_refuses_open_in_fiji_and_import() {
    use cellquant_desktop_lib::editor::IN_CONFLICT;
    let f = fixture(true);
    let exe = f.fake_fiji("Fiji.app", "fiji-windows-x64.exe");
    f.choose(&exe);
    f.host.edit(f.handle, &EditOp::Delete { ids: vec![2] }).unwrap();
    // The mask file is replaced outside the editor: the next save is a conflict.
    write_mask(&f.engine.mask, &Labels::new().rect((100, 100, 140, 140), 7));
    assert!(f.host.save(f.handle).is_err(), "the save finds the conflict");
    let err = f.host.open_in_fiji(f.handle).unwrap_err();
    assert!(matches!(&err, EditorError::ViewOnly(m) if m == IN_CONFLICT), "{err:?}");
    assert_eq!(f.questions(), vec![CHOOSE_TITLE.to_string()], "Fiji was not asked about again");
    assert!(f.engine.roisets.lock().unwrap().is_empty());
    assert!(f.launches().is_empty());
    f.engine_imports(imported());
    assert!(matches!(f.import(ImportMode::Add), Err(EditorError::ViewOnly(m)) if m == IN_CONFLICT));
    assert!(f.engine.imports.lock().unwrap().is_empty(), "the engine was not asked");
}

// ── preview, then apply exactly what was shown (final-review I-IJ1/I-IJ2) ──

#[test]
fn a_preview_changes_nothing_and_says_what_the_import_would_do() {
    let f = fixture(true);
    f.engine_imports(imported());
    let preview = f.host.preview_import(f.handle, f.roi_file.to_str().unwrap(), ImportMode::Add).unwrap();
    assert_eq!(f.labels(), two_cells(), "nothing applied");
    assert_eq!(f.undo_len(), 0);
    assert!(f.engine.staged_files().is_empty(), "a preview stages nothing");
    assert_eq!((preview.mode.as_str(), preview.file.as_str()), ("add", "RoiSet.zip"));
    assert!(preview.lines.iter().any(|l| l == "2 ROIs become new cells (a, b)"), "{:?}", preview.lines);
    assert!(preview.lines.iter().any(|l| l.starts_with("1 ROIs are left out: l: a straight line")), "{:?}", preview.lines);
    let req = f.engine.imports.lock().unwrap()[0].clone();
    assert!(req.dry_run && req.expect_sha256.is_none());
    // Applied: the engine is asked for exactly the file the preview read.
    let result = f.host.apply_import(f.handle, preview.token).unwrap();
    assert!(result.meta.edit_id > 0);
    let req = f.engine.imports.lock().unwrap()[1].clone();
    assert!(!req.dry_run);
    assert_eq!(req.expect_sha256.as_deref(), Some("0".repeat(64).as_str()));
    // A token is used once.
    assert!(matches!(f.host.apply_import(f.handle, preview.token), Err(EditorError::Invalid(m)) if m.contains("no longer current")));
}

#[test]
fn an_edit_between_the_preview_and_the_apply_refuses_the_apply() {
    let f = fixture(true);
    f.engine_imports(imported());
    let preview = f.host.preview_import(f.handle, f.roi_file.to_str().unwrap(), ImportMode::Replace).unwrap();
    f.host.edit(f.handle, &EditOp::Delete { ids: vec![2] }).unwrap();
    let err = f.host.apply_import(f.handle, preview.token).unwrap_err();
    assert!(matches!(&err, EditorError::Invalid(m) if m.contains("changed since the import's summary")), "{err:?}");
    assert_eq!(f.engine.imports.lock().unwrap().len(), 1, "only the preview reached the engine");
    assert_eq!(f.undo_len(), 1, "only the person's delete");
    // A newer preview replaces the older one.
    let first = f.host.preview_import(f.handle, f.roi_file.to_str().unwrap(), ImportMode::Replace).unwrap();
    let second = f.host.preview_import(f.handle, f.roi_file.to_str().unwrap(), ImportMode::Add).unwrap();
    assert!(f.host.apply_import(f.handle, first.token).is_err());
    assert!(f.host.apply_import(f.handle, second.token).is_ok());
}

/// The ROI file's path comes from the webview: Rust checks it before the
/// engine reads anything (final-review residual c).
#[test]
fn the_roi_file_path_is_checked_in_rust_before_the_engine_reads_it() {
    let f = fixture(true);
    f.engine_imports(imported());
    let refused = |path: &str, why: &str| {
        let err = f.host.preview_import(f.handle, path, ImportMode::Add).unwrap_err();
        assert!(matches!(&err, EditorError::Invalid(m) | EditorError::NotFound(m) if m.contains(why)), "{path}: {err:?}");
    };
    refused(r"\\fileserver\lab\RoiSet.zip", "network share");
    refused(r"\\?\C:\x\RoiSet.zip", "\\\\?\\");
    refused(r"\\.\PhysicalDrive0", "device");
    refused("relative.zip", "drive letter");
    let txt = f.roi_file.with_extension("txt");
    std::fs::write(&txt, b"x").unwrap();
    refused(txt.to_str().unwrap(), ".roi file or a RoiSet .zip");
    // Through a junction.
    let real = f.engine.dir.join("real rois");
    std::fs::create_dir_all(&real).unwrap();
    std::fs::write(real.join("set.zip"), b"PK\x05\x06").unwrap();
    let junction = f.engine.dir.join("via junction");
    let ok = std::process::Command::new("cmd").args(["/c", "mklink", "/J"]).arg(&junction).arg(&real).output().unwrap();
    assert!(ok.status.success());
    refused(junction.join("set.zip").to_str().unwrap(), "reparse point");
    // A folder named like a RoiSet.
    let dir = f.engine.dir.join("folder.zip");
    std::fs::create_dir_all(&dir).unwrap();
    refused(dir.to_str().unwrap(), "not a regular file");
    // Larger than any ROI set the engine reads.
    let huge = f.engine.dir.join("huge.zip");
    std::fs::File::create(&huge).unwrap().set_len(fiji_trust::MAX_ROI_FILE_BYTES + 1).unwrap();
    refused(huge.to_str().unwrap(), "larger than");
    // Not on a fixed drive (as a USB stick or a mapped drive would be): refused, unless the
    // file is in the experiment's own folders.
    *f.probes.drive.lock().unwrap() = Some(2);
    refused(f.roi_file.to_str().unwrap(), "fixed local drive");
    let inside = f.engine.mask.with_file_name("A1_RoiSet.zip");
    std::fs::write(&inside, b"PK\x05\x06").unwrap();
    assert!(f.host.preview_import(f.handle, inside.to_str().unwrap(), ImportMode::Add).is_ok());
    let asked = f.engine.imports.lock().unwrap().clone();
    assert_eq!(asked.len(), 1, "the engine read only the file in the experiment's folder");
    assert_eq!(fiji_trust::validate_roi_file(&inside, &[], &SystemProbes).unwrap().path, real_path(&inside));
}

fn real_path(p: &Path) -> PathBuf {
    let r = std::fs::canonicalize(p).unwrap();
    PathBuf::from(r.to_string_lossy().trim_start_matches(r"\\?\").to_string())
}

// ── the import summary says only what is known ──────────────────────────────

fn changed_import(sidecar: &str, n_changed: u32, changed_differ: u32) -> StagedImport {
    StagedImport {
        n_rois: n_changed,
        n_changed,
        changed: (1..=n_changed).map(|i| format!("Cell_{i}")).collect(),
        changed_differ,
        sidecar: sidecar.into(),
        ..Default::default()
    }
}

#[test]
fn an_roiset_of_an_earlier_mask_says_so_and_counts_the_cells_that_differ() {
    let lines = fiji::summary_lines(&changed_import("earlier", 43, 2), ImportMode::Replace);
    assert_eq!(lines[0], "This ROI set was saved from an earlier version of the mask; 2 cells differ from the current mask");
    assert!(lines[1].starts_with("43 cells are redrawn from their ROIs (Cell_1, Cell_2"), "{lines:?}");
    assert!(lines[1].ends_with("; 41 of them already match the current mask"), "{lines:?}");
    assert!(lines.iter().all(|l| !l.contains("Fiji")), "where the file was edited is not known: {lines:?}");
}

#[test]
fn a_deleted_cell_coming_back_from_an_earlier_roiset_counts_as_differing() {
    // Written, then cell 23 deleted, then the same RoiSet imported: the other
    // cells are redrawn exactly as they are, Cell_23 becomes a cell again.
    let mut s = changed_import("earlier", 43, 0);
    s.n_new = 1;
    s.new = vec!["Cell_23".into()];
    let lines = fiji::summary_lines(&s, ImportMode::Replace);
    assert_eq!(lines[0], "This ROI set was saved from an earlier version of the mask; 1 cell differs from the current mask");
    assert!(lines[1].ends_with("; they already match the current mask"), "{lines:?}");
    assert_eq!(lines[2], "1 ROIs become new cells (Cell_23)");
}

#[test]
fn one_differing_cell_is_singular() {
    let lines = fiji::summary_lines(&changed_import("earlier", 1, 1), ImportMode::Add);
    assert_eq!(lines[0], "This ROI set was saved from an earlier version of the mask; 1 cell differs from the current mask");
    assert_eq!(lines[1], "1 cell is redrawn from its ROI (Cell_1)");
}

#[test]
fn a_current_sidecar_says_the_rois_differ_from_what_cellquant_wrote() {
    let lines = fiji::summary_lines(&changed_import("current", 2, 2), ImportMode::Add);
    assert_eq!(lines, vec!["2 cells differ from what CellQuant wrote into this ROI set and are redrawn from their ROIs (Cell_1, Cell_2)"]);
}

#[test]
fn without_a_sidecar_nothing_is_claimed_about_edits() {
    for sidecar in ["unknown", ""] {
        let lines = fiji::summary_lines(&changed_import(sidecar, 3, 0), ImportMode::Add);
        assert_eq!(
            lines,
            vec!["3 cells of the mask have an ROI of their name and are redrawn from it (Cell_1, Cell_2, Cell_3); they already match the current mask"],
            "sidecar {sidecar:?}"
        );
    }
}

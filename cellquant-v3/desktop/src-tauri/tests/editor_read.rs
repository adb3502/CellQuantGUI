//! Read side of the ROI editor: `.npy` label masks, the engine's image
//! pyramids, the tiled label store and the open / tiles / pick IPC, driven
//! through `EditorHost` with a fake engine.
//!
//! Coordinates are `x` = column, `y` = row, row 0 at the top, everywhere here.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cellquant_desktop_lib::editor::engine_api::{CommitRequest, Committed, EngineApi, Prepared};
use cellquant_desktop_lib::editor::labels::{fingerprint_of, LabelStore, MemBudget};
use cellquant_desktop_lib::editor::npy::{self, LabelDtype};
use cellquant_desktop_lib::editor::pyramid::{Pyramid, TileData};
use cellquant_desktop_lib::editor::stats::{cancelled, CellStats};
use cellquant_desktop_lib::editor::{
    check_staged, protocol, EditorError, EditorHost, EventSink, MaskKind, OpenRequest, TileReq,
};

// ── helpers ──────────────────────────────────────────────

/// A temporary directory whose path contains spaces.
fn spaced_dir(prefix: &str) -> tempfile::TempDir {
    tempfile::Builder::new().prefix(prefix).tempdir().expect("create temp dir")
}

/// A complete `.npy` file, built by hand from the format spec (not by numpy).
fn npy_bytes(descr: &str, h: usize, w: usize, fortran: bool, version: u8, data: &[u8]) -> Vec<u8> {
    let dict = format!(
        "{{'descr': '{descr}', 'fortran_order': {}, 'shape': ({h}, {w}), }}",
        if fortran { "True" } else { "False" }
    );
    let prefix = if version == 1 { 10 } else { 12 };
    let mut header = dict.into_bytes();
    let pad = (64 - (prefix + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat(b' ').take(pad));
    header.push(b'\n');
    let mut out = b"\x93NUMPY".to_vec();
    out.extend([version, 0]);
    if version == 1 {
        out.extend((header.len() as u16).to_le_bytes());
    } else {
        out.extend((header.len() as u32).to_le_bytes());
    }
    out.extend(header);
    out.extend(data);
    out
}

/// Little-endian element bytes for `descr`.
fn encode(descr: &str, values: &[i128]) -> Vec<u8> {
    let mut out = Vec::new();
    for &v in values {
        match &descr[1..] {
            "u1" => out.push(v as u8),
            "u2" => out.extend((v as u16).to_le_bytes()),
            "i2" => out.extend((v as i16).to_le_bytes()),
            "i4" => out.extend((v as i32).to_le_bytes()),
            "u4" => out.extend((v as u32).to_le_bytes()),
            "i8" => out.extend((v as i64).to_le_bytes()),
            "u8" => out.extend((v as u64).to_le_bytes()),
            other => panic!("no encoder for {other}"),
        }
    }
    out
}

/// Write a C-order mask whose pixel (x, y) is `f(x, y)`.
fn write_mask(path: &Path, descr: &str, w: usize, h: usize, f: impl Fn(usize, usize) -> i128) {
    let values: Vec<i128> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| f(x, y)).collect();
    std::fs::write(path, npy_bytes(descr, h, w, false, 1, &encode(descr, &values))).unwrap();
}

/// A large all-zero `<i4` C-order mask made with `set_len` (no data is
/// written), plus a few non-zero pixels. The file is marked sparse first, so a
/// pixel near the end does not make NTFS zero-fill (write) everything before it.
fn sparse_mask(path: &Path, w: u64, h: u64, pixels: &[(u64, u64, i32)]) {
    let header = npy_bytes("<i4", h as usize, w as usize, false, 1, &[]);
    std::fs::write(path, &header).unwrap();
    let sparse = std::process::Command::new("fsutil").args(["sparse", "setflag"]).arg(path).output().unwrap();
    assert!(sparse.status.success(), "fsutil sparse setflag: {}", String::from_utf8_lossy(&sparse.stdout));
    let file = OpenOptions::new().write(true).open(path).unwrap();
    file.set_len(header.len() as u64 + w * h * 4).unwrap();
    for &(x, y, v) in pixels {
        file.seek_write(&v.to_le_bytes(), header.len() as u64 + (y * w + x) * 4).unwrap();
    }
}

fn read_all(path: &Path) -> (npy::NpyHeader, Vec<u32>) {
    let f = File::open(path).unwrap();
    let hdr = npy::read_header(&f).unwrap();
    let mut out = vec![0u32; (hdr.width * hdr.height) as usize];
    npy::read_rect(&f, &hdr, 0, 0, hdr.width, hdr.height, &mut out).unwrap();
    (hdr, out)
}

fn pyramid_fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/editor/pyramid_small")
}

fn open_store(path: &Path, budget: Arc<MemBudget>) -> LabelStore {
    let hdr = npy::read_header(&File::open(path).unwrap()).unwrap();
    let fp = fingerprint_of(path).unwrap();
    LabelStore::open(path.to_path_buf(), fp, hdr.width, hdr.height, budget).unwrap()
}

/// Label at apron coordinates (ax, ay) of a tile: (0, 0) is the apron corner.
fn apron_at(tile: &cellquant_desktop_lib::editor::labels::LabelTile, ax: usize, ay: usize) -> u32 {
    tile.ids[ay * (tile.w as usize + 2) + ax]
}

struct FakeEngine {
    answer: Box<dyn Fn(&OpenRequest) -> Result<Prepared, EditorError> + Send + Sync>,
    calls: AtomicUsize,
}

impl EngineApi for FakeEngine {
    fn prepare(&self, req: &OpenRequest) -> Result<Prepared, EditorError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        (self.answer)(req)
    }

    fn commit(&self, _req: &CommitRequest) -> Result<Committed, EditorError> {
        Err(EditorError::EngineUnavailable("these tests do not commit".into()))
    }
}

fn fake(answer: impl Fn(&OpenRequest) -> Result<Prepared, EditorError> + Send + Sync + 'static) -> Arc<FakeEngine> {
    Arc::new(FakeEngine { answer: Box::new(answer), calls: AtomicUsize::new(0) })
}

/// What `prepare` answers for a mask at `mask` (no image channels).
fn prepared(mask: &Path, w: u32, h: u32, staged: &Path) -> Prepared {
    Prepared {
        width: w,
        height: h,
        kind: MaskKind::Cell,
        editable: true,
        view_only_reason: None,
        available_kinds: vec!["cell".into()],
        login: "tester".into(),
        mask_path: mask.to_path_buf(),
        mask_exists: mask.exists(),
        mask_fingerprint: fingerprint_of(mask).unwrap(),
        // `<mask dir>/.edits/<mask file>.cqj`, as the engine names it.
        journal_path: Some(mask.parent().unwrap().join(".edits").join(format!("{}.cqj", mask.file_name().unwrap().to_str().unwrap()))),
        roiset_path: None,
        fiji_image_path: None,
        staged_dir: staged.to_path_buf(),
        channels: Vec::new(),
    }
}

type Events = Arc<Mutex<Vec<(String, serde_json::Value)>>>;

fn host_with(engine: Arc<FakeEngine>, cap_bytes: u64) -> (EditorHost, Events) {
    let events: Events = Arc::default();
    let sink = Arc::clone(&events);
    let on_event: EventSink = Arc::new(move |name: &str, payload| sink.lock().unwrap().push((name.to_string(), payload)));
    (EditorHost::new(engine, Arc::new(MemBudget::new(cap_bytes)), on_event), events)
}

fn request(base: &str, kind: MaskKind, preview: bool) -> OpenRequest {
    OpenRequest { session_id: "s 1".into(), condition: "c1".into(), base_name: base.into(), kind, preview }
}

fn label(level: u8, tx: u32, ty: u32) -> TileReq {
    TileReq { layer: 0, level, tx, ty }
}

/// One decoded record of an `editor_tiles` batch (decoded here independently
/// of the encoder, from the documented layout).
#[derive(Debug)]
struct Record {
    layer: u8,
    level: u8,
    dtype: u8,
    apron: u8,
    tx: u32,
    ty: u32,
    w: u16,
    h: u16,
    payload: Vec<u8>,
}

fn decode_batch(bytes: &[u8]) -> Vec<Record> {
    let mut out = Vec::new();
    let mut at = 0;
    let u32_at = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    let u16_at = |i: usize| u16::from_le_bytes(bytes[i..i + 2].try_into().unwrap());
    while at < bytes.len() {
        let len = u32_at(at + 16) as usize;
        out.push(Record {
            layer: bytes[at],
            level: bytes[at + 1],
            dtype: bytes[at + 2],
            apron: bytes[at + 3],
            tx: u32_at(at + 4),
            ty: u32_at(at + 8),
            w: u16_at(at + 12),
            h: u16_at(at + 14),
            payload: bytes[at + 20..at + 20 + len].to_vec(),
        });
        at += 20 + len;
    }
    assert_eq!(at, bytes.len(), "batch ends exactly after its last record");
    out
}

fn u32s(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn pairs(record: &Record) -> Vec<(u32, u32)> {
    assert_eq!(record.layer, 255);
    u32s(&record.payload).chunks_exact(2).map(|p| (p[0], p[1])).collect()
}

fn wait_cells_ready(host: &EditorHost, handle: u32) -> cellquant_desktop_lib::editor::CellsInfo {
    let deadline = Instant::now() + Duration::from_secs(300);
    loop {
        let cells = host.cells(handle).unwrap();
        if cells.ready {
            return cells;
        }
        assert_eq!(cells.error, None, "the cell scan failed");
        assert!(Instant::now() < deadline, "cell scan did not finish");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Every file under `dir` with its size, for "touched no files" checks.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, u64> {
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let entry = entry.unwrap();
            let meta = entry.metadata().unwrap();
            if meta.is_dir() {
                stack.push(entry.path());
            }
            out.insert(entry.path(), if meta.is_dir() { 0 } else { meta.len() });
        }
    }
    out
}

const HUGE_SIDE: u64 = 20_000;

/// A test's temporary directory. Dropping it (also when the test panics)
/// first cancels and waits for the cell scans it tracks, so no scan still
/// reads a file when the directory is removed.
struct Workspace {
    scans: Mutex<Vec<CellStats>>,
    dir: tempfile::TempDir,
}

impl Workspace {
    fn new(prefix: &str) -> Workspace {
        Workspace { scans: Mutex::default(), dir: spaced_dir(prefix) }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn track(&self, host: &EditorHost, handle: u32) -> CellStats {
        let stats = host.store(handle).unwrap().stats.clone();
        self.scans.lock().unwrap_or_else(|e| e.into_inner()).push(stats.clone());
        stats
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        for scan in self.scans.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            scan.cancel();
            let _ = scan.wait_ready();
        }
    }
}

/// A 20000x20000 `<i4` mask (1.6 GB logical, sparse on disk) with id 3 at
/// (0, 0) and id 7 at the last pixel.
fn huge_mask(ws: &Workspace) -> PathBuf {
    let mask = ws.path().join("A1_masks.npy");
    sparse_mask(&mask, HUGE_SIDE, HUGE_SIDE, &[(0, 0, 3), (HUGE_SIDE - 1, HUGE_SIDE - 1, 7)]);
    mask
}

// ── npy ──────────────────────────────────────────────────

#[test]
fn npy_reads_all_supported_dtypes_and_fortran_order() {
    let dir = spaced_dir("cq npy ");
    // 3 wide, 2 high: v(x, y) = 1 + x + 10y.
    let c_order: Vec<i128> = vec![1, 2, 3, 11, 12, 13];
    let f_order: Vec<i128> = vec![1, 11, 2, 12, 3, 13];
    let cases = [
        ("<u2", LabelDtype::U16, 1u8, false),
        ("<i4", LabelDtype::I32, 2, false),
        ("<i8", LabelDtype::I64, 3, false),
        ("|u1", LabelDtype::U8, 1, false),
        ("<i2", LabelDtype::I16, 1, false),
        ("<u4", LabelDtype::U32, 1, false),
        ("<u8", LabelDtype::U64, 2, false),
        ("<i4", LabelDtype::I32, 1, true),
    ];
    for (i, (descr, dtype, version, fortran)) in cases.into_iter().enumerate() {
        let path = dir.path().join(format!("m {i}.npy"));
        let values = if fortran { &f_order } else { &c_order };
        std::fs::write(&path, npy_bytes(descr, 2, 3, fortran, version, &encode(descr, values))).unwrap();
        let (hdr, all) = read_all(&path);
        let case = format!("{descr} v{version} fortran={fortran}");
        assert_eq!((hdr.dtype, hdr.width, hdr.height, hdr.fortran), (dtype, 3, 2, fortran), "{case}");
        assert_eq!(all, vec![1, 2, 3, 11, 12, 13], "{case}");
        let mut sub = vec![0u32; 2];
        npy::read_rect(&File::open(&path).unwrap(), &hdr, 1, 1, 2, 1, &mut sub).unwrap();
        assert_eq!(sub, vec![12, 13], "{case}");
    }

    // Ids above i32::MAX survive in unsigned and 64-bit files.
    let big = dir.path().join("big.npy");
    std::fs::write(&big, npy_bytes("<u8", 1, 2, false, 1, &encode("<u8", &[4_000_000_000, 0]))).unwrap();
    assert_eq!(read_all(&big).1, vec![4_000_000_000, 0]);
}

#[test]
fn npy_rejects_negative_labels() {
    let dir = spaced_dir("cq npy neg ");
    let out_of_range = EditorError::Invalid("label value out of range".into());
    for (descr, values) in [("<i4", [5i128, -1]), ("<i2", [-3, 0]), ("<i8", [1, 1 << 32])] {
        let path = dir.path().join(format!("bad {}.npy", &descr[1..]));
        std::fs::write(&path, npy_bytes(descr, 1, 2, false, 1, &encode(descr, &values))).unwrap();
        let f = File::open(&path).unwrap();
        let hdr = npy::read_header(&f).unwrap();
        let mut out = vec![0u32; 2];
        assert_eq!(npy::read_rect(&f, &hdr, 0, 0, 2, 1, &mut out), Err(out_of_range.clone()), "{descr}");
        // The store reports it too, rather than showing a wrong tile.
        let store = open_store(&path, Arc::new(MemBudget::new(1 << 30)));
        assert_eq!(store.tile(0, 0, 0).err(), Some(out_of_range.clone()), "{descr}");
    }
}

// ── pyramid ──────────────────────────────────────────────

#[test]
fn reads_python_pyramid_fixture_upright() {
    let pyr = Pyramid::open(&pyramid_fixture()).unwrap();
    assert_eq!((pyr.width, pyr.height), (1300, 700));
    assert_eq!(pyr.levels.len(), 3);
    assert_eq!((pyr.levels[0].cols, pyr.levels[0].rows), (3, 2));
    assert_eq!((pyr.display_min, pyr.display_max), (136.0, 3260.0));

    let value = |level: u8, x: u32, y: u32| -> u16 {
        let (w, _) = pyr.tile_size(level, x / 512, y / 512).unwrap();
        match pyr.read_tile(level, x / 512, y / 512).unwrap() {
            TileData::U16(v) => v[((y % 512) * w + x % 512) as usize],
            TileData::F32(_) => panic!("the fixture is u16"),
        }
    };

    // The three values README.txt promises, parsed from it.
    let readme = std::fs::read_to_string(pyramid_fixture().join("README.txt")).unwrap();
    let mut checked = 0;
    for line in readme.lines().filter(|l| l.trim_start().starts_with('(') && l.contains("->")) {
        let nums: Vec<u32> = line
            .split(|c: char| !c.is_ascii_digit())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(value(0, nums[0], nums[1]) as u32, nums[2], "{line}");
        checked += 1;
    }
    assert_eq!(checked, 3);

    // Row 0 is the top: the ramp grows by 3 per row going down.
    assert_eq!(value(0, 0, 699), 3 * 699);
    // Level 1 is the rounded 2x2 mean: (8x + 24y + 8 + 2) // 4 = 2x + 6y + 2.
    assert_eq!(value(1, 100, 50), 2 * 100 + 6 * 50 + 2);
    assert_eq!(value(1, 600, 300), 2 * 600 + 6 * 300 + 2);
}

#[test]
fn edge_tiles_are_cropped_to_image() {
    let pyr = Pyramid::open(&pyramid_fixture()).unwrap();
    assert_eq!(pyr.tile_size(0, 2, 1).unwrap(), (276, 188));
    match pyr.read_tile(0, 2, 1).unwrap() {
        TileData::U16(v) => {
            assert_eq!(v.len(), 276 * 188);
            // Last pixel of the image, (1299, 699).
            assert_eq!(v[187 * 276 + 275], 3396);
        }
        TileData::F32(_) => panic!("u16 expected"),
    }
    assert!(pyr.read_tile(0, 3, 0).is_err(), "no tile column 3");

    let dir = spaced_dir("cq edge ");
    let mask = dir.path().join("A1_masks.npy");
    write_mask(&mask, "<i4", 1300, 700, |x, y| (1 + x + 3 * y) as i128);
    let store = open_store(&mask, Arc::new(MemBudget::new(1 << 30)));
    let tile = store.tile(0, 2, 1).unwrap();
    assert_eq!((tile.w, tile.h, tile.ids.len()), (276, 188, 278 * 190));
    assert_eq!(apron_at(&tile, 276, 188), 1 + 1299 + 3 * 699);
    // The apron beyond the image's right and bottom edges is 0.
    assert!((0..190).all(|ay| apron_at(&tile, 277, ay) == 0));
    assert!((0..278).all(|ax| apron_at(&tile, ax, 189) == 0));
}

// ── label store ──────────────────────────────────────────

#[test]
fn label_tiles_have_correct_apron_across_tile_borders() {
    let dir = spaced_dir("cq apron ");
    let mask = dir.path().join("A1_masks.npy");
    write_mask(&mask, "<i4", 1300, 700, |x, y| (1 + x + 3 * y) as i128);
    let store = open_store(&mask, Arc::new(MemBudget::new(1 << 30)));
    let (a, b, below) = (store.tile(0, 0, 0).unwrap(), store.tile(0, 1, 0).unwrap(), store.tile(0, 0, 1).unwrap());
    assert_eq!((a.w, a.h), (512, 512));
    for ay in 1..=512 {
        assert_eq!(apron_at(&a, 513, ay), apron_at(&b, 1, ay), "right apron of (0,0), row {ay}");
        assert_eq!(apron_at(&b, 0, ay), apron_at(&a, 512, ay), "left apron of (1,0), row {ay}");
    }
    for ax in 1..=512 {
        assert_eq!(apron_at(&a, ax, 513), apron_at(&below, ax, 1), "bottom apron of (0,0), col {ax}");
        assert_eq!(apron_at(&a, ax, 0), 0, "top apron of (0,0) is outside the image");
    }
    assert_eq!(apron_at(&a, 0, 5), 0, "left apron of (0,0) is outside the image");
    // Diagonal corner comes from tile (1, 1).
    assert_eq!(apron_at(&a, 513, 513), (1 + 512 + 3 * 512) as u32);
}

#[test]
fn level_n_samples_level0() {
    let dir = spaced_dir("cq levels ");
    let mask = dir.path().join("A1_masks.npy");
    let v = |x: usize, y: usize| (1 + x + 3 * y) as u32;
    write_mask(&mask, "<i4", 1300, 700, |x, y| v(x, y) as i128);
    let store = open_store(&mask, Arc::new(MemBudget::new(1 << 30)));
    assert_eq!(store.levels(), 3);

    let l1 = store.tile(1, 1, 0).unwrap();
    assert_eq!((l1.w, l1.h), (650 - 512, 350));
    assert_eq!(apron_at(&l1, 1 + 10, 1 + 20), v(2 * (512 + 10), 2 * 20));
    assert_eq!(apron_at(&l1, 0, 1), v(2 * 511, 0), "left apron samples level 0 too");

    let l2 = store.tile(2, 0, 0).unwrap();
    assert_eq!((l2.w, l2.h), (325, 175));
    for (x, y) in [(0, 0), (324, 174), (100, 50)] {
        assert_eq!(apron_at(&l2, x + 1, y + 1), v(4 * x, 4 * y), "level 2 ({x},{y})");
    }
    assert!(store.tile(3, 0, 0).is_err(), "no level 3");
    assert_eq!(store.value_at(1299, 699).unwrap(), v(1299, 699));
}

#[test]
fn memory_cap_evicts_clean_tiles() {
    let dir = spaced_dir("cq cap ");
    let mask = dir.path().join("A1_masks.npy");
    sparse_mask(&mask, 6000, 6000, &[(5, 5, 9)]);
    let cap = 8 * 1024 * 1024;
    let budget = Arc::new(MemBudget::new(cap));
    let store = open_store(&mask, Arc::clone(&budget));
    assert_eq!(store.tile_grid(0), (12, 12));
    let mut read = 0;
    for ty in 0..12 {
        for tx in 0..12 {
            if read == 30 {
                break;
            }
            store.tile(0, tx, ty).unwrap();
            read += 1;
            assert!(budget.label_bytes() <= cap, "after {read} tiles: {} bytes", budget.label_bytes());
        }
    }
    assert!(budget.label_bytes() > 0);
    // An evicted tile reads back correctly.
    assert_eq!(apron_at(&store.tile(0, 0, 0).unwrap(), 6, 6), 9);
}

#[test]
fn cell_scan_reads_c_and_fortran_masks() {
    let dir = spaced_dir("cq scan ");
    // 5 wide, 3 high. Cell 2 is L-shaped; cell 9 is one pixel.
    #[rustfmt::skip]
    let rows: [[i128; 5]; 3] = [
        [0, 2, 2, 0, 0],
        [0, 2, 0, 0, 9],
        [4, 0, 0, 0, 0],
    ];
    let c_order: Vec<i128> = rows.iter().flatten().copied().collect();
    let f_order: Vec<i128> = (0..5).flat_map(|x| (0..3).map(move |y| (x, y))).map(|(x, y)| rows[y][x]).collect();
    for (name, fortran, values) in [("c", false, c_order), ("f", true, f_order)] {
        let path = dir.path().join(format!("{name}.npy"));
        std::fs::write(&path, npy_bytes("<i4", 3, 5, fortran, 1, &encode("<i4", &values))).unwrap();
        let store = open_store(&path, Arc::new(MemBudget::new(1 << 30)));
        let stats = CellStats::scan(&store);
        assert_eq!(stats.wait_ready(), Ok(()), "{name}");
        assert!(stats.ready() && stats.error().is_none());
        assert_eq!(stats.max_id(), 9, "{name}");
        let summary: Vec<(u32, u64, [u32; 4])> = stats.cells().iter().map(|c| (c.id, c.area, c.bbox)).collect();
        assert_eq!(summary, vec![(2, 3, [1, 0, 3, 2]), (4, 1, [0, 2, 1, 3]), (9, 1, [4, 1, 5, 2])], "{name}");
        assert_eq!(stats.get(4).map(|c| c.area), Some(1));
        assert_eq!(stats.get(5), None);
    }

    // A bad label fails the scan: an error and no index at all, not a partial one.
    let bad = dir.path().join("bad.npy");
    std::fs::write(&bad, npy_bytes("<i4", 1, 3, false, 1, &encode("<i4", &[9, 1, -1]))).unwrap();
    let stats = CellStats::scan(&open_store(&bad, Arc::new(MemBudget::new(1 << 30))));
    let out_of_range = EditorError::Invalid("label value out of range".into());
    assert_eq!(stats.wait_ready(), Err(out_of_range.clone()));
    assert_eq!(stats.error(), Some(out_of_range));
    assert!(!stats.ready());
    assert_eq!((stats.max_id(), stats.cells(), stats.get(9)), (0, vec![], None));
}

#[test]
fn failed_scan_is_reported_to_the_webview_and_blocks_edits() {
    let dir = spaced_dir("cq failed scan ");
    let mask = dir.path().join("A1_masks.npy");
    // Tiles away from the bad pixel display fine; the scan reads it all.
    write_mask(&mask, "<i4", 600, 600, |x, y| if (x, y) == (599, 599) { -1 } else { 1 + (x / 100) as i128 });
    let (m, s) = (mask.clone(), dir.path().to_path_buf());
    let (host, events) = host_with(fake(move |_| Ok(prepared(&m, 600, 600, &s))), 1 << 30);
    let info = host.open(request("A1", MaskKind::Cell, false)).unwrap();
    assert!(host.tiles(info.handle, &[label(0, 0, 0)]).is_ok());

    let out_of_range = EditorError::Invalid("label value out of range".into());
    assert_eq!(host.store(info.handle).unwrap().stats.wait_ready(), Err(out_of_range.clone()));
    let cells = host.cells(info.handle).unwrap();
    assert_eq!(
        cells,
        cellquant_desktop_lib::editor::CellsInfo { ready: false, max_id: 0, cells: vec![], error: Some(out_of_range.clone()) }
    );
    assert_eq!(host.editable_store(info.handle).err(), Some(out_of_range));

    let deadline = Instant::now() + Duration::from_secs(10);
    while events.lock().unwrap().is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let expected = serde_json::json!({
        "handle": info.handle, "ready": false, "max_id": 0,
        "error": {"kind": "Invalid", "message": "label value out of range"},
    });
    assert_eq!(*events.lock().unwrap(), vec![("editor://cells".to_string(), expected)]);
    // The wire form of editor_cells in the failed state.
    assert_eq!(
        serde_json::to_value(&cells).unwrap(),
        serde_json::json!({"ready": false, "max_id": 0, "cells": [],
            "error": {"kind": "Invalid", "message": "label value out of range"}})
    );
}

/// The engine commits a save with `os.replace` over the mask while a store
/// is open on it: the store must not block that (it never keeps the mask
/// open), and must notice any replacement it did not make itself.
#[test]
fn engine_can_replace_the_mask_while_it_is_open() {
    let python = match std::env::var_os("CELLQUANT_TEST_PYTHON") {
        Some(p) if !p.is_empty() => PathBuf::from(p),
        _ => panic!("CELLQUANT_TEST_PYTHON is not set: point it at a Python 3 interpreter"),
    };
    let dir = spaced_dir("cq replace ");
    let mask = dir.path().join("A1_masks.npy");
    write_mask(&mask, "<u2", 600, 600, |_, _| 5);
    let (m, s) = (mask.clone(), dir.path().to_path_buf());
    let (host, _) = host_with(fake(move |_| Ok(prepared(&m, 600, 600, &s))), 1 << 30);
    let info = host.open(request("A1", MaskKind::Cell, false)).unwrap();
    host.tiles(info.handle, &[label(0, 0, 0)]).unwrap();
    host.pick(info.handle, 1, 1).unwrap();
    wait_cells_ready(&host, info.handle);

    let python_stat = |path: &Path| -> (u64, i64) {
        let out = std::process::Command::new(&python)
            .args(["-c", "import os, sys; s = os.stat(sys.argv[1]); print(s.st_size, s.st_mtime_ns)"])
            .arg(path)
            .output()
            .unwrap();
        let text = String::from_utf8(out.stdout).unwrap();
        let mut parts = text.split_whitespace();
        (parts.next().unwrap().parse().unwrap(), parts.next().unwrap().parse().unwrap())
    };
    let os_replace = |tmp: &Path| {
        let replaced = std::process::Command::new(&python)
            .args(["-c", "import os, sys; os.replace(sys.argv[1], sys.argv[2])"])
            .arg(tmp)
            .arg(&mask)
            .output()
            .unwrap();
        assert!(replaced.status.success(), "os.replace failed: {}", String::from_utf8_lossy(&replaced.stderr));
    };
    // The store's fingerprint is exactly what the engine's os.stat reports.
    let fp = fingerprint_of(&mask).unwrap().unwrap();
    assert_eq!((fp.size, fp.mtime_ns), python_stat(&mask));

    // Same layout, other contents (a re-segmentation): every read refuses.
    let changed = Some(EditorError::Conflict("the mask file changed on disk".into()));
    let tmp = dir.path().join(".A1_masks.npy.cq-1.tmp");
    write_mask(&tmp, "<u2", 600, 600, |_, _| 6);
    std::thread::sleep(Duration::from_millis(20)); // a distinct mtime
    os_replace(&tmp);
    assert_eq!(read_all(&mask).1[0], 6);
    assert_eq!(host.tiles(info.handle, &[label(0, 1, 0)]).err(), changed);
    assert_eq!(host.pick(info.handle, 550, 550).err(), changed);
    assert_eq!(host.ids_in_rect(info.handle, 520, 520, 560, 560).err(), changed);

    // Task 5's hook: after its own commit the store accepts the new file.
    let store = host.store(info.handle).unwrap();
    let new_fp = fingerprint_of(&mask).unwrap().unwrap();
    assert_eq!(store.labels.rebase(fp).err(), changed, "rebase checks the fingerprint it is given");
    store.labels.rebase(new_fp).unwrap();
    assert_eq!(store.labels.fingerprint(), Some(new_fp));
    assert_eq!(host.pick(info.handle, 550, 550).unwrap(), 6);

    // Another layout is refused too, and rebase accepts a new dtype of the same shape.
    write_mask(&tmp, "<i4", 600, 600, |_, _| 7);
    os_replace(&tmp);
    assert_eq!(host.tiles(info.handle, &[label(0, 1, 1)]).err(), changed);
    store.labels.rebase(fingerprint_of(&mask).unwrap().unwrap()).unwrap();
    assert_eq!(host.pick(info.handle, 550, 550).unwrap(), 7);

    // A deleted mask is a conflict as well, not an I/O error.
    std::fs::remove_file(&mask).unwrap();
    assert_eq!(host.pick(info.handle, 551, 551).err(), changed);
    host.close(info.handle).unwrap();
}

// ── open / tiles / pick ──────────────────────────────────

#[test]
fn huge_mask_opens_without_reading_it_all() {
    let ws = Workspace::new("cq huge mask ");
    let mask = huge_mask(&ws);
    let (m, s) = (mask.clone(), ws.path().to_path_buf());
    let (host, _) = host_with(fake(move |_| Ok(prepared(&m, 20_000, 20_000, &s))), 1 << 30);

    let started = Instant::now();
    let info = host.open(request("A1", MaskKind::Cell, false)).unwrap();
    ws.track(&host, info.handle);
    let batch = host
        .tiles(info.handle, &[label(0, 0, 0), label(0, 39, 39), label(0, 20, 7), label(info.levels - 1, 0, 0)])
        .unwrap();
    let elapsed = started.elapsed();
    assert!(elapsed < Duration::from_millis(500), "open + 4 tiles took {elapsed:?}");

    assert_eq!((info.width, info.height, info.tile, info.levels), (20_000, 20_000, 512, 7));
    let records = decode_batch(&batch);
    assert_eq!(records.len(), 5);
    assert_eq!((records[1].w, records[1].h), (20_000 - 39 * 512, 20_000 - 39 * 512));
    assert!(host.mem_stats().label_bytes < 16 * 1024 * 1024, "{:?}", host.mem_stats());
    host.close(info.handle).unwrap();
}

#[test]
fn open_returns_before_scan_finishes() {
    let ws = Workspace::new("cq huge mask ");
    let mask = huge_mask(&ws);
    let (m, s) = (mask.clone(), ws.path().to_path_buf());
    let (host, events) = host_with(fake(move |_| Ok(prepared(&m, 20_000, 20_000, &s))), 1 << 30);

    let info = host.open(request("A1", MaskKind::Cell, false)).unwrap();
    ws.track(&host, info.handle);
    assert!(!info.cells_ready, "open must not wait for the cell scan");
    // editor_cells answers at any time: here, still scanning.
    let early = host.cells(info.handle).unwrap();
    assert_eq!((early.ready, early.max_id, early.cells.len(), early.error), (false, 0, 0, None));
    // Viewing and picking work during the scan.
    assert_eq!(host.pick(info.handle, 0, 0).unwrap(), 3);

    let cells = wait_cells_ready(&host, info.handle);
    assert_eq!(cells.max_id, 7);
    let summary: Vec<(u32, u64, [u32; 4])> = cells.cells.iter().map(|c| (c.id, c.area, c.bbox)).collect();
    assert_eq!(summary, vec![(3, 1, [0, 0, 1, 1]), (7, 1, [19_999, 19_999, 20_000, 20_000])]);

    let deadline = Instant::now() + Duration::from_secs(10);
    while events.lock().unwrap().is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let expected = serde_json::json!({"handle": info.handle, "ready": true, "max_id": 7, "error": null});
    assert_eq!(*events.lock().unwrap(), vec![("editor://cells".to_string(), expected)]);
    host.close(info.handle).unwrap();
}

#[test]
fn close_cancels_the_scan_and_releases_the_mask() {
    let ws = Workspace::new("cq huge mask ");
    let mask = huge_mask(&ws);
    let (m, s) = (mask.clone(), ws.path().to_path_buf());
    let (host, events) = host_with(fake(move |_| Ok(prepared(&m, 20_000, 20_000, &s))), 1 << 30);

    // Open, close at once, reopen: the first scan stops, only the second runs.
    let first = host.open(request("A1", MaskKind::Cell, false)).unwrap();
    let first_scan = ws.track(&host, first.handle);
    host.close(first.handle).unwrap();
    let stopped = Instant::now();
    assert_eq!(first_scan.wait_ready(), Err(cancelled()));
    assert!(stopped.elapsed() < Duration::from_secs(2), "cancel took {:?}", stopped.elapsed());

    let second = host.open(request("A1", MaskKind::Cell, false)).unwrap();
    assert_ne!(second.handle, first.handle);
    let second_scan = ws.track(&host, second.handle);
    // Dropping the host (window closing) cancels too.
    drop(host);
    assert_eq!(second_scan.wait_ready(), Err(cancelled()));

    // No scan holds the mask any more: it can be deleted, and no event came
    // for a cancelled scan.
    std::fs::remove_file(&mask).unwrap();
    assert!(events.lock().unwrap().is_empty());
}

#[test]
fn npy_rejects_impossible_sizes() {
    let dir = spaced_dir("cq npy size ");
    let path = dir.path().join("huge header.npy");
    std::fs::write(&path, npy_bytes("<u8", 4_294_967_295, 4_294_967_295, false, 1, &[0; 8])).unwrap();
    assert_eq!(
        npy::read_header(&File::open(&path).unwrap()),
        Err(EditorError::Invalid("the mask is too large".into()))
    );
}

#[test]
fn dense_index_handles_sparse_and_huge_ids() {
    let dir = spaced_dir("cq dense ");
    let mask = dir.path().join("A1_masks.npy");
    // Row-major first sight: 1 at (1,0), 70 000 at (3,1), 4e9 at (5,2).
    write_mask(&mask, "<u4", 8, 4, |x, y| match (x, y) {
        (1, 0) => 1,
        (3, 1) | (4, 1) => 70_000,
        (5, 2) => 4_000_000_000,
        _ => 0,
    });
    let s = dir.path().to_path_buf();
    let m = mask.clone();
    let (host, _) = host_with(fake(move |_| Ok(prepared(&m, 8, 4, &s))), 1 << 30);
    let info = host.open(request("A1", MaskKind::Cell, false)).unwrap();

    let records = decode_batch(&host.tiles(info.handle, &[label(0, 0, 0), label(0, 0, 0)]).unwrap());
    assert_eq!(records.len(), 3);
    for tile in &records[..2] {
        assert_eq!((tile.layer, tile.level, tile.dtype, tile.apron, tile.tx, tile.ty), (0, 0, 3, 1, 0, 0));
        assert_eq!((tile.w, tile.h), (8, 4));
        let idx = u32s(&tile.payload);
        assert_eq!(idx.len(), 10 * 6);
        let at = |x: usize, y: usize| idx[(y + 1) * 10 + x + 1];
        assert_eq!((at(1, 0), at(3, 1), at(4, 1), at(5, 2), at(0, 0)), (1, 2, 2, 3, 0));
    }
    assert_eq!(pairs(&records[2]), vec![(1, 1), (2, 70_000), (3, 4_000_000_000)]);

    // Already sent: the next batch's record is empty.
    let again = decode_batch(&host.tiles(info.handle, &[label(0, 0, 0)]).unwrap());
    assert_eq!(again.len(), 2);
    assert!(pairs(&again[1]).is_empty());
    assert_eq!(host.pick(info.handle, 5, 2).unwrap(), 4_000_000_000);

    let cells = wait_cells_ready(&host, info.handle);
    assert_eq!(cells.max_id, 4_000_000_000);
    let by_id: Vec<(u32, u32, u64)> = cells.cells.iter().map(|c| (c.id, c.index, c.area)).collect();
    assert_eq!(by_id, vec![(1, 1, 1), (70_000, 2, 2), (4_000_000_000, 3, 1)]);
}

#[test]
fn pick_and_ids_in_rect_are_exact_for_a_one_pixel_cell() {
    let dir = spaced_dir("cq pick ");
    let mask = dir.path().join("A1_masks.npy");
    sparse_mask(&mask, 4096, 4096, &[(1001, 777, 42)]);
    let (m, s) = (mask.clone(), dir.path().to_path_buf());
    let (host, _) = host_with(fake(move |_| Ok(prepared(&m, 4096, 4096, &s))), 1 << 30);
    let info = host.open(request("A1", MaskKind::Cell, false)).unwrap();
    let h = info.handle;

    let check = |when: &str| {
        assert_eq!(host.pick(h, 1001, 777).unwrap(), 42, "{when}");
        assert_eq!(host.pick(h, 1000, 777).unwrap(), 0, "{when}");
        assert_eq!(host.ids_in_rect(h, 990, 770, 1010, 780).unwrap(), vec![42], "{when}");
        assert_eq!(host.ids_in_rect(h, 1001, 777, 1002, 778).unwrap(), vec![42], "{when}");
        // x1 and y1 are exclusive.
        assert!(host.ids_in_rect(h, 0, 0, 1001, 4096).unwrap().is_empty(), "{when}");
        assert!(host.ids_in_rect(h, 0, 0, 4096, 777).unwrap().is_empty(), "{when}");
        assert_eq!(host.ids_in_rect(h, 0, 0, 5000, 5000).unwrap(), vec![42], "{when}: clipped to the image");
    };
    check("during the scan");
    wait_cells_ready(&host, h);
    check("after the scan");
    assert!(host.pick(h, 4096, 0).is_err(), "outside the image");

    // Level 3 samples every 8th pixel: the 1-px cell at x = 1001 is not on it.
    let records = decode_batch(&host.tiles(h, &[label(3, 0, 0)]).unwrap());
    assert!(u32s(&records[0].payload).iter().all(|&i| i == 0));
}

#[test]
fn preview_store_refuses_edits_and_touches_no_files() {
    let project = spaced_dir("cq preview ");
    let mask_dir = project.path().join("masks").join("c1");
    std::fs::create_dir_all(&mask_dir).unwrap();
    let mask = mask_dir.join("A1_masks.npy");
    write_mask(&mask, "<u2", 600, 300, |x, y| ((x / 100) + 10 * (y / 100)) as i128);
    let staged = project.path().join("staged");
    std::fs::create_dir_all(&staged).unwrap();
    let mut p = prepared(&mask, 600, 300, &staged);
    p.channels = Vec::new();
    let engine = fake(move |_| Ok(p.clone()));
    let (host, _) = host_with(engine, 1 << 30);

    let before = snapshot(project.path());
    let info = host.open(request("A1", MaskKind::Cell, true)).unwrap();
    assert!(info.preview && !info.editable);
    assert!(matches!(host.editable_store(info.handle), Err(EditorError::ViewOnly(_))));
    host.tiles(info.handle, &[label(0, 0, 0), label(0, 1, 0)]).unwrap();
    host.pick(info.handle, 150, 150).unwrap();
    wait_cells_ready(&host, info.handle);
    assert_eq!(snapshot(project.path()), before, "a preview writes nothing");

    // Opening the image for real upgrades the same store.
    let full = host.open(request("A1", MaskKind::Cell, false)).unwrap();
    assert_eq!(full.handle, info.handle);
    assert!(!full.preview && full.editable);
    assert!(host.editable_store(full.handle).is_ok());
    host.close(full.handle).unwrap();
    assert_eq!(snapshot(project.path()), before);
}

#[test]
fn view_only_prepare_gives_a_store_that_refuses_edits() {
    let dir = spaced_dir("cq view only ");
    let mask = dir.path().join("A1_masks.npy");
    write_mask(&mask, "<u2", 4, 4, |_, _| 1);
    let mut p = prepared(&mask, 4, 4, dir.path());
    p.kind = MaskKind::Tracked; // the engine answers the kind it was asked for
    p.editable = false;
    p.view_only_reason = Some("tracked time-lapse masks cannot be edited".into());
    let (host, _) = host_with(fake(move |_| Ok(p.clone())), 1 << 30);
    let info = host.open(request("A1", MaskKind::Tracked, false)).unwrap();
    assert!(!info.editable);
    assert_eq!(info.view_only_reason.as_deref(), Some("tracked time-lapse masks cannot be edited"));
    assert_eq!(
        host.editable_store(info.handle).err(),
        Some(EditorError::ViewOnly("tracked time-lapse masks cannot be edited".into()))
    );
}

#[test]
fn open_reads_channels_and_missing_mask_is_empty() {
    let dir = spaced_dir("cq channels ");
    let mask = dir.path().join("A1_masks.npy"); // never written
    let mut p = prepared(&mask, 1300, 700, dir.path());
    p.channels = vec![cellquant_desktop_lib::editor::engine_api::PreparedChannel {
        name: "DAPI".into(),
        source_path: dir.path().join("A1 DAPI.tif"),
        dtype: "u16".into(),
        pyramid_dir: pyramid_fixture(),
        levels: 3,
        display_min: 136.0,
        display_max: 3260.0,
        plane_min: 0.0,
        plane_max: 3396.0,
        ready_from: 0,
    }];
    let (host, _) = host_with(fake(move |_| Ok(p.clone())), 1 << 30);
    let info = host.open(request("A1", MaskKind::Cell, false)).unwrap();
    assert_eq!(info.channels.len(), 1);
    assert_eq!((info.channels[0].name.as_str(), info.channels[0].dtype.as_str()), ("DAPI", "u16"));
    assert_eq!(info.levels, 3);
    assert_eq!((info.channels[0].plane_min, info.channels[0].plane_max), (0.0, 3396.0));

    let records = decode_batch(
        &host.tiles(info.handle, &[TileReq { layer: 1, level: 0, tx: 2, ty: 1 }, label(0, 2, 1)]).unwrap(),
    );
    assert_eq!(host.pick(info.handle, 3, 3).unwrap(), 0);
    assert_eq!((records[0].layer, records[0].dtype, records[0].apron, records[0].w, records[0].h), (1, 1, 0, 276, 188));
    let px: Vec<u16> = records[0].payload.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(px[187 * 276 + 275], 3396);
    assert!(u32s(&records[1].payload).iter().all(|&i| i == 0), "a missing mask is empty");
    assert_eq!(wait_cells_ready(&host, info.handle).max_id, 0);
    assert!(host.tiles(info.handle, &[TileReq { layer: 2, level: 0, tx: 0, ty: 0 }]).is_err(), "no channel 1");

    // A mask file appearing under an empty store is a change on disk.
    write_mask(&mask, "<u2", 1300, 700, |_, _| 1);
    let changed = Some(EditorError::Conflict("the mask file changed on disk".into()));
    assert_eq!(host.tiles(info.handle, &[label(0, 0, 0)]).err(), changed);
    assert_eq!(host.pick(info.handle, 3, 3).err(), changed);
}

#[test]
fn tile_batch_matches_golden() {
    let mut batch = Vec::new();
    // Label tile 2x1 at level 0, tile (1, 2), with its apron: 4x3 indices.
    protocol::push_label_tile(&mut batch, 0, 1, 2, 2, 1, &[0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0]);
    protocol::push_u16_tile(&mut batch, 1, 1, 0, 0, 2, 1, &[0x0102, 0xFFFF]);
    protocol::push_f32_tile(&mut batch, 2, 0, 3, 0, 1, 1, &[1.5]);
    protocol::push_index_pairs(&mut batch, &[(1, 70_000), (2, 4_000_000_000)]);

    #[rustfmt::skip]
    let expected: Vec<u8> = vec![
        // [layer][level][dtype u32=3][apron 1] tx=1 ty=2 w=2 h=1 len=48
        0, 0, 3, 1,  1, 0, 0, 0,  2, 0, 0, 0,  2, 0,  1, 0,  48, 0, 0, 0,
        0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0,
        0, 0, 0, 0,  1, 0, 0, 0,  2, 0, 0, 0,  0, 0, 0, 0,
        0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0,
        // channel 0 (layer 1), level 1, dtype u16=1, no apron, tile (0,0), 2x1, len=4
        1, 1, 1, 0,  0, 0, 0, 0,  0, 0, 0, 0,  2, 0,  1, 0,  4, 0, 0, 0,
        0x02, 0x01,  0xFF, 0xFF,
        // channel 1 (layer 2), level 0, dtype f32=2, tile (3,0), 1x1, len=4; 1.5f32 = 0x3FC00000
        2, 0, 2, 0,  3, 0, 0, 0,  0, 0, 0, 0,  1, 0,  1, 0,  4, 0, 0, 0,
        0x00, 0x00, 0xC0, 0x3F,
        // index pairs: layer 255, dtype u32, len=16; (1, 70000) (2, 4000000000)
        255, 0, 3, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0,  0, 0,  16, 0, 0, 0,
        1, 0, 0, 0,  0x70, 0x11, 0x01, 0x00,  2, 0, 0, 0,  0x00, 0x28, 0x6B, 0xEE,
    ];
    assert_eq!(batch, expected);

    // The same bytes pin the webview's decoder (frontend vitest).
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/editor/tile_batch.bin");
    if std::fs::read(&golden).ok().as_deref() != Some(&expected[..]) {
        std::fs::write(&golden, &expected).unwrap();
    }
}

#[test]
fn open_maps_engine_errors() {
    for err in [
        EditorError::NotFound("No video masks for this image".into()),
        EditorError::EngineUnavailable("the engine is not running".into()),
        EditorError::Invalid("mask and image sizes differ".into()),
    ] {
        let e = err.clone();
        let (host, _) = host_with(fake(move |_| Err(e.clone())), 1 << 30);
        assert_eq!(host.open(request("A1", MaskKind::Video, false)).err(), Some(err));
        assert_eq!(host.mem_stats().open_stores, 0);
    }
    // The wire form the webview sees.
    assert_eq!(
        serde_json::to_value(EditorError::NotFound("No video masks for this image".into())).unwrap(),
        serde_json::json!({"kind": "NotFound", "message": "No video masks for this image"})
    );

    // A mask whose size disagrees with the image is refused.
    let dir = spaced_dir("cq mismatch ");
    let mask = dir.path().join("A1_masks.npy");
    write_mask(&mask, "<u2", 10, 10, |_, _| 0);
    let p = prepared(&mask, 300, 200, dir.path());
    let (host, _) = host_with(fake(move |_| Ok(p.clone())), 1 << 30);
    assert!(matches!(host.open(request("A1", MaskKind::Cell, false)), Err(EditorError::Invalid(_))));
}

#[test]
fn reopen_same_key_returns_same_handle() {
    let dir = spaced_dir("cq reopen ");
    let mask = dir.path().join("A1_masks.npy");
    write_mask(&mask, "<u2", 16, 16, |x, _| (x / 4) as i128);
    let (m, s) = (mask.clone(), dir.path().to_path_buf());
    let engine = fake(move |req| {
        let mut p = prepared(&m, 16, 16, &s);
        p.kind = req.kind;
        Ok(p)
    });
    let (host, _) = host_with(Arc::clone(&engine), 1 << 30);
    let a = host.open(request("A1", MaskKind::Cell, false)).unwrap();
    let b = host.open(request("A1", MaskKind::Cell, false)).unwrap();
    assert_eq!(a.handle, b.handle);
    assert_eq!(engine.calls.load(Ordering::SeqCst), 1, "a reopen does not prepare again");
    let nuclear = host.open(request("A1", MaskKind::Nuclear, false)).unwrap();
    assert_ne!(nuclear.handle, a.handle);
    assert_eq!(nuclear.kind, MaskKind::Nuclear);
    assert_eq!(host.mem_stats().open_stores, 2);

    host.close(a.handle).unwrap();
    assert_eq!(host.mem_stats().open_stores, 1);
    assert!(matches!(host.pick(a.handle, 0, 0), Err(EditorError::NotFound(_))));
    let c = host.open(request("A1", MaskKind::Cell, false)).unwrap();
    assert_ne!(c.handle, a.handle, "a closed clean store is gone");
}

#[test]
fn check_staged_rejects_paths_outside_staged_dir() {
    let root = spaced_dir("cq staged rule ");
    let staged = root.path().join("editor staged");
    std::fs::create_dir_all(&staged).unwrap();
    let good = staged.join("op 1.npy");
    std::fs::write(&good, b"x").unwrap();
    let outside = root.path().join("outside.npy");
    std::fs::write(&outside, b"x").unwrap();
    let not_npy = staged.join("op 1.tif");
    std::fs::write(&not_npy, b"x").unwrap();

    assert_eq!(check_staged(&good, &staged).unwrap(), std::fs::canonicalize(&good).unwrap());
    let rejected = |p: &Path| matches!(check_staged(p, &staged), Err(EditorError::Invalid(_)));
    assert!(rejected(Path::new("..\\x.npy")), "relative");
    assert!(rejected(&outside), "absolute elsewhere");
    assert!(rejected(&staged.join("..").join("outside.npy")), "dot-dot out");
    assert!(rejected(&not_npy), "not .npy");
    assert!(rejected(&staged.join("missing.npy")), "missing");

    // A directory junction inside the staged dir that points outside it.
    let target = root.path().join("elsewhere");
    std::fs::create_dir_all(&target).unwrap();
    std::fs::write(target.join("x.npy"), b"x").unwrap();
    let link = staged.join("link");
    let made = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&link)
        .arg(&target)
        .output()
        .unwrap();
    assert!(made.status.success(), "mklink /J: {}", String::from_utf8_lossy(&made.stderr));
    assert!(rejected(&link.join("x.npy")), "junction out");
    std::fs::remove_dir(&link).unwrap();
}

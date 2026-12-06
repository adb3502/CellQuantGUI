//! The drawing tools through `EditorHost`: brush and eraser strokes (one
//! undo entry per stroke, one journal record per segment), draw cell, split,
//! grow / shrink and the wand; edits across tile seams, tile corners and
//! image edges (the webview's patched tiles and aprons are checked against
//! a reference); new ids above `max_id`, past 65535 on a `<u2` mask; and
//! view-only refusal.
//!
//! The reference is the whole image as one array, edited with the pure
//! `raster` functions (which `editor_ops_vectors.rs` pins to the Python
//! reference bit for bit): what these tests check is that the store's
//! per-tile plumbing gives exactly the whole-image answer.
//!
//! Coordinates are `x` = column, `y` = row, row 0 at the top.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cellquant_desktop_lib::editor::engine_api::{CommitRequest, Committed, EngineApi, Prepared, PreparedChannel};
use cellquant_desktop_lib::editor::journal::{journal_file, parse_header, parse_records, EditKind, End, Record};
use cellquant_desktop_lib::editor::labels::{fingerprint_of, MemBudget};
use cellquant_desktop_lib::editor::ops::{EditOp, EditResult};
use cellquant_desktop_lib::editor::pyramid::level_count;
use cellquant_desktop_lib::editor::raster::{self, Region};
use cellquant_desktop_lib::editor::save::Clock;
use cellquant_desktop_lib::editor::{EditorError, EditorHost, EventSink, MaskKind, OpenInfo, OpenRequest, TileReq};

const T: u32 = 512;
const LOGIN: &str = "tester";

// ── files ────────────────────────────────────────────────

fn spaced_dir(prefix: &str) -> tempfile::TempDir {
    tempfile::Builder::new().prefix(prefix).tempdir().expect("create temp dir")
}

fn npy_bytes(descr: &str, h: usize, w: usize, data: &[u8]) -> Vec<u8> {
    let dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({h}, {w}), }}");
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

fn write_mask(path: &Path, descr: &str, m: &Model) {
    let mut data = Vec::new();
    for &v in &m.px {
        match descr {
            "<u2" => data.extend(u16::try_from(v).unwrap().to_le_bytes()),
            "<i4" => data.extend(i32::try_from(v).unwrap().to_le_bytes()),
            other => panic!("no encoder for {other}"),
        }
    }
    std::fs::write(path, npy_bytes(descr, m.h as usize, m.w as usize, &data)).unwrap();
}

/// What `np.load` gives for `path`: `(dtype str, labels)`.
fn python_load(path: &Path) -> (String, Model) {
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
    (dtype, Model { w, h, px })
}

/// A channel pyramid (format v1) whose level 0 is `plane`; coarser levels are zeros.
fn write_pyramid(dir: &Path, w: u32, h: u32, plane: &Plane) {
    std::fs::create_dir_all(dir).unwrap();
    let size = match plane {
        Plane::U16(_) => 2,
        Plane::F32(_) => 4,
    };
    let mut levels = Vec::new();
    let (mut lw, mut lh) = (w, h);
    for n in 0..level_count(w, h) {
        let (cols, rows) = (lw.div_ceil(T), lh.div_ceil(T));
        levels.push(serde_json::json!({ "width": lw, "height": lh, "cols": cols, "rows": rows }));
        let mut bytes = vec![0u8; (cols * rows) as usize * (T * T) as usize * size];
        if n == 0 {
            for y in 0..h {
                for x in 0..w {
                    let (tx, ty) = (x / T, y / T);
                    let at = ((ty * cols + tx) * T * T + (y % T) * T + x % T) as usize * size;
                    let i = (y * w + x) as usize;
                    match plane {
                        Plane::U16(p) => bytes[at..at + 2].copy_from_slice(&p[i].to_le_bytes()),
                        Plane::F32(p) => bytes[at..at + 4].copy_from_slice(&p[i].to_le_bytes()),
                    }
                }
            }
        }
        std::fs::write(dir.join(format!("L{n}.bin")), bytes).unwrap();
        (lw, lh) = (lw.div_ceil(2), lh.div_ceil(2));
    }
    let dtype = if size == 2 { "u16" } else { "f32" };
    let meta = serde_json::json!({
        "version": 1, "width": w, "height": h, "dtype": dtype, "tile": T,
        "levels": levels, "display_min": 0.0, "display_max": 1000.0
    });
    std::fs::write(dir.join("meta.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
}

#[derive(Clone)]
enum Plane {
    U16(Vec<u16>),
    F32(Vec<f32>),
}

// ── the reference ────────────────────────────────────────

/// The mask as one row-major array.
#[derive(Clone, PartialEq, Eq)]
struct Model {
    w: u32,
    h: u32,
    px: Vec<u32>,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Model {}x{} ({} cells)", self.w, self.h, self.stats().len())
    }
}

impl Model {
    fn new(w: u32, h: u32) -> Model {
        Model { w, h, px: vec![0; (w * h) as usize] }
    }

    fn at(&self, x: u32, y: u32) -> u32 {
        self.px[(y * self.w + x) as usize]
    }

    fn rect(mut self, (x0, y0, x1, y1): (u32, u32, u32, u32), id: u32) -> Model {
        for y in y0..y1 {
            for x in x0..x1 {
                self.px[(y * self.w + x) as usize] = id;
            }
        }
        self
    }

    fn max_id(&self) -> u32 {
        self.px.iter().copied().max().unwrap_or(0)
    }

    fn area(&self, id: u32) -> u64 {
        self.px.iter().filter(|&&v| v == id).count() as u64
    }

    fn region(&self) -> Region {
        let mut r = Region::new([0, 0, self.w, self.h]);
        r.ids.copy_from_slice(&self.px);
        r
    }

    fn set(&mut self, r: Region) {
        self.px = r.ids;
    }

    /// Area and bbox `[x0, y0, x1, y1)` of every id.
    fn stats(&self) -> BTreeMap<u32, (u64, [u32; 4])> {
        let mut out: BTreeMap<u32, (u64, [u32; 4])> = BTreeMap::new();
        for y in 0..self.h {
            for x in 0..self.w {
                let id = self.at(x, y);
                if id != 0 {
                    let e = out.entry(id).or_insert((0, [x, y, x + 1, y + 1]));
                    e.0 += 1;
                    e.1 = [e.1[0].min(x), e.1[1].min(y), e.1[2].max(x + 1), e.1[3].max(y + 1)];
                }
            }
        }
        out
    }

    /// Tile (tx, ty) of `level` with its apron, as ids (level n samples level 0 at (x·2ⁿ, y·2ⁿ)).
    fn tile(&self, level: u8, tx: u32, ty: u32) -> (u16, u16, Vec<u32>) {
        let step = 1u32 << level;
        let (lw, lh) = (self.w.div_ceil(step), self.h.div_ceil(step));
        let (x0, y0) = (tx * T, ty * T);
        let (tw, th) = ((lw - x0).min(T), (lh - y0).min(T));
        let mut out = Vec::with_capacity(((tw + 2) * (th + 2)) as usize);
        for ay in 0..th + 2 {
            for ax in 0..tw + 2 {
                let (px, py) = (x0 as i64 + ax as i64 - 1, y0 as i64 + ay as i64 - 1);
                let inside = px >= 0 && py >= 0 && px < lw as i64 && py < lh as i64;
                out.push(if inside { self.at(px as u32 * step, py as u32 * step) } else { 0 });
            }
        }
        (tw as u16, th as u16, out)
    }

    fn all_tiles(&self) -> Vec<TileReq> {
        let mut out = Vec::new();
        for level in 0..level_count(self.w, self.h) {
            let step = 1u32 << level;
            let (lw, lh) = (self.w.div_ceil(step), self.h.div_ceil(step));
            for ty in 0..lh.div_ceil(T) {
                for tx in 0..lw.div_ceil(T) {
                    out.push(TileReq { layer: 0, level, tx, ty });
                }
            }
        }
        out
    }

    // The ops, on the whole image.

    /// One stroke: every segment with the stroke's label (given, else the id
    /// under the first point, else `max_id + 1`).
    fn stroke(&mut self, segments: &[Vec<[f32; 2]>], radius: f32, label: Option<u32>, erase: bool, overwrite: bool) {
        let [px, py] = segments[0][0];
        let under = if px >= 0.0 && py >= 0.0 && (px.round() as u32) < self.w && (py.round() as u32) < self.h {
            self.at(px.round() as u32, py.round() as u32)
        } else {
            0
        };
        let id = raster::brush_label(label, under, self.max_id());
        let mut r = self.region();
        for points in segments {
            let spans = raster::stroke_spans(points, radius, self.w, self.h);
            if erase {
                raster::erase(&mut r, &spans, label);
            } else {
                raster::paint(&mut r, &spans, id, overwrite);
            }
        }
        self.set(r);
    }

    fn polygon(&mut self, points: &[[f32; 2]]) -> u32 {
        let id = self.max_id() + 1;
        let spans = raster::polygon_spans(points, self.w, self.h);
        let mut r = self.region();
        raster::fill_background(&mut r, &spans, id);
        self.set(r);
        id
    }

    fn split(&mut self, points: &[[f32; 2]]) -> Vec<raster::SplitCell> {
        let line = raster::polyline_pixels(points, self.w, self.h);
        let mut r = self.region();
        let cut = raster::split(&mut r, &line, self.max_id() + 1);
        self.set(r);
        cut
    }

    fn grow(&mut self, ids: &[u32], grow: bool) {
        let set: BTreeSet<u32> = ids.iter().copied().collect();
        let mut r = self.region();
        if grow {
            raster::grow(&mut r, &set);
        } else {
            raster::shrink(&mut r, &set);
        }
        self.set(r);
    }

    fn flood(&mut self, plane: &Plane, x: u32, y: u32, threshold: f32) -> (u32, bool) {
        let window = raster::flood_window(x, y, self.w, self.h);
        let [x0, y0, x1, y1] = window;
        let t = raster::threshold_f64(threshold);
        let flood = match plane {
            Plane::U16(p) => {
                let mut win = Vec::new();
                for yy in y0..y1 {
                    win.extend_from_slice(&p[(yy * self.w + x0) as usize..(yy * self.w + x1) as usize]);
                }
                raster::flood(&win, window, (x, y), t, self.w, self.h)
            }
            Plane::F32(p) => {
                let mut win = Vec::new();
                for yy in y0..y1 {
                    win.extend_from_slice(&p[(yy * self.w + x0) as usize..(yy * self.w + x1) as usize]);
                }
                raster::flood(&win, window, (x, y), t, self.w, self.h)
            }
        };
        let id = self.max_id() + 1;
        let mut r = self.region();
        raster::fill_background(&mut r, &flood.spans, id);
        self.set(r);
        (id, flood.cut_off)
    }
}

/// Cells spread over the six tiles of a 1100×600 image (ids 1..=30), id 2
/// across the vertical seam at x = 512 and id 30 at the right image edge.
fn many_cells() -> Model {
    let mut m = Model::new(1100, 600);
    for id in 1..=30u32 {
        let (gx, gy) = ((id - 1) % 10, (id - 1) / 10);
        let (x0, y0) = (15 + gx * 108, 20 + gy * 195);
        m = m.rect((x0, y0, x0 + 60, y0 + 70), id);
    }
    m.rect((490, 230, 540, 260), 2).rect((1060, 420, 1100, 480), 30)
}

/// A 1030×1030 image (3×3 tiles): cells at the four-tile corner (512, 512),
/// on both seams, and at the image's bottom-right corner.
fn corner_cells() -> Model {
    Model::new(1030, 1030)
        .rect((500, 500, 524, 524), 1)
        .rect((480, 100, 540, 140), 2)
        .rect((100, 495, 140, 530), 3)
        .rect((1000, 1000, 1030, 1030), 4)
        .rect((524, 500, 560, 524), 5)
}

// ── the fake engine and the app ──────────────────────────

struct Engine {
    mask: PathBuf,
    staged: PathBuf,
    size: (u32, u32),
    editable: bool,
    channels: Vec<PreparedChannel>,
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
            login: LOGIN.into(),
            mask_path: self.mask.clone(),
            mask_exists: self.mask.exists(),
            mask_fingerprint: fingerprint_of(&self.mask).unwrap(),
            journal_path: self.editable.then(|| journal_path(&self.mask)),
            roiset_path: None,
            fiji_image_path: None,
            staged_dir: self.staged.clone(),
            channels: self.channels.clone(),
        })
    }

    fn commit(&self, req: &CommitRequest) -> Result<Committed, EditorError> {
        self.commits.fetch_add(1, Ordering::SeqCst);
        let tmp = self.mask.with_file_name(&req.tmp_name);
        if !req.force && fingerprint_of(&self.mask).unwrap() != req.base_fingerprint {
            return Err(EditorError::Conflict("The mask was changed outside the editor since it was opened".into()));
        }
        std::fs::rename(&tmp, &self.mask).unwrap();
        Ok(Committed { fingerprint: fingerprint_of(&self.mask).unwrap().unwrap(), n_cells: 0, saved_at: "2026-12-02T10:00:00+00:00".into() })
    }
}

fn journal_path(mask: &Path) -> PathBuf {
    mask.parent().unwrap().join(".edits").join(format!("{}.cqj", mask.file_name().unwrap().to_str().unwrap()))
}

struct ManualClock(Mutex<Instant>);

impl Clock for ManualClock {
    fn now(&self) -> Instant {
        *self.0.lock().unwrap()
    }
}

/// A dataset folder that outlives the apps opened on it (dropping an app
/// without saving is a crash).
struct Dataset {
    dir: tempfile::TempDir,
    mask: PathBuf,
    size: (u32, u32),
    channels: Vec<PreparedChannel>,
}

impl Dataset {
    fn new(prefix: &str, model: &Model) -> Dataset {
        Self::with_descr(prefix, "<i4", model)
    }

    fn with_descr(prefix: &str, descr: &str, model: &Model) -> Dataset {
        let dir = spaced_dir(prefix);
        let mask = dir.path().join("A1_masks.npy");
        write_mask(&mask, descr, model);
        Dataset { dir, mask, size: (model.w, model.h), channels: Vec::new() }
    }

    /// Add an image channel whose level-0 plane is `plane`.
    fn channel(mut self, name: &str, plane: &Plane) -> Dataset {
        let (w, h) = self.size;
        let dir = self.dir.path().join("pyramids").join(name);
        write_pyramid(&dir, w, h, plane);
        self.channels.push(PreparedChannel {
            name: name.into(),
            source_path: dir.join("source.tif"),
            dtype: match plane {
                Plane::U16(_) => "u16".into(),
                Plane::F32(_) => "f32".into(),
            },
            pyramid_dir: dir,
            levels: level_count(w, h),
            display_min: 0.0,
            display_max: 1000.0,
            plane_min: 0.0,
            plane_max: 1000.0,
            ready_from: 0,
        });
        self
    }

    fn journal(&self) -> PathBuf {
        journal_file(&journal_path(&self.mask), LOGIN)
    }

    fn records(&self) -> (Vec<Record>, End) {
        let bytes = std::fs::read(self.journal()).unwrap();
        let (_, start) = parse_header(&bytes).unwrap();
        let (records, end) = parse_records(&bytes, start, self.size.0, self.size.1);
        (records.into_iter().map(|(r, _)| r).collect(), end)
    }

    fn edit_kinds(&self) -> Vec<EditKind> {
        self.records().0.into_iter().filter_map(|r| if let Record::Edit { kind, .. } = r { Some(kind) } else { None }).collect()
    }

    fn launch(&self) -> App {
        self.launch_as(true)
    }

    fn launch_as(&self, editable: bool) -> App {
        let engine = Arc::new(Engine {
            mask: self.mask.clone(),
            // A folder that cannot be made: no base copy thread races the tests.
            staged: self.mask.join("no copies"),
            size: self.size,
            editable,
            channels: self.channels.clone(),
            commits: AtomicUsize::new(0),
        });
        let clock = Arc::new(ManualClock(Mutex::new(Instant::now())));
        let on_event: EventSink = Arc::new(|_: &str, _| {});
        let host = EditorHost::with_clock(
            Arc::clone(&engine) as Arc<dyn EngineApi>,
            Arc::new(MemBudget::new(1 << 30)),
            on_event,
            clock as Arc<dyn Clock>,
        );
        let request = OpenRequest { session_id: "s 1".into(), condition: "c1".into(), base_name: "A1".into(), kind: MaskKind::Cell, preview: false };
        let info = host.open(request).unwrap();
        host.store(info.handle).unwrap().stats.wait_ready().unwrap();
        App { host, handle: info.handle, info, web: Webview::default() }
    }
}

struct App {
    host: EditorHost,
    handle: u32,
    info: OpenInfo,
    web: Webview,
}

impl App {
    fn edit(&mut self, op: EditOp) -> serde_json::Value {
        let r = self.host.edit(self.handle, &op).unwrap();
        self.web.apply(&self.host, self.handle, &r).0
    }

    /// One brush segment through `points`.
    fn segment(&mut self, stroke_id: u32, points: &[[f32; 2]], radius: f32, label: Option<u32>, erase: bool, overwrite: bool) -> serde_json::Value {
        self.edit(EditOp::Brush { stroke_id, points: points.to_vec(), radius, label, erase, overwrite })
    }

    fn undo(&mut self) -> serde_json::Value {
        let r = self.host.undo(self.handle).unwrap();
        self.web.apply(&self.host, self.handle, &r).0
    }

    fn redo(&mut self) -> serde_json::Value {
        let r = self.host.redo(self.handle).unwrap();
        self.web.apply(&self.host, self.handle, &r).0
    }

    fn undo_redo(&self) -> (usize, usize) {
        let store = self.host.store(self.handle).unwrap();
        let h = store.history();
        (h.undo_len(), h.redo_len())
    }

    /// Fetch every tile the webview shows.
    fn show_all(&mut self, model: &Model) {
        self.web.fetch(&self.host, self.handle, &model.all_tiles());
    }

    fn labels(&self) -> Vec<u32> {
        let store = self.host.store(self.handle).unwrap();
        let (w, h) = (store.labels.width(), store.labels.height());
        let mut out = vec![0u32; (w * h) as usize];
        for ty in 0..h.div_ceil(T) {
            for tx in 0..w.div_ceil(T) {
                let tile = store.labels.tile(0, tx, ty).unwrap();
                let stride = tile.w as usize + 2;
                for y in 0..tile.h as u32 {
                    let src = (y as usize + 1) * stride + 1;
                    let dst = ((ty * T + y) * w + tx * T) as usize;
                    out[dst..dst + tile.w as usize].copy_from_slice(&tile.ids[src..src + tile.w as usize]);
                }
            }
        }
        out
    }

    /// The store, the webview's patched tiles (with aprons), freshly fetched
    /// tiles of every level and the cell index all equal `model`.
    fn check(&mut self, model: &Model, when: &str) {
        assert!(self.labels() == model.px, "{when}: store labels differ from the reference");
        for &key in self.web.tiles.keys() {
            assert!(self.web.tile_ids(key) == model.tile(key.0, key.1, key.2), "{when}: the webview's tile {key:?} differs");
        }
        let mut fresh = Webview { ids: self.web.ids.clone(), tiles: HashMap::new() };
        fresh.fetch(&self.host, self.handle, &model.all_tiles());
        for &key in fresh.tiles.keys() {
            assert!(fresh.tile_ids(key) == model.tile(key.0, key.1, key.2), "{when}: fetched tile {key:?} differs");
        }
        self.web.ids = fresh.ids;
        let cells = self.host.cells(self.handle).unwrap();
        let got: BTreeMap<u32, (u64, [u32; 4])> = cells.cells.iter().map(|c| (c.id, (c.area, c.bbox))).collect();
        assert_eq!(got, model.stats(), "{when}: cell index");
        assert_eq!(cells.max_id, model.max_id(), "{when}: max_id");
    }
}

// ── the webview ──────────────────────────────────────────

/// `[u32 json_len][json]`, then patches `[u32 tx][u32 ty][u16 x][u16 y][u16 w][u16 h][u32 × w·h]` to the end.
fn decode_result(bytes: &[u8]) -> (serde_json::Value, Vec<(u32, u32, u16, u16, u16, u16, Vec<u32>)>) {
    let u32_at = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    let u16_at = |i: usize| u16::from_le_bytes(bytes[i..i + 2].try_into().unwrap());
    let len = u32_at(0) as usize;
    let meta = serde_json::from_slice(&bytes[4..4 + len]).unwrap();
    let mut at = 4 + len;
    let mut patches = Vec::new();
    while at < bytes.len() {
        let (w, h) = (u16_at(at + 12), u16_at(at + 14));
        let n = w as usize * h as usize * 4;
        let data = bytes[at + 16..at + 16 + n].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        patches.push((u32_at(at), u32_at(at + 4), u16_at(at + 8), u16_at(at + 10), w, h, data));
        at += 16 + n;
    }
    assert_eq!(at, bytes.len());
    (meta, patches)
}

/// Tiles as dense indices and the index → id map, patched the way the canvas does.
#[derive(Default)]
struct Webview {
    ids: HashMap<u32, u32>,
    tiles: HashMap<(u8, u32, u32), (u16, u16, Vec<u32>)>,
}

impl Webview {
    fn add_pairs(&mut self, pairs: impl IntoIterator<Item = (u32, u32)>) {
        for (index, id) in pairs {
            let before = self.ids.insert(index, id);
            assert!(before.is_none() || before == Some(id), "index {index} reassigned from {before:?} to {id}");
        }
    }

    fn fetch(&mut self, host: &EditorHost, h: u32, reqs: &[TileReq]) {
        let bytes = host.tiles(h, reqs).unwrap();
        let mut at = 0;
        while at < bytes.len() {
            let (layer, level) = (bytes[at], bytes[at + 1]);
            let tx = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap());
            let ty = u32::from_le_bytes(bytes[at + 8..at + 12].try_into().unwrap());
            let w = u16::from_le_bytes(bytes[at + 12..at + 14].try_into().unwrap());
            let hh = u16::from_le_bytes(bytes[at + 14..at + 16].try_into().unwrap());
            let len = u32::from_le_bytes(bytes[at + 16..at + 20].try_into().unwrap()) as usize;
            let payload: Vec<u32> = bytes[at + 20..at + 20 + len].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            if layer == 255 {
                self.add_pairs(payload.chunks_exact(2).map(|p| (p[0], p[1])));
            } else {
                self.tiles.insert((level, tx, ty), (w, hh, payload));
            }
            at += 20 + len;
        }
    }

    fn apply(&mut self, host: &EditorHost, h: u32, result: &EditResult) -> (serde_json::Value, usize) {
        let (meta, patches) = decode_result(&result.encode());
        self.add_pairs(meta["new_indices"].as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_u64().unwrap() as u32)));
        for (tx, ty, x, y, w, hh, data) in &patches {
            if let Some((tw, _, tile)) = self.tiles.get_mut(&(0, *tx, *ty)) {
                let stride = *tw as usize + 2;
                for j in 0..*hh as usize {
                    let at = (*y as usize + j) * stride + *x as usize;
                    tile[at..at + *w as usize].copy_from_slice(&data[j * *w as usize..(j + 1) * *w as usize]);
                }
            }
        }
        let invalid: Vec<TileReq> = meta["coarse_invalid"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| TileReq { layer: 0, level: t[0].as_u64().unwrap() as u8, tx: t[1].as_u64().unwrap() as u32, ty: t[2].as_u64().unwrap() as u32 })
            .filter(|r| self.tiles.remove(&(r.level, r.tx, r.ty)).is_some())
            .collect();
        if !invalid.is_empty() {
            self.fetch(host, h, &invalid);
        }
        (meta, patches.len())
    }

    fn tile_ids(&self, key: (u8, u32, u32)) -> (u16, u16, Vec<u32>) {
        let (w, h, data) = &self.tiles[&key];
        let ids = data.iter().map(|&i| if i == 0 { 0 } else { *self.ids.get(&i).expect("an announced index") }).collect();
        (*w, *h, ids)
    }
}

/// A straight stroke from `a` to `b` cut into `n` segments, each `[start, end]`.
fn segments(a: [f32; 2], b: [f32; 2], n: usize) -> Vec<Vec<[f32; 2]>> {
    let at = |k: usize| {
        let t = k as f32 / n as f32;
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    };
    (0..n).map(|k| vec![at(k), at(k + 1)]).collect()
}

fn message(meta: &serde_json::Value) -> Option<&str> {
    meta["message"].as_str()
}

// ── brush and eraser ─────────────────────────────────────

#[test]
fn brush_stroke_is_one_undo_entry() {
    let original = many_cells();
    let ds = Dataset::new("cq draw stroke ", &original);
    let mut app = ds.launch();
    app.show_all(&original);
    let mut model = original.clone();

    // From the background across the seam at x = 512: a new cell, max_id + 1.
    let stroke = segments([420.0, 300.0], [700.5, 330.25], 12);
    let mut ids = Vec::new();
    for (k, points) in stroke.iter().enumerate() {
        let meta = app.segment(1, points, 6.0, None, false, false);
        assert!(meta["edit_id"].as_u64().unwrap() > 0, "segment {k} changed pixels");
        assert_eq!(meta["label"], "Paint cell 31", "segment {k}");
        ids.push(meta["edit_id"].as_u64().unwrap());
        assert_eq!(app.undo_redo(), (1, 0), "segment {k}: still one entry");
    }
    model.stroke(&stroke, 6.0, None, false, false);
    assert_eq!(model.max_id(), 31);
    app.check(&model, "after the stroke");
    app.host.end_stroke(app.handle, 1).unwrap();

    // A second stroke, starting on cell 3, paints cell 3: its own entry.
    let second = segments([290.0, 40.0], [300.0, 140.0], 5);
    for points in &second {
        app.segment(2, points, 3.5, None, false, false);
    }
    app.host.end_stroke(app.handle, 2).unwrap();
    let mut both = model.clone();
    both.stroke(&second, 3.5, None, false, false);
    assert!(both.area(3) > model.area(3));
    app.check(&both, "after the second stroke");
    assert_eq!(app.undo_redo(), (2, 0));

    // One undo per stroke, exactly.
    assert_eq!(app.undo()["label"], "Paint cell 3");
    app.check(&model, "second stroke undone");
    assert_eq!(app.undo()["label"], "Paint cell 31");
    app.check(&original, "first stroke undone");
    assert_eq!(app.undo_redo(), (0, 2));
    app.redo();
    app.check(&model, "first stroke redone");
    app.redo();
    app.check(&both, "second stroke redone");
}

#[test]
fn another_edit_an_undo_or_a_new_stroke_id_starts_a_new_entry() {
    let original = many_cells();
    let ds = Dataset::new("cq draw stroke ends ", &original);
    let mut app = ds.launch();
    let seg = |k: f32| vec![[300.0 + k * 10.0, 330.0], [310.0 + k * 10.0, 330.0]];
    app.segment(1, &seg(0.0), 4.0, None, false, false);
    app.segment(1, &seg(1.0), 4.0, None, false, false);
    assert_eq!(app.undo_redo(), (1, 0));
    app.edit(EditOp::Delete { ids: vec![12] });
    app.segment(1, &seg(2.0), 4.0, None, false, false);
    assert_eq!(app.undo_redo(), (3, 0), "a delete ends the stroke");
    app.undo();
    app.segment(1, &seg(3.0), 4.0, None, false, false);
    assert_eq!(app.undo_redo(), (3, 0), "an undo ends it too (and the new segment cleared redo)");
    app.segment(2, &seg(4.0), 4.0, None, false, false);
    assert_eq!(app.undo_redo(), (4, 0), "another stroke id");
    app.host.end_stroke(app.handle, 2).unwrap();
    app.segment(2, &seg(5.0), 4.0, None, false, false);
    assert_eq!(app.undo_redo(), (5, 0), "an ended stroke is not continued");
    // A brush and an eraser never share an entry.
    app.segment(3, &seg(6.0), 4.0, None, false, false);
    app.segment(3, &seg(6.0), 4.0, None, true, false);
    assert_eq!(app.undo_redo(), (7, 0));
}

#[test]
fn a_segment_that_changes_nothing_is_quiet_and_the_stroke_keeps_its_label() {
    let original = many_cells();
    let ds = Dataset::new("cq draw quiet ", &original);
    let mut app = ds.launch();
    // Inside cell 1, painting cell 1: nothing changes, no message.
    let meta = app.segment(1, &[[40.0, 50.0], [45.0, 50.0]], 3.0, None, false, false);
    assert_eq!((meta["edit_id"].as_u64(), message(&meta)), (Some(0), None));
    // The stroke goes on into the background, still painting cell 1.
    let meta = app.segment(1, &[[45.0, 50.0], [120.0, 150.0]], 3.0, None, false, false);
    assert_eq!(meta["label"], "Paint cell 1");
    let mut model = original.clone();
    model.stroke(&[vec![[40.0, 50.0], [45.0, 50.0]], vec![[45.0, 50.0], [120.0, 150.0]]], 3.0, None, false, false);
    app.check(&model, "after the stroke");
    assert_eq!(app.undo_redo(), (1, 0));
    // Entirely outside the image: nothing.
    let meta = app.segment(2, &[[-500.0, -500.0], [-400.0, -480.0]], 10.0, None, false, false);
    assert_eq!(meta["edit_id"], 0);
}

#[test]
fn brush_does_not_take_pixels_from_other_cells_without_overwrite() {
    let original = many_cells();
    let ds = Dataset::new("cq draw overwrite ", &original);
    let mut app = ds.launch();
    app.show_all(&original);
    // Cell 1 painted down from cell 1 into cell 11 below it.
    let stroke = segments([50.0, 60.0], [50.0, 260.0], 4);
    for points in &stroke {
        app.segment(1, points, 8.0, Some(1), false, false);
    }
    let mut model = original.clone();
    model.stroke(&stroke, 8.0, Some(1), false, false);
    assert_eq!(model.area(11), original.area(11), "cell 11 kept every pixel");
    app.check(&model, "without overwrite");

    // Alt held: overwrite takes them.
    let over = segments([60.0, 60.0], [60.0, 260.0], 4);
    for points in &over {
        app.segment(2, points, 8.0, Some(1), false, true);
    }
    model.stroke(&over, 8.0, Some(1), false, true);
    assert!(model.area(11) < original.area(11));
    app.check(&model, "with overwrite");
}

#[test]
fn eraser_clears_any_cell_or_only_the_given_one() {
    let original = many_cells();
    let ds = Dataset::new("cq draw erase ", &original);
    let mut app = ds.launch();
    app.show_all(&original);
    let mut model = original.clone();
    // Across cells 1 and 2: only cell 1 is erased.
    let stroke = segments([20.0, 50.0], [200.0, 50.0], 3);
    for points in &stroke {
        let meta = app.segment(1, points, 6.0, Some(1), true, false);
        // Past cell 1 a segment changes nothing (edit_id 0, no label).
        if meta["edit_id"] != 0 {
            assert_eq!(meta["label"], "Erase from cell 1");
        }
    }
    model.stroke(&stroke, 6.0, Some(1), true, false);
    assert_eq!(model.area(2), original.area(2));
    app.check(&model, "only cell 1");
    // Any cell, across the seam.
    let any = segments([480.0, 245.0], [560.0, 245.0], 3);
    for points in &any {
        app.segment(2, points, 5.0, None, true, false);
    }
    model.stroke(&any, 5.0, None, true, false);
    app.check(&model, "any cell");
    assert_eq!(app.undo()["label"], "Erase");
}

#[test]
fn brush_across_tile_seam_patches_both_tiles() {
    // The four-tile corner, both seams and the image's corner.
    let original = corner_cells();
    let ds = Dataset::new("cq draw seams ", &original);
    let mut app = ds.launch();
    app.show_all(&original);
    let mut model = original.clone();
    let strokes: Vec<(u32, Vec<Vec<[f32; 2]>>, f32, Option<u32>)> = vec![
        (1, segments([505.0, 505.0], [520.0, 519.0], 3), 9.0, None), // cell 1 grows over the corner
        (2, segments([511.0, 90.0], [511.0, 200.0], 4), 1.0, Some(2)), // x = 511 / 512 seam
        (3, segments([120.0, 511.5], [300.0, 512.0], 4), 2.0, None),   // y = 511 / 512 seam, new cell
        (4, segments([1029.0, 990.0], [1029.0, 1029.0], 2), 3.0, Some(4)), // the image's corner
        (5, segments([700.0, 511.0], [700.0, 513.0], 1), 0.5, None),   // a 1-pixel brush on the seam
    ];
    for (id, stroke, radius, label) in &strokes {
        let mut changed = 0;
        for points in stroke {
            let meta = app.segment(*id, points, *radius, *label, false, false);
            changed += u32::from(meta["edit_id"] != 0);
        }
        assert!(changed > 0, "stroke {id} changed pixels");
        app.host.end_stroke(app.handle, *id).unwrap();
        model.stroke(stroke, *radius, *label, false, false);
        app.check(&model, &format!("stroke {id}"));
    }
    for k in (0..strokes.len()).rev() {
        app.undo();
        let mut m = original.clone();
        for (_, stroke, radius, label) in &strokes[..k] {
            m.stroke(stroke, *radius, *label, false, false);
        }
        app.check(&m, &format!("undone to {k} strokes"));
    }
}

#[test]
fn brush_refuses_a_radius_out_of_range_and_too_many_points() {
    let ds = Dataset::new("cq draw limits ", &many_cells());
    let app = ds.launch();
    for radius in [0.0, -1.0, 200.5, f32::NAN, f32::INFINITY] {
        let op = EditOp::Brush { stroke_id: 1, points: vec![[10.0, 10.0]], radius, label: None, erase: false, overwrite: false };
        assert!(matches!(app.host.edit(app.handle, &op), Err(EditorError::Invalid(_))), "radius {radius}");
    }
    let op = EditOp::Brush { stroke_id: 1, points: vec![[10.0, 10.0]; 1001], radius: 3.0, label: None, erase: false, overwrite: false };
    assert!(matches!(app.host.edit(app.handle, &op), Err(EditorError::Invalid(_))));
    let op = EditOp::Brush { stroke_id: 1, points: vec![[f32::NAN, 10.0]], radius: 3.0, label: None, erase: false, overwrite: false };
    assert!(matches!(app.host.edit(app.handle, &op), Err(EditorError::Invalid(_))));
    assert_eq!(app.undo_redo(), (0, 0));
}

// ── draw cell ────────────────────────────────────────────

#[test]
fn a_drawn_cell_takes_the_next_id_and_only_background() {
    let original = many_cells();
    let ds = Dataset::new("cq draw polygon ", &original);
    let mut app = ds.launch();
    app.show_all(&original);
    let mut model = original.clone();
    // Concave, over cells 1, 2, 11 and the seam: written on background only.
    let shape = vec![[10.0, 10.0], [600.0, 40.5], [300.0, 150.0], [560.0, 400.0], [5.0, 350.0]];
    let meta = app.edit(EditOp::AddPolygon { points: shape.clone() });
    let id = model.polygon(&shape);
    assert_eq!((id, meta["label"].as_str().unwrap()), (31, "Draw cell 31"));
    assert_eq!(model.area(1), original.area(1), "cell 1 is untouched");
    app.check(&model, "after drawing");
    // Partly off the image, over the four corner tiles of the right edge.
    let off = vec![[1000.0, 500.0], [1300.0, 520.0], [1200.0, 700.0], [900.0, 650.0]];
    app.edit(EditOp::AddPolygon { points: off.clone() });
    assert_eq!(model.polygon(&off), 32);
    app.check(&model, "partly off the image");
    app.undo();
    app.undo();
    app.check(&original, "both undone");
}

#[test]
fn draw_cell_no_ops_say_why() {
    let original = many_cells();
    let ds = Dataset::new("cq draw polygon noop ", &original);
    let mut app = ds.launch();
    let cases: Vec<(Vec<[f32; 2]>, &str)> = vec![
        (vec![[10.0, 10.0], [50.0, 50.0]], "Draw at least three points"),
        (vec![[-90.0, -90.0], [-50.0, -90.0], [-50.0, -40.0]], "The shape has no pixels in the image"),
        (vec![[20.0, 25.0], [60.0, 25.0], [60.0, 80.0]], "The shape lies on other cells only"),
    ];
    for (points, why) in cases {
        let meta = app.edit(EditOp::AddPolygon { points });
        assert_eq!((meta["edit_id"].as_u64(), message(&meta)), (Some(0), Some(why)));
    }
    assert_eq!(app.undo_redo(), (0, 0));
    app.check(&original, "nothing changed");
    // Three identical integer points: a one-pixel cell (boundary-inclusive, as scikit-image).
    let meta = app.edit(EditOp::AddPolygon { points: vec![[300.0, 330.0]; 3] });
    assert_eq!(meta["changed"][0]["area"], 1);
}

// ── split ────────────────────────────────────────────────

#[test]
fn split_line_across_cell_makes_two_cells_and_keeps_area() {
    let original = Model::new(1100, 600).rect((450, 200, 580, 260), 4).rect((100, 100, 150, 150), 9);
    let ds = Dataset::new("cq draw split ", &original);
    let mut app = ds.launch();
    app.show_all(&original);
    let mut model = original.clone();
    // Cell 4 spans the seam: cut it on the seam itself.
    let line = vec![[512.0, 190.0], [511.0, 270.0]];
    let meta = app.edit(EditOp::Split { points: line.clone() });
    let cut = model.split(&line);
    assert_eq!(cut.len(), 1);
    assert_eq!(meta["label"], "Split cell 4");
    assert_eq!(cut[0].new_ids, vec![10], "max_id + 1");
    assert_eq!(model.area(4) + model.area(10), original.area(4), "no pixel lost");
    app.check(&model, "after the split");
    app.undo();
    app.check(&original, "undone");
}

#[test]
fn split_line_missing_cells_is_noop_with_message() {
    let original = many_cells();
    let ds = Dataset::new("cq draw split noop ", &original);
    let mut app = ds.launch();
    for line in [vec![[100.0, 120.0], [100.0, 180.0]], vec![[20.0, 30.0], [40.0, 40.0]], vec![[-50.0, -5.0], [-10.0, -9.0]]] {
        let meta = app.edit(EditOp::Split { points: line });
        assert_eq!((meta["edit_id"].as_u64(), message(&meta)), (Some(0), Some("The line does not cut any cell in two")));
    }
    assert_eq!(app.undo_redo(), (0, 0));
    app.check(&original, "nothing changed");
}

#[test]
fn one_line_through_several_cells_in_the_same_tiles_splits_each() {
    // Two cells side by side in the same two tiles, a third far away: one line cuts all three.
    let original = Model::new(1100, 600)
        .rect((480, 100, 505, 300), 7)
        .rect((506, 100, 530, 300), 3)
        .rect((900, 100, 950, 300), 12)
        .rect((520, 400, 530, 410), 20);
    let ds = Dataset::new("cq draw split many ", &original);
    let mut app = ds.launch();
    app.show_all(&original);
    let mut model = original.clone();
    let line = vec![[400.0, 200.0], [1000.0, 210.0]];
    let meta = app.edit(EditOp::Split { points: line.clone() });
    let cut = model.split(&line);
    assert_eq!(cut.iter().map(|c| c.id).collect::<Vec<_>>(), vec![3, 7, 12]);
    assert_eq!(meta["label"], "Split 3 cells");
    assert_eq!(cut.iter().flat_map(|c| c.new_ids.clone()).collect::<Vec<_>>(), vec![21, 22, 23], "ascending cells, from max_id + 1");
    app.check(&model, "after the split");
    app.undo();
    app.check(&original, "undone");
}

// ── grow and shrink ──────────────────────────────────────

#[test]
fn grow_with_no_ids_is_noop() {
    let original = many_cells();
    let ds = Dataset::new("cq draw grow noop ", &original);
    let mut app = ds.launch();
    for op in [EditOp::Grow { ids: vec![] }, EditOp::Shrink { ids: vec![] }] {
        let meta = app.edit(op);
        assert_eq!((meta["edit_id"].as_u64(), message(&meta)), (Some(0), Some("Select cells first")));
    }
    let meta = app.edit(EditOp::Grow { ids: vec![99, 0] });
    assert_eq!((meta["edit_id"].as_u64(), message(&meta)), (Some(0), Some("Nothing to change")));
    assert_eq!(app.undo_redo(), (0, 0));
}

#[test]
fn grow_and_shrink_match_the_whole_image_reference_across_seams() {
    // Cells 8, 9 and 10 end or start exactly on a seam: a pixel's only
    // neighbour of the cell is in the next tile (its apron).
    let original = corner_cells()
        .rect((524, 140, 530, 160), 6)
        .rect((0, 0, 3, 1030), 7)
        .rect((300, 300, 512, 320), 8)
        .rect((700, 480, 720, 512), 9)
        .rect((512, 600, 530, 640), 10);
    let ds = Dataset::new("cq draw grow ", &original);
    let mut app = ds.launch();
    app.show_all(&original);
    let mut model = original.clone();
    // Touching cells (1 and 5), cells on both seams, the image's edges, and
    // cells far apart in one op.
    let steps: Vec<(Vec<u32>, bool)> = vec![
        (vec![1], true),
        (vec![1, 5], true),
        (vec![2, 3, 4, 7], true),
        (vec![2, 6], true),
        (vec![1, 2, 3, 4, 5, 6, 7], false),
        (vec![4], false),
        (vec![7, 1], false),
        (vec![8, 9, 10], true),
        (vec![8, 9, 10], false),
        (vec![8, 9, 10], false),
    ];
    for (k, (ids, grow)) in steps.iter().enumerate() {
        let op = if *grow { EditOp::Grow { ids: ids.clone() } } else { EditOp::Shrink { ids: ids.clone() } };
        let meta = app.edit(op);
        model.grow(ids, *grow);
        assert!(meta["edit_id"].as_u64().unwrap() > 0, "step {k}");
        app.check(&model, &format!("step {k} ({ids:?}, grow {grow})"));
    }
    for _ in 0..steps.len() {
        app.undo();
    }
    app.check(&original, "all undone");
}

// ── the wand ─────────────────────────────────────────────

/// A plane of blobs: value 1000 in two discs (one on the x = 512 seam), a
/// ramp elsewhere.
fn blobs(w: u32, h: u32) -> Vec<f32> {
    let mut p = vec![0f32; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let d = |cx: f32, cy: f32, r: f32| ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt() <= r;
            p[(y * w + x) as usize] = if d(512.0, 300.0, 40.0) || d(800.0, 150.0, 25.0) { 1000.0 } else { (x / 50) as f32 * 3.0 + 10.0 };
        }
    }
    p
}

#[test]
fn flood_matches_add_cell_from_click_u16_and_f32() {
    let original = many_cells();
    let (w, h) = (original.w, original.h);
    let f = blobs(w, h);
    let u: Vec<u16> = f.iter().map(|&v| v as u16).collect();
    for (name, plane) in [("u16", Plane::U16(u)), ("f32", Plane::F32(f))] {
        let ds = Dataset::new(&format!("cq draw wand {name} "), &original).channel("DAPI", &plane);
        let mut app = ds.launch();
        app.show_all(&original);
        let mut model = original.clone();
        // The seam blob, then a ramp step, then a click with a tight threshold.
        for (x, y, threshold) in [(512u32, 300u32, 0.3f32), (980, 590, 0.3), (805, 150, 0.0)] {
            let meta = app.edit(EditOp::FloodAdd { x, y, threshold, channel: 0 });
            let (id, cut_off) = model.flood(&plane, x, y, threshold);
            assert!(!cut_off);
            assert_eq!(meta["label"].as_str().unwrap(), format!("Add cell {id}"), "{name} ({x}, {y})");
            assert_eq!(message(&meta), None);
            app.check(&model, &format!("{name} wand at ({x}, {y})"));
        }
        // The default threshold and channel come from JSON.
        let op: EditOp = serde_json::from_value(serde_json::json!({ "op": "flood_add", "x": 700, "y": 590 })).unwrap();
        assert_eq!(op, EditOp::FloodAdd { x: 700, y: 590, threshold: 0.3, channel: 0 });
    }
}

/// A region far larger than the wand's first search window (the whole
/// background of a uniform plane) is still found whole: the search widens.
#[test]
fn the_wand_widens_its_search_for_a_region_larger_than_its_first_window() {
    let original = many_cells();
    let plane = Plane::U16(vec![100; (original.w * original.h) as usize]);
    let ds = Dataset::new("cq draw wand wide ", &original).channel("DAPI", &plane);
    let mut app = ds.launch();
    app.show_all(&original);
    let mut model = original.clone();
    let (x, y) = (300u32, 330u32);
    let meta = app.edit(EditOp::FloodAdd { x, y, threshold: 0.3, channel: 0 });
    let (id, cut_off) = model.flood(&plane, x, y, 0.3);
    assert!(!cut_off);
    assert_eq!(meta["label"].as_str().unwrap(), format!("Add cell {id}"));
    app.check(&model, "the whole background, past the first window");
}

#[test]
fn the_wand_says_why_it_did_nothing() {
    let original = many_cells();
    let plane = Plane::U16(vec![100; (original.w * original.h) as usize]);
    let ds = Dataset::new("cq draw wand noop ", &original).channel("DAPI", &plane);
    let mut app = ds.launch();
    let cases = [
        (EditOp::FloodAdd { x: 30, y: 40, threshold: 0.3, channel: 0 }, "Click on the background to add a cell"),
        (EditOp::FloodAdd { x: 1100, y: 40, threshold: 0.3, channel: 0 }, "Click inside the image"),
        (EditOp::FloodAdd { x: 300, y: 330, threshold: 0.3, channel: 1 }, "The wand needs image channel 2, which this image does not have"),
    ];
    for (op, why) in cases {
        let meta = app.edit(op);
        assert_eq!((meta["edit_id"].as_u64(), message(&meta)), (Some(0), Some(why)));
    }
    let bad = EditOp::FloodAdd { x: 300, y: 330, threshold: f32::NAN, channel: 0 };
    assert!(matches!(app.host.edit(app.handle, &bad), Err(EditorError::Invalid(_))));
    // No channel at all (as for an image opened without its pyramid).
    let ds = Dataset::new("cq draw wand none ", &original);
    let mut app = ds.launch();
    let meta = app.edit(EditOp::FloodAdd { x: 300, y: 330, threshold: 0.3, channel: 0 });
    assert_eq!(message(&meta), Some("The wand needs image channel 1, which this image does not have"));
}

#[test]
fn a_wand_region_larger_than_the_bound_is_cut_off_and_says_so() {
    let original = Model::new(4200, 6);
    let plane = Plane::U16(vec![7; (original.w * original.h) as usize]);
    let ds = Dataset::new("cq draw wand bound ", &original).channel("DAPI", &plane);
    let mut app = ds.launch();
    let meta = app.edit(EditOp::FloodAdd { x: 10, y: 3, threshold: 0.3, channel: 0 });
    assert_eq!(message(&meta), Some("Region was larger than 4096 px and was cut off"));
    let mut model = original.clone();
    let (_, cut_off) = model.flood(&plane, 10, 3, 0.3);
    assert!(cut_off);
    assert_eq!(model.area(1), 4096 * 6);
    assert!(app.labels() == model.px);
}

// ── ids, saving, view-only ───────────────────────────────

#[test]
fn new_ids_past_65535_on_a_u16_mask_save_widened() {
    // The largest u16 id is taken: the next cell needs a wider type.
    let original = Model::new(700, 300).rect((10, 10, 40, 40), 65535).rect((600, 100, 650, 200), 7);
    let ds = Dataset::with_descr("cq draw widen ", "<u2", &original);
    let mut app = ds.launch();
    let mut model = original.clone();
    let shape = vec![[100.0, 100.0], [200.0, 100.0], [200.0, 200.0], [100.0, 200.0]];
    app.edit(EditOp::AddPolygon { points: shape.clone() });
    assert_eq!(model.polygon(&shape), 65536);
    let stroke = segments([300.0, 50.0], [560.0, 60.0], 3);
    for points in &stroke {
        app.segment(9, points, 5.0, None, false, false);
    }
    model.stroke(&stroke, 5.0, None, false, false);
    assert_eq!(model.max_id(), 65537);
    let line = vec![[625.0, 90.0], [625.0, 210.0]];
    app.edit(EditOp::Split { points: line.clone() });
    assert_eq!(model.split(&line)[0].new_ids, vec![65538]);
    app.check(&model, "before saving");

    app.host.save(app.handle).unwrap();
    let (dtype, saved) = python_load(&ds.mask);
    assert_eq!(dtype, "<i4", "widened from <u2");
    assert!(saved == model, "every id intact after np.load");
}

#[test]
fn view_only_store_refuses_every_drawing_op_without_change() {
    let original = many_cells();
    let plane = Plane::U16(vec![5; (original.w * original.h) as usize]);
    let ds = Dataset::new("cq draw view only ", &original).channel("DAPI", &plane);
    let before = std::fs::read(&ds.mask).unwrap();
    let mut app = ds.launch_as(false);
    assert!(!app.info.editable);
    app.show_all(&original);
    let ops = vec![
        EditOp::Brush { stroke_id: 1, points: vec![[300.0, 330.0], [400.0, 330.0]], radius: 5.0, label: None, erase: false, overwrite: false },
        EditOp::Brush { stroke_id: 2, points: vec![[30.0, 40.0]], radius: 5.0, label: None, erase: true, overwrite: false },
        EditOp::AddPolygon { points: vec![[300.0, 300.0], [400.0, 300.0], [400.0, 380.0]] },
        EditOp::Split { points: vec![[512.0, 200.0], [512.0, 290.0]] },
        EditOp::Grow { ids: vec![1] },
        EditOp::Shrink { ids: vec![1] },
        EditOp::FloodAdd { x: 300, y: 330, threshold: 0.3, channel: 0 },
    ];
    for op in ops {
        match app.host.edit(app.handle, &op) {
            Err(EditorError::ViewOnly(why)) => assert!(why.contains("another CellQuant window"), "{why}"),
            other => panic!("{op:?} was not refused: {other:?}"),
        }
    }
    assert!(matches!(app.host.end_stroke(app.handle, 1), Err(EditorError::ViewOnly(_))));
    app.check(&original, "nothing changed");
    assert_eq!(app.undo_redo(), (0, 0));
    assert_eq!(std::fs::read(&ds.mask).unwrap(), before);
    assert!(!ds.dir.path().join(".edits").exists(), "no journal");
}

// ── the journal ──────────────────────────────────────────

#[test]
fn a_stroke_is_journalled_per_segment_and_a_crash_recovers_it_as_one_entry() {
    let original = many_cells();
    let ds = Dataset::new("cq draw journal ", &original);
    let mut app = ds.launch();
    let stroke = segments([420.0, 300.0], [700.5, 330.25], 10);
    for points in &stroke {
        app.segment(1, points, 6.0, None, false, false);
        // Each segment is in the journal before it returns.
    }
    let mut kinds = vec![EditKind::Apply];
    kinds.extend([EditKind::Extend; 9]);
    assert_eq!(ds.edit_kinds(), kinds, "one record per segment");
    let mut model = original.clone();
    model.stroke(&stroke, 6.0, None, false, false);
    drop(app); // a crash mid-stroke, before end_stroke

    let mut app = ds.launch();
    assert_eq!(app.info.recovered_edits, 1, "one stroke");
    assert_eq!(app.info.journal_notice, None);
    assert!(app.labels() == model.px, "every segment is back");
    assert_eq!(app.undo_redo(), (1, 0), "as one undo entry");
    app.undo();
    app.check(&original, "the whole stroke undone at once");
    // The undo is journalled with the whole stroke's diffs: a second crash replays it.
    drop(app);
    let mut app = ds.launch();
    app.check(&original, "after the second crash");
    assert_eq!(app.undo_redo(), (0, 1));
    app.redo();
    app.check(&model, "redone");
}

#[test]
fn a_crash_mid_stroke_keeps_the_segments_written() {
    let original = many_cells();
    let stroke = segments([420.0, 300.0], [700.5, 330.25], 10);
    for kept in [1usize, 4, 9] {
        let ds = Dataset::new(&format!("cq draw journal cut {kept} "), &original);
        let mut app = ds.launch();
        for points in &stroke {
            app.segment(1, points, 6.0, None, false, false);
        }
        drop(app);
        // Keep the first `kept` records, and cut the next one in half (a torn write).
        let bytes = std::fs::read(ds.journal()).unwrap();
        let (_, start) = parse_header(&bytes).unwrap();
        let mut at = start;
        for _ in 0..kept {
            at += 8 + u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        }
        let next = 8 + u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        std::fs::write(ds.journal(), &bytes[..at + next / 2]).unwrap();

        let mut app = ds.launch();
        let mut model = original.clone();
        model.stroke(&stroke[..kept], 6.0, None, false, false);
        assert_eq!(app.info.recovered_edits, 1, "kept {kept}");
        app.check(&model, &format!("the first {kept} segments"));
        assert_eq!(app.undo_redo(), (1, 0), "one entry");
        app.undo();
        app.check(&original, "undone at once");
    }
}

#[test]
fn a_save_in_the_middle_of_a_stroke_leaves_the_rest_unsaved_and_journalled() {
    let original = many_cells();
    let ds = Dataset::new("cq draw journal save ", &original);
    let mut app = ds.launch();
    let stroke = segments([420.0, 300.0], [700.5, 330.25], 6);
    for points in &stroke[..3] {
        app.segment(1, points, 6.0, None, false, false);
    }
    app.host.save(app.handle).unwrap();
    assert!(!app.host.store(app.handle).unwrap().is_dirty());
    for points in &stroke[3..] {
        app.segment(1, points, 6.0, None, false, false);
    }
    assert!(app.host.store(app.handle).unwrap().is_dirty(), "the file holds half the stroke");
    assert_eq!(ds.edit_kinds(), vec![EditKind::Extend; 3], "only the later segments");
    let mut model = original.clone();
    model.stroke(&stroke, 6.0, None, false, false);
    drop(app);
    let mut app = ds.launch();
    app.check(&model, "after the crash");
    assert!(app.host.store(app.handle).unwrap().is_dirty());
    app.host.save(app.handle).unwrap();
    let (_, saved) = python_load(&ds.mask);
    assert!(saved == model, "the whole stroke is saved");
}

#[test]
fn end_stroke_returns_once_the_stroke_is_in_the_journal() {
    let original = many_cells();
    let ds = Dataset::new("cq draw end stroke ", &original);
    let mut app = ds.launch();
    for points in &segments([420.0, 300.0], [700.5, 330.25], 5) {
        app.segment(4, points, 6.0, None, false, false);
    }
    let t = Instant::now();
    app.host.end_stroke(app.handle, 4).unwrap();
    eprintln!("end_stroke (fsync of the journal): {:?}", t.elapsed());
    let (records, end) = ds.records();
    assert_eq!((records.len(), end), (5, End::Clean));
    // Ending a stroke that is not open, or twice, is fine.
    app.host.end_stroke(app.handle, 4).unwrap();
    app.host.end_stroke(app.handle, 77).unwrap();
}

// ── perf ─────────────────────────────────────────────────

fn p95(mut times: Vec<Duration>) -> Duration {
    times.sort();
    times[times.len() * 95 / 100]
}

#[test]
#[ignore = "perf: run with --release -- --ignored perf_"]
fn perf_stroke_journal_bytes_and_the_save_hitch() {
    // A continuous stroke (radius 8, 3 px per segment, 60 Hz pointer) while
    // saves commit: bytes per segment record, and how long a segment waits
    // behind a save's journal rewrite under the history lock.
    let mut m = Model::new(2048, 2048);
    for id in 1..=500u32 {
        let (gx, gy) = ((id - 1) % 25, (id - 1) / 25);
        m = m.rect((10 + gx * 81, 10 + gy * 101, 60 + gx * 81, 70 + gy * 101), id);
    }
    let ds = Dataset::new("cq draw perf journal ", &m);
    let app = ds.launch();
    let h = app.handle;
    let level0: Vec<TileReq> = (0..4).flat_map(|ty| (0..4).map(move |tx| TileReq { layer: 0, level: 0, tx, ty })).collect();
    app.host.tiles(h, &level0).unwrap();
    let journal = app.host.store(h).unwrap().journal().unwrap();

    let seg = |k: u32| {
        let x = 100.0 + (k % 600) as f32 * 3.0;
        let y = 300.0 + (k / 600) as f32 * 25.0 + ((k as f32) * 0.05).sin() * 6.0;
        EditOp::Brush { stroke_id: 1, points: vec![[x, y], [x + 3.0, y + 0.5]], radius: 8.0, label: None, erase: false, overwrite: false }
    };
    // Bytes per segment: 300 segments, no save.
    let (b0, n0) = (journal.bytes_written(), journal.position());
    for k in 0..300 {
        app.host.edit(h, &seg(k)).unwrap();
    }
    let per = (journal.bytes_written() - b0) as f64 / (journal.position() - n0) as f64;

    // The same stroke going on, with a save every 100 segments.
    let mut quiet = Vec::new();
    let mut after_save = Vec::new();
    let mut saves = Vec::new();
    for k in 300..900u32 {
        if k % 100 == 0 {
            let t = Instant::now();
            app.host.save(h).unwrap();
            saves.push(t.elapsed());
            let t = Instant::now();
            app.host.edit(h, &seg(k)).unwrap();
            after_save.push(t.elapsed());
            continue;
        }
        let t = Instant::now();
        app.host.edit(h, &seg(k)).unwrap();
        quiet.push(t.elapsed());
    }
    // The rewrite alone, as it runs inside a save (under the history and batch locks).
    let store = app.host.store(h).unwrap();
    for k in 900..1000 {
        app.host.edit(h, &seg(k)).unwrap();
    }
    let records = journal.position();
    drop(store);
    let mut lock_held = Vec::new();
    for _ in 0..6 {
        // A concurrent segment, started while a save runs, waits at most for the locked part.
        let host = app.host.clone();
        let saver = std::thread::spawn(move || host.save(h).unwrap());
        let t = Instant::now();
        app.host.edit(h, &seg(1000)).unwrap();
        lock_held.push(t.elapsed());
        saver.join().unwrap();
        app.host.edit(h, &seg(1001)).unwrap();
    }
    lock_held.sort();
    let max_wait = *lock_held.last().unwrap();
    eprintln!(
        "perf_stroke_journal: {per:.0} bytes per segment record; segment p95 {:?}; first segment after a save {:?} (max); \
         a save {:?} (max); a segment racing a save waited at most {max_wait:?}; {records} records before the last saves",
        p95(quiet),
        after_save.iter().max().unwrap(),
        saves.iter().max().unwrap()
    );
    assert!(per < 4096.0, "a segment record of {per} bytes: diffs are not bbox-tight");
}

#[test]
#[ignore = "perf: run with --release -- --ignored perf_"]
fn perf_drawing_ops() {
    // 2048², 500 cells, journal on.
    let mut m = Model::new(2048, 2048);
    for id in 1..=500u32 {
        let (gx, gy) = ((id - 1) % 25, (id - 1) / 25);
        m = m.rect((10 + gx * 81, 10 + gy * 101, 60 + gx * 81, 70 + gy * 101), id);
    }
    let ds = Dataset::new("cq draw perf ", &m);
    let app = ds.launch();
    let h = app.handle;
    // The person draws where they look: those tiles are resident (a cold
    // level-0 tile read from the file costs a few ms on its own).
    let level0: Vec<TileReq> = (0..4).flat_map(|ty| (0..4).map(move |tx| TileReq { layer: 0, level: 0, tx, ty })).collect();
    app.host.tiles(h, &level0).unwrap();

    // A brush segment: a few pixels of pointer travel, radius 10, inside a long stroke.
    let mut brush = Vec::new();
    for k in 0..400u32 {
        let x = 100.0 + (k % 200) as f32 * 4.0;
        let y = 300.0 + (k / 200) as f32 * 40.0;
        let op = EditOp::Brush { stroke_id: 1 + k / 100, points: vec![[x, y], [x + 4.0, y + 1.0]], radius: 10.0, label: None, erase: false, overwrite: false };
        let t = Instant::now();
        app.host.edit(h, &op).unwrap().encode();
        brush.push(t.elapsed());
        if k % 100 == 99 {
            app.host.end_stroke(h, 1 + k / 100).unwrap();
        }
    }
    let mut split = Vec::new();
    let mut grow = Vec::new();
    let mut polygon = Vec::new();
    for k in 0..60u32 {
        let id = 1 + k * 7;
        let b = app.host.cells(h).unwrap().cells.into_iter().find(|c| c.id == id).unwrap().bbox;
        let cx = (b[0] + b[2]) as f32 / 2.0;
        let op = EditOp::Split { points: vec![[cx, b[1] as f32 - 2.0], [cx + 0.5, b[3] as f32 + 2.0]] };
        let t = Instant::now();
        app.host.edit(h, &op).unwrap().encode();
        split.push(t.elapsed());

        let t = Instant::now();
        app.host.edit(h, &EditOp::Grow { ids: vec![id + 1] }).unwrap().encode();
        app.host.edit(h, &EditOp::Shrink { ids: vec![id + 1] }).unwrap().encode();
        grow.push(t.elapsed());

        let (cx, cy) = (1024.0 + (k % 8) as f32 * 100.0, 1024.0 + (k / 8) as f32 * 100.0);
        let points: Vec<[f32; 2]> = (0..200)
            .map(|i| {
                let a = i as f32 / 200.0 * std::f32::consts::TAU;
                let r = 30.0 + 8.0 * (5.0 * a).sin();
                [cx + r * a.cos(), cy + r * a.sin()]
            })
            .collect();
        let t = Instant::now();
        app.host.edit(h, &EditOp::AddPolygon { points }).unwrap().encode();
        polygon.push(t.elapsed());
    }
    let (b, s, g, p) = (p95(brush), p95(split), p95(grow), p95(polygon));
    eprintln!("perf_drawing_ops p95: brush segment {b:?}, split {s:?}, grow+shrink one cell {g:?}, 200-point polygon {p:?}");
    assert!(b <= Duration::from_millis(1), "brush segment p95 {b:?} (budget 1 ms)");
    assert!(s <= Duration::from_millis(10), "split p95 {s:?} (budget 10 ms)");
    assert!(g <= Duration::from_millis(5), "grow+shrink p95 {g:?} (budget 5 ms)");
    assert!(p <= Duration::from_millis(10), "polygon p95 {p:?} (budget 10 ms)");
}

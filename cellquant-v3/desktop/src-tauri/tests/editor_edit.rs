//! Edit side of the ROI editor: delete and merge, undo and redo, the patches
//! an edit returns for the webview's tiles (across tile seams and aprons),
//! and view-only refusal, driven through `EditorHost` with a fake engine.
//!
//! The webview is simulated: it fetches tiles, then applies each edit
//! result's patches and refetches its `coarse_invalid` tiles. After every
//! step its tiles, the store's labels and the cell index are compared with a
//! plain reference model of the mask, so a missed seam, apron or coarse tile
//! fails the test.
//!
//! Coordinates are `x` = column, `y` = row, row 0 at the top; Python's
//! `mask_utils` is `(row, col)`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::OpenOptions;
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cellquant_desktop_lib::editor::engine_api::{CommitRequest, Committed, EngineApi, Prepared};
use cellquant_desktop_lib::editor::labels::{fingerprint_of, MemBudget};
use cellquant_desktop_lib::editor::ops::{EditMeta, EditOp, EditResult};
use cellquant_desktop_lib::editor::protocol::LabelPatch;
use cellquant_desktop_lib::editor::stats::CellStats;
use cellquant_desktop_lib::editor::{
    CellStatIdx, EditorError, EditorHost, EventSink, MaskKind, OpenRequest, TileReq,
};

// ── helpers ──────────────────────────────────────────────

const T: u32 = 512;

/// A temporary directory whose path contains spaces.
fn spaced_dir(prefix: &str) -> tempfile::TempDir {
    tempfile::Builder::new().prefix(prefix).tempdir().expect("create temp dir")
}

/// A C-order `.npy` (v1.0) built by hand from the format spec.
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

/// Write `px` (row-major, `w`×`h`) as a mask of dtype `descr` (`<u2`, `<i4` or `<u4`).
fn write_mask(path: &Path, descr: &str, w: u32, h: u32, px: &[u32]) {
    assert_eq!(px.len(), (w * h) as usize);
    let mut data = Vec::new();
    for &v in px {
        match descr {
            "<u2" => data.extend(u16::try_from(v).unwrap().to_le_bytes()),
            "<i4" => data.extend(i32::try_from(v).unwrap().to_le_bytes()),
            "<u4" => data.extend(v.to_le_bytes()),
            other => panic!("no encoder for {other}"),
        }
    }
    std::fs::write(path, npy_bytes(descr, h as usize, w as usize, &data)).unwrap();
}

/// A large all-zero `<i4` mask made with `set_len` on a sparse file, plus a few pixels.
fn sparse_mask(path: &Path, w: u64, h: u64, pixels: &[(u64, u64, i32)]) {
    let header = npy_bytes("<i4", h as usize, w as usize, &[]);
    std::fs::write(path, &header).unwrap();
    let sparse = std::process::Command::new("fsutil").args(["sparse", "setflag"]).arg(path).output().unwrap();
    assert!(sparse.status.success(), "fsutil sparse setflag: {}", String::from_utf8_lossy(&sparse.stdout));
    let file = OpenOptions::new().write(true).open(path).unwrap();
    file.set_len(header.len() as u64 + w * h * 4).unwrap();
    for &(x, y, v) in pixels {
        file.seek_write(&v.to_le_bytes(), header.len() as u64 + (y * w + x) * 4).unwrap();
    }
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

/// What `prepare` answers for the mask at `mask`, read now (fingerprint included).
fn prepared(mask: &Path, w: u32, h: u32) -> Prepared {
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
        staged_dir: mask.parent().unwrap().to_path_buf(),
        channels: Vec::new(),
    }
}

fn host_with(engine: Arc<FakeEngine>, cap_bytes: u64) -> EditorHost {
    let on_event: EventSink = Arc::new(|_: &str, _| {});
    EditorHost::new(engine, Arc::new(MemBudget::new(cap_bytes)), on_event)
}

fn request(base: &str, preview: bool) -> OpenRequest {
    OpenRequest { session_id: "s 1".into(), condition: "c1".into(), base_name: base.into(), kind: MaskKind::Cell, preview }
}

/// A host over one mask file (base name "A1"), opened and with its cell index ready.
fn open_ready(mask: &Path, w: u32, h: u32, cap_bytes: u64) -> (EditorHost, u32, Arc<FakeEngine>) {
    let m = mask.to_path_buf();
    let engine = fake(move |_| Ok(prepared(&m, w, h)));
    let host = host_with(Arc::clone(&engine), cap_bytes);
    let info = host.open(request("A1", false)).unwrap();
    host.store(info.handle).unwrap().stats.wait_ready().unwrap();
    (host, info.handle, engine)
}

fn u32s(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// One patch, decoded independently of the encoder from the documented layout.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Patch {
    tx: u32,
    ty: u32,
    x: u16,
    y: u16,
    w: u16,
    h: u16,
    data: Vec<u32>,
}

/// `[u32 json_len][json]`, then `[u32 tx][u32 ty][u16 x][u16 y][u16 w][u16 h][u32 × w·h]` to the end.
fn decode_result(bytes: &[u8]) -> (serde_json::Value, Vec<Patch>) {
    let u32_at = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    let u16_at = |i: usize| u16::from_le_bytes(bytes[i..i + 2].try_into().unwrap());
    let len = u32_at(0) as usize;
    let meta = serde_json::from_slice(&bytes[4..4 + len]).unwrap();
    let mut at = 4 + len;
    let mut patches = Vec::new();
    while at < bytes.len() {
        let (w, h) = (u16_at(at + 12), u16_at(at + 14));
        let n = w as usize * h as usize * 4;
        patches.push(Patch {
            tx: u32_at(at),
            ty: u32_at(at + 4),
            x: u16_at(at + 8),
            y: u16_at(at + 10),
            w,
            h,
            data: u32s(&bytes[at + 16..at + 16 + n]),
        });
        at += 16 + n;
    }
    assert_eq!(at, bytes.len(), "the result ends exactly after its last patch");
    (meta, patches)
}

/// The plain reference: the mask as one row-major array, edited the way
/// `mask_utils` does it.
#[derive(Clone, PartialEq, Eq)]
struct Model {
    w: u32,
    h: u32,
    px: Vec<u32>,
}

impl Model {
    fn at(&self, x: u32, y: u32) -> u32 {
        self.px[(y * self.w + x) as usize]
    }

    /// `remove_cell` for each id.
    fn delete(&mut self, ids: &[u32]) {
        for &id in ids {
            self.px.iter_mut().filter(|v| **v == id).for_each(|v| *v = 0);
        }
    }

    /// `merge_cells`: fewer than 2 ids is a no-op, else relabel to the smallest.
    fn merge(&mut self, ids: &[u32]) {
        if ids.len() < 2 {
            return;
        }
        let target = *ids.iter().min().unwrap();
        for &id in ids {
            if id != target {
                self.px.iter_mut().filter(|v| **v == id).for_each(|v| *v = target);
            }
        }
    }

    /// Area and bbox `[x0, y0, x1, y1)` of every id.
    fn stats(&self) -> BTreeMap<u32, (u64, [u32; 4])> {
        let mut out: BTreeMap<u32, (u64, [u32; 4])> = BTreeMap::new();
        for y in 0..self.h {
            let row = &self.px[(y * self.w) as usize..((y + 1) * self.w) as usize];
            let mut x = 0;
            while x < self.w {
                let id = row[x as usize];
                let start = x;
                while x < self.w && row[x as usize] == id {
                    x += 1;
                }
                if id != 0 {
                    let e = out.entry(id).or_insert((0, [start, y, x, y + 1]));
                    e.0 += (x - start) as u64;
                    e.1 = [e.1[0].min(start), e.1[1].min(y), e.1[2].max(x), e.1[3].max(y + 1)];
                }
            }
        }
        out
    }

    /// Tile (tx, ty) of `level` with its apron, as ids: level n samples
    /// level 0 at (x·2ⁿ, y·2ⁿ); 0 outside the image.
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

    fn levels(&self) -> u8 {
        let (mut w, mut h, mut n) = (self.w, self.h, 1u8);
        while w.max(h) > T {
            (w, h, n) = (w.div_ceil(2), h.div_ceil(2), n + 1);
        }
        n
    }

    fn all_tiles(&self) -> Vec<TileReq> {
        let mut out = Vec::new();
        for level in 0..self.levels() {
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
}

/// The store's level-0 labels as one row-major array.
fn store_labels(host: &EditorHost, h: u32) -> Vec<u32> {
    let store = host.store(h).unwrap();
    let (w, hgt) = (store.labels.width(), store.labels.height());
    let mut out = vec![0u32; (w * hgt) as usize];
    for ty in 0..hgt.div_ceil(T) {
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

/// The webview's side: tiles as dense indices, and the index → id map.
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
            let layer = bytes[at];
            let level = bytes[at + 1];
            let tx = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap());
            let ty = u32::from_le_bytes(bytes[at + 8..at + 12].try_into().unwrap());
            let w = u16::from_le_bytes(bytes[at + 12..at + 14].try_into().unwrap());
            let hh = u16::from_le_bytes(bytes[at + 14..at + 16].try_into().unwrap());
            let len = u32::from_le_bytes(bytes[at + 16..at + 20].try_into().unwrap()) as usize;
            let payload = u32s(&bytes[at + 20..at + 20 + len]);
            if layer == 255 {
                self.add_pairs(payload.chunks_exact(2).map(|p| (p[0], p[1])));
            } else {
                self.tiles.insert((level, tx, ty), (w, hh, payload));
            }
            at += 20 + len;
        }
    }

    /// Apply an edit result the way the canvas does; returns it decoded.
    fn apply(&mut self, host: &EditorHost, h: u32, result: &EditResult) -> (serde_json::Value, Vec<Patch>) {
        let (meta, patches) = decode_result(&result.encode());
        self.add_pairs(meta["new_indices"].as_array().unwrap().iter().map(|p| {
            (p[0].as_u64().unwrap() as u32, p[1].as_u64().unwrap() as u32)
        }));
        for p in &patches {
            if let Some((w, _, data)) = self.tiles.get_mut(&(0, p.tx, p.ty)) {
                let stride = *w as usize + 2;
                for j in 0..p.h as usize {
                    let at = (p.y as usize + j) * stride + p.x as usize;
                    data[at..at + p.w as usize].copy_from_slice(&p.data[j * p.w as usize..(j + 1) * p.w as usize]);
                }
            }
        }
        let invalid: Vec<TileReq> = meta["coarse_invalid"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| TileReq {
                layer: 0,
                level: t[0].as_u64().unwrap() as u8,
                tx: t[1].as_u64().unwrap() as u32,
                ty: t[2].as_u64().unwrap() as u32,
            })
            .filter(|r| self.tiles.remove(&(r.level, r.tx, r.ty)).is_some())
            .collect();
        if !invalid.is_empty() {
            self.fetch(host, h, &invalid);
        }
        (meta, patches)
    }

    /// A tile as ids.
    fn tile_ids(&self, key: (u8, u32, u32)) -> (u16, u16, Vec<u32>) {
        let (w, h, data) = &self.tiles[&key];
        let mut lookup = vec![u32::MAX; self.ids.keys().copied().max().unwrap_or(0) as usize + 1];
        lookup[0] = 0;
        self.ids.iter().for_each(|(&i, &id)| lookup[i as usize] = id);
        let ids = data.iter().map(|&i| *lookup.get(i as usize).filter(|&&id| id != u32::MAX).expect("an announced index")).collect();
        (*w, *h, ids)
    }
}

/// Everything the store and the webview hold agrees with `model`: level-0
/// labels, the webview's (patched) tiles, the cell index and `ids_in_rect`.
fn check(host: &EditorHost, h: u32, model: &Model, web: &mut Webview, when: &str) {
    check_with(host, h, model, web, when, true);
}

/// [`check`]; `refetch` also fetches every tile of every level afresh and
/// compares it (slow in a debug build).
fn check_with(host: &EditorHost, h: u32, model: &Model, web: &mut Webview, when: &str, refetch: bool) {
    assert!(store_labels(host, h) == model.px, "{when}: store labels differ from the model");
    for (&key, _) in web.tiles.iter() {
        assert!(web.tile_ids(key) == model.tile(key.0, key.1, key.2), "{when}: the webview's tile {key:?} differs from the model");
    }
    if refetch {
        let mut fresh = Webview { ids: web.ids.clone(), tiles: HashMap::new() };
        fresh.fetch(host, h, &model.all_tiles());
        for &key in fresh.tiles.keys() {
            assert!(fresh.tile_ids(key) == model.tile(key.0, key.1, key.2), "{when}: fetched tile {key:?} differs from the model");
        }
        web.ids = fresh.ids;
    }

    let cells = host.cells(h).unwrap();
    let got: BTreeMap<u32, (u64, [u32; 4])> = cells.cells.iter().map(|c| (c.id, (c.area, c.bbox))).collect();
    let want = model.stats();
    assert_eq!(got, want, "{when}: cell index");
    assert_eq!(cells.max_id, want.keys().copied().max().unwrap_or(0), "{when}: max_id");
    for c in &cells.cells {
        assert_eq!(web.ids.get(&c.index).copied().unwrap_or(c.id), c.id, "{when}: index of {}", c.id);
    }

    for (x0, y0, x1, y1) in [(0, 0, model.w, model.h), (100, 50, 530, 520), (505, 505, 520, 520), (0, 0, 513, 9)] {
        let (x1, y1) = (x1.min(model.w), y1.min(model.h));
        let mut want = BTreeSet::new();
        for y in y0..y1 {
            let mut last = 0;
            for x in x0..x1 {
                let id = model.at(x, y);
                if id != 0 && id != last {
                    want.insert(id);
                }
                last = id;
            }
        }
        let got = host.ids_in_rect(h, x0, y0, x1, y1).unwrap();
        assert_eq!(got, want.into_iter().collect::<Vec<_>>(), "{when}: ids_in_rect({x0}, {y0}, {x1}, {y1})");
    }
}

/// The result says exactly which cells changed: `changed` and `removed` are
/// the difference between the model's cell stats before and after.
fn check_cell_changes(meta: &serde_json::Value, before: &Model, after: &Model, when: &str) {
    let (b, a) = (before.stats(), after.stats());
    let mut changed: Vec<(u32, u64, [u32; 4])> =
        a.iter().filter(|(id, s)| b.get(id) != Some(s)).map(|(&id, &(area, bbox))| (id, area, bbox)).collect();
    changed.sort();
    let removed: Vec<u32> = b.keys().filter(|id| !a.contains_key(id)).copied().collect();
    let got: Vec<(u32, u64, [u32; 4])> = meta["changed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let bb: Vec<u32> = c["bbox"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            (c["id"].as_u64().unwrap() as u32, c["area"].as_u64().unwrap(), [bb[0], bb[1], bb[2], bb[3]])
        })
        .collect();
    let got_removed: Vec<u32> = meta["removed"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    assert_eq!(got, changed, "{when}: changed cells");
    assert_eq!(got_removed, removed, "{when}: removed cells");
    assert_eq!(meta["max_id"].as_u64().unwrap() as u32, a.keys().copied().max().unwrap_or(0), "{when}: max_id");
}

/// A deterministic pseudo-random sequence (64-bit LCG).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as u32
    }
}

/// Paint filled axis-aligned ellipses `(cx, cy, rx, ry, id)` on a `w`×`h` model.
fn ellipses(w: u32, h: u32, cells: &[(u32, u32, u32, u32, u32)]) -> Model {
    let mut m = Model { w, h, px: vec![0; (w * h) as usize] };
    for &(cx, cy, rx, ry, id) in cells {
        for y in cy.saturating_sub(ry)..(cy + ry + 1).min(h) {
            for x in cx.saturating_sub(rx)..(cx + rx + 1).min(w) {
                let (dx, dy) = (x as f64 - cx as f64, y as f64 - cy as f64);
                if (dx / rx as f64).powi(2) + (dy / ry as f64).powi(2) <= 1.0 {
                    m.px[(y * w + x) as usize] = id;
                }
            }
        }
    }
    m
}

/// Paint the rectangle `[x0, x1) × [y0, y1)` with `id`.
fn rect(m: &mut Model, (x0, y0, x1, y1): (u32, u32, u32, u32), id: u32) {
    for y in y0..y1 {
        for x in x0..x1 {
            m.px[(y * m.w + x) as usize] = id;
        }
    }
}

fn delete(ids: &[u32]) -> EditOp {
    EditOp::Delete { ids: ids.to_vec() }
}

fn merge(ids: &[u32]) -> EditOp {
    EditOp::Merge { ids: ids.to_vec() }
}

/// Every file under `dir` with its size.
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

/// A test directory that, when dropped (also on panic), first cancels and
/// waits for the cell scans it tracks.
struct Workspace {
    scans: Mutex<Vec<CellStats>>,
    dir: tempfile::TempDir,
}

impl Workspace {
    fn new(prefix: &str) -> Workspace {
        Workspace { scans: Mutex::default(), dir: spaced_dir(prefix) }
    }

    fn track(&self, host: &EditorHost, handle: u32) {
        let stats = host.store(handle).unwrap().stats.clone();
        self.scans.lock().unwrap_or_else(|e| e.into_inner()).push(stats);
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

// ── seams and aprons (Review Focus 4) ────────────────────

#[test]
fn delete_cell_spanning_four_tiles_clears_only_it() {
    let dir = spaced_dir("cq edit seam ");
    let mask = dir.path().join("A1_masks.npy");
    let mut model = Model { w: 700, h: 700, px: vec![0; 700 * 700] };
    rect(&mut model, (500, 500, 530, 530), 5); // over the (512, 512) corner
    rect(&mut model, (480, 500, 500, 530), 6); // touching it on the left
    rect(&mut model, (530, 505, 560, 520), 7); // and on the right
    rect(&mut model, (10, 10, 40, 40), 8);
    write_mask(&mask, "<i4", 700, 700, &model.px);
    let (host, h, _) = open_ready(&mask, 700, 700, 1 << 30);
    let mut web = Webview::default();
    web.fetch(&host, h, &model.all_tiles());
    check(&host, h, &model, &mut web, "before");

    let before = model.clone();
    let result = host.edit(h, &delete(&[5])).unwrap();
    model.delete(&[5]);
    let (meta, patches) = web.apply(&host, h, &result);
    check(&host, h, &model, &mut web, "after the delete");
    check_cell_changes(&meta, &before, &model, "delete");
    assert_eq!(meta["label"], "Delete cell 5");
    assert_eq!(meta["dirty"], true);
    assert!(meta["edit_id"].as_u64().unwrap() > 0);
    assert_eq!((host.pick(h, 515, 515).unwrap(), host.pick(h, 490, 510).unwrap()), (0, 6));

    // Each of the four tiles got its own pixels, and each neighbour the
    // strip of its apron that faces the cell. Tile (0, 0) is 512 wide, so
    // its right apron column is 513; tiles (1, *) are 188 wide.
    let has = |tx: u32, ty: u32, f: &dyn Fn(&Patch) -> bool| patches.iter().any(|p| (p.tx, p.ty) == (tx, ty) && f(p));
    assert!(has(0, 0, &|p| (p.x, p.y, p.w, p.h) == (501, 501, 12, 12)), "{patches:?}");
    assert!(has(1, 0, &|p| (p.x, p.y, p.w, p.h) == (1, 501, 18, 12)));
    assert!(has(0, 1, &|p| (p.x, p.y, p.w, p.h) == (501, 1, 12, 18)));
    assert!(has(1, 1, &|p| (p.x, p.y, p.w, p.h) == (1, 1, 18, 18)));
    assert!(has(1, 0, &|p| (p.x, p.y, p.w, p.h) == (0, 501, 1, 12)), "left apron of (1, 0)");
    assert!(has(0, 0, &|p| (p.x, p.y, p.w, p.h) == (513, 501, 1, 12)), "right apron of (0, 0)");
    assert!(has(0, 1, &|p| (p.x, p.y, p.w, p.h) == (501, 0, 12, 1)), "top apron of (0, 1)");
    assert!(has(0, 0, &|p| (p.x, p.y, p.w, p.h) == (501, 513, 12, 1)), "bottom apron of (0, 0)");
    assert!(has(1, 1, &|p| (p.x, p.y) == (0, 0)), "corner of (1, 1)'s apron");
    assert!(has(0, 0, &|p| (p.x, p.y) == (513, 513)), "corner of (0, 0)'s apron");
    assert!(patches.iter().all(|p| p.data.iter().all(|&i| i == 0)), "the cell is gone and nothing else changed");
}

#[test]
fn apron_updates_on_edge_edit() {
    let dir = spaced_dir("cq edit apron ");
    let mut model = Model { w: 1100, h: 300, px: vec![0; 1100 * 300] };
    rect(&mut model, (480, 10, 512, 21), 9); // its right edge is x = 511
    rect(&mut model, (512, 10, 530, 21), 10); // the neighbour across the seam
    for (base, preload) in [("A1", true), ("A2", false)] {
        let mask = dir.path().join(format!("{base}_masks.npy"));
        write_mask(&mask, "<u2", 1100, 300, &model.px);
        let m = mask.clone();
        let host = host_with(fake(move |_| Ok(prepared(&m, 1100, 300))), 1 << 30);
        let h = host.open(request(base, false)).unwrap().handle;
        host.store(h).unwrap().stats.wait_ready().unwrap();
        let mut web = Webview::default();
        let tile = |tx| TileReq { layer: 0, level: 0, tx, ty: 0 };
        web.fetch(&host, h, &[tile(0)]);
        if preload {
            web.fetch(&host, h, &[tile(1)]);
        }

        let result = host.edit(h, &delete(&[9])).unwrap();
        let (meta, patches) = web.apply(&host, h, &result);
        assert_eq!(meta["removed"], serde_json::json!([9]));
        // Tile (1, 0)'s apron column 0 is image column 511: now 0 for rows 10..21.
        assert!(patches.iter().any(|p| (p.tx, p.ty, p.x, p.y, p.w, p.h) == (1, 0, 0, 11, 1, 11)));
        let store = host.store(h).unwrap();
        let t = store.labels.tile(0, 1, 0).unwrap(); // read now if it was not resident
        let stride = t.w as usize + 2;
        for y in 0..300 {
            let want = if (10..21).contains(&y) { 0 } else { model.at(511, y) };
            assert_eq!(t.ids[(y as usize + 1) * stride], want, "{base}: apron of (1, 0) at row {y}");
            assert_eq!(t.ids[(y as usize + 1) * stride + 1], model.at(512, y), "{base}: its own column 0");
        }
        web.fetch(&host, h, &[tile(1)]);
        let mut after = model.clone();
        after.delete(&[9]);
        check(&host, h, &after, &mut web, base);
    }
}

#[test]
fn dirty_tiles_survive_memory_pressure() {
    // A cap of 3 MB holds about 3 tiles of 2048² (16 tiles of 1 MB each).
    let dir = spaced_dir("cq edit pinned ");
    let mask = dir.path().join("A1_masks.npy");
    let mut model = Model { w: 2048, h: 2048, px: vec![0; 2048 * 2048] };
    rect(&mut model, (100, 100, 300, 300), 3);
    rect(&mut model, (300, 100, 520, 300), 4); // crosses into tile (1, 0)
    write_mask(&mask, "<u2", 2048, 2048, &model.px);
    let (host, h, _) = open_ready(&mask, 2048, 2048, 3 << 20);
    let mut web = Webview::default();
    let result = host.edit(h, &delete(&[3, 4])).unwrap();
    web.apply(&host, h, &result);
    model.delete(&[3, 4]);
    let dirty = host.mem_stats().dirty_bytes;
    assert_eq!(dirty, (514 * 514 * 4) * 2, "tiles (0, 0) and (1, 0) are pinned");

    // Read every tile of every level, twice: far more than the cap.
    for _ in 0..2 {
        web.fetch(&host, h, &model.all_tiles());
    }
    let stats = host.mem_stats();
    assert_eq!(stats.dirty_bytes, dirty);
    assert!(stats.label_bytes <= (3 << 20) + dirty, "{stats:?}");
    assert_eq!(host.pick(h, 200, 200).unwrap(), 0, "the edit was not lost to eviction");
    // Every tile, including coarser ones and the aprons of tiles read again
    // after eviction, shows the edit (taken from the dirty tiles, not the file).
    check(&host, h, &model, &mut web, "after eviction");
}

// ── Python reference vectors ─────────────────────────────

/// Run-length pairs `[value, count]` from the fixture, as a row-major array.
fn unrle(runs: &serde_json::Value) -> Vec<u32> {
    let mut out = Vec::new();
    for r in runs.as_array().unwrap() {
        let (v, n) = (r[0].as_u64().unwrap() as u32, r[1].as_u64().unwrap() as usize);
        out.extend(std::iter::repeat_n(v, n));
    }
    out
}

#[test]
fn delete_and_merge_match_mask_utils_vectors() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/editor/vectors");
    let dir = spaced_dir("cq edit vectors ");
    for op in ["delete", "merge"] {
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(fixtures.join(op).join("cases.json")).unwrap()).unwrap();
        let (w, h) = (doc["width"].as_u64().unwrap() as u32, doc["height"].as_u64().unwrap() as u32);
        // Python's arrays are (row, col) in C order: index row·w + col, which
        // is index y·w + x of the store's (x, y). The same flattening on both sides.
        let input = unrle(&doc["input"]);
        assert_eq!(input.len(), (w * h) as usize);
        let cases = doc["cases"].as_array().unwrap();
        let mut changed = 0;
        for (k, case) in cases.iter().enumerate() {
            let ids: Vec<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let expected = unrle(&case["output"]);
            let mask = dir.path().join(format!("{op} {k}.npy"));
            write_mask(&mask, doc["dtype"].as_str().unwrap(), w, h, &input);
            let (host, handle, _) = open_ready(&mask, w, h, 1 << 30);
            let edit = if op == "delete" { delete(&ids) } else { merge(&ids) };
            let result = host.edit(handle, &edit).unwrap();
            let mut web = Webview::default();
            web.apply(&host, handle, &result);
            let got = store_labels(&host, handle);
            assert!(got == expected, "{op} {ids:?}: the store differs from mask_utils");
            assert_eq!(result.meta.edit_id == 0, expected == input, "{op} {ids:?}: an edit id iff something changed");
            changed += usize::from(expected != input);
            let model = Model { w, h, px: expected };
            check(&host, handle, &model, &mut web, &format!("{op} {ids:?}"));
        }
        assert!(changed >= 3, "{op}: the vectors exercise real changes");
    }
}

// ── undo and redo ────────────────────────────────────────

/// A 1100×600 `<u4` mask (3×2 level-0 tiles, 3 levels) of 150 overlapping
/// ellipses, with sparse ids up to 4·10⁹, some over the tile seams.
fn random_model(rng: &mut Lcg) -> Model {
    let mut cells = Vec::new();
    for k in 0..150u32 {
        let id = if k % 7 == 0 { 4_000_000_000 - k } else { 1 + k * 37 };
        let (cx, cy) = if k % 10 == 0 { (512 + rng.next(9) - 4, 512 + rng.next(9) - 4 - 30) } else { (rng.next(1100), rng.next(600)) };
        cells.push((cx, cy.min(599), 5 + rng.next(30), 5 + rng.next(30), id));
    }
    ellipses(1100, 600, &cells)
}

#[test]
fn undo_redo_restore_exact_labels() {
    let dir = spaced_dir("cq edit undo ");
    let mask = dir.path().join("A1_masks.npy");
    let mut rng = Lcg(20261202);
    let mut model = random_model(&mut rng);
    write_mask(&mask, "<u4", 1100, 600, &model.px);
    let (host, h, _) = open_ready(&mask, 1100, 600, 1 << 30);
    let mut web = Webview::default();
    web.fetch(&host, h, &model.all_tiles());
    check(&host, h, &model, &mut web, "original");

    let mut states = vec![model.clone()];
    for step in 0..50 {
        let present: Vec<u32> = model.stats().into_keys().collect();
        let op = if rng.next(2) == 0 { "delete" } else { "merge" };
        let n = if op == "delete" { 1 + rng.next(2) } else { 2 + rng.next(2) };
        let ids: Vec<u32> = (0..n).map(|_| present[rng.next(present.len() as u32) as usize]).collect();
        let before = model.clone();
        let result = if op == "delete" {
            model.delete(&ids);
            host.edit(h, &delete(&ids)).unwrap()
        } else {
            model.merge(&ids);
            host.edit(h, &merge(&ids)).unwrap()
        };
        let when = format!("step {step}: {op} {ids:?}");
        let (meta, _) = web.apply(&host, h, &result);
        if model != before {
            assert!(meta["edit_id"].as_u64().unwrap() > 0, "{when}");
            check_cell_changes(&meta, &before, &model, &when);
            states.push(model.clone());
        } else {
            assert_eq!(meta["edit_id"], 0, "{when}: a no-op is not an edit");
        }
        check_with(&host, h, &model, &mut web, &when, step % 10 == 9);
    }
    let edits = states.len() - 1;
    assert!(edits >= 40, "only {edits} of 50 random edits changed something");

    for k in (0..edits).rev() {
        let result = host.undo(h).unwrap();
        let (meta, _) = web.apply(&host, h, &result);
        check_cell_changes(&meta, &states[k + 1], &states[k], &format!("undo to {k}"));
        assert_eq!(meta["dirty"], k != 0, "undo to {k}");
        check_with(&host, h, &states[k], &mut web, &format!("undo to {k}"), k % 10 == 0);
    }
    assert!(store_labels(&host, h) == states[0].px, "undo all == original");
    let empty = host.undo(h).unwrap();
    assert_eq!((empty.meta.edit_id, empty.patches.len()), (0, 0));
    assert_eq!(empty.meta.message.as_deref(), Some("Nothing to undo"));

    for k in 1..=edits {
        let result = host.redo(h).unwrap();
        let (meta, _) = web.apply(&host, h, &result);
        check_cell_changes(&meta, &states[k - 1], &states[k], &format!("redo to {k}"));
        check_with(&host, h, &states[k], &mut web, &format!("redo to {k}"), k % 10 == 0 || k == edits);
    }
    assert!(store_labels(&host, h) == states[edits].px, "redo all == final");
    let empty = host.redo(h).unwrap();
    assert_eq!((empty.meta.edit_id, empty.patches.len()), (0, 0));
    assert_eq!(empty.meta.message.as_deref(), Some("Nothing to redo"));
}

/// A 600×300 `<u2` mask with three separate cells 1, 2 and 3.
fn three_cells() -> Model {
    let mut m = Model { w: 600, h: 300, px: vec![0; 600 * 300] };
    rect(&mut m, (10, 10, 50, 50), 1);
    rect(&mut m, (500, 100, 560, 160), 2); // crosses x = 512
    rect(&mut m, (100, 200, 150, 250), 3);
    m
}

#[test]
fn new_edit_clears_redo() {
    let dir = spaced_dir("cq edit redo ");
    let mask = dir.path().join("A1_masks.npy");
    let original = three_cells();
    write_mask(&mask, "<u2", 600, 300, &original.px);
    let (host, h, _) = open_ready(&mask, 600, 300, 1 << 30);

    host.edit(h, &delete(&[1])).unwrap();
    host.edit(h, &delete(&[2])).unwrap();
    assert!(host.undo(h).unwrap().meta.edit_id > 0); // 2 is back
    host.edit(h, &delete(&[3])).unwrap();
    let redo = host.redo(h).unwrap();
    assert_eq!((redo.meta.edit_id, redo.meta.message.as_deref()), (0, Some("Nothing to redo")));
    let mut want = original.clone();
    want.delete(&[1, 3]);
    assert!(store_labels(&host, h) == want.px, "1 and 3 deleted, 2 kept");

    assert_eq!(host.undo(h).unwrap().meta.label, "Delete cell 3");
    assert_eq!(host.undo(h).unwrap().meta.label, "Delete cell 1");
    assert_eq!(host.undo(h).unwrap().meta.edit_id, 0);
    assert!(store_labels(&host, h) == original.px);
}

#[test]
fn merge_relabels_to_the_smallest_id_and_undo_shrinks_it_back() {
    let dir = spaced_dir("cq edit merge ");
    let mask = dir.path().join("A1_masks.npy");
    let mut model = three_cells();
    write_mask(&mask, "<u2", 600, 300, &model.px);
    let (host, h, _) = open_ready(&mask, 600, 300, 1 << 30);
    let mut web = Webview::default();
    web.fetch(&host, h, &model.all_tiles());

    let one = host.edit(h, &merge(&[3])).unwrap();
    assert_eq!((one.meta.edit_id, one.meta.message.as_deref()), (0, Some("Select at least two cells to merge")));
    let before = model.clone();
    let result = host.edit(h, &merge(&[3, 2])).unwrap();
    model.merge(&[3, 2]);
    let (meta, _) = web.apply(&host, h, &result);
    assert_eq!(meta["label"], "Merge 2 cells into cell 2");
    check_cell_changes(&meta, &before, &model, "merge");
    assert_eq!(meta["changed"][0]["bbox"], serde_json::json!([100, 100, 560, 250]));
    check(&host, h, &model, &mut web, "merged");

    let (meta, _) = web.apply(&host, h, &host.undo(h).unwrap());
    check_cell_changes(&meta, &model, &before, "undo merge");
    assert_eq!(meta["changed"][0]["bbox"], serde_json::json!([500, 100, 560, 160]), "2 shrank back");
    check(&host, h, &before, &mut web, "unmerged");
}

// ── view-only, the scan, the history's lifetime ──────────

#[test]
fn view_only_store_refuses_edit_without_change() {
    let dir = spaced_dir("cq edit view only ");
    let mask = dir.path().join("A1_masks.npy");
    let model = three_cells();
    write_mask(&mask, "<u2", 600, 300, &model.px);
    let reason = "the output folder cannot be written";
    let m = mask.clone();
    let host = host_with(
        fake(move |_| {
            let mut p = prepared(&m, 600, 300);
            p.editable = false;
            p.view_only_reason = Some(reason.into());
            Ok(p)
        }),
        1 << 30,
    );
    let before = snapshot(dir.path());
    let h = host.open(request("A1", false)).unwrap().handle;
    let refused = Some(EditorError::ViewOnly(reason.into()));
    assert_eq!(host.edit(h, &delete(&[1])).err(), refused);
    assert_eq!(host.edit(h, &merge(&[1, 2])).err(), refused);
    assert_eq!(host.undo(h).err(), refused);
    assert_eq!(host.redo(h).err(), refused);
    assert_eq!(host.mem_stats().dirty_bytes, 0);
    assert_eq!(host.mem_stats().label_bytes, 0, "no tile was touched");
    assert!(!host.store(h).unwrap().is_dirty());
    assert!(store_labels(&host, h) == model.px);
    assert_eq!(snapshot(dir.path()), before, "nothing written");

    // A preview refuses as well.
    let m = mask.clone();
    let host = host_with(fake(move |_| Ok(prepared(&m, 600, 300))), 1 << 30);
    let h = host.open(request("A1", true)).unwrap().handle;
    assert_eq!(host.edit(h, &delete(&[1])).err(), Some(EditorError::ViewOnly("this image is open as a preview".into())));
    assert!(store_labels(&host, h) == model.px);
    assert_eq!(snapshot(dir.path()), before);
}

#[test]
fn edits_wait_for_cell_scan() {
    let ws = Workspace::new("cq edit huge ");
    let mask = ws.dir.path().join("A1_masks.npy");
    const SIDE: u64 = 20_000;
    sparse_mask(&mask, SIDE, SIDE, &[(0, 0, 3), (SIDE - 1, SIDE - 1, 7), (SIDE - 2, SIDE - 1, 7)]);
    let m = mask.clone();
    let host = host_with(fake(move |_| Ok(prepared(&m, 20_000, 20_000))), 1 << 30);
    let info = host.open(request("A1", false)).unwrap();
    ws.track(&host, info.handle);
    assert!(!info.cells_ready);

    // Issued right after open: it waits for the scan, then runs.
    let result = host.edit(info.handle, &delete(&[7])).unwrap();
    assert!(host.store(info.handle).unwrap().stats.ready(), "the edit returned only after the scan");
    assert_eq!(result.meta.removed, vec![7]);
    assert_eq!(result.meta.max_id, 3);
    assert!(result.patches.iter().any(|p| (p.tx, p.ty, p.x, p.y, p.w, p.h) == (39, 39, 31, 32, 2, 1)), "{:?}", result.patches.iter().map(|p| (p.tx, p.ty, p.x, p.y, p.w, p.h)).collect::<Vec<_>>());
    assert_eq!(host.pick(info.handle, 19_999, 19_999).unwrap(), 0);
    assert_eq!(host.pick(info.handle, 0, 0).unwrap(), 3);
    assert_eq!(host.cells(info.handle).unwrap().cells.iter().map(|c| c.id).collect::<Vec<_>>(), vec![3]);
    drop(host);
}

#[test]
fn history_survives_close_and_reopen() {
    let dir = spaced_dir("cq edit reopen ");
    let mask = dir.path().join("A1_masks.npy");
    let original = three_cells();
    write_mask(&mask, "<u2", 600, 300, &original.px);
    let (host, h, engine) = open_ready(&mask, 600, 300, 1 << 30);
    let mut deleted = original.clone();
    deleted.delete(&[2]);

    // A closed store with unsaved edits stays open with them.
    host.edit(h, &delete(&[2])).unwrap();
    host.close(h).unwrap();
    let again = host.open(request("A1", false)).unwrap();
    assert_eq!((again.handle, engine.calls.load(Ordering::SeqCst)), (h, 1), "the same store, with its edits");
    assert!(store_labels(&host, h) == deleted.px);
    let undo = host.undo(h).unwrap();
    assert!(undo.meta.edit_id > 0 && !undo.meta.dirty);
    assert!(store_labels(&host, h) == original.px);

    // Clean again: closing removes the store, but the history stays with the
    // image, and the reopened store (from the unchanged file) can redo.
    host.close(h).unwrap();
    assert!(host.store(h).is_err(), "a clean store is removed on close");
    let reopened = host.open(request("A1", false)).unwrap();
    assert_ne!(reopened.handle, h);
    assert_eq!(engine.calls.load(Ordering::SeqCst), 2);
    let h2 = reopened.handle;
    host.store(h2).unwrap().stats.wait_ready().unwrap();
    let redo = host.redo(h2).unwrap();
    assert_eq!((redo.meta.label.as_str(), redo.meta.dirty), ("Delete cell 2", true));
    assert_eq!(redo.meta.removed, vec![2]);
    assert!(store_labels(&host, h2) == deleted.px);
    let mut web = Webview::default();
    check(&host, h2, &deleted, &mut web, "redone after reopening");
    assert!(host.undo(h2).unwrap().meta.edit_id > 0);
    assert!(store_labels(&host, h2) == original.px);
}

#[test]
fn undo_history_memory_is_counted_and_kept_for_a_closed_image() {
    let dir = spaced_dir("cq edit history bytes ");
    let mask = dir.path().join("A1_masks.npy");
    let original = three_cells();
    write_mask(&mask, "<u2", 600, 300, &original.px);
    let (host, h, _) = open_ready(&mask, 600, 300, 1 << 30);
    assert_eq!(host.mem_stats().history_bytes, 0);
    host.edit(h, &delete(&[2])).unwrap();
    let held = host.mem_stats().history_bytes;
    assert!(held > 0, "the edit's diffs are counted");
    host.undo(h).unwrap();
    assert_eq!(host.mem_stats().history_bytes, held, "undo moves the entry, it does not copy it");
    // Clean: the store goes on close, its history stays for a reopen (within the cache's limits).
    host.close(h).unwrap();
    assert!(host.store(h).is_err());
    assert_eq!(host.mem_stats().history_bytes, held);
    // No step was let go: "Nothing to undo" says just that.
    let h2 = host.open(request("A1", false)).unwrap().handle;
    host.store(h2).unwrap().stats.wait_ready().unwrap();
    assert_eq!(host.undo(h2).unwrap().meta.message.as_deref(), Some("Nothing to undo"));
}

#[test]
fn history_dropped_when_mask_changed_on_disk() {
    let dir = spaced_dir("cq edit changed ");
    let mask = dir.path().join("A1_masks.npy");
    let original = three_cells();
    write_mask(&mask, "<u2", 600, 300, &original.px);
    let (host, h, _) = open_ready(&mask, 600, 300, 1 << 30);
    host.edit(h, &delete(&[1])).unwrap();
    host.edit(h, &delete(&[3])).unwrap();
    host.undo(h).unwrap();
    host.undo(h).unwrap(); // clean, with two edits to redo
    host.close(h).unwrap();

    // Rewritten underneath (a re-segmentation): a new fingerprint.
    let mut other = original.clone();
    other.merge(&[1, 3]);
    write_mask(&mask, "<i4", 600, 300, &other.px);
    let h2 = host.open(request("A1", false)).unwrap().handle;
    host.store(h2).unwrap().stats.wait_ready().unwrap();
    assert_eq!(host.undo(h2).unwrap().meta.edit_id, 0);
    let redo = host.redo(h2).unwrap();
    assert_eq!((redo.meta.edit_id, redo.patches.len()), (0, 0), "the old history is gone");
    assert!(store_labels(&host, h2) == other.px);
}

// ── wire format ──────────────────────────────────────────

#[test]
fn edit_op_json_is_tagged_by_op() {
    let op: EditOp = serde_json::from_str(r#"{"op": "merge", "ids": [3, 70000]}"#).unwrap();
    assert_eq!(op, merge(&[3, 70_000]));
    assert_eq!(serde_json::to_value(delete(&[4])).unwrap(), serde_json::json!({"op": "delete", "ids": [4]}));
}

#[test]
fn edit_result_matches_golden() {
    let result = EditResult {
        meta: EditMeta {
            edit_id: 7,
            label: "Merge 2 cells into cell 3".into(),
            changed: vec![CellStatIdx { id: 3, index: 1, area: 5, bbox: [1, 2, 4, 4] }],
            removed: vec![9],
            new_indices: vec![(2, 70_000)],
            max_id: 70_000,
            dirty: true,
            coarse_invalid: vec![(1, 0, 0)],
            message: None,
            resync: false,
        },
        patches: vec![
            LabelPatch { tx: 1, ty: 2, x: 3, y: 4, w: 2, h: 1, data: vec![1, 2] },
            LabelPatch { tx: 0, ty: 0, x: 513, y: 0, w: 1, h: 1, data: vec![0] },
        ],
    };
    let json = br#"{"edit_id":7,"label":"Merge 2 cells into cell 3","changed":[{"id":3,"index":1,"area":5,"bbox":[1,2,4,4]}],"removed":[9],"new_indices":[[2,70000]],"max_id":70000,"dirty":true,"coarse_invalid":[[1,0,0]],"message":null}"#;
    let mut expected: Vec<u8> = (json.len() as u32).to_le_bytes().to_vec();
    expected.extend_from_slice(json);
    #[rustfmt::skip]
    expected.extend([
        // tx=1 ty=2 x=3 y=4 w=2 h=1, then 2 dense indices
        1, 0, 0, 0,  2, 0, 0, 0,  3, 0,  4, 0,  2, 0,  1, 0,
        1, 0, 0, 0,  2, 0, 0, 0,
        // tx=0 ty=0 x=513 (0x0201) y=0 w=1 h=1, index 0
        0, 0, 0, 0,  0, 0, 0, 0,  0x01, 0x02,  0, 0,  1, 0,  1, 0,
        0, 0, 0, 0,
    ]);
    assert_eq!(json.len(), 216);
    assert_eq!(result.encode(), expected);

    // The same bytes pin the webview's decoder (frontend vitest).
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/editor/edit_result.bin");
    if std::fs::read(&golden).ok().as_deref() != Some(&expected[..]) {
        std::fs::write(&golden, &expected).unwrap();
    }
}

// ── performance (release) ────────────────────────────────

fn p95(mut times: Vec<Duration>) -> Duration {
    times.sort();
    times[(times.len() * 95).div_ceil(100) - 1]
}

/// `cargo test --release --test editor_edit -- --ignored perf_ --nocapture`
#[test]
#[ignore]
fn perf_delete_merge_undo_2048() {
    // 500 cells on a 25 × 20 grid of 81 × 102 px boxes, each an ellipse.
    let mut cells = Vec::new();
    for gy in 0..20u32 {
        for gx in 0..25u32 {
            let id = 1 + gy * 25 + gx;
            cells.push((gx * 2048 / 25 + 40, gy * 2048 / 20 + 51, 38, 48, id));
        }
    }
    let model = ellipses(2048, 2048, &cells);
    let dir = spaced_dir("cq edit perf ");
    let mask = dir.path().join("A1_masks.npy");
    write_mask(&mask, "<i4", 2048, 2048, &model.px);
    let (host, h, _) = open_ready(&mask, 2048, 2048, 1 << 30);
    host.tiles(h, &model.all_tiles()).unwrap(); // the displayed tiles are resident

    let (mut del, mut mrg, mut und) = (Vec::new(), Vec::new(), Vec::new());
    // Each round deletes one cell, merges two neighbours and undoes the merge,
    // each including encoding the result for IPC.
    for k in 0..150u32 {
        let (gy, gx) = (k / 8, (k % 8) * 3);
        let id = 1 + gy * 25 + gx;
        let t = Instant::now();
        let r = host.edit(h, &delete(&[id])).unwrap();
        std::hint::black_box(r.encode());
        del.push(t.elapsed());
        assert_eq!(r.meta.removed, vec![id]);

        let t = Instant::now();
        let r = host.edit(h, &merge(&[id + 1, id + 2])).unwrap();
        std::hint::black_box(r.encode());
        mrg.push(t.elapsed());
        assert_eq!(r.meta.removed, vec![id + 2]);

        let t = Instant::now();
        let r = host.undo(h).unwrap();
        std::hint::black_box(r.encode());
        und.push(t.elapsed());
        assert!(r.meta.edit_id > 0);
    }
    // Every one of those actions was journalled (Task 6): the budgets include it.
    assert!(host.store(h).unwrap().journal().expect("an editable store has a journal").position() >= 450);
    let (d, m, u) = (p95(del), p95(mrg), p95(und));
    eprintln!("perf_delete_merge_undo_2048: p95 delete {d:?}, merge(2) {m:?}, undo {u:?}");
    let budget = Duration::from_millis(3);
    assert!(d <= budget && m <= budget && u <= budget, "p95 delete {d:?}, merge {m:?}, undo {u:?} (budget 3 ms)");
}

// ── closing during an edit; saving during edits; failures change nothing ──

// `close_during_edit_fails_the_edit_and_leaves_no_history` is in
// `src/editor/tests.rs`: it needs the crate's test-only edit hook.

#[test]
fn close_waiting_for_an_edit_does_not_block_other_images() {
    let dir = spaced_dir("cq edit close wait ");
    let model = three_cells();
    let masks: Vec<PathBuf> = ["A1", "A2"].iter().map(|b| dir.path().join(format!("{b}_masks.npy"))).collect();
    for m in &masks {
        write_mask(m, "<u2", 600, 300, &model.px);
    }
    let paths = masks.clone();
    let host = host_with(
        fake(move |req| Ok(prepared(&paths[if req.base_name == "A1" { 0 } else { 1 }], 600, 300))),
        1 << 30,
    );
    let h1 = host.open(request("A1", false)).unwrap().handle;
    let h2 = host.open(request("A2", false)).unwrap().handle;

    // An edit of A1 is running (it holds A1's history lock).
    let store1 = host.store(h1).unwrap();
    let running = store1.history();
    let closer = host.clone();
    let close = std::thread::spawn(move || closer.close(h1));
    std::thread::sleep(Duration::from_millis(100));
    // Meanwhile every other command still finds its store.
    let (tx, rx) = std::sync::mpsc::channel();
    let other = host.clone();
    std::thread::spawn(move || tx.send((other.pick(h2, 20, 20), other.pick(h1, 20, 20))).unwrap());
    let picks = rx.recv_timeout(Duration::from_secs(5)).expect("picks were blocked by the waiting close");
    assert_eq!((picks.0.unwrap(), picks.1.unwrap()), (1, 1));
    assert!(!close.is_finished(), "the close waits for the edit");
    drop(running);
    close.join().unwrap().unwrap();
    assert!(host.store(h1).is_err() && host.store(h2).is_ok());
}

#[test]
fn a_save_marks_saved_only_what_it_wrote() {
    let dir = spaced_dir("cq edit save ");
    let mask = dir.path().join("A1_masks.npy");
    let mut model = Model { w: 1100, h: 300, px: vec![0; 1100 * 300] };
    rect(&mut model, (10, 10, 50, 50), 1); // tile (0, 0)
    rect(&mut model, (600, 10, 650, 50), 2); // tile (1, 0)
    rect(&mut model, (100, 100, 150, 150), 3); // tile (0, 0)
    rect(&mut model, (1050, 10, 1090, 50), 4); // tile (2, 0)
    write_mask(&mask, "<u2", 1100, 300, &model.px);
    let (host, h, _) = open_ready(&mask, 1100, 300, 1 << 30);
    let tile_bytes = |w: u64| (w + 2) * 302 * 4;

    host.edit(h, &delete(&[1])).unwrap();
    host.edit(h, &delete(&[4])).unwrap();
    model.delete(&[1, 4]);
    let snapshot = host.snapshot(h).unwrap();
    let saved = model.clone();
    assert_eq!((snapshot.cols, snapshot.rows, snapshot.max_id), (3, 1, 3));
    assert_eq!(snapshot.dtype, Some(cellquant_desktop_lib::editor::npy::LabelDtype::U16));
    assert_eq!(snapshot.base, fingerprint_of(&mask).unwrap());
    assert!(snapshot.tiles[0].is_some() && snapshot.tiles[2].is_some(), "the dirty tiles");

    // Edits while the save runs: one in a tile the save wrote, one in another.
    host.edit(h, &delete(&[2])).unwrap();
    host.edit(h, &delete(&[3])).unwrap();
    model.delete(&[2, 3]);

    // The engine commits the snapshot's labels (as Task 5 will).
    std::thread::sleep(Duration::from_millis(20));
    write_mask(&mask, "<u2", 1100, 300, &saved.px);
    let committed = fingerprint_of(&mask).unwrap().unwrap();
    host.finish_save(h, &snapshot, committed).unwrap();

    let store = host.store(h).unwrap();
    assert!(store.is_dirty(), "2 and 3 were deleted after the snapshot");
    assert_eq!(store.labels.dirty_tiles(), vec![(0, 0), (1, 0)], "(2, 0) was saved; (0, 0) changed again since");
    assert_eq!(host.mem_stats().dirty_bytes, tile_bytes(512) * 2);
    assert_eq!(store.labels.fingerprint(), Some(committed));
    assert!(store_labels(&host, h) == model.px, "nothing was lost");
    let mut web = Webview::default();
    check(&host, h, &model, &mut web, "after the save");

    // Undoing the two later edits is the saved file again.
    host.undo(h).unwrap();
    assert!(host.store(h).unwrap().is_dirty());
    let back = host.undo(h).unwrap();
    assert!(!back.meta.dirty, "the saved state");
    assert!(store_labels(&host, h) == saved.px);
    let before_save = host.undo(h).unwrap(); // 4 back: differs from the new file
    assert!(before_save.meta.dirty);

    // A save with no edit during it leaves nothing pinned.
    host.redo(h).unwrap();
    let snapshot = host.snapshot(h).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    write_mask(&mask, "<u2", 1100, 300, &saved.px);
    host.finish_save(h, &snapshot, fingerprint_of(&mask).unwrap().unwrap()).unwrap();
    assert!(!host.store(h).unwrap().is_dirty());
    assert_eq!(host.mem_stats().dirty_bytes, 0);
    assert!(host.store(h).unwrap().labels.dirty_tiles().is_empty());
}

/// Cell 5 spans tiles (0, 0) and (1, 0); cell 6 is in (0, 0) only.
fn seam_cells() -> Model {
    let mut m = Model { w: 1100, h: 300, px: vec![0; 1100 * 300] };
    rect(&mut m, (500, 100, 530, 140), 5);
    rect(&mut m, (100, 100, 140, 140), 6);
    m
}

/// Replace the mask with the same labels: a new fingerprint (a re-segmentation).
fn rewrite(mask: &Path, model: &Model) {
    std::thread::sleep(Duration::from_millis(20));
    write_mask(mask, "<u2", model.w, model.h, &model.px);
}

#[test]
fn an_edit_that_fails_midway_changes_nothing() {
    let dir = spaced_dir("cq edit conflict ");
    let mask = dir.path().join("A1_masks.npy");
    let model = seam_cells();
    write_mask(&mask, "<u2", 1100, 300, &model.px);
    let (host, h, _) = open_ready(&mask, 1100, 300, 1 << 30);
    host.tiles(h, &[TileReq { layer: 0, level: 0, tx: 0, ty: 0 }]).unwrap(); // (1, 0) is not resident
    let cells = host.cells(h).unwrap();
    rewrite(&mask, &model);

    let failed = host.edit(h, &delete(&[5]));
    assert_eq!(failed.err(), Some(EditorError::Conflict("the mask file changed on disk".into())));
    let store = host.store(h).unwrap();
    assert!(store.labels.dirty_tiles().is_empty());
    assert_eq!(host.mem_stats().dirty_bytes, 0);
    assert_eq!(store.history().undo_len(), 0);
    assert!(!store.is_dirty());
    assert_eq!(host.cells(h).unwrap(), cells);
    let t = store.labels.resident(0, 0).unwrap();
    assert_eq!(t.ids[(110 + 1) * 514 + 510 + 1], 5, "the resident tile still holds the cell");
}

#[test]
fn a_failed_bbox_recompute_leaves_the_undo_undone() {
    let dir = spaced_dir("cq edit bbox ");
    let mask = dir.path().join("A1_masks.npy");
    let mut model = seam_cells();
    write_mask(&mask, "<u2", 1100, 300, &model.px);
    let (host, h, _) = open_ready(&mask, 1100, 300, 1 << 30);
    // Merging reads only 6's tile; 5 just gains pixels.
    host.edit(h, &merge(&[6, 5])).unwrap();
    model.merge(&[6, 5]);
    let cells = host.cells(h).unwrap();
    assert!(host.store(h).unwrap().labels.resident(1, 0).is_none());
    rewrite(&mask, &seam_cells());

    // Undoing shrinks 5 back: its bbox is recomputed over (1, 0), which can
    // no longer be read. The undo fails before writing anything.
    let failed = host.undo(h);
    assert_eq!(failed.err(), Some(EditorError::Conflict("the mask file changed on disk".into())));
    let store = host.store(h).unwrap();
    let history = store.history();
    assert_eq!((history.undo_len(), history.redo_len()), (1, 0), "the entry is back");
    drop(history);
    assert_eq!(host.cells(h).unwrap(), cells, "the cell index is unchanged");
    let t = store.labels.resident(0, 0).unwrap();
    assert_eq!(t.ids[(110 + 1) * 514 + 110 + 1], 5, "6 is still merged into 5");
    assert_eq!(store.labels.dirty_tiles(), vec![(0, 0)]);
}

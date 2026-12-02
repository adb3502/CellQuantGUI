//! The label image as a tiled store read on demand from the mask `.npy`.
//!
//! Tiles are 512×512 with a 1-pixel apron copied from the neighbouring
//! tiles (0 outside the image), so outlines are right across tile seams.
//! Level n is display-only stride sampling: its pixel (x, y) is level 0's
//! pixel (x·2ⁿ, y·2ⁿ). Picking always reads level 0.
//!
//! Every resident tile is accounted in one [`MemBudget`] shared by all the
//! window's stores; clean tiles are evicted least-recently-used once the cap
//! is exceeded, and dirty tiles are never evicted.
//!
//! The mask file is opened for each read and never held open, and every read
//! checks that the file is still the one the store was opened on (see
//! [`MaskSource::read`]). `value_at` and `ids_in_tile_rect` read the file only where
//! no level-0 tile is resident, so a resident (possibly dirty) tile is the
//! truth for its pixels. Coarser levels, however, are sampled from the file
//! alone: once tiles can be dirty, coarser tiles over them must be rebuilt
//! from the level-0 tiles, not re-read.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use super::engine_api::Fingerprint;
use super::npy::{self, NpyHeader};
use super::pyramid::{level_count, TILE};
use super::EditorError;

/// One label tile: `ids` holds `(w+2)·(h+2)` labels, row-major, including the
/// apron; `ids[(y+1)·(w+2) + (x+1)]` is the tile's own pixel (x, y).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelTile {
    pub w: u16,
    pub h: u16,
    pub ids: Vec<u32>,
}

impl LabelTile {
    fn bytes(&self) -> u64 {
        self.ids.len() as u64 * 4
    }
}

/// Identifies a resident tile across all stores sharing a budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TileKey {
    pub store: u64,
    pub level: u8,
    pub tx: u32,
    pub ty: u32,
}

struct Entry {
    tile: Arc<LabelTile>,
    dirty: bool,
    tick: u64,
}

#[derive(Default)]
struct Resident {
    entries: HashMap<TileKey, Entry>,
    /// Clean tiles by last use, oldest first.
    lru: BTreeMap<u64, TileKey>,
    tick: u64,
    label_bytes: u64,
    dirty_bytes: u64,
}

/// The memory cap on resident label tiles, shared by a window's stores.
pub struct MemBudget {
    cap: u64,
    resident: Mutex<Resident>,
}

impl MemBudget {
    pub fn new(cap_bytes: u64) -> MemBudget {
        MemBudget { cap: cap_bytes, resident: Mutex::default() }
    }

    /// Cap from `CELLQUANT_EDITOR_MEM_MB` (default 1024 MB).
    pub fn from_env() -> MemBudget {
        let mb = std::env::var("CELLQUANT_EDITOR_MEM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb > 0)
            .unwrap_or(1024);
        MemBudget::new(mb * 1024 * 1024)
    }

    pub fn cap_bytes(&self) -> u64 {
        self.cap
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Resident> {
        self.resident.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Bytes of all resident label tiles, clean and dirty.
    pub fn label_bytes(&self) -> u64 {
        self.lock().label_bytes
    }

    pub fn dirty_bytes(&self) -> u64 {
        self.lock().dirty_bytes
    }

    pub(crate) fn get(&self, key: &TileKey) -> Option<Arc<LabelTile>> {
        let mut r = self.lock();
        r.tick += 1;
        let tick = r.tick;
        let entry = r.entries.get_mut(key)?;
        let tile = Arc::clone(&entry.tile);
        if !entry.dirty {
            let old = std::mem::replace(&mut entry.tick, tick);
            r.lru.remove(&old);
            r.lru.insert(tick, *key);
        }
        Some(tile)
    }

    /// Make a freshly read clean tile resident, then evict clean tiles,
    /// oldest first, until under the cap. If another reader made the tile
    /// resident meanwhile, that copy wins and is returned.
    pub(crate) fn insert(&self, key: TileKey, tile: Arc<LabelTile>) -> Arc<LabelTile> {
        let mut r = self.lock();
        if let Some(existing) = r.entries.get(&key) {
            return Arc::clone(&existing.tile);
        }
        r.tick += 1;
        let tick = r.tick;
        r.label_bytes += tile.bytes();
        r.lru.insert(tick, key);
        r.entries.insert(key, Entry { tile: Arc::clone(&tile), dirty: false, tick });
        while r.label_bytes > self.cap {
            let Some((_, oldest)) = r.lru.pop_first() else { break };
            if let Some(e) = r.entries.remove(&oldest) {
                r.label_bytes -= e.tile.bytes();
            }
        }
        tile
    }

    /// Pin or unpin a resident tile. A dirty tile is never evicted.
    #[allow(dead_code)] // the edit core (Task 4) marks tiles dirty
    pub(crate) fn set_dirty(&self, key: &TileKey, dirty: bool) {
        let mut r = self.lock();
        let r = &mut *r;
        let Some(e) = r.entries.get_mut(key) else { return };
        if e.dirty == dirty {
            return;
        }
        e.dirty = dirty;
        if dirty {
            r.lru.remove(&e.tick);
            r.dirty_bytes += e.tile.bytes();
        } else {
            r.tick += 1;
            e.tick = r.tick;
            r.lru.insert(e.tick, *key);
            r.dirty_bytes -= e.tile.bytes();
        }
    }

    fn remove_entry(r: &mut Resident, key: &TileKey) {
        if let Some(e) = r.entries.remove(key) {
            r.label_bytes -= e.tile.bytes();
            if e.dirty {
                r.dirty_bytes -= e.tile.bytes();
            } else {
                r.lru.remove(&e.tick);
            }
        }
    }

    /// Drop every tile of a store (when it closes).
    pub(crate) fn remove_store(&self, store: u64) {
        let mut r = self.lock();
        let keys: Vec<TileKey> = r.entries.keys().filter(|k| k.store == store).copied().collect();
        for key in keys {
            Self::remove_entry(&mut r, &key);
        }
    }
}

static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

/// The fingerprint of an open file, exactly as Python's `os.stat` reports it
/// on Windows (`st_size`, and `st_mtime_ns` from the last-write FILETIME).
pub fn fingerprint(meta: &std::fs::Metadata) -> Fingerprint {
    use std::os::windows::fs::MetadataExt;
    /// 100 ns intervals between 1601-01-01 and 1970-01-01.
    const UNIX_EPOCH_AS_FILETIME: i64 = 116_444_736_000_000_000;
    Fingerprint { size: meta.len(), mtime_ns: (meta.last_write_time() as i64 - UNIX_EPOCH_AS_FILETIME) * 100 }
}

/// The fingerprint of the file at `path`, or `None` when there is none.
pub fn fingerprint_of(path: &Path) -> Result<Option<Fingerprint>, EditorError> {
    match std::fs::metadata(path) {
        Ok(meta) => Ok(Some(fingerprint(&meta))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn changed_on_disk() -> EditorError {
    EditorError::Conflict("the mask file changed on disk".into())
}

fn open_existing(path: &Path) -> Result<File, EditorError> {
    File::open(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => changed_on_disk(),
        _ => e.into(),
    })
}

/// The mask file a store reads, and what it must still be.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MaskSource {
    pub path: PathBuf,
    /// `None` while the store is an empty mask (no file).
    pub header: Option<NpyHeader>,
    pub fingerprint: Option<Fingerprint>,
}

impl MaskSource {
    /// Run `read` on the mask, opened for this read only, and check that the
    /// file is the one the store expects before and after it: same
    /// fingerprint (size and mtime) and header. Otherwise `Conflict`.
    /// For an empty store there is nothing to read (`Ok(None)`), but a file
    /// that has appeared is a `Conflict` too.
    ///
    /// The store never keeps the mask open: the engine commits a save with
    /// `os.replace`, which Windows refuses while any handle is open on the
    /// target, even one that allows deletion.
    pub(crate) fn read<T>(
        &self,
        read: impl FnOnce(&File, &NpyHeader) -> Result<T, EditorError>,
    ) -> Result<Option<T>, EditorError> {
        let (Some(header), Some(expected)) = (&self.header, self.fingerprint) else {
            return match fingerprint_of(&self.path)? {
                None => Ok(None),
                Some(_) => Err(changed_on_disk()),
            };
        };
        let file = open_existing(&self.path)?;
        let unchanged = |file: &File| -> Result<(), EditorError> {
            if fingerprint(&file.metadata()?) != expected {
                return Err(changed_on_disk());
            }
            Ok(())
        };
        unchanged(&file)?;
        if npy::read_header(&file).ok().as_ref() != Some(header) {
            return Err(changed_on_disk());
        }
        let result = read(&file, header);
        // A rewrite in place during the read: report it, not what it caused.
        unchanged(&file)?;
        result.map(Some)
    }

    /// The source for the file now at `path`, which must have `expected`
    /// as its fingerprint and `width`×`height` as its shape.
    fn current(path: PathBuf, expected: Option<Fingerprint>, width: u32, height: u32) -> Result<MaskSource, EditorError> {
        let Some(expected) = expected else {
            if fingerprint_of(&path)?.is_some() {
                return Err(changed_on_disk());
            }
            return Ok(MaskSource { path, header: None, fingerprint: None });
        };
        let file = open_existing(&path)?;
        if fingerprint(&file.metadata()?) != expected {
            return Err(changed_on_disk());
        }
        let header = npy::read_header(&file)?;
        if (header.width, header.height) != (width, height) {
            return Err(EditorError::Invalid("mask and image sizes differ".into()));
        }
        Ok(MaskSource { path, header: Some(header), fingerprint: Some(expected) })
    }
}

/// The label image of one mask, read tile by tile.
pub struct LabelStore {
    id: u64,
    source: RwLock<MaskSource>,
    width: u32,
    height: u32,
    levels: u8,
    budget: Arc<MemBudget>,
}

impl LabelStore {
    /// Open a store over the mask at `path`, which must have `fingerprint`
    /// (as `prepare` reported it). `None` means there is no mask file yet: the
    /// store is an all-zero `width`×`height` mask, and a file appearing at
    /// `path` is a `Conflict`.
    pub fn open(
        path: PathBuf,
        fingerprint: Option<Fingerprint>,
        width: u32,
        height: u32,
        budget: Arc<MemBudget>,
    ) -> Result<LabelStore, EditorError> {
        if width == 0 || height == 0 {
            return Err(EditorError::Invalid("the image is empty".into()));
        }
        Ok(LabelStore {
            id: NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed),
            source: RwLock::new(MaskSource::current(path, fingerprint, width, height)?),
            width,
            height,
            levels: level_count(width, height),
            budget,
        })
    }

    /// Accept the file now on disk as the store's own, after the store's
    /// contents were committed to it (Task 5 calls this after a successful
    /// commit, with the committed file's fingerprint). The file must have
    /// exactly that fingerprint and the store's shape; its header (dtype) may
    /// differ from before. Resident tiles are kept: they equal the file.
    pub fn rebase(&self, fingerprint: Fingerprint) -> Result<(), EditorError> {
        let source = MaskSource::current(self.path(), Some(fingerprint), self.width, self.height)?;
        *self.source.write().unwrap_or_else(|e| e.into_inner()) = source;
        Ok(())
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn levels(&self) -> u8 {
        self.levels
    }

    /// The mask file this store reads (it may not exist yet).
    pub fn path(&self) -> PathBuf {
        self.source().path
    }

    /// The fingerprint the mask file must have; `None` while there is no file.
    pub fn fingerprint(&self) -> Option<Fingerprint> {
        self.source().fingerprint
    }

    /// A snapshot of the mask file and what it must still be.
    pub(crate) fn source(&self) -> MaskSource {
        self.source.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Size of a level: level n samples every 2ⁿ-th pixel of level 0.
    pub fn level_size(&self, level: u8) -> (u32, u32) {
        let s = 1u32 << level;
        (self.width.div_ceil(s), self.height.div_ceil(s))
    }

    /// Tile columns and rows of a level.
    pub fn tile_grid(&self, level: u8) -> (u32, u32) {
        let (w, h) = self.level_size(level);
        (w.div_ceil(TILE), h.div_ceil(TILE))
    }

    fn key(&self, level: u8, tx: u32, ty: u32) -> TileKey {
        TileKey { store: self.id, level, tx, ty }
    }

    /// The tile with its apron, from memory or read from the file.
    pub fn tile(&self, level: u8, tx: u32, ty: u32) -> Result<Arc<LabelTile>, EditorError> {
        if level >= self.levels {
            return Err(EditorError::Invalid(format!("no label level {level}")));
        }
        let (cols, rows) = self.tile_grid(level);
        if tx >= cols || ty >= rows {
            return Err(EditorError::Invalid(format!("no label tile ({tx}, {ty}) at level {level}")));
        }
        let key = self.key(level, tx, ty);
        if let Some(tile) = self.budget.get(&key) {
            return Ok(tile);
        }
        Ok(self.budget.insert(key, Arc::new(self.read_tile(level, tx, ty)?)))
    }

    fn read_tile(&self, level: u8, tx: u32, ty: u32) -> Result<LabelTile, EditorError> {
        let (lw, lh) = self.level_size(level);
        let (x0, y0) = (tx * TILE, ty * TILE);
        let (w, h) = ((lw - x0).min(TILE), (lh - y0).min(TILE));
        let stride = w as usize + 2;
        let mut ids = vec![0u32; stride * (h as usize + 2)];
        // The apron rectangle in level-n pixels, clipped to the level.
        let ax0 = x0.saturating_sub(1);
        let ay0 = y0.saturating_sub(1);
        let ax1 = (x0 + w + 1).min(lw);
        let ay1 = (y0 + h + 1).min(lh);
        let (cw, ch) = (ax1 - ax0, ay1 - ay0);
        let mut region = vec![0u32; cw as usize * ch as usize];
        let step = 1u32 << level;
        let read = self.source().read(|file, header| {
            npy::read_sampled(file, header, ax0 * step, ay0 * step, step, cw, ch, &mut region)
        })?;
        if read.is_none() {
            return Ok(LabelTile { w: w as u16, h: h as u16, ids });
        }
        // Where the clipped region starts inside the apron grid.
        let (ox, oy) = ((ax0 + 1 - x0) as usize, (ay0 + 1 - y0) as usize);
        for (j, row) in region.chunks_exact(cw as usize).enumerate() {
            let at = (oy + j) * stride + ox;
            ids[at..at + cw as usize].copy_from_slice(row);
        }
        Ok(LabelTile { w: w as u16, h: h as u16, ids })
    }

    /// The label at level-0 pixel (x, y). A resident tile answers from memory
    /// (it may hold edits); otherwise the one pixel is read from the file.
    pub fn value_at(&self, x: u32, y: u32) -> Result<u32, EditorError> {
        if x >= self.width || y >= self.height {
            return Err(EditorError::Invalid(format!("({x}, {y}) is outside the image")));
        }
        let (tx, ty) = (x / TILE, y / TILE);
        if let Some(tile) = self.budget.get(&self.key(0, tx, ty)) {
            let stride = tile.w as usize + 2;
            return Ok(tile.ids[(y - ty * TILE + 1) as usize * stride + (x - tx * TILE + 1) as usize]);
        }
        let mut v = [0u32];
        self.source().read(|file, header| npy::read_rect(file, header, x, y, 1, 1, &mut v))?;
        Ok(v[0])
    }

    /// Every non-zero label in level-0 tile (tx, ty) that lies inside the
    /// rectangle `[x0, x1) × [y0, y1)` (already clipped to that tile).
    pub(crate) fn ids_in_tile_rect(
        &self,
        tx: u32,
        ty: u32,
        (x0, y0, x1, y1): (u32, u32, u32, u32),
        out: &mut Vec<u32>,
    ) -> Result<(), EditorError> {
        let (w, h) = (x1 - x0, y1 - y0);
        let mut push_run = |row: &[u32]| {
            let mut last = 0;
            for &id in row {
                if id != 0 && id != last {
                    out.push(id);
                }
                last = id;
            }
        };
        if let Some(tile) = self.budget.get(&self.key(0, tx, ty)) {
            let stride = tile.w as usize + 2;
            for y in y0..y1 {
                let at = (y - ty * TILE + 1) as usize * stride + (x0 - tx * TILE + 1) as usize;
                push_run(&tile.ids[at..at + w as usize]);
            }
            return Ok(());
        }
        // Read without caching: a box select over a large image must not
        // flush the tiles being displayed.
        let mut region = vec![0u32; w as usize * h as usize];
        let read = self.source().read(|file, header| npy::read_rect(file, header, x0, y0, w, h, &mut region))?;
        if read.is_some() {
            region.chunks_exact(w as usize).for_each(&mut push_run);
        }
        Ok(())
    }
}

impl Drop for LabelStore {
    fn drop(&mut self) {
        self.budget.remove_store(self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile(n: usize) -> Arc<LabelTile> {
        Arc::new(LabelTile { w: 1, h: n as u16, ids: vec![0; n] })
    }

    fn key(tx: u32) -> TileKey {
        TileKey { store: 1, level: 0, tx, ty: 0 }
    }

    #[test]
    fn evicts_least_recently_used_clean_tiles() {
        let budget = MemBudget::new(3 * 400);
        for tx in 0..3 {
            budget.insert(key(tx), tile(100));
        }
        budget.get(&key(0)); // 0 is now the most recent
        budget.insert(key(3), tile(100));
        assert!(budget.get(&key(1)).is_none(), "1 was the least recently used");
        assert!(budget.get(&key(0)).is_some() && budget.get(&key(2)).is_some());
        assert_eq!(budget.label_bytes(), 1200);
    }

    #[test]
    fn dirty_tiles_are_never_evicted() {
        let budget = MemBudget::new(2 * 400);
        budget.insert(key(0), tile(100));
        budget.set_dirty(&key(0), true);
        for tx in 1..10 {
            budget.insert(key(tx), tile(100));
        }
        assert!(budget.get(&key(0)).is_some());
        assert_eq!(budget.dirty_bytes(), 400);
        assert!(budget.label_bytes() <= 800);

        budget.set_dirty(&key(0), false);
        assert_eq!(budget.dirty_bytes(), 0);
        budget.insert(key(20), tile(100));
        budget.insert(key(21), tile(100));
        assert!(budget.get(&key(0)).is_none(), "clean again, so evictable");
    }

    #[test]
    fn remove_store_frees_its_tiles_only() {
        let budget = MemBudget::new(1 << 20);
        budget.insert(key(0), tile(10));
        budget.insert(TileKey { store: 2, level: 0, tx: 0, ty: 0 }, tile(10));
        budget.remove_store(1);
        assert_eq!(budget.label_bytes(), 40);
    }

    #[test]
    fn empty_store_is_all_zero_with_a_zero_apron() {
        let path = std::env::temp_dir().join(format!("cq no such mask {}.npy", std::process::id()));
        let store = LabelStore::open(path, None, 600, 10, Arc::new(MemBudget::new(1 << 30))).unwrap();
        let t = store.tile(0, 1, 0).unwrap();
        assert_eq!((t.w, t.h, t.ids.len()), (88, 10, 90 * 12));
        assert!(t.ids.iter().all(|&v| v == 0));
        assert_eq!(store.value_at(599, 9).unwrap(), 0);
    }
}

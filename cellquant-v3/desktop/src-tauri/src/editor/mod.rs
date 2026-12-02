//! The ROI editor's Rust core: open stores of label masks and image
//! pyramids, and the Tauri commands the webview's canvas talks to.
//!
//! Coordinates are `x` = column, `y` = row, row 0 at the top. Rectangles are
//! `[x0, x1) × [y0, y1)`.

pub mod base_copy;
pub mod engine_api;
pub mod history;
pub mod index;
pub mod journal;
pub mod labels;
pub mod npy;
pub mod ops;
pub mod protocol;
pub mod pyramid;
pub mod raster;
pub mod rle;
pub mod save;
pub mod stats;

#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use serde::{Deserialize, Serialize};
use tauri::State;

use engine_api::{EngineApi, Fingerprint, Prepared};
use history::{History, SavePoint};
use index::DisplayIndex;
use journal::EditKind;
use labels::{LabelStore, LabelTile, MaskSource, MemBudget};
use npy::LabelDtype;
use ops::{EditOp, EditResult, OpenStroke};
use pyramid::{Pyramid, TileData, TILE};
use save::{Clock, FlushReport, SaveSlot, SaveStatus, SystemClock, Wake};
use stats::CellStats;

/// Every editor command. Each must also be in the `lib.rs` invoke handler,
/// the `build.rs` app manifest and `capabilities/default.json`
/// (`tests/editor_registration.rs` checks).
pub const COMMANDS: &[&str] = &[
    "editor_open",
    "editor_tiles",
    "editor_cells",
    "editor_pick",
    "editor_ids_in_rect",
    "editor_close",
    "editor_mem_stats",
    "editor_edit",
    "editor_undo",
    "editor_redo",
    "editor_save",
    "editor_resolve_conflict",
    "editor_flush_all",
    "editor_has_unsaved",
    "editor_close_all",
    "editor_end_stroke",
];

/// Event fired when a store's cell scan finishes: `{ handle, ready, max_id }`.
pub const CELLS_EVENT: &str = "editor://cells";

/// Every editor failure, serialised as `{ "kind": ..., "message": ... }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "message")]
pub enum EditorError {
    /// The store may be viewed but not edited.
    ViewOnly(String),
    /// The engine refused a write: the session is read-only (423).
    ReadOnly(String),
    /// The mask changed on disk underneath the store (409).
    Conflict(String),
    EngineUnavailable(String),
    NotFound(String),
    Invalid(String),
    Io(String),
}

impl std::fmt::Display for EditorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, message) = match self {
            Self::ViewOnly(m) => ("view only", m),
            Self::ReadOnly(m) => ("read only", m),
            Self::Conflict(m) => ("conflict", m),
            Self::EngineUnavailable(m) => ("engine unavailable", m),
            Self::NotFound(m) => ("not found", m),
            Self::Invalid(m) => ("invalid", m),
            Self::Io(m) => ("i/o error", m),
        };
        write!(f, "{kind}: {message}")
    }
}

impl std::error::Error for EditorError {}

impl From<std::io::Error> for EditorError {
    fn from(e: std::io::Error) -> Self {
        EditorError::Io(e.to_string())
    }
}

/// Which mask of an image set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MaskKind {
    Cell,
    Nuclear,
    Video,
    Tracked,
}

impl MaskKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cell => "cell",
            Self::Nuclear => "nuclear",
            Self::Video => "video",
            Self::Tracked => "tracked",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenRequest {
    pub session_id: String,
    pub condition: String,
    pub base_name: String,
    pub kind: MaskKind,
    /// Display only: no journal, no temp cleanup, no autosave, no history,
    /// and edits are refused.
    pub preview: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChannelInfo {
    pub name: String,
    pub dtype: String,
    pub display_min: f64,
    pub display_max: f64,
    /// The plane's own finite range: the **Reset** contrast of an f32 channel.
    pub plane_min: f64,
    pub plane_max: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OpenInfo {
    pub handle: u32,
    pub width: u32,
    pub height: u32,
    pub tile: u32,
    pub levels: u8,
    pub channels: Vec<ChannelInfo>,
    pub editable: bool,
    pub view_only_reason: Option<String>,
    pub available_kinds: Vec<String>,
    pub kind: MaskKind,
    pub preview: bool,
    pub cells_ready: bool,
    pub recovered_edits: u32,
    pub journal_notice: Option<String>,
}

/// One requested tile: layer 0 is labels, layer 1+i is channel i.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileReq {
    pub layer: u8,
    pub level: u8,
    pub tx: u32,
    pub ty: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CellStatIdx {
    pub id: u32,
    pub index: u32,
    pub area: u64,
    pub bbox: [u32; 4],
}

/// The cell index of a store, in one of three states:
/// scanning `{ready: false, error: null}`, ready `{ready: true, error: null}`
/// (complete `cells` and `max_id`), or failed `{ready: false, error: {kind,
/// message}}`. Unless ready, `max_id` is 0 and `cells` is empty.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CellsInfo {
    pub ready: bool,
    pub max_id: u32,
    pub cells: Vec<CellStatIdx>,
    pub error: Option<EditorError>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MemStats {
    pub label_bytes: u64,
    pub dirty_bytes: u64,
    pub cap_bytes: u64,
    pub open_stores: u32,
}

/// Receives editor events (`name`, JSON payload); the app forwards them to
/// the webview.
pub type EventSink = Arc<dyn Fn(&str, serde_json::Value) + Send + Sync>;

/// `(session_id, condition, base_name, kind)`: one store per key.
type StoreKey = (String, String, String, MaskKind);

/// One open mask with its image channels.
pub struct Store {
    pub handle: u32,
    key: StoreKey,
    pub prepared: Prepared,
    pub labels: LabelStore,
    pub stats: CellStats,
    index: Mutex<DisplayIndex>,
    channels: Vec<Pyramid>,
    preview: AtomicBool,
    closing: AtomicBool,
    /// Closed for good: set by `close`, under the history lock, when it
    /// removes the store. An edit that got the store before that checks it
    /// under the same lock and fails, so nothing is applied to a store (or a
    /// history) that is gone.
    closed: AtomicBool,
    /// Serialises tile batches, so every index a batch carries was announced
    /// by that batch's closing record or by an earlier batch. Edits hold it
    /// too, so a batch never carries a half-applied edit.
    batch: Mutex<()>,
    /// This image's undo and redo, shared with the host (it outlives the store).
    /// Holding it serialises the store's edits.
    history: Arc<Mutex<History>>,
    /// Saves that took a snapshot and have not finished: changed only under
    /// the history lock, where `close` reads it (a store with a save in
    /// flight is not removed).
    in_flight: AtomicU32,
    /// Where saving stands ([`save`]). Taken after the history lock, never before.
    save: Mutex<SaveSlot>,
    /// Held for the whole of a save, a discard or an overwrite: one at a time.
    save_lock: Mutex<()>,
    /// The copy of the base file a save falls back on ([`base_copy`]).
    base_copy: Mutex<base_copy::CopyState>,
    /// The edit journal ([`journal`]); `None` for a preview, a store that may
    /// not be edited, or one whose journal could not be opened.
    journal: Mutex<Option<Arc<journal::Journal>>>,
    /// The brush stroke whose segments go into the history's last entry
    /// ([`ops`]). Taken only under the history lock.
    stroke: Mutex<Option<OpenStroke>>,
}

impl Store {
    pub fn preview(&self) -> bool {
        self.preview.load(Ordering::SeqCst)
    }

    pub fn editable(&self) -> bool {
        !self.preview() && self.prepared.editable
    }

    /// Whether the store holds edits the mask file does not.
    pub fn is_dirty(&self) -> bool {
        self.history().is_dirty()
    }

    /// No brush stroke is open any more: the next segment starts a new undo entry.
    pub(crate) fn end_stroke(&self) {
        *self.stroke.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// This image's undo and redo. Holding the guard serialises edits.
    pub fn history(&self) -> MutexGuard<'_, History> {
        self.history.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The store's edit journal, if it has one.
    pub fn journal(&self) -> Option<Arc<journal::Journal>> {
        self.journal.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// What a save writes, taken at one instant between edits: every level-0
    /// tile as it is now (the `Arc`s, no pixel copy), and the history's state.
    /// Waits for the cell index (the dtype is chosen from its exact `max_id`).
    /// The save is in flight from here until it is finished or aborted.
    pub fn snapshot(&self) -> Result<StoreSnapshot, EditorError> {
        self.stats.wait_ready()?;
        let history = self.history();
        if self.closed.load(Ordering::SeqCst) {
            return Err(EditorError::NotFound(format!("editor store {} was closed", self.handle)));
        }
        let _batch = self.batch.lock().unwrap_or_else(|e| e.into_inner());
        let (cols, rows) = self.labels.tile_grid(0);
        let tiles = (0..rows).flat_map(|ty| (0..cols).map(move |tx| (tx, ty))).map(|(tx, ty)| self.labels.resident(tx, ty)).collect();
        let source = self.labels.source();
        let base_copy = match &*self.base_copy() {
            base_copy::CopyState::Ready(c) if Some(c.base) == source.fingerprint => Some(Arc::clone(c)),
            _ => None,
        };
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        let journal_pos = self.journal().map_or(0, |j| j.position());
        Ok(StoreSnapshot {
            width: self.labels.width(),
            height: self.labels.height(),
            dtype: source.header.map(|h| h.dtype),
            max_id: self.stats.max_id(),
            cols,
            rows,
            tiles,
            base: source.fingerprint,
            point: history.save_point(),
            source,
            base_copy,
            journal_pos,
        })
    }

    pub fn index(&self) -> MutexGuard<'_, DisplayIndex> {
        self.index.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn info(&self) -> OpenInfo {
        let p = &self.prepared;
        let preview = self.preview();
        OpenInfo {
            handle: self.handle,
            width: p.width,
            height: p.height,
            tile: TILE,
            levels: self.labels.levels(),
            channels: self
                .channels
                .iter()
                .zip(&p.channels)
                .map(|(pyr, c)| ChannelInfo {
                    name: c.name.clone(),
                    dtype: pyr.dtype.name().to_string(),
                    display_min: c.display_min,
                    display_max: c.display_max,
                    plane_min: c.plane_min,
                    plane_max: c.plane_max,
                })
                .collect(),
            editable: self.editable(),
            view_only_reason: p.view_only_reason.clone(),
            available_kinds: p.available_kinds.clone(),
            kind: self.key.3,
            preview,
            cells_ready: self.stats.ready(),
            recovered_edits: 0,
            journal_notice: None,
        }
    }

    /// Encode the requested tiles as one `editor_tiles` batch.
    fn encode_tiles(&self, reqs: &[TileReq]) -> Result<Vec<u8>, EditorError> {
        let _batch = self.batch.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        let mut indices = Vec::new();
        for r in reqs {
            if r.layer == 0 {
                let tile = self.labels.tile(r.level, r.tx, r.ty)?;
                self.index().map_into(&tile.ids, &mut indices);
                protocol::push_label_tile(&mut out, r.level, r.tx, r.ty, tile.w, tile.h, &indices);
                continue;
            }
            let pyr = self
                .channels
                .get(r.layer as usize - 1)
                .ok_or_else(|| EditorError::Invalid(format!("no channel for layer {}", r.layer)))?;
            let (w, h) = pyr.tile_size(r.level, r.tx, r.ty)?;
            match pyr.read_tile(r.level, r.tx, r.ty)? {
                TileData::U16(d) => protocol::push_u16_tile(&mut out, r.layer, r.level, r.tx, r.ty, w as u16, h as u16, &d),
                TileData::F32(d) => protocol::push_f32_tile(&mut out, r.layer, r.level, r.tx, r.ty, w as u16, h as u16, &d),
            }
        }
        let pairs = self.index().take_new();
        protocol::push_index_pairs(&mut out, &pairs);
        Ok(out)
    }

    /// Every id with a level-0 pixel in `[x0, x1) × [y0, y1)`, ascending.
    fn ids_in_rect(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> Result<Vec<u32>, EditorError> {
        let (x1, y1) = (x1.min(self.labels.width()), y1.min(self.labels.height()));
        if x0 >= x1 || y0 >= y1 {
            return Ok(Vec::new());
        }
        let overlaps = |b: &[u32; 4], r: (u32, u32, u32, u32)| b[0] < r.2 && r.0 < b[2] && b[1] < r.3 && r.1 < b[3];
        let mut ids = Vec::new();
        // Once the cell index is ready, a cell whose bbox lies inside the
        // rectangle is in it, and a tile needs reading only where some cell's
        // bbox straddles the rectangle's edge. Before that, read every tile.
        let straddling = if self.stats.ready() && self.stats.error().is_none() {
            let mut boxes = Vec::new();
            for c in self.stats.cells() {
                let b = c.bbox;
                if !overlaps(&b, (x0, y0, x1, y1)) {
                    continue;
                }
                if x0 <= b[0] && b[2] <= x1 && y0 <= b[1] && b[3] <= y1 {
                    ids.push(c.id);
                } else {
                    boxes.push(b);
                }
            }
            Some(boxes)
        } else {
            None
        };
        for ty in y0 / TILE..=(y1 - 1) / TILE {
            for tx in x0 / TILE..=(x1 - 1) / TILE {
                let part = (
                    x0.max(tx * TILE),
                    y0.max(ty * TILE),
                    x1.min((tx + 1) * TILE),
                    y1.min((ty + 1) * TILE),
                );
                if let Some(boxes) = &straddling {
                    if !boxes.iter().any(|b| overlaps(b, part)) {
                        continue;
                    }
                }
                self.labels.ids_in_tile_rect(tx, ty, part, &mut ids)?;
            }
        }
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        // A closed image's scan must not keep reading (and opening) its mask.
        self.stats.cancel();
    }
}

/// A store's labels at one instant, for saving ([`Store::snapshot`]).
#[derive(Debug, Clone)]
pub struct StoreSnapshot {
    pub width: u32,
    pub height: u32,
    /// The mask file's dtype; `None` while there is no file (a store opened empty).
    pub dtype: Option<LabelDtype>,
    pub max_id: u32,
    /// The level-0 tile grid.
    pub cols: u32,
    pub rows: u32,
    /// Every level-0 tile, row-major (`ty * cols + tx`): the tile as it was
    /// (every dirty tile is resident), or `None` for a clean tile not in
    /// memory, whose pixels are the file `base`'s.
    pub tiles: Vec<Option<Arc<LabelTile>>>,
    /// The mask file the store was reading (the commit's expected fingerprint).
    pub base: Option<Fingerprint>,
    /// The history state the tiles show.
    pub point: SavePoint,
    /// The mask file as it was: where the tiles not held are read from.
    pub(crate) source: MaskSource,
    /// A complete copy of `base`, if the store has one: read where `base`
    /// itself was replaced since.
    pub(crate) base_copy: Option<Arc<base_copy::BaseCopy>>,
    /// Journal records written before the snapshot (they are in the save).
    pub(crate) journal_pos: usize,
}

/// The [`CELLS_EVENT`] payload: `{handle, ready, max_id, error}`, with
/// `error` `{kind, message}` when the scan failed (then `ready` is false and
/// `max_id` 0).
fn cells_event(handle: u32, result: Result<(), EditorError>, max_id: u32) -> serde_json::Value {
    match result {
        Ok(()) => serde_json::json!({ "handle": handle, "ready": true, "max_id": max_id, "error": null }),
        Err(e) => serde_json::json!({ "handle": handle, "ready": false, "max_id": 0, "error": e }),
    }
}

#[derive(Default)]
struct Stores {
    by_handle: HashMap<u32, Arc<Store>>,
    by_key: HashMap<StoreKey, u32>,
}

struct HostInner {
    engine: Arc<dyn EngineApi>,
    budget: Arc<MemBudget>,
    events: EventSink,
    stores: Mutex<Stores>,
    /// One gate per key being opened, so concurrent opens of one key share a store.
    opening: Mutex<HashMap<StoreKey, Arc<Mutex<()>>>>,
    next_handle: AtomicU32,
    /// Undo and redo per store key, for the app's lifetime (closing and
    /// reopening an image keeps them while the mask file is unchanged).
    histories: Mutex<HashMap<StoreKey, Arc<Mutex<History>>>>,
    /// The next edit id (0 means "nothing changed").
    next_edit: AtomicU64,
    /// The time autosave runs on.
    clock: Arc<dyn Clock>,
    /// Wakes the autosave thread when a save becomes due sooner.
    wake: Wake,
    /// Staged folders already swept of orphaned base copies.
    swept: Mutex<HashSet<PathBuf>>,
    /// Test hook: runs in each edit after it has its store and before it
    /// takes the store's history lock.
    #[cfg(test)]
    edit_hook: Mutex<Option<EditHook>>,
}

/// See [`EditorHost::set_edit_hook`].
#[cfg(test)]
pub(crate) type EditHook = Arc<dyn Fn(u32) + Send + Sync>;

/// All open stores of the window. Cheap to clone; clones share the stores.
#[derive(Clone)]
pub struct EditorHost(Arc<HostInner>);

impl EditorHost {
    pub fn new(engine: Arc<dyn EngineApi>, budget: Arc<MemBudget>, events: EventSink) -> EditorHost {
        EditorHost::with_clock(engine, budget, events, Arc::new(SystemClock))
    }

    /// [`EditorHost::new`] with autosave on `clock`'s time.
    pub fn with_clock(
        engine: Arc<dyn EngineApi>,
        budget: Arc<MemBudget>,
        events: EventSink,
        clock: Arc<dyn Clock>,
    ) -> EditorHost {
        EditorHost(Arc::new(HostInner {
            engine,
            budget,
            events,
            stores: Mutex::default(),
            opening: Mutex::default(),
            next_handle: AtomicU32::new(1),
            histories: Mutex::default(),
            next_edit: AtomicU64::new(1),
            clock,
            wake: Wake::default(),
            swept: Mutex::default(),
            #[cfg(test)]
            edit_hook: Mutex::default(),
        }))
    }

    fn stores(&self) -> MutexGuard<'_, Stores> {
        self.0.stores.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// An open store, for reading.
    pub fn store(&self, handle: u32) -> Result<Arc<Store>, EditorError> {
        self.stores()
            .by_handle
            .get(&handle)
            .cloned()
            .ok_or_else(|| EditorError::NotFound(format!("no open editor store {handle}")))
    }

    /// A store that may be edited: `ViewOnly` with the reason when it may not,
    /// and the scan's error when its cell index failed.
    pub fn editable_store(&self, handle: u32) -> Result<Arc<Store>, EditorError> {
        let store = self.store(handle)?;
        if let Some(e) = store.stats.error() {
            return Err(e);
        }
        if store.preview() {
            return Err(EditorError::ViewOnly("this image is open as a preview".into()));
        }
        if !store.prepared.editable {
            let reason = store.prepared.view_only_reason.clone();
            return Err(EditorError::ViewOnly(reason.unwrap_or_else(|| "this mask cannot be edited".into())));
        }
        Ok(store)
    }

    /// Open (or re-open) the store for one mask. Returns before the cell scan
    /// finishes; [`CELLS_EVENT`] fires when it does.
    pub fn open(&self, req: OpenRequest) -> Result<OpenInfo, EditorError> {
        let key: StoreKey = (req.session_id.clone(), req.condition.clone(), req.base_name.clone(), req.kind);
        let gate = Arc::clone(
            self.0.opening.lock().unwrap_or_else(|e| e.into_inner()).entry(key.clone()).or_default(),
        );
        let _gate = gate.lock().unwrap_or_else(|e| e.into_inner());
        let result = self.open_gated(key.clone(), &req);
        self.0.opening.lock().unwrap_or_else(|e| e.into_inner()).remove(&key);
        result
    }

    fn open_gated(&self, key: StoreKey, req: &OpenRequest) -> Result<OpenInfo, EditorError> {
        let existing = self.stores().by_key.get(&key).copied();
        if let Some(store) = existing.and_then(|handle| self.store(handle).ok()) {
            // Under the history lock, against a concurrent `close`: either
            // the close sees this reopen and keeps the store, or it has
            // closed it and a new store is opened below.
            let mut history = store.history();
            if !store.closed.load(Ordering::SeqCst) {
                store.closing.store(false, Ordering::SeqCst);
                if !req.preview && store.preview.swap(false, Ordering::SeqCst) && store.prepared.editable {
                    // A preview opened for real: as a new non-preview open.
                    self.clean_up_after_crashes(&store.prepared);
                    let (recovered, notice, rescanned) = self.start_journal(&store, &mut history);
                    drop(history);
                    if rescanned {
                        self.announce_cells(store.handle, &store.stats)?;
                    }
                    let mut info = store.info();
                    (info.recovered_edits, info.journal_notice) = (recovered, notice);
                    return Ok(info);
                }
                return Ok(store.info());
            }
        }

        let prepared = self.0.engine.prepare(req)?;
        let fingerprint = match (prepared.mask_exists, prepared.mask_fingerprint) {
            (true, Some(fp)) => Some(fp),
            (true, None) => return Err(EditorError::Invalid("the engine gave no fingerprint for the mask".into())),
            (false, _) => None,
        };
        let labels = LabelStore::open(
            prepared.mask_path.clone(),
            fingerprint,
            prepared.width,
            prepared.height,
            Arc::clone(&self.0.budget),
        )?;
        let mut channels = Vec::with_capacity(prepared.channels.len());
        for c in &prepared.channels {
            let pyr = Pyramid::open(&c.pyramid_dir)?;
            if (pyr.width, pyr.height) != (prepared.width, prepared.height)
                || pyr.levels.len() != labels.levels() as usize
            {
                return Err(EditorError::Invalid(format!("the pyramid of {} does not match the image", c.name)));
            }
            channels.push(pyr);
        }
        if !req.preview && prepared.editable {
            // Temp files of saves that a crash cut short.
            self.clean_up_after_crashes(&prepared);
        }
        let history = self.history_for(&key, prepared.mask_fingerprint);
        let handle = self.0.next_handle.fetch_add(1, Ordering::SeqCst);
        let store = Arc::new(Store {
            handle,
            key: key.clone(),
            stats: CellStats::scan(&labels),
            prepared,
            labels,
            index: Mutex::default(),
            channels,
            preview: AtomicBool::new(req.preview),
            closing: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            batch: Mutex::default(),
            history,
            in_flight: AtomicU32::new(0),
            save: Mutex::new(SaveSlot::new(fingerprint)),
            save_lock: Mutex::default(),
            base_copy: Mutex::default(),
            journal: Mutex::default(),
            stroke: Mutex::default(),
        });
        let (mut recovered, mut notice) = (0, None);
        if !req.preview && store.prepared.editable {
            let mut history = store.history();
            (recovered, notice, _) = self.start_journal(&store, &mut history);
        }
        let mut info = store.info();
        (info.recovered_edits, info.journal_notice) = (recovered, notice);
        self.announce_cells(handle, &store.stats)?;

        let mut stores = self.stores();
        stores.by_key.insert(key, handle);
        stores.by_handle.insert(handle, store);
        drop(stores);
        if recovered > 0 {
            self.0.wake.notify(); // its autosave is due: the store is findable now
        }
        Ok(info)
    }

    /// Open the journal of an editable store that has just become a full
    /// (non-preview) store, replaying the edits it holds. Under the store's
    /// history lock. Returns the edits replayed, the notice for the person,
    /// and whether the cell index was rebuilt (it reads a copy of the base).
    fn start_journal(&self, store: &Arc<Store>, history: &mut History) -> (u32, Option<String>, bool) {
        let recovered = journal::recover(store, history);
        *store.journal.lock().unwrap_or_else(|e| e.into_inner()) = recovered.journal;
        if let Some(copy) = recovered.copy {
            *store.base_copy() = base_copy::CopyState::Ready(copy);
        }
        if recovered.replayed > 0 {
            // Dirty: saved as after any edit.
            self.after_edit(store, true);
        }
        (recovered.replayed, recovered.notice, recovered.rescanned)
    }

    /// Delete what saves cut short by a crash left behind: this mask's temp
    /// files, and (once per staged folder) orphaned base copies.
    fn clean_up_after_crashes(&self, prepared: &Prepared) {
        save::remove_stale_tmps(&prepared.mask_path);
        if self.0.swept.lock().unwrap_or_else(|e| e.into_inner()).insert(prepared.staged_dir.clone()) {
            base_copy::sweep_orphans(&prepared.staged_dir);
        }
    }

    /// Fire [`CELLS_EVENT`] for `handle` when its cell scan ends.
    fn announce_cells(&self, handle: u32, stats: &CellStats) -> Result<(), EditorError> {
        let (stats, events) = (stats.clone(), Arc::clone(&self.0.events));
        std::thread::Builder::new()
            .name("editor cells event".into())
            .spawn(move || {
                let result = stats.wait_ready();
                if !stats.is_cancelled() {
                    events(CELLS_EVENT, cells_event(handle, result, stats.max_id()));
                }
            })
            .map(drop)
            .map_err(|e| EditorError::Io(format!("could not start the cell scan: {e}")))
    }

    /// The history of `key`, kept if it was built on the mask file `base`
    /// (the fingerprint `prepare` just reported) and started afresh otherwise:
    /// diffs of another file must never be applied.
    fn history_for(&self, key: &StoreKey, base: Option<Fingerprint>) -> Arc<Mutex<History>> {
        let mut histories = self.0.histories.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = histories.get(key) {
            if h.lock().unwrap_or_else(|e| e.into_inner()).base == base {
                return Arc::clone(h);
            }
        }
        let h = Arc::new(Mutex::new(History::new(base)));
        histories.insert(key.clone(), Arc::clone(&h));
        h
    }

    /// Apply an edit ([`EditOp`]). Refuses a store that may not be edited
    /// before touching anything, then waits for the cell index (new ids are
    /// above its exact `max_id`).
    pub fn edit(&self, handle: u32, op: &EditOp) -> Result<EditResult, EditorError> {
        self.edit_with(handle, EditKind::Apply, |store, history| {
            ops::edit(store, history, op, &self.0.next_edit).map(|e| (e.result, e.segment))
        })
    }

    /// Undo the image's last edit (`edit_id` 0 when there is none).
    pub fn undo(&self, handle: u32) -> Result<EditResult, EditorError> {
        self.edit_with(handle, EditKind::Undo, |store, history| ops::undo(store, history, &self.0.next_edit).map(|r| (r, None)))
    }

    /// Redo the image's last undone edit (`edit_id` 0 when there is none).
    pub fn redo(&self, handle: u32) -> Result<EditResult, EditorError> {
        self.edit_with(handle, EditKind::Redo, |store, history| ops::redo(store, history, &self.0.next_edit).map(|r| (r, None)))
    }

    /// Close the brush stroke `stroke_id` (the pointer was released): its
    /// next segment, if any, starts a new undo entry. Returns once every
    /// segment of it is durable in the journal (synced to disk). Refused
    /// like an edit on a store that may not be edited.
    pub fn end_stroke(&self, handle: u32, stroke_id: u32) -> Result<(), EditorError> {
        let store = self.editable_store(handle)?;
        let journal = {
            let _history = store.history();
            if store.closed.load(Ordering::SeqCst) {
                return Err(EditorError::NotFound(format!("editor store {handle} was closed")));
            }
            let mut stroke = store.stroke.lock().unwrap_or_else(|e| e.into_inner());
            if stroke.is_some_and(|s| s.stroke_id() == stroke_id) {
                *stroke = None;
            }
            store.journal()
        };
        // Outside the history lock: the next stroke's segments need not wait for the disk.
        if let Some(journal) = journal {
            if let Err(e) = journal.sync() {
                self.journal_failed(&store, &journal, &e);
            }
        }
        Ok(())
    }

    fn edit_with(
        &self,
        handle: u32,
        kind: EditKind,
        run: impl FnOnce(&Store, &mut History) -> Result<(EditResult, Option<Vec<history::TileDiff>>), EditorError>,
    ) -> Result<EditResult, EditorError> {
        let store = self.editable_store(handle)?;
        store.stats.wait_ready()?;
        #[cfg(test)]
        {
            let hook = self.0.edit_hook.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if let Some(hook) = hook {
                hook(handle);
            }
        }
        let mut history = store.history();
        if store.closed.load(Ordering::SeqCst) {
            return Err(EditorError::NotFound(format!("editor store {handle} was closed")));
        }
        let _batch = store.batch.lock().unwrap_or_else(|e| e.into_inner());
        let (result, segment) = run(&store, &mut history)?;
        if result.meta.edit_id != 0 {
            // Under the history lock: journal records and save states follow
            // the edits' order, and the record is written before the edit returns.
            self.journal_edit(&store, &history, kind, result.meta.edit_id, segment.as_deref());
            self.after_edit(&store, result.meta.dirty);
        }
        Ok(result)
    }

    /// Append the user action just applied to the store's journal: an edit or
    /// a redo is the history's last undo entry, an undo its last redo entry,
    /// and a brush segment that extended the last entry is its own diffs (a
    /// continuation record).
    fn journal_edit(&self, store: &Store, history: &History, kind: EditKind, edit_id: u64, segment: Option<&[history::TileDiff]>) {
        let Some(journal) = store.journal() else { return };
        let (kind, diffs) = match (kind, segment) {
            (_, Some(diffs)) => (EditKind::Extend, diffs),
            (EditKind::Undo, None) => match history.last_redo() {
                Some(e) => (kind, &e.diffs[..]),
                None => return,
            },
            (_, None) => match history.last_undo() {
                Some(e) => (kind, &e.diffs[..]),
                None => return,
            },
        };
        if let Err(e) = journal.append_edit(edit_id, kind, diffs) {
            self.journal_failed(store, &journal, &e);
        }
    }

    /// Tell the webview, once per journal, that it stopped working.
    pub(crate) fn journal_failed(&self, store: &Store, journal: &journal::Journal, e: &EditorError) {
        if !journal.reported.swap(true, Ordering::SeqCst) {
            let message = format!("Edits to this image are not protected against a crash: {}", save::message_of(e));
            eprintln!("editor: {message}");
            (self.0.events)(journal::JOURNAL_EVENT, serde_json::json!({ "handle": store.handle, "message": message }));
        }
    }

    /// Tests only: run `hook(handle)` in every edit, undo and redo after it
    /// has its store and before it takes the store's history lock.
    #[cfg(test)]
    pub(crate) fn set_edit_hook(&self, hook: Option<EditHook>) {
        *self.0.edit_hook.lock().unwrap_or_else(|e| e.into_inner()) = hook;
    }

    /// What a save of `handle` writes ([`Store::snapshot`]). Refused for a
    /// store that may not be edited (it is never saved). The save is in
    /// flight until [`EditorHost::finish_save`] or [`EditorHost::abort_save`].
    pub fn snapshot(&self, handle: u32) -> Result<StoreSnapshot, EditorError> {
        self.editable_store(handle)?.snapshot()
    }

    /// The save of `snapshot` is committed: the mask file is now `committed`
    /// and holds exactly the snapshot's labels. The store reads that file
    /// from now on, the tiles the save wrote are no longer pinned, and the
    /// history's saved state is the snapshot's. Tiles and edits changed
    /// after the snapshot stay dirty (pinned) and unsaved. If the rebase
    /// fails, nothing changes and the save is still in flight.
    pub fn finish_save(&self, handle: u32, snapshot: &StoreSnapshot, committed: Fingerprint) -> Result<SaveStatus, EditorError> {
        let store = self.store(handle)?;
        store.labels.rebase(committed)?;
        let saved_at = chrono::Utc::now().to_rfc3339();
        let status = self.saved(&store, snapshot, &engine_api::Committed { fingerprint: committed, n_cells: 0, saved_at });
        if store.closing.load(Ordering::SeqCst) {
            self.close_if_done(&store);
        }
        Ok(status)
    }

    /// A save that took a snapshot gave up: it is no longer in flight.
    pub fn abort_save(&self, handle: u32) -> Result<(), EditorError> {
        let store = self.store(handle)?;
        self.abort_store_save(&store);
        if store.closing.load(Ordering::SeqCst) {
            self.close_if_done(&store);
        }
        Ok(())
    }

    /// Encode a batch of tiles (see [`protocol`]).
    pub fn tiles(&self, handle: u32, reqs: &[TileReq]) -> Result<Vec<u8>, EditorError> {
        self.store(handle)?.encode_tiles(reqs)
    }

    pub fn cells(&self, handle: u32) -> Result<CellsInfo, EditorError> {
        let store = self.store(handle)?;
        if !store.stats.ready() {
            return Ok(CellsInfo { ready: false, max_id: 0, cells: Vec::new(), error: store.stats.error() });
        }
        let cells = store.stats.cells();
        let mut index = store.index();
        Ok(CellsInfo {
            ready: true,
            max_id: store.stats.max_id(),
            cells: cells
                .into_iter()
                .map(|c| CellStatIdx { id: c.id, index: index.index_of(c.id), area: c.area, bbox: c.bbox })
                .collect(),
            error: None,
        })
    }

    /// The id at level-0 pixel (x, y).
    pub fn pick(&self, handle: u32, x: u32, y: u32) -> Result<u32, EditorError> {
        self.store(handle)?.labels.value_at(x, y)
    }

    /// Every id with at least one level-0 pixel in `[x0, x1) × [y0, y1)`.
    pub fn ids_in_rect(&self, handle: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> Result<Vec<u32>, EditorError> {
        self.store(handle)?.ids_in_rect(x0, y0, x1, y1)
    }

    /// Close a store. Returns at once. A store with unsaved edits, or with a
    /// save in flight, stays alive: it saves at once in the background and is
    /// removed when that save succeeds (or when it is discarded). Reopening
    /// the image meanwhile returns it. Unknown handles are ignored.
    pub fn close(&self, handle: u32) -> Result<(), EditorError> {
        let Some(store) = self.stores().by_handle.get(&handle).cloned() else { return Ok(()) };
        store.closing.store(true, Ordering::SeqCst);
        self.close_if_done(&store);
        Ok(())
    }

    /// Remove a closing store if nothing keeps it: no unsaved edit, no save
    /// in flight, and no reopen since it was closed. A store kept for its
    /// edits is saved as soon as possible. Returns whether it was removed.
    pub(crate) fn close_if_done(&self, store: &Arc<Store>) -> bool {
        {
            // Waits for a running edit, without holding the host's stores.
            let history = store.history();
            // A reopen since `closing` was set keeps the store.
            if !store.closing.load(Ordering::SeqCst) {
                return false;
            }
            if history.is_dirty() {
                self.save_soon(store);
                return false;
            }
            if store.in_flight.load(Ordering::SeqCst) > 0 {
                return false;
            }
            store.closed.store(true, Ordering::SeqCst);
            store.stats.cancel();
            *store.base_copy() = base_copy::CopyState::None; // deletes the copy
            // The file holds every edit: the journal (and copies it kept) can go.
            if let Some(journal) = store.journal.lock().unwrap_or_else(|e| e.into_inner()).take() {
                journal.remove();
            }
            self.forget_save_state(store);
        }
        let handle = store.handle;
        let mut stores = self.stores();
        if stores.by_handle.get(&handle).is_some_and(|s| Arc::ptr_eq(s, store)) {
            stores.by_handle.remove(&handle);
        }
        if stores.by_key.get(&store.key) == Some(&handle) {
            stores.by_key.remove(&store.key);
        }
        true
    }

    /// Close every store (the session changed): each is removed once it
    /// has nothing unsaved, as [`EditorHost::close`] does.
    pub fn close_all(&self) {
        let handles: Vec<u32> = self.stores().by_handle.keys().copied().collect();
        for handle in handles {
            let _ = self.close(handle);
        }
    }

    pub fn mem_stats(&self) -> MemStats {
        let open_stores = self.stores().by_handle.len() as u32;
        let budget = &self.0.budget;
        MemStats {
            label_bytes: budget.label_bytes(),
            dirty_bytes: budget.dirty_bytes(),
            cap_bytes: budget.cap_bytes(),
            open_stores,
        }
    }
}

/// The staged-path rule: a staged file the engine names is accepted only if
/// it exists, is a `.npy`, and its canonical path lies inside `staged_dir`.
pub fn check_staged(path: &Path, staged_dir: &Path) -> Result<PathBuf, EditorError> {
    let refuse = |why: &str| EditorError::Invalid(format!("staged file {} {why}", path.display()));
    if !path.is_absolute() {
        return Err(refuse("is not an absolute path"));
    }
    let file = std::fs::canonicalize(path).map_err(|_| refuse("does not exist"))?;
    let dir = std::fs::canonicalize(staged_dir).map_err(|_| refuse("has no staged directory"))?;
    if !file.starts_with(&dir) {
        return Err(refuse("is outside the staged directory"));
    }
    if !file.extension().is_some_and(|e| e.eq_ignore_ascii_case("npy")) || !file.is_file() {
        return Err(refuse("is not a .npy file"));
    }
    Ok(file)
}

// ── Tauri commands ───────────────────────────────────────

/// Run editor work off the IPC thread.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, EditorError> + Send + 'static,
) -> Result<T, EditorError> {
    tauri::async_runtime::spawn_blocking(work)
        .await
        .map_err(|e| EditorError::Io(format!("editor task failed: {e}")))?
}

#[tauri::command]
pub async fn editor_open(host: State<'_, EditorHost>, req: OpenRequest) -> Result<OpenInfo, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.open(req)).await
}

#[tauri::command]
pub async fn editor_tiles(
    host: State<'_, EditorHost>,
    handle: u32,
    reqs: Vec<TileReq>,
) -> Result<tauri::ipc::Response, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.tiles(handle, &reqs)).await.map(tauri::ipc::Response::new)
}

#[tauri::command]
pub async fn editor_cells(host: State<'_, EditorHost>, handle: u32) -> Result<CellsInfo, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.cells(handle)).await
}

#[tauri::command]
pub async fn editor_pick(host: State<'_, EditorHost>, handle: u32, x: u32, y: u32) -> Result<u32, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.pick(handle, x, y)).await
}

#[tauri::command]
pub async fn editor_ids_in_rect(
    host: State<'_, EditorHost>,
    handle: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
) -> Result<Vec<u32>, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.ids_in_rect(handle, x0, y0, x1, y1)).await
}

#[tauri::command]
pub async fn editor_edit(
    host: State<'_, EditorHost>,
    handle: u32,
    op: EditOp,
) -> Result<tauri::ipc::Response, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.edit(handle, &op).map(|r| r.encode())).await.map(tauri::ipc::Response::new)
}

#[tauri::command]
pub async fn editor_undo(host: State<'_, EditorHost>, handle: u32) -> Result<tauri::ipc::Response, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.undo(handle).map(|r| r.encode())).await.map(tauri::ipc::Response::new)
}

#[tauri::command]
pub async fn editor_redo(host: State<'_, EditorHost>, handle: u32) -> Result<tauri::ipc::Response, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.redo(handle).map(|r| r.encode())).await.map(tauri::ipc::Response::new)
}

/// The pointer was released: close brush stroke `stroke_id`. Resolves once
/// the stroke is durable in the journal.
#[tauri::command]
pub async fn editor_end_stroke(host: State<'_, EditorHost>, handle: u32, stroke_id: u32) -> Result<(), EditorError> {
    let host = host.inner().clone();
    blocking(move || host.end_stroke(handle, stroke_id)).await
}

#[tauri::command]
pub fn editor_close(host: State<'_, EditorHost>, handle: u32) -> Result<(), EditorError> {
    host.close(handle)
}

/// Save one store now (`Ctrl+S`).
#[tauri::command]
pub async fn editor_save(host: State<'_, EditorHost>, handle: u32) -> Result<SaveStatus, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.save(handle)).await
}

/// `choice`: `"overwrite"` (keep the edits) or `"discard"` (reload from disk).
#[tauri::command]
pub async fn editor_resolve_conflict(
    host: State<'_, EditorHost>,
    handle: u32,
    choice: String,
) -> Result<SaveStatus, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.resolve_conflict(handle, &choice)).await
}

/// Save every store with unsaved edits (the window is closing).
#[tauri::command]
pub async fn editor_flush_all(host: State<'_, EditorHost>) -> Result<FlushReport, EditorError> {
    let host = host.inner().clone();
    blocking(move || Ok(host.flush_all())).await
}

#[tauri::command]
pub async fn editor_has_unsaved(host: State<'_, EditorHost>) -> Result<bool, EditorError> {
    let host = host.inner().clone();
    blocking(move || Ok(host.has_unsaved())).await
}

/// Close every store (the session changed or was closed).
#[tauri::command]
pub fn editor_close_all(host: State<'_, EditorHost>) {
    host.close_all()
}

#[tauri::command]
pub fn editor_mem_stats(host: State<'_, EditorHost>) -> MemStats {
    host.mem_stats()
}

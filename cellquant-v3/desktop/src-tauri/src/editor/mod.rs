//! The ROI editor's Rust core: open stores of label masks and image
//! pyramids, and the Tauri commands the webview's canvas talks to.
//!
//! Coordinates are `x` = column, `y` = row, row 0 at the top. Rectangles are
//! `[x0, x1) × [y0, y1)`.

pub mod base_copy;
pub mod engine_api;
pub mod fiji;
pub mod fiji_trust;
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
use history::{History, HistoryCache, SavePoint};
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
    "editor_run_op",
    "editor_close_session",
    "editor_undo_recovery",
    "editor_preview_import",
    "editor_import_rois",
    "editor_open_in_fiji",
    "editor_choose_fiji",
    "editor_fiji_status",
];

/// Why an edit is refused while a save conflict waits for the person.
pub const IN_CONFLICT: &str =
    "The mask was changed outside the editor: choose Keep my edits or Discard before editing it further";

/// Why an edit is refused while a Mask-menu operation runs on the image (the
/// webview's toast says the same).
pub const OP_RUNNING: &str = "A mask operation is still running on this image";

/// Event fired when a store's cell scan finishes: `{ handle, ready, max_id }`.
pub const CELLS_EVENT: &str = "editor://cells";

/// Event fired while a store's image pyramids are still being built (coarse
/// levels first): `{ handle, ready_from: [per channel], percent, complete,
/// error }`. `ready_from[i]` is the finest level of channel i that can be
/// read; `complete` once every level of every channel is there; `error` when
/// the engine stopped building (the image shows what it has).
pub const PYRAMID_EVENT: &str = "editor://pyramid";

/// How often a store checks on pyramids still being built.
const PYRAMID_POLL: std::time::Duration = std::time::Duration::from_millis(200);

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

/// A Mask-menu operation, run by the engine on the whole mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MenuOpKind {
    Dilate,
    Erode,
    Smooth,
    FillHoles,
    CleanSmall,
}

/// What the webview asks for: `{"op": "dilate", "cell_ids": [3], "iterations": 2}`.
/// Parameters the operation does not use are ignored. No `cell_ids`: every cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MenuOp {
    pub op: MenuOpKind,
    #[serde(default)]
    pub cell_ids: Vec<u32>,
    #[serde(default = "default_iterations")]
    pub iterations: u32,
    #[serde(default = "default_sigma")]
    pub sigma: f64,
    #[serde(default)]
    pub max_hole_size: Option<u32>,
    #[serde(default = "default_min_size")]
    pub min_size: u32,
}

fn default_iterations() -> u32 {
    1
}

fn default_sigma() -> f64 {
    1.0
}

fn default_min_size() -> u32 {
    50
}

/// Most iterations a dilate or erode may be asked for.
pub const MAX_MENU_ITERATIONS: u32 = 100;
/// Largest smoothing strength.
pub const MAX_MENU_SIGMA: f64 = 20.0;

impl MenuOp {
    fn validate(&self) -> Result<(), EditorError> {
        let bad = |m: &str| Err(EditorError::Invalid(m.into()));
        if !(1..=MAX_MENU_ITERATIONS).contains(&self.iterations) {
            return bad("iterations must be between 1 and 100");
        }
        if !(self.sigma > 0.0 && self.sigma <= MAX_MENU_SIGMA) {
            return bad("the smoothing strength must be above 0 and at most 20");
        }
        if self.cell_ids.contains(&0) || self.cell_ids.iter().any(|&id| id > ops::MAX_NEW_ID) {
            return bad("cell ids must be between 1 and 2147483647");
        }
        Ok(())
    }

    /// The undo entry's name: "Dilate 2 px (all cells)", "Fill holes (3 cells)".
    fn label(&self, cells: &[u32]) -> String {
        let what = match cells {
            [] => "all cells".to_string(),
            [id] => format!("cell {id}"),
            more => format!("{} cells", more.len()),
        };
        match self.op {
            MenuOpKind::Dilate => format!("Dilate {} px ({what})", self.iterations),
            MenuOpKind::Erode => format!("Erode {} px ({what})", self.iterations),
            MenuOpKind::Smooth => format!("Smooth by {} px ({what})", (self.sigma as u32).max(1)),
            MenuOpKind::FillHoles => match self.max_hole_size {
                Some(n) => format!("Fill holes up to {n} px ({what})"),
                None => format!("Fill holes ({what})"),
            },
            MenuOpKind::CleanSmall => format!("Remove cells under {} px ({what})", self.min_size),
        }
    }

    fn name(&self) -> &'static str {
        match self.op {
            MenuOpKind::Dilate => "Dilate",
            MenuOpKind::Erode => "Erode",
            MenuOpKind::Smooth => "Smooth",
            MenuOpKind::FillHoles => "Fill holes",
            MenuOpKind::CleanSmall => "Remove small cells",
        }
    }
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
    /// The finest level that can be read now; 0 once the pyramid is complete
    /// (until then [`PYRAMID_EVENT`] reports it).
    pub ready_from: u8,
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
    /// Bytes held by the undo histories (open and closed images).
    pub history_bytes: u64,
}

/// Receives editor events (`name`, JSON payload); the app forwards them to
/// the webview.
pub type EventSink = Arc<dyn Fn(&str, serde_json::Value) + Send + Sync>;

/// Why a tracked time-lapse mask is view-only (the engine's wording).
pub const TRACKED_VIEW_ONLY: &str = "tracked time-lapse masks cannot be edited";

/// Tracked time-lapse masks are view-only, whatever the engine answered (the
/// owner's decision). Applied where a `Prepared` enters the host, so every
/// edit, menu op, save and journal path, which all go by `prepared.editable`
/// (`editable_store`, `Store::editable`, the journal start), refuses it. The
/// engine's commit 400 stays as defence in depth. The tracked reason is the
/// first step of the edit gate ([`EditorHost::edit_gate`]): it is given even
/// when the engine named another (a read-only project), since it holds
/// whatever else changes.
fn gate_kind(p: &mut Prepared) {
    if p.kind == MaskKind::Tracked {
        p.view_only_reason = Some(TRACKED_VIEW_ONLY.into());
        p.editable = false;
        p.journal_path = None;
        p.roiset_path = None;
    }
}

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
    /// A menu operation is running on this image ([`EditorHost::run_op`]): one at a time.
    menu_op: AtomicBool,
}

/// Who passes the edit gate ([`EditorHost::edit_gate`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Gate {
    /// The person's edit, undo, redo or "Undo recovered edits".
    Edit,
    /// A Mask-menu operation applying its own result (it holds `menu_op`).
    OwnMenuOp,
}

/// Holds a store's `menu_op` flag for the length of one operation.
struct MenuOpGuard<'a>(&'a AtomicBool);

impl<'a> MenuOpGuard<'a> {
    fn start(flag: &'a AtomicBool) -> Result<MenuOpGuard<'a>, EditorError> {
        flag.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .map(|_| MenuOpGuard(flag))
            .map_err(|_| EditorError::Invalid("Another operation is already running on this image".into()))
    }
}

impl Drop for MenuOpGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// A staged result in the staged folder, deleted when dropped.
struct StagedFile(PathBuf);

impl StagedFile {
    /// Takes charge of `path` only if it lies inside `staged_dir`: a path the
    /// engine names elsewhere is never ours to delete.
    fn claim(path: &Path, staged_dir: &Path) -> Option<StagedFile> {
        let dir = std::fs::canonicalize(staged_dir).ok()?;
        let parent = std::fs::canonicalize(path.parent()?).ok()?;
        (path.is_absolute() && parent == dir).then(|| StagedFile(path.to_path_buf()))
    }
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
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

    /// Each channel's finest readable level (0: complete).
    pub fn pyramid_ready_from(&self) -> Vec<u8> {
        self.channels.iter().map(Pyramid::ready_from).collect()
    }

    /// The pyramid folders of this store's channels that are not complete yet.
    fn unfinished_pyramids(&self) -> Vec<PathBuf> {
        self.channels.iter().filter(|p| p.ready_from() > 0).map(|p| p.dir.clone()).collect()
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
                    ready_from: pyr.ready_from(),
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
        // Image channel tiles first, without the lock: they never change, and
        // reading them from disk under it held up any edit sent meanwhile (a
        // grow took 95 ms against its 2 ms while tiles streamed in).
        let mut channel_tiles = Vec::with_capacity(reqs.len());
        for r in reqs {
            if r.layer == 0 {
                channel_tiles.push(None);
                continue;
            }
            let pyr = self
                .channels
                .get(r.layer as usize - 1)
                .ok_or_else(|| EditorError::Invalid(format!("no channel for layer {}", r.layer)))?;
            let (w, h) = pyr.tile_size(r.level, r.tx, r.ty)?;
            if !pyr.level_ready(r.level) {
                // Still being built: left out (the webview asks only for levels it was told are
                // ready, and draws a coarser one meanwhile).
                channel_tiles.push(Some(None));
                continue;
            }
            channel_tiles.push(Some(Some((w as u16, h as u16, pyr.read_tile(r.level, r.tx, r.ty)?))));
        }
        // Label tiles carry dense indices: those, and the closing record that
        // announces new ones, are taken under the lock. A batch of channel
        // tiles alone carries none and announces none.
        let has_labels = channel_tiles.iter().any(Option::is_none);
        let _batch = has_labels.then(|| self.batch.lock().unwrap_or_else(|e| e.into_inner()));
        let mut out = Vec::new();
        let mut indices = Vec::new();
        for (r, channel) in reqs.iter().zip(channel_tiles) {
            match channel {
                None => {
                    let tile = self.labels.tile(r.level, r.tx, r.ty)?;
                    self.index().map_into(&tile.ids, &mut indices);
                    protocol::push_label_tile(&mut out, r.level, r.tx, r.ty, tile.w, tile.h, &indices);
                }
                Some(None) => {}
                Some(Some((w, h, TileData::U16(d)))) => protocol::push_u16_tile(&mut out, r.layer, r.level, r.tx, r.ty, w, h, &d),
                Some(Some((w, h, TileData::F32(d)))) => protocol::push_f32_tile(&mut out, r.layer, r.level, r.tx, r.ty, w, h, &d),
            }
        }
        let pairs = if has_labels { self.index().take_new() } else { Vec::new() };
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
    /// Undo and redo per store key (closing and reopening an image keeps
    /// them while the mask file is unchanged and they fit [`HistoryCache`]).
    histories: Mutex<HistoryCache<StoreKey>>,
    /// The next edit id (0 means "nothing changed").
    next_edit: AtomicU64,
    /// The time autosave runs on.
    clock: Arc<dyn Clock>,
    /// Wakes the autosave thread when a save becomes due sooner.
    wake: Wake,
    /// Staged folders already swept of orphaned base copies.
    swept: Mutex<HashSet<PathBuf>>,
    /// Stores given up ([`EditorHost::close_session`]) that may still have a
    /// save in flight.
    abandoned: Mutex<Vec<std::sync::Weak<Store>>>,
    /// What starting Fiji needs from the system ([`fiji_trust`]); tests substitute fakes.
    fiji: Mutex<fiji_trust::FijiEnv>,
    /// One choice of Fiji at a time (it may wait on the person in a dialog).
    fiji_choice: Mutex<()>,
    /// Imports previewed and not yet applied, by store handle ([`fiji`]).
    imports: Mutex<HashMap<u32, fiji::PendingImport>>,
    next_import: AtomicU64,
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
            abandoned: Mutex::default(),
            fiji: Mutex::new(fiji_trust::FijiEnv::system()),
            fiji_choice: Mutex::default(),
            imports: Mutex::default(),
            next_import: AtomicU64::new(1),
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
        // A mask that may never be edited (tracked first: `gate_kind` gave it
        // its reason) before a preview, which may be once opened for real.
        if !store.prepared.editable {
            let reason = store.prepared.view_only_reason.clone();
            return Err(EditorError::ViewOnly(reason.unwrap_or_else(|| "this mask cannot be edited".into())));
        }
        if store.preview() {
            return Err(EditorError::ViewOnly("this image is open as a preview".into()));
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

        let mut prepared = self.0.engine.prepare(req)?;
        if prepared.kind != req.kind {
            // Each kind is its own file: never open one kind's mask as another's.
            return Err(EditorError::Invalid(format!(
                "the engine prepared a {} mask for a {} request",
                prepared.kind.as_str(),
                req.kind.as_str()
            )));
        }
        gate_kind(&mut prepared);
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
            menu_op: AtomicBool::new(false),
        });
        let (mut recovered, mut notice) = (0, None);
        if !req.preview && store.prepared.editable {
            let mut history = store.history();
            (recovered, notice, _) = self.start_journal(&store, &mut history);
        }
        let mut info = store.info();
        (info.recovered_edits, info.journal_notice) = (recovered, notice);
        self.announce_cells(handle, &store.stats)?;

        let unfinished = !store.unfinished_pyramids().is_empty();
        let watched = unfinished.then(|| Arc::downgrade(&store));
        let mut stores = self.stores();
        stores.by_key.insert(key, handle);
        stores.by_handle.insert(handle, store);
        drop(stores);
        if let Some(store) = watched {
            self.watch_pyramids(store);
        }
        if recovered > 0 {
            self.0.wake.notify(); // its autosave is due: the store is findable now
        }
        Ok(info)
    }

    /// Follow the pyramids of `store` still being built: fire [`PYRAMID_EVENT`]
    /// whenever a level becomes readable or the progress moves, until they
    /// are complete, the engine stops building them, or the store is closed.
    fn watch_pyramids(&self, store: std::sync::Weak<Store>) {
        let (engine, events) = (Arc::clone(&self.0.engine), Arc::clone(&self.0.events));
        let spawned = std::thread::Builder::new().name("editor pyramid watch".into()).spawn(move || {
            let mut last: Option<serde_json::Value> = None;
            loop {
                std::thread::sleep(PYRAMID_POLL);
                let Some(store) = store.upgrade() else { return };
                if store.closed.load(Ordering::SeqCst) {
                    return;
                }
                let ready_from = store.pyramid_ready_from();
                let dirs: Vec<PathBuf> = store.channels.iter().map(|p| p.dir.clone()).collect();
                let files_complete = ready_from.iter().all(|&r| r == 0);
                let (mut done, mut total, mut error) = (0u64, 0u64, None::<String>);
                match engine.pyramid_progress(&dirs) {
                    Ok(progress) => {
                        for p in &progress {
                            done += p.done_bytes;
                            total += p.total_bytes;
                            if let Some(e) = &p.error {
                                error = Some(e.clone());
                            } else if !p.complete && p.cancelled && !files_complete {
                                error = Some("the image's detail stopped loading; open it again to finish".into());
                            }
                        }
                    }
                    // A slow or restarting engine: the levels on disk still say how far it is.
                    Err(_) => {}
                }
                let percent = if files_complete {
                    100
                } else if total > 0 {
                    ((done.min(total) * 100) / total).min(99) as u32
                } else {
                    0
                };
                let payload = serde_json::json!({
                    "handle": store.handle,
                    "ready_from": ready_from,
                    "percent": percent,
                    "complete": files_complete,
                    "error": error,
                });
                if last.as_ref() != Some(&payload) {
                    events(PYRAMID_EVENT, payload.clone());
                    last = Some(payload);
                }
                if files_complete || error.is_some() {
                    return;
                }
            }
        });
        if let Err(e) = spawned {
            eprintln!("[CellQuant] could not follow the image pyramid build: {e}");
        }
    }

    /// `store` is gone: stop building its pyramids that are not complete,
    /// unless another open store shows the same image. In the background,
    /// so closing never waits for the engine.
    fn cancel_unfinished_pyramids(&self, store: &Arc<Store>) {
        let mut dirs = store.unfinished_pyramids();
        if dirs.is_empty() {
            return;
        }
        let in_use: HashSet<PathBuf> = self
            .stores()
            .by_handle
            .values()
            .filter(|s| !Arc::ptr_eq(s, store) && !s.closed.load(Ordering::SeqCst))
            .flat_map(|s| s.channels.iter().map(|p| p.dir.clone()).collect::<Vec<_>>())
            .collect();
        dirs.retain(|d| !in_use.contains(d));
        if dirs.is_empty() {
            return;
        }
        let engine = Arc::clone(&self.0.engine);
        let _ = std::thread::Builder::new().name("editor pyramid cancel".into()).spawn(move || {
            if let Err(e) = engine.cancel_pyramids(&dirs) {
                eprintln!("[CellQuant] could not stop building the closed image's pyramids: {e}");
            }
        });
    }

    /// Open the journal of an editable store that has just become a full
    /// (non-preview) store, replaying the edits it holds. Under the store's
    /// history lock. Returns the edits replayed, the notice for the person,
    /// and whether the cell index was rebuilt (it reads a copy of the base).
    fn start_journal(&self, store: &Arc<Store>, history: &mut History) -> (u32, Option<String>, bool) {
        if let Some(jp) = &store.prepared.journal_path {
            self.take_over_journal(store, &journal::journal_file(jp, &store.prepared.login));
        }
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
        self.0.histories.lock().unwrap_or_else(|e| e.into_inner()).open(key, base)
    }

    /// The store of `key` is gone: its history is kept for a reopen only
    /// while it fits ([`HistoryCache::close`]). Not if the key was opened again meanwhile.
    fn retire_history(&self, key: &StoreKey) {
        if self.stores().by_key.contains_key(key) {
            return;
        }
        self.0.histories.lock().unwrap_or_else(|e| e.into_inner()).close(key);
    }

    /// Apply an edit ([`EditOp`]). Refuses a store that may not be edited
    /// before touching anything, then waits for the cell index (new ids are
    /// above its exact `max_id`).
    pub fn edit(&self, handle: u32, op: &EditOp) -> Result<EditResult, EditorError> {
        self.edit_with(handle, EditKind::Apply, Gate::Edit, |store, history| {
            ops::edit(store, history, op, &self.0.next_edit).map(|e| (e.result, e.segment))
        })
    }

    /// Run a Mask-menu operation on the whole mask and apply its result as
    /// ONE undoable, journalled edit (one change per tile).
    ///
    /// In order: a store that may not be edited is refused (`ViewOnly`), then
    /// a second operation on the image (`Invalid`); the cell scan is waited
    /// for; the store is saved so the engine computes from exactly what the
    /// person sees (a failed save, or a store in conflict, refuses the
    /// operation); the engine runs the op on the committed mask and stages the
    /// result; the staged file is checked ([`check_staged`], then its header
    /// and size against the store) and diffed into the labels under the
    /// history lock, where the store must still be exactly what was committed
    /// (an edit made meanwhile refuses the result). The staged file is
    /// deleted on every path. A result equal to the labels changes nothing
    /// and adds no undo entry (`edit_id` 0 with a message).
    pub fn run_op(&self, handle: u32, op: &MenuOp) -> Result<EditResult, EditorError> {
        // The gate's steps in its order: view-only (tracked first), an
        // operation already running, then a conflict (below: the save before
        // the engine is asked reports it, so the engine never computes from
        // a mask the person's edits are not in).
        let store = self.editable_store(handle)?;
        op.validate()?;
        let _running = MenuOpGuard::start(&store.menu_op)?;
        store.stats.wait_ready()?;
        let nothing = |message: String| -> Result<EditResult, EditorError> {
            let history = store.history();
            Ok(ops::unchanged_result(&store, &history, Some(message)))
        };

        // The cells to act on: the selected ones that exist. A selection with
        // none of them left must not become "every cell".
        let mut ids = op.cell_ids.clone();
        ids.sort_unstable();
        ids.dedup();
        if !ids.is_empty() {
            ids.retain(|&id| store.stats.get(id).is_some());
            if ids.is_empty() {
                return nothing(format!("{}: none of the selected cells is in this image", op.name()));
            }
        } else if store.stats.max_id() == 0 {
            return nothing(format!("{}: there are no cells in this image", op.name()));
        }

        self.save_store(&store, false)?;
        let Some(base) = store.labels.fingerprint() else {
            return nothing(format!("{}: this image has no saved mask yet", op.name()));
        };
        let (session_id, condition, base_name, kind) = store.key.clone();
        let staged = self.0.engine.op(&engine_api::OpRequest {
            session_id,
            condition,
            base_name,
            kind,
            op: op.op,
            cell_ids: ids.clone(),
            iterations: op.iterations,
            sigma: op.sigma,
            max_hole_size: op.max_hole_size,
            min_size: op.min_size,
            fingerprint: base,
        })?;
        let staged_dir = &store.prepared.staged_dir;
        // Declared before `mask`, so the file is closed before it is deleted.
        let _cleanup = StagedFile::claim(&staged.staged_path, staged_dir);
        let path = check_staged(&staged.staged_path, staged_dir)?;
        let mask = ops::open_staged(&path, store.labels.width(), store.labels.height())?;
        let (label, empty) = (op.label(&ids), format!("{} changed nothing", op.name()));
        self.edit_with(handle, EditKind::Apply, Gate::OwnMenuOp, |store, history| {
            ops::apply_staged(store, history, &mask, Some(base), label, &empty, &self.0.next_edit).map(|e| (e.result, e.segment))
        })
    }

    /// Undo the image's last edit (`edit_id` 0 when there is none).
    pub fn undo(&self, handle: u32) -> Result<EditResult, EditorError> {
        self.edit_with(handle, EditKind::Undo, Gate::Edit, |store, history| ops::undo(store, history, &self.0.next_edit).map(|r| (r, None)))
    }

    /// Redo the image's last undone edit (`edit_id` 0 when there is none).
    pub fn redo(&self, handle: u32) -> Result<EditResult, EditorError> {
        self.edit_with(handle, EditKind::Redo, Gate::Edit, |store, history| ops::redo(store, history, &self.0.next_edit).map(|r| (r, None)))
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
                // The stroke stays applied; it is not yet safe from a crash.
                self.journal_failed(&store, &journal, &e);
                return Err(EditorError::Io(format!(
                    "The stroke is applied but not yet protected against a crash: {}",
                    save::message_of(&e)
                )));
            }
        }
        Ok(())
    }

    /// The one gate of every editing action (edit, undo, redo, "Undo
    /// recovered edits", a menu op's result), in this order (the first that
    /// applies is the reason given): a tracked mask is view-only
    /// ([`TRACKED_VIEW_ONLY`]); any other view-only store (a preview, or the
    /// engine's reason); a Mask-menu operation is running on the image
    /// ([`OP_RUNNING`]; not for that operation's own result); a save
    /// conflict waits for the person ([`IN_CONFLICT`]). The webview refuses in
    /// the same order before asking. An edit that passed the gate just before
    /// an operation started is caught when the operation's result is applied
    /// (the image changed while it ran).
    fn edit_gate(&self, handle: u32, gate: Gate) -> Result<Arc<Store>, EditorError> {
        let store = self.editable_store(handle)?;
        if gate == Gate::Edit && store.menu_op.load(Ordering::SeqCst) {
            return Err(EditorError::Invalid(OP_RUNNING.into()));
        }
        if store.slot().in_conflict() {
            return Err(EditorError::ViewOnly(IN_CONFLICT.into()));
        }
        Ok(store)
    }

    fn edit_with(
        &self,
        handle: u32,
        kind: EditKind,
        gate: Gate,
        run: impl FnOnce(&Store, &mut History) -> Result<(EditResult, Option<Vec<history::TileDiff>>), EditorError>,
    ) -> Result<EditResult, EditorError> {
        let store = self.edit_gate(handle, gate)?;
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
        let (mut result, segment) = run(&store, &mut history)?;
        if let Some(note) = history.take_trim_note() {
            result.meta.message = Some(match result.meta.message.take() {
                Some(m) => format!("{m}. {note}"),
                None => note.to_string(),
            });
        }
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
        let live = journal::Live::new(store, history);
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
        if let Err(e) = journal.append_live(edit_id, kind, diffs, &live) {
            self.journal_failed(store, &journal, &e);
        }
    }

    /// Tell the webview, once per journal (again once it works again), that
    /// it stopped working. `until_saved`: only because the unsaved edits no
    /// longer fit it; the next save protects them again.
    pub(crate) fn journal_failed(&self, store: &Store, journal: &journal::Journal, e: &EditorError) {
        if !journal.reported.swap(true, Ordering::SeqCst) {
            let until_saved = journal.unprotected() && journal.failure().is_none();
            let why = if until_saved { journal::UNPROTECTED.to_string() } else { save::message_of(e) };
            let message = format!("Edits to this image are not protected against a crash: {why}");
            eprintln!("editor: {message}");
            let payload = serde_json::json!({ "handle": store.handle, "message": message, "until_saved": until_saved });
            (self.0.events)(journal::JOURNAL_EVENT, payload);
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
        drop(stores);
        self.retire_history(&store.key);
        self.cancel_unfinished_pyramids(store);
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

    /// The session `session_id` was left (another opened, or none): give up
    /// every store of it now, saved or not, even one opened since this was
    /// asked for elsewhere. Each journal is synced first and then left on
    /// disk as it is, with the base copies it keeps: the next open of the
    /// image (in any session) recovers what was not saved. No save runs, and
    /// a save of such a store still in flight changes no journal when it ends.
    pub fn close_session(&self, session_id: &str) {
        let stores: Vec<Arc<Store>> = self.stores().by_handle.values().filter(|s| s.key.0 == session_id).cloned().collect();
        for store in stores {
            self.abandon(&store);
        }
    }

    /// Give `store` up: closed for good and removed, its journal synced and
    /// detached (never written, renamed or deleted through it again).
    fn abandon(&self, store: &Arc<Store>) {
        {
            let _history = store.history();
            store.closed.store(true, Ordering::SeqCst);
            store.stats.cancel();
            store.end_stroke();
            if let Some(journal) = store.journal.lock().unwrap_or_else(|e| e.into_inner()).take() {
                let _ = journal.sync();
                journal.abandon();
            }
        }
        let mut stores = self.stores();
        if stores.by_handle.get(&store.handle).is_some_and(|s| Arc::ptr_eq(s, store)) {
            stores.by_handle.remove(&store.handle);
        }
        if stores.by_key.get(&store.key) == Some(&store.handle) {
            stores.by_key.remove(&store.key);
        }
        drop(stores);
        self.retire_history(&store.key);
        self.cancel_unfinished_pyramids(store);
        let mut abandoned = self.0.abandoned.lock().unwrap_or_else(|e| e.into_inner());
        abandoned.retain(|w| w.strong_count() > 0);
        abandoned.push(Arc::downgrade(store));
    }

    /// `store` is about to open its journal file at `path`: another store
    /// with that file (the same image under the session being left, still
    /// open or given up with a save in flight) gives it up, and its save in
    /// flight, if any, ends first, so the file read is the one it left.
    fn take_over_journal(&self, store: &Arc<Store>, path: &Path) {
        // Only another session's store: within a session one key is one store.
        let same = |s: &Arc<Store>| {
            !Arc::ptr_eq(s, store)
                && s.key.0 != store.key.0
                && s.prepared.journal_path.as_deref().is_some_and(|jp| journal::journal_file(jp, &s.prepared.login) == path)
        };
        let live: Vec<Arc<Store>> =
            self.stores().by_handle.values().filter(|s| same(s) && s.journal().is_some()).cloned().collect();
        for other in &live {
            self.abandon(other);
        }
        let given_up: Vec<Arc<Store>> =
            self.0.abandoned.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).filter(same).collect();
        for other in given_up {
            // A commit cannot start on a closed store; one already running holds this.
            drop(other.save_lock.lock().unwrap_or_else(|e| e.into_inner()));
        }
    }

    /// "Undo recovered edits": take back, as one step, every user action
    /// the journal replayed when the image was opened. Possible until the
    /// person's next edit (an undo or redo counts); then normal undo
    /// applies. The reversal is one history entry on top of the recovered
    /// ones (so undo brings them back), journalled as one record, and saved
    /// like any edit. Returns how many actions were taken back.
    pub fn undo_recovery(&self, handle: u32) -> Result<u32, EditorError> {
        let store = self.edit_gate(handle, Gate::Edit)?;
        store.stats.wait_ready()?;
        let mut history = store.history();
        if store.closed.load(Ordering::SeqCst) {
            return Err(EditorError::NotFound(format!("editor store {handle} was closed")));
        }
        let nothing = || EditorError::Invalid(journal::NOTHING_RECOVERED.into());
        let journal = store.journal().ok_or_else(nothing)?;
        let batch = store.batch.lock().unwrap_or_else(|e| e.into_inner());
        let (count, records, onto_mask) = journal.take_recovered().ok_or_else(nothing)?;
        let tiles: std::collections::BTreeSet<(u32, u32)> = records.iter().flat_map(|(_, d)| d.iter().map(|d| (d.tx, d.ty))).collect();
        let mut before = Vec::with_capacity(tiles.len());
        for &(tx, ty) in &tiles {
            match store.labels.tile(0, tx, ty) {
                Ok(tile) => before.push(((tx, ty), journal::interior(&tile), tile.w as u32)),
                Err(e) => {
                    journal.set_recovered(Some((count, records, onto_mask)));
                    return Err(e);
                }
            }
        }
        let entry = |diffs: &Vec<history::TileDiff>| history::HistoryEntry::new(String::new(), diffs.clone());
        // Last first, each checked as an undo is; an undo record is taken back by redoing it.
        for (i, (kind, diffs)) in records.iter().enumerate().rev() {
            if let Err(e) = ops::replay_entry(&store, &entry(diffs), *kind != EditKind::Undo) {
                for (kind, diffs) in &records[i + 1..] {
                    let _ = ops::replay_entry(&store, &entry(diffs), *kind == EditKind::Undo);
                }
                journal.set_recovered(Some((count, records, onto_mask)));
                return Err(e);
            }
        }
        let mut diffs = Vec::new();
        for ((tx, ty), old, w) in before {
            let now = journal::interior(&*store.labels.tile(0, tx, ty)?);
            diffs.extend(journal::tile_change(tx, ty, w, &old, &now));
        }
        store.end_stroke();
        // The labels are the mask file again only if nothing was saved since
        // the recovery (a save would have put the recovered edits in the file)
        // and no save is under way.
        let back_to_file = onto_mask && !history.knows_saved_state() && store.in_flight.load(Ordering::SeqCst) == 0;
        if !diffs.is_empty() {
            history.push(history::HistoryEntry::new("Undo recovered edits".into(), diffs));
            let edit_id = self.0.next_edit.fetch_add(1, Ordering::SeqCst);
            self.journal_edit(&store, &history, EditKind::Apply, edit_id, None);
        }
        if back_to_file {
            // Every recovered action is taken back and they were replayed onto
            // the mask file itself: the labels are that file again. Nothing to
            // save (a save would mark the image hand-edited and its results
            // stale for no change), and the journal starts afresh, as after a
            // discard; the history keeps the step, so the person can redo it.
            let point = history.save_point();
            history.mark_saved_at(point, store.labels.fingerprint());
            if let Err(e) = journal.reset(store.labels.fingerprint()) {
                self.journal_failed(&store, &journal, &e);
            }
        }
        drop(batch);
        self.after_edit(&store, history.is_dirty());
        Ok(count)
    }

    pub fn mem_stats(&self) -> MemStats {
        let open_stores = self.stores().by_handle.len() as u32;
        let budget = &self.0.budget;
        MemStats {
            label_bytes: budget.label_bytes(),
            dirty_bytes: budget.dirty_bytes(),
            cap_bytes: budget.cap_bytes(),
            open_stores,
            history_bytes: self.0.histories.lock().unwrap_or_else(|e| e.into_inner()).bytes() as u64,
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
    // The file itself, not what a link at that name points to: a link or a
    // junction in the staged folder is never read.
    let own = std::fs::symlink_metadata(path).map_err(|_| refuse("does not exist"))?;
    if own.file_type().is_symlink() || !own.is_file() || is_reparse_point(&own) {
        return Err(refuse("is a link, not a file"));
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

/// A symbolic link, junction or other reparse point (Windows).
pub(crate) fn is_reparse_point(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
    meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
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

/// Run a Mask-menu operation on the whole image ([`EditorHost::run_op`]).
/// Takes as long as the engine does; the webview keeps panning meanwhile.
#[tauri::command]
pub async fn editor_run_op(
    host: State<'_, EditorHost>,
    handle: u32,
    req: MenuOp,
) -> Result<tauri::ipc::Response, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.run_op(handle, &req).map(|r| r.encode())).await.map(tauri::ipc::Response::new)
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

/// The session `session_id` was left: give up its stores, saved or not
/// (their journals keep what is unsaved). Call after the flush.
#[tauri::command]
pub async fn editor_close_session(host: State<'_, EditorHost>, session_id: String) -> Result<(), EditorError> {
    let host = host.inner().clone();
    blocking(move || {
        host.close_session(&session_id);
        Ok(())
    })
    .await
}

/// "Undo recovered edits": every edit recovered at the open, taken back in one step.
#[tauri::command]
pub async fn editor_undo_recovery(host: State<'_, EditorHost>, handle: u32) -> Result<u32, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.undo_recovery(handle)).await
}

/// What importing an ImageJ `.roi` or RoiSet `.zip` as `mode` (`"replace"`
/// or `"add"`) would do, before anything is applied
/// ([`EditorHost::preview_import`]); the path is checked in Rust.
#[tauri::command]
pub async fn editor_preview_import(
    host: State<'_, EditorHost>,
    handle: u32,
    path: String,
    mode: String,
) -> Result<fiji::ImportPreview, EditorError> {
    let host = host.inner().clone();
    blocking(move || {
        let mode = fiji::ImportMode::parse(&mode)?;
        host.preview_import(handle, &path, mode)
    })
    .await
}

/// Apply the import previewed as `token` as one undoable edit ([`EditorHost::apply_import`]).
#[tauri::command]
pub async fn editor_import_rois(host: State<'_, EditorHost>, handle: u32, token: u64) -> Result<tauri::ipc::Response, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.apply_import(handle, token).map(|r| r.encode())).await.map(tauri::ipc::Response::new)
}

/// Open the image with its RoiSet in Fiji ([`EditorHost::open_in_fiji`]).
/// Takes no program path: Fiji is only ever the program kept by
/// [`editor_choose_fiji`] or found in a well-known install folder.
#[tauri::command]
pub async fn editor_open_in_fiji(host: State<'_, EditorHost>, handle: u32) -> Result<(), EditorError> {
    let host = host.inner().clone();
    blocking(move || host.open_in_fiji(handle)).await
}

/// Choose Fiji's program in the native dialog, opened by Rust
/// ([`EditorHost::choose_fiji`]); `null` when cancelled.
#[tauri::command]
pub async fn editor_choose_fiji(host: State<'_, EditorHost>) -> Result<Option<fiji::FijiStatus>, EditorError> {
    let host = host.inner().clone();
    blocking(move || host.choose_fiji()).await
}

/// The kept choice of Fiji ([`EditorHost::fiji_status`]).
#[tauri::command]
pub async fn editor_fiji_status(host: State<'_, EditorHost>) -> Result<fiji::FijiStatus, EditorError> {
    let host = host.inner().clone();
    blocking(move || Ok(host.fiji_status())).await
}

#[tauri::command]
pub fn editor_mem_stats(host: State<'_, EditorHost>) -> MemStats {
    host.mem_stats()
}

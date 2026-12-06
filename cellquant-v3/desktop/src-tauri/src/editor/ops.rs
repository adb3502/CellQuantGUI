//! Edits of the label image: delete and merge, undo and redo.
//!
//! Every edit, undo and redo is a list of level-0 tile changes (a rectangle
//! of a tile with its old and new values) that [`apply`] writes into the
//! store. Applying keeps everything derived from the labels exact: the cell
//! index (area, bbox, `max_id`), the aprons of resident neighbour tiles, and
//! which coarser tiles are out of date. It returns the changed rectangles as
//! patches for the webview's textures, including the 1-pixel strips of the
//! neighbours' aprons when a changed pixel lies on a tile edge.
//!
//! Operations visit only the tiles under the target cells' bounding boxes
//! (from the cell index) and never scan the whole image.
//!
//! Coordinates are `x` = column, `y` = row, row 0 at the top; Python's
//! `mask_utils` is `(row, col)`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::history::{History, HistoryEntry, TileDiff};
use super::labels::LabelTile;
use super::npy::{self, NpyHeader};
use super::protocol::{self, LabelPatch};
use super::pyramid::{PixelType, Pyramid, TileData, TILE};
use super::raster::{self, Region};
use super::stats::CellStat;
use super::{rle, CellStatIdx, EditorError, Store};

/// An edit the webview asks for: `{"op": "delete", "ids": [...]}`. Points
/// are image coordinates `[x, y]` (level-0 pixels, a pixel's centre at its
/// integer coordinates).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum EditOp {
    /// Set every pixel of these cells to 0 (`mask_utils.remove_cell`, for each id).
    Delete { ids: Vec<u32> },
    /// Relabel these cells to the smallest of the ids (`mask_utils.merge_cells`).
    /// Fewer than 2 ids is a no-op.
    Merge { ids: Vec<u32> },
    /// Draw a cell: the polygon's pixels (`skimage.draw.polygon`) that are
    /// background get a new id, `max_id + 1` (`mask_utils.add_cell` without
    /// overwriting).
    AddPolygon { points: Vec<[f32; 2]> },
    /// One segment of a brush or eraser stroke. Segments with the same
    /// `stroke_id`, one after another, are one undo entry;
    /// `editor_end_stroke` closes the stroke.
    Brush {
        stroke_id: u32,
        points: Vec<[f32; 2]>,
        radius: f32,
        /// Paint: this id (the single selected cell). Erase: only this id.
        #[serde(default)]
        label: Option<u32>,
        #[serde(default)]
        erase: bool,
        /// Paint over other cells too.
        #[serde(default)]
        overwrite: bool,
    },
    /// Cut the cells the polyline separates ([`raster::split`]).
    Split { points: Vec<[f32; 2]> },
    /// Grow the cells by one pixel (the engine's selected-cell `dilate`, one iteration).
    Grow { ids: Vec<u32> },
    /// Shrink the cells by one pixel (the engine's selected-cell `erode`, one iteration).
    Shrink { ids: Vec<u32> },
    /// The wand: a new cell from the background pixels connected to the
    /// click whose value on `channel`'s level-0 plane is within
    /// `value · threshold` of the click's (`mask_utils.add_cell_from_click`).
    FloodAdd {
        x: u32,
        y: u32,
        #[serde(default = "default_threshold")]
        threshold: f32,
        #[serde(default)]
        channel: u8,
    },
}

fn default_threshold() -> f32 {
    0.3
}

/// The widest brush or eraser, in image pixels.
pub const MAX_BRUSH_RADIUS: f32 = 200.0;
/// Most points one brush segment may carry (the webview sends a few per frame).
pub const MAX_SEGMENT_POINTS: usize = 1_000;
/// Most points of a drawn cell or a split line.
pub const MAX_SHAPE_POINTS: usize = 20_000;
/// The largest id an edit makes: what the journal accepts (`i32::MAX`, the
/// widest type segmentation writes).
pub const MAX_NEW_ID: u32 = super::journal::MAX_LABEL;

/// The brush stroke whose segments are going into one undo entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OpenStroke {
    stroke_id: u32,
    erase: bool,
    /// Paint: the id painted. Erase: the only id erased (`None`: any).
    label: Option<u32>,
    /// The serial of the history entry the stroke made, once it changed a pixel.
    serial: Option<u64>,
}

impl OpenStroke {
    pub(crate) fn stroke_id(&self) -> u32 {
        self.stroke_id
    }

    /// The serial of the history entry the stroke is growing, once it has one.
    pub(crate) fn serial(&self) -> Option<u64> {
        self.serial
    }
}

/// The JSON part of an edit result (see [`protocol::encode_edit_result`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EditMeta {
    /// Unique per app run; 0 when nothing changed (an empty undo or redo, a no-op edit).
    pub edit_id: u64,
    /// What was done or undone ("Delete cell 12"); empty when nothing changed.
    pub label: String,
    /// Cells whose area or bbox changed, with their (possibly new) display index.
    pub changed: Vec<CellStatIdx>,
    /// Ids no longer in the mask.
    pub removed: Vec<u32>,
    /// `(index, id)` pairs first assigned by this result (used by its patches or `changed`).
    pub new_indices: Vec<(u32, u32)>,
    pub max_id: u32,
    /// The store holds edits the file does not.
    pub dirty: bool,
    /// Coarser-level tiles `(level, tx, ty)` whose samples changed: the webview drops and refetches them.
    pub coarse_invalid: Vec<(u8, u32, u32)>,
    /// For the person: why nothing changed (`edit_id` 0), or a note on an
    /// edit that was made ("Region was larger than 4096 px and was cut off").
    pub message: Option<String>,
    /// The edit changed too much for `patches` to carry it (a whole-image
    /// menu operation): there are none, and the webview refetches the labels.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub resync: bool,
}

/// What `editor_edit`, `editor_undo` and `editor_redo` return.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditResult {
    pub meta: EditMeta,
    /// Level-0 label tile rectangles, in apron coordinates, as dense indices.
    pub patches: Vec<LabelPatch>,
}

impl EditResult {
    /// The binary message (see [`protocol::encode_edit_result`]).
    pub fn encode(&self) -> Vec<u8> {
        let json = serde_json::to_vec(&self.meta).expect("an edit result serialises");
        protocol::encode_edit_result(&json, &self.patches)
    }
}

/// One changed rectangle of level-0 tile (tx, ty): `[x, x + w) × [y, y + h)`
/// in the tile's own pixels, its values before and after, row-major.
struct TileChange {
    tx: u32,
    ty: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    old: Vec<u32>,
    new: Vec<u32>,
}

impl TileChange {
    /// The rectangle in level-0 image pixels: `(x0, y0, x1, y1)`, exclusive.
    fn global(&self) -> (u32, u32, u32, u32) {
        let (x0, y0) = (self.tx * TILE + self.x, self.ty * TILE + self.y);
        (x0, y0, x0 + self.w, y0 + self.h)
    }
}

/// What [`edit`] did: the result, and what the journal records for it.
pub(crate) struct Edited {
    pub result: EditResult,
    /// A brush segment that extended the history's last entry: its own
    /// diffs, journalled as a continuation of that entry. `None`: the
    /// history's last entry is the whole edit.
    pub segment: Option<Vec<TileDiff>>,
}

/// What an op will change, before anything is written.
enum Plan {
    /// Nothing to do, and why.
    Nothing(String),
    Edit {
        changes: Vec<(TileChange, Arc<LabelTile>)>,
        label: String,
        /// Said to the person with the result.
        note: Option<String>,
        /// The message when the op turns out to change no pixel.
        empty: &'static str,
    },
}

/// Run an edit on a store whose cell index is ready, with its history and
/// tile-batch locks held by the caller. Any edit but a brush segment of the
/// open stroke ends that stroke.
pub(crate) fn edit(store: &Store, history: &mut History, op: &EditOp, edit_ids: &AtomicU64) -> Result<Edited, EditorError> {
    if let EditOp::Brush { stroke_id, points, radius, label, erase, overwrite } = op {
        let segment = Segment { stroke_id: *stroke_id, points, radius: *radius, label: *label, erase: *erase, overwrite: *overwrite };
        return brush(store, history, &segment, edit_ids);
    }
    store.end_stroke();
    let result = match plan(store, op)? {
        Plan::Nothing(message) => nothing(store, history, &message),
        Plan::Edit { changes, empty, .. } if changes.is_empty() => nothing(store, history, empty),
        Plan::Edit { changes, label, note, .. } => {
            let mut applied = apply(store, changes)?;
            history.push(applied.entry(label.clone()));
            let mut result = applied.finish(store, history, edit_ids, label);
            result.meta.message = note;
            result
        }
    };
    Ok(Edited { result, segment: None })
}

/// The changes `op` (not a brush segment) makes. Reads tiles, writes nothing.
fn plan(store: &Store, op: &EditOp) -> Result<Plan, EditorError> {
    let (width, height) = (store.labels.width(), store.labels.height());
    let edit = |changes, label: String, empty| Ok(Plan::Edit { changes, label, note: None, empty });
    match op {
        EditOp::Delete { ids } => {
            let present: BTreeSet<u32> = ids.iter().copied().filter(|&id| id != 0 && store.stats.get(id).is_some()).collect();
            if present.is_empty() {
                return Ok(Plan::Nothing("No cell to delete".into()));
            }
            let label = match present.len() {
                1 => format!("Delete cell {}", present.first().unwrap()),
                n => format!("Delete {n} cells"),
            };
            let map: BTreeMap<u32, u32> = present.into_iter().map(|id| (id, 0)).collect();
            edit(relabel(store, &map)?, label, "Nothing to change")
        }
        EditOp::Merge { ids } => {
            if ids.len() < 2 {
                return Ok(Plan::Nothing("Select at least two cells to merge".into()));
            }
            let target = *ids.iter().min().unwrap();
            let distinct: BTreeSet<u32> = ids.iter().copied().collect();
            let map: BTreeMap<u32, u32> = distinct.iter().filter(|&&id| id != target).map(|&id| (id, target)).collect();
            edit(relabel(store, &map)?, format!("Merge {} cells into cell {target}", distinct.len()), "Nothing to change")
        }
        EditOp::AddPolygon { points } => {
            check_points(points, MAX_SHAPE_POINTS, "a drawn cell")?;
            if points.len() < 3 {
                return Ok(Plan::Nothing("Draw at least three points".into()));
            }
            let spans = raster::polygon_spans(points, width, height);
            let Some(bbox) = raster::spans_bbox(&spans) else {
                return Ok(Plan::Nothing("The shape has no pixels in the image".into()));
            };
            let Some(id) = new_id(store) else { return Ok(Plan::Nothing(NO_FREE_ID.into())) };
            let changes = over_tiles(store, bbox, |r| {
                raster::fill_background(r, &spans, id);
            })?;
            edit(changes, format!("Draw cell {id}"), "The shape lies on other cells only")
        }
        EditOp::Split { points } => split(store, points),
        EditOp::Grow { ids } => grow_shrink(store, ids, true),
        EditOp::Shrink { ids } => grow_shrink(store, ids, false),
        EditOp::FloodAdd { x, y, threshold, channel } => flood_add(store, *x, *y, *threshold, *channel),
        EditOp::Brush { .. } => unreachable!("brush segments are run by `brush`"),
    }
}

/// "The mask has no free cell id left".
const NO_FREE_ID: &str = "The mask has no free cell id left";

/// The id a new cell gets: `max_id + 1`, if it is at most [`MAX_NEW_ID`].
fn new_id(store: &Store) -> Option<u32> {
    store.stats.max_id().checked_add(1).filter(|&id| id <= MAX_NEW_ID)
}

/// Points are finite and at most `max` of them.
fn check_points(points: &[[f32; 2]], max: usize, what: &str) -> Result<(), EditorError> {
    if points.len() > max {
        return Err(EditorError::Invalid(format!("{what} of more than {max} points")));
    }
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err(EditorError::Invalid(format!("{what} with a point that is not a number")));
    }
    Ok(())
}

/// Level-0 tiles read during one op, each once (before anything is written).
struct Tiles<'a> {
    store: &'a Store,
    read: BTreeMap<(u32, u32), Arc<LabelTile>>,
}

impl<'a> Tiles<'a> {
    fn new(store: &'a Store) -> Self {
        Tiles { store, read: BTreeMap::new() }
    }

    fn get(&mut self, tx: u32, ty: u32) -> Result<Arc<LabelTile>, EditorError> {
        if let Some(t) = self.read.get(&(tx, ty)) {
            return Ok(Arc::clone(t));
        }
        let t = self.store.labels.tile(0, tx, ty)?;
        self.read.insert((tx, ty), Arc::clone(&t));
        Ok(t)
    }

    /// The label at image pixel `(x, y)` (inside the image).
    fn value(&mut self, x: u32, y: u32) -> Result<u32, EditorError> {
        let t = self.get(x / TILE, y / TILE)?;
        let stride = t.w as usize + 2;
        Ok(t.ids[(y % TILE + 1) as usize * stride + (x % TILE + 1) as usize])
    }
}

impl From<raster::TileRect> for TileChange {
    fn from(r: raster::TileRect) -> Self {
        TileChange { tx: r.tx, ty: r.ty, x: r.x, y: r.y, w: r.w, h: r.h, old: r.old, new: r.new }
    }
}

/// Run `f` on the labels of `bbox` one level-0 tile at a time (a region per
/// tile, so memory stays at one tile however large `bbox` is), and collect
/// the changes: at most one per tile.
fn over_tiles(store: &Store, bbox: [u32; 4], mut f: impl FnMut(&mut Region)) -> Result<Vec<(TileChange, Arc<LabelTile>)>, EditorError> {
    let mut out = Vec::new();
    for ((tx, ty), [x0, y0, x1, y1]) in tiles_of(bbox) {
        let tile = store.labels.tile(0, tx, ty)?;
        let (ox, oy) = (tx * TILE, ty * TILE);
        let mut region = Region::new([ox + x0, oy + y0, ox + x1, oy + y1]);
        region.copy_from_tile(tx, ty, tile.w.into(), tile.h.into(), &tile.ids);
        let before = region.ids.clone();
        f(&mut region);
        for r in region.tile_changes(&before) {
            out.push((r.into(), Arc::clone(&tile)));
        }
    }
    Ok(out)
}

/// Undo the last edit.
pub(crate) fn undo(store: &Store, history: &mut History, edit_ids: &AtomicU64) -> Result<EditResult, EditorError> {
    store.end_stroke();
    let Some(entry) = history.pop_undo() else {
        let message = history.nothing_to_undo();
        return Ok(nothing(store, history, message));
    };
    match replay(store, &entry, true) {
        Ok(mut applied) => {
            let label = entry.label.clone();
            history.undone(entry);
            Ok(applied.finish(store, history, edit_ids, label))
        }
        Err(e) => {
            history.push_back_undo(entry);
            Err(e)
        }
    }
}

/// Redo the last undone edit.
pub(crate) fn redo(store: &Store, history: &mut History, edit_ids: &AtomicU64) -> Result<EditResult, EditorError> {
    store.end_stroke();
    let Some(entry) = history.pop_redo() else { return Ok(nothing(store, history, "Nothing to redo")) };
    match replay(store, &entry, false) {
        Ok(mut applied) => {
            let label = entry.label.clone();
            history.redone(entry);
            Ok(applied.finish(store, history, edit_ids, label))
        }
        Err(e) => {
            history.push_back_redo(entry);
            Err(e)
        }
    }
}

/// Write a history entry's new values (`undo` false) or old values (`undo`
/// true) into the store, checked against the labels as an undo or redo is
/// (journal replay). The caller holds the history and tile-batch locks.
pub(crate) fn replay_entry(store: &Store, entry: &HistoryEntry, undo: bool) -> Result<(), EditorError> {
    replay(store, entry, undo).map(drop)
}

/// The result when nothing changed.
fn nothing(store: &Store, history: &History, message: &str) -> EditResult {
    unchanged(store, history, Some(message.into()))
}

/// The result when nothing changed, with or without a reason for the person.
pub(crate) fn unchanged_result(store: &Store, history: &History, message: Option<String>) -> EditResult {
    unchanged(store, history, message)
}

fn unchanged(store: &Store, history: &History, message: Option<String>) -> EditResult {
    EditResult {
        meta: EditMeta {
            edit_id: 0,
            label: String::new(),
            changed: Vec::new(),
            removed: Vec::new(),
            new_indices: Vec::new(),
            max_id: store.stats.max_id(),
            dirty: history.is_dirty(),
            coarse_invalid: Vec::new(),
            message,
            resync: false,
        },
        patches: Vec::new(),
    }
}

/// Level-0 tiles `(tx, ty)` that `bbox` (`[x0, y0, x1, y1)`) covers, each with
/// the part of `bbox` in the tile's own pixels.
fn tiles_of(bbox: [u32; 4]) -> impl Iterator<Item = ((u32, u32), [u32; 4])> {
    let [x0, y0, x1, y1] = bbox;
    (y0 / TILE..y1.div_ceil(TILE)).flat_map(move |ty| {
        (x0 / TILE..x1.div_ceil(TILE)).map(move |tx| {
            let (ox, oy) = (tx * TILE, ty * TILE);
            let part = [x0.max(ox) - ox, y0.max(oy) - oy, x1.min(ox + TILE) - ox, y1.min(oy + TILE) - oy];
            ((tx, ty), part)
        })
    })
}

/// The changes that relabel every pixel of each cell `from` in `map` to
/// `map[from]`. Reads only the tiles under those cells' bboxes.
fn relabel(store: &Store, map: &BTreeMap<u32, u32>) -> Result<Vec<(TileChange, Arc<LabelTile>)>, EditorError> {
    let mut parts: BTreeMap<(u32, u32), Vec<[u32; 4]>> = BTreeMap::new();
    for (&from, &to) in map {
        if from == to {
            continue;
        }
        if let Some(cell) = store.stats.get(from) {
            for (tile, part) in tiles_of(cell.bbox) {
                parts.entry(tile).or_default().push(part);
            }
        }
    }
    let lookup = |v: u32| map.get(&v).copied().filter(|&to| to != v);
    let mut changes = Vec::new();
    for ((tx, ty), rects) in parts {
        let tile = store.labels.tile(0, tx, ty)?;
        let stride = tile.w as usize + 2;
        let at = |x: u32, y: u32| (y as usize + 1) * stride + x as usize + 1;
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
        for [rx0, ry0, rx1, ry1] in rects {
            for y in ry0..ry1 {
                let row = &tile.ids[at(rx0, y)..at(rx1, y)];
                for (k, &v) in row.iter().enumerate() {
                    if lookup(v).is_some() {
                        let x = rx0 + k as u32;
                        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
                    }
                }
            }
        }
        if x0 >= x1 {
            continue;
        }
        let (w, h) = (x1 - x0, y1 - y0);
        let mut old = Vec::with_capacity((w * h) as usize);
        for y in y0..y1 {
            old.extend_from_slice(&tile.ids[at(x0, y)..at(x1, y)]);
        }
        let new = old.iter().map(|&v| lookup(v).unwrap_or(v)).collect();
        changes.push((TileChange { tx, ty, x: x0, y: y0, w, h, old, new }, tile));
    }
    Ok(changes)
}

/// The changes that write a history entry's old (`undo`) or new values back.
/// Every tile is read before anything is written, so a failed read changes
/// nothing; and each rectangle must hold exactly the values the entry left
/// there, or the history does not belong to these labels (`Invalid`, and
/// nothing is written).
fn replay(store: &Store, entry: &HistoryEntry, undo: bool) -> Result<Applied, EditorError> {
    let mut changes = Vec::with_capacity(entry.diffs.len());
    for d in &entry.diffs {
        let tile = store.labels.tile(0, d.tx, d.ty)?;
        let (old, new) = if undo { (&d.new, &d.old) } else { (&d.old, &d.new) };
        let change = TileChange {
            tx: d.tx,
            ty: d.ty,
            x: d.x.into(),
            y: d.y.into(),
            w: d.w.into(),
            h: d.h.into(),
            old: rle::decode(old),
            new: rle::decode(new),
        };
        let stride = tile.w as usize + 2;
        let (cx, cw) = (change.x as usize, change.w as usize);
        let matches = change.old.chunks_exact(cw).enumerate().all(|(j, row)| {
            let at = (change.y as usize + j + 1) * stride + cx + 1;
            tile.ids[at..at + cw] == *row
        });
        if !matches {
            return Err(EditorError::Invalid("the undo history does not match the labels".into()));
        }
        changes.push((change, tile));
    }
    apply(store, changes)
}

/// An applied set of changes, before its result is finished.
struct Applied {
    diffs: Vec<TileDiff>,
    patches: Vec<LabelPatch>,
    set: Vec<CellStat>,
    removed: Vec<u32>,
    coarse_invalid: Vec<(u8, u32, u32)>,
}

impl Applied {
    /// The history entry that undoes and redoes these changes.
    fn entry(&mut self, label: String) -> HistoryEntry {
        HistoryEntry::new(label, std::mem::take(&mut self.diffs))
    }

    /// The edit result: dense indices for the changed cells, every index
    /// first assigned by the patches or the cells, and a fresh edit id.
    fn finish(&mut self, store: &Store, history: &History, ids: &AtomicU64, label: String) -> EditResult {
        let mut index = store.index();
        let changed = self
            .set
            .iter()
            .map(|c| CellStatIdx { id: c.id, index: index.index_of(c.id), area: c.area, bbox: c.bbox })
            .collect();
        EditResult {
            meta: EditMeta {
                edit_id: ids.fetch_add(1, Ordering::SeqCst),
                label,
                changed,
                removed: std::mem::take(&mut self.removed),
                new_indices: index.take_new(),
                max_id: store.stats.max_id(),
                dirty: history.is_dirty(),
                coarse_invalid: std::mem::take(&mut self.coarse_invalid),
                message: None,
                resync: false,
            },
            patches: std::mem::take(&mut self.patches),
        }
    }
}

/// Per-id effect of a set of changes on the cell index.
#[derive(Default)]
struct Delta {
    gained: u64,
    lost: u64,
    /// Bbox of the pixels gained, `[x0, y0, x1, y1)`.
    gained_box: Option<[u32; 4]>,
}

fn union(a: Option<[u32; 4]>, b: [u32; 4]) -> [u32; 4] {
    match a {
        None => b,
        Some(a) => [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])],
    }
}

/// Write `changes` into the store and keep everything derived exact. The
/// tiles were read by the caller (each `Arc` is that tile as read; it is
/// passed on so the write is in place). Everything that can fail (reading
/// the tiles a shrinking cell's bbox is recomputed from) happens before the
/// first write, so a failure leaves the store, its cell index and the history
/// as they were.
fn apply(store: &Store, changes: Vec<(TileChange, Arc<LabelTile>)>) -> Result<Applied, EditorError> {
    let labels = &store.labels;
    let (width, height) = (labels.width(), labels.height());

    // The cell index's view of the changes, from the old and new values.
    let mut deltas: BTreeMap<u32, Delta> = BTreeMap::new();
    for (c, _) in &changes {
        let (gx0, gy0, _, _) = c.global();
        for (i, (&o, &n)) in c.old.iter().zip(&c.new).enumerate() {
            if o == n {
                continue;
            }
            if o != 0 {
                deltas.entry(o).or_default().lost += 1;
            }
            if n != 0 {
                let (x, y) = (gx0 + i as u32 % c.w, gy0 + i as u32 / c.w);
                let d = deltas.entry(n).or_default();
                d.gained += 1;
                d.gained_box = Some(union(d.gained_box, [x, y, x + 1, y + 1]));
            }
        }
    }

    // New areas and bboxes; a cell that lost pixels but not all of them gets
    // its bbox recomputed inside its old one, as the labels will be.
    let pending: BTreeMap<(u32, u32), &TileChange> = changes.iter().map(|(c, _)| ((c.tx, c.ty), c)).collect();
    let mut set = Vec::new();
    let mut removed = Vec::new();
    for (id, d) in deltas {
        let before = store.stats.get(id);
        let area = (before.map_or(0, |c| c.area) + d.gained)
            .checked_sub(d.lost)
            .ok_or_else(|| EditorError::Invalid(format!("the cell index does not match the labels at cell {id}")))?;
        if area == 0 {
            if before.is_some() {
                removed.push(id);
            }
            continue;
        }
        let mut bbox = match (before, d.gained_box) {
            (Some(c), gained) => gained.map_or(c.bbox, |g| union(Some(c.bbox), g)),
            (None, Some(g)) => g,
            (None, None) => unreachable!("a new cell gained its pixels"),
        };
        if d.lost > 0 {
            bbox = bbox_within(store, id, bbox, &pending)?.ok_or_else(|| {
                EditorError::Invalid(format!("the cell index does not match the labels at cell {id}"))
            })?;
        }
        set.push(CellStat { id, area, bbox });
    }
    drop(pending);

    // Nothing below fails.
    let mut patches = Vec::new();
    let mut coarse = BTreeSet::new();
    let mut diffs = Vec::with_capacity(changes.len());
    let (cols, rows) = labels.tile_grid(0);
    for (c, tile) in changes {
        // The tile itself: its own pixels, pinned as dirty.
        let (cx, cy, cw) = (c.x as usize, c.y as usize, c.w as usize);
        labels.write(c.tx, c.ty, tile, |t| {
            let stride = t.w as usize + 2;
            for (j, row) in c.new.chunks_exact(cw).enumerate() {
                let at = (cy + j + 1) * stride + cx + 1;
                t.ids[at..at + cw].copy_from_slice(row);
            }
        });

        // Its rectangle as seen by itself and by each neighbour's apron.
        let (gx0, gy0, gx1, gy1) = c.global();
        for nty in c.ty.saturating_sub(1)..=(c.ty + 1).min(rows - 1) {
            for ntx in c.tx.saturating_sub(1)..=(c.tx + 1).min(cols - 1) {
                let (ox, oy) = (ntx * TILE, nty * TILE);
                let (nw, nh) = ((width - ox).min(TILE), (height - oy).min(TILE));
                // The neighbour's apron grid in image pixels: [ox - 1, ox + nw + 1).
                let ix0 = gx0.max(ox.saturating_sub(1));
                let iy0 = gy0.max(oy.saturating_sub(1));
                let ix1 = gx1.min(ox + nw + 1);
                let iy1 = gy1.min(oy + nh + 1);
                if ix0 >= ix1 || iy0 >= iy1 {
                    continue;
                }
                let (pw, ph) = (ix1 - ix0, iy1 - iy0);
                let mut values = Vec::with_capacity((pw * ph) as usize);
                for y in iy0..iy1 {
                    let at = ((y - gy0) * c.w + (ix0 - gx0)) as usize;
                    values.extend_from_slice(&c.new[at..at + pw as usize]);
                }
                // Apron coordinates: image pixel ox - 1 is apron column 0.
                let (ax, ay) = (ix0 + 1 - ox, iy0 + 1 - oy);
                if (ntx, nty) != (c.tx, c.ty) {
                    labels.update_resident(0, ntx, nty, |t| {
                        let stride = t.w as usize + 2;
                        for (j, row) in values.chunks_exact(pw as usize).enumerate() {
                            let at = (ay as usize + j) * stride + ax as usize;
                            t.ids[at..at + pw as usize].copy_from_slice(row);
                        }
                    });
                }
                patches.push(LabelPatch {
                    tx: ntx,
                    ty: nty,
                    x: ax as u16,
                    y: ay as u16,
                    w: pw as u16,
                    h: ph as u16,
                    data: values,
                });
            }
        }

        // Coarser tiles with a sample (own pixel or apron) in the rectangle.
        for level in 1..labels.levels() {
            let step = 1u32 << level;
            let (px0, px1) = (gx0.div_ceil(step), gx1.div_ceil(step));
            let (py0, py1) = (gy0.div_ceil(step), gy1.div_ceil(step));
            if px0 >= px1 || py0 >= py1 {
                continue;
            }
            let (lcols, lrows) = labels.tile_grid(level);
            for ty in py0.saturating_sub(1) / TILE..=(py1 / TILE).min(lrows - 1) {
                for tx in px0.saturating_sub(1) / TILE..=(px1 / TILE).min(lcols - 1) {
                    coarse.insert((level, tx, ty));
                }
            }
        }

        diffs.push(TileDiff {
            tx: c.tx,
            ty: c.ty,
            x: c.x as u16,
            y: c.y as u16,
            w: c.w as u16,
            h: c.h as u16,
            old: rle::encode(&c.old),
            new: rle::encode(&c.new),
        });
    }
    for &(level, tx, ty) in &coarse {
        labels.invalidate(level, tx, ty);
    }
    store.stats.update(&set, &removed);

    // Patch order is the change order; the webview applies them in order.
    let mut index = store.index();
    let mut dense = Vec::new();
    for p in &mut patches {
        index.map_into(&p.data, &mut dense);
        std::mem::swap(&mut p.data, &mut dense);
    }
    drop(index);

    Ok(Applied { diffs, patches, set, removed, coarse_invalid: coarse.into_iter().collect() })
}

/// The bbox of `id`'s pixels inside `within` once `pending` (the changes
/// about to be written, by tile) are applied, or `None` if it has none there.
fn bbox_within(
    store: &Store,
    id: u32,
    within: [u32; 4],
    pending: &BTreeMap<(u32, u32), &TileChange>,
) -> Result<Option<[u32; 4]>, EditorError> {
    let mut found: Option<[u32; 4]> = None;
    let mut buf = Vec::new();
    for ((tx, ty), [x0, y0, x1, y1]) in tiles_of(within) {
        let tile = store.labels.tile(0, tx, ty)?;
        let stride = tile.w as usize + 2;
        let change = pending.get(&(tx, ty));
        for y in y0..y1 {
            let at = (y as usize + 1) * stride + 1;
            buf.clear();
            buf.extend_from_slice(&tile.ids[at + x0 as usize..at + x1 as usize]);
            // The pending change's new values where its rectangle crosses this row.
            if let Some(c) = change.filter(|c| (c.y..c.y + c.h).contains(&y)) {
                let (cx0, cx1) = (c.x.max(x0), (c.x + c.w).min(x1));
                for x in cx0..cx1 {
                    buf[(x - x0) as usize] = c.new[((y - c.y) * c.w + x - c.x) as usize];
                }
            }
            let row = &buf[..];
            let (Some(first), Some(last)) = (row.iter().position(|&v| v == id), row.iter().rposition(|&v| v == id)) else {
                continue;
            };
            let (gx, gy) = (tx * TILE + x0, ty * TILE + y);
            found = Some(union(found, [gx + first as u32, gy, gx + last as u32 + 1, gy + 1]));
        }
    }
    Ok(found)
}

// ── drawing tools ────────────────────────────────────────

/// One `Brush` op.
struct Segment<'a> {
    stroke_id: u32,
    points: &'a [[f32; 2]],
    radius: f32,
    label: Option<u32>,
    erase: bool,
    overwrite: bool,
}

/// A brush or eraser segment. The first segment of a stroke makes a history
/// entry; later segments of the same stroke are folded into it (one undo
/// for the whole stroke) and journalled on their own. A segment that changes
/// nothing returns `edit_id` 0 with no message, and the stroke stays open.
fn brush(store: &Store, history: &mut History, s: &Segment<'_>, edit_ids: &AtomicU64) -> Result<Edited, EditorError> {
    if !(s.radius > 0.0 && s.radius <= MAX_BRUSH_RADIUS) {
        return Err(EditorError::Invalid(format!(
            "a brush radius of {} (it must be more than 0 and at most {MAX_BRUSH_RADIUS} px)",
            s.radius
        )));
    }
    check_points(s.points, MAX_SEGMENT_POINTS, "a brush segment")?;
    if s.label.is_some_and(|l| l > MAX_NEW_ID) {
        return Err(EditorError::Invalid(format!("cell id {} is larger than a mask can hold", s.label.unwrap_or(0))));
    }
    let (width, height) = (store.labels.width(), store.labels.height());
    let quiet = |history: &History| Edited { result: unchanged(store, history, None), segment: None };
    let mut slot = store.stroke.lock().unwrap_or_else(|e| e.into_inner());
    let top = history.last_undo().map(|e| e.serial);
    let open = slot.filter(|o| {
        o.stroke_id == s.stroke_id && o.erase == s.erase && o.serial.is_none_or(|ser| Some(ser) == top && history.redo_len() == 0)
    });
    let mut stroke = match open {
        Some(o) => o,
        None => {
            let given = s.label.filter(|&l| l != 0);
            let label = if s.erase {
                given
            } else {
                let under = match s.points.first() {
                    Some(&[px, py]) => {
                        let (rx, ry) = (px.round(), py.round());
                        if rx >= 0.0 && ry >= 0.0 && rx < width as f32 && ry < height as f32 {
                            Tiles::new(store).value(rx as u32, ry as u32)?
                        } else {
                            0
                        }
                    }
                    None => 0,
                };
                if given.is_none() && under == 0 && new_id(store).is_none() {
                    *slot = None;
                    return Ok(Edited { result: unchanged(store, history, Some(NO_FREE_ID.into())), segment: None });
                }
                Some(raster::brush_label(given, under, store.stats.max_id()))
            };
            OpenStroke { stroke_id: s.stroke_id, erase: s.erase, label, serial: None }
        }
    };
    // Kept even when this segment changes nothing: the stroke goes on with its label.
    *slot = Some(stroke);

    let spans = raster::stroke_spans(s.points, s.radius, width, height);
    let Some(bbox) = raster::spans_bbox(&spans) else { return Ok(quiet(history)) };
    let changes = over_tiles(store, bbox, |r| {
        match (stroke.erase, stroke.label) {
            (true, only) => raster::erase(r, &spans, only),
            (false, Some(id)) => raster::paint(r, &spans, id, s.overwrite),
            (false, None) => 0,
        };
    })?;
    if changes.is_empty() {
        return Ok(quiet(history));
    }
    // A later segment: what folding it into the entry needs, read before it is written.
    let bases = match (stroke.serial, history.last_undo()) {
        (Some(_), Some(entry)) => {
            let rects: Vec<(u32, u32, [u32; 4])> = changes.iter().map(|(c, _)| (c.tx, c.ty, [c.x, c.y, c.x + c.w, c.y + c.h])).collect();
            let tiles: BTreeMap<(u32, u32), &Arc<LabelTile>> = changes.iter().map(|(c, t)| ((c.tx, c.ty), t)).collect();
            Some(extension_bases(entry, &rects, |tx, ty| Ok(Arc::clone(tiles[&(tx, ty)])))?)
        }
        _ => None,
    };
    let mut applied = apply(store, changes)?;
    let segment = match bases {
        Some(bases) => {
            let seg = std::mem::take(&mut applied.diffs);
            history.extend_last(|entry| extend_entry(entry, &seg, &bases));
            Some(seg)
        }
        None => {
            let label = match (stroke.erase, stroke.label) {
                (true, Some(id)) => format!("Erase from cell {id}"),
                (true, None) => "Erase".to_string(),
                (false, id) => format!("Paint cell {}", id.unwrap_or(0)),
            };
            history.push(applied.entry(label));
            None
        }
    };
    let entry = history.last_undo().expect("the stroke's entry");
    stroke.serial = Some(entry.serial);
    let label = entry.label.clone();
    *slot = Some(stroke);
    drop(slot);
    Ok(Edited { result: applied.finish(store, history, edit_ids, label), segment })
}

/// Journal replay of a stroke segment (a continuation record): apply its
/// diffs, checked as a redo is, and fold them into the history's last entry
/// as the live stroke did. With no last entry (the stroke's start was saved
/// before the journal restarted), or one followed by undone edits, the
/// segment becomes an entry of its own. Returns whether it was folded in.
pub(crate) fn replay_segment(store: &Store, history: &mut History, diffs: &[TileDiff]) -> Result<bool, EditorError> {
    let entry = HistoryEntry::new("Recovered edit".into(), diffs.to_vec());
    let last = history.last_undo().filter(|_| history.redo_len() == 0);
    let Some(last) = last else {
        replay(store, &entry, false)?;
        history.push(entry);
        return Ok(false);
    };
    let rects: Vec<(u32, u32, [u32; 4])> =
        diffs.iter().map(|d| (d.tx, d.ty, [d.x.into(), d.y.into(), u32::from(d.x + d.w), u32::from(d.y + d.h)])).collect();
    let mut tiles = Tiles::new(store);
    let bases = extension_bases(last, &rects, |tx, ty| tiles.get(tx, ty))?;
    drop(tiles);
    replay(store, &entry, false)?;
    history.extend_last(|e| extend_entry(e, diffs, &bases));
    Ok(true)
}

/// Per tile that both `entry` and a segment change: the union of their
/// rectangles (tile pixels, `[x0, y0, x1, y1)`) and the tile's values there
/// before the segment is written.
type Bases = BTreeMap<(u32, u32), ([u32; 4], Vec<u32>)>;

fn extension_bases(
    entry: &HistoryEntry,
    segment: &[(u32, u32, [u32; 4])],
    mut tile: impl FnMut(u32, u32) -> Result<Arc<LabelTile>, EditorError>,
) -> Result<Bases, EditorError> {
    let mut out = Bases::new();
    for &(tx, ty, [x0, y0, x1, y1]) in segment {
        let Some(d) = entry.diffs.iter().find(|d| (d.tx, d.ty) == (tx, ty)) else { continue };
        let (dx0, dy0) = (u32::from(d.x), u32::from(d.y));
        let rect = [x0.min(dx0), y0.min(dy0), x1.max(dx0 + u32::from(d.w)), y1.max(dy0 + u32::from(d.h))];
        out.insert((tx, ty), (rect, copy_rect(&*tile(tx, ty)?, rect)));
    }
    Ok(out)
}

/// Fold a segment's diffs into `entry`: a tile it shares with the entry gets
/// one diff from both ([`combine`]), others are added.
fn extend_entry(entry: &mut HistoryEntry, segment: &[TileDiff], bases: &Bases) {
    for d in segment {
        match entry.diffs.iter().position(|e| (e.tx, e.ty) == (d.tx, d.ty)) {
            None => entry.diffs.push(d.clone()),
            Some(i) => {
                let (rect, base) = &bases[&(d.tx, d.ty)];
                let merged = combine(&dense(&entry.diffs[i]), &dense(d), *rect, base);
                entry.diffs[i] = TileDiff {
                    tx: d.tx,
                    ty: d.ty,
                    x: merged.x as u16,
                    y: merged.y as u16,
                    w: merged.w as u16,
                    h: merged.h as u16,
                    old: rle::encode(&merged.old),
                    new: rle::encode(&merged.new),
                };
            }
        }
    }
}

fn dense(d: &TileDiff) -> TileChange {
    TileChange { tx: d.tx, ty: d.ty, x: d.x.into(), y: d.y.into(), w: d.w.into(), h: d.h.into(), old: rle::decode(&d.old), new: rle::decode(&d.new) }
}

/// A tile's own pixels `[x0, x1) × [y0, y1)` (tile coordinates), row-major.
fn copy_rect(tile: &LabelTile, [x0, y0, x1, y1]: [u32; 4]) -> Vec<u32> {
    let stride = tile.w as usize + 2;
    let mut out = Vec::with_capacity(((x1 - x0) * (y1 - y0)) as usize);
    for y in y0..y1 {
        let at = (y as usize + 1) * stride + x0 as usize + 1;
        out.extend_from_slice(&tile.ids[at..at + (x1 - x0) as usize]);
    }
    out
}

/// One change of a tile from two, `later` made after `earlier`: either on
/// the labels `earlier` left (a stroke's next segment), or on the same
/// labels as `earlier` when they change different pixels (two cells split
/// at once). `rect` covers both rectangles and `base` is the tile there
/// before `later` was written. The old values are `earlier`'s where it has
/// them; the new ones are `later`'s where it changed a pixel, else
/// `earlier`'s, else `base`.
fn combine(earlier: &TileChange, later: &TileChange, rect: [u32; 4], base: &[u32]) -> TileChange {
    let [x0, y0, x1, y1] = rect;
    let w = (x1 - x0) as usize;
    let (mut old, mut new) = (base.to_vec(), base.to_vec());
    let at = |c: &TileChange, j: usize| (c.y as usize + j - y0 as usize) * w + (c.x - x0) as usize;
    let ew = earlier.w as usize;
    for (j, (o, n)) in earlier.old.chunks_exact(ew).zip(earlier.new.chunks_exact(ew)).enumerate() {
        let i = at(earlier, j);
        old[i..i + ew].copy_from_slice(o);
        new[i..i + ew].copy_from_slice(n);
    }
    let lw = later.w as usize;
    for (j, (o, n)) in later.old.chunks_exact(lw).zip(later.new.chunks_exact(lw)).enumerate() {
        let i = at(later, j);
        for k in 0..lw {
            if o[k] != n[k] {
                new[i + k] = n[k];
            }
        }
    }
    TileChange { tx: later.tx, ty: later.ty, x: x0, y: y0, w: x1 - x0, h: y1 - y0, old, new }
}

/// Cut each cell the line separates ([`raster::split`]), one cell at a time
/// over its own bbox (so a line across the image never needs the whole
/// image in memory), cells in ascending id and new ids from `max_id + 1`.
fn split(store: &Store, points: &[[f32; 2]]) -> Result<Plan, EditorError> {
    const NOT_CUT: &str = "The line does not cut any cell in two";
    check_points(points, MAX_SHAPE_POINTS, "a split line")?;
    let line = raster::polyline_pixels(points, store.labels.width(), store.labels.height());
    let mut tiles = Tiles::new(store);
    let mut crossed = BTreeSet::new();
    for &(x, y) in &line {
        match tiles.value(x, y)? {
            0 => {}
            id => {
                crossed.insert(id);
            }
        }
    }
    let Some(mut next) = new_id(store) else {
        return Ok(Plan::Nothing(if crossed.is_empty() { NOT_CUT } else { NO_FREE_ID }.into()));
    };
    let mut cut = Vec::new();
    let mut by_tile: BTreeMap<(u32, u32), (TileChange, Arc<LabelTile>)> = BTreeMap::new();
    for id in crossed {
        let Some(cell) = store.stats.get(id) else { continue };
        let mut region = Region::new(cell.bbox);
        for (tx, ty) in region.tiles() {
            let t = tiles.get(tx, ty)?;
            region.copy_from_tile(tx, ty, t.w.into(), t.h.into(), &t.ids);
        }
        let mine: Vec<(u32, u32)> = line.iter().copied().filter(|&(x, y)| region.get(x, y) == Some(id)).collect();
        let before = region.ids.clone();
        let Some(done) = raster::split(&mut region, &mine, next).into_iter().next() else { continue };
        match next.checked_add(done.new_ids.len() as u32) {
            Some(n) if n - 1 <= MAX_NEW_ID => next = n,
            _ => return Ok(Plan::Nothing(NO_FREE_ID.into())),
        }
        cut.push(id);
        for r in region.tile_changes(&before) {
            let change: TileChange = r.into();
            let key = (change.tx, change.ty);
            let entry = match by_tile.remove(&key) {
                None => (change, tiles.get(key.0, key.1)?),
                Some((earlier, tile)) => {
                    let rect = [
                        earlier.x.min(change.x),
                        earlier.y.min(change.y),
                        (earlier.x + earlier.w).max(change.x + change.w),
                        (earlier.y + earlier.h).max(change.y + change.h),
                    ];
                    let merged = combine(&earlier, &change, rect, &copy_rect(&tile, rect));
                    (merged, tile)
                }
            };
            by_tile.insert(key, entry);
        }
    }
    let label = match cut.as_slice() {
        [] => return Ok(Plan::Nothing(NOT_CUT.into())),
        [id] => format!("Split cell {id}"),
        many => format!("Split {} cells", many.len()),
    };
    Ok(Plan::Edit { changes: by_tile.into_values().collect(), label, note: None, empty: NOT_CUT })
}

/// Grow or shrink the cells by one pixel ([`raster::grow`], [`raster::shrink`]),
/// one level-0 tile at a time: each tile's pixels are decided from the tile
/// and its 1-pixel apron (every 4-neighbour of a tile pixel), so the work
/// and memory stay per tile however far apart the cells are.
fn grow_shrink(store: &Store, ids: &[u32], grow: bool) -> Result<Plan, EditorError> {
    if ids.is_empty() {
        return Ok(Plan::Nothing("Select cells first".into()));
    }
    let present: BTreeSet<u32> = ids.iter().copied().filter(|&id| id != 0 && store.stats.get(id).is_some()).collect();
    if present.is_empty() {
        return Ok(Plan::Nothing("Nothing to change".into()));
    }
    let (width, height) = (store.labels.width(), store.labels.height());
    // The pixels a cell can change (its bbox + 1), and their 4-neighbours (+ 2).
    let mut reach = Vec::new();
    let mut tiles = BTreeSet::new();
    for &id in &present {
        let b = store.stats.get(id).expect("present").bbox;
        tiles.extend(tiles_of(raster::grow_bbox(b, 1, width, height)).map(|(t, _)| t));
        reach.push(raster::grow_bbox(b, 2, width, height));
    }
    let overlaps = |a: [u32; 4], b: [u32; 4]| a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
    let mut changes = Vec::new();
    for (tx, ty) in tiles {
        let tile = store.labels.tile(0, tx, ty)?;
        let (ox, oy) = (tx * TILE, ty * TILE);
        let own = [ox, oy, ox + u32::from(tile.w), oy + u32::from(tile.h)];
        let near = reach.iter().filter(|&&b| overlaps(b, own)).fold(None, |u: Option<[u32; 4]>, &b| Some(union(u, b)));
        let Some(near) = near else { continue };
        let apron = raster::grow_bbox(own, 1, width, height);
        let rect = [apron[0].max(near[0]), apron[1].max(near[1]), apron[2].min(near[2]), apron[3].min(near[3])];
        let mut region = region_with_apron(&tile, tx, ty, rect);
        let before = region.ids.clone();
        if grow {
            raster::grow(&mut region, &present);
        } else {
            raster::shrink(&mut region, &present);
        }
        // Only the tile's own pixels: its neighbours decide theirs.
        let rw = region.w as usize;
        for (j, y) in (rect[1]..rect[3]).enumerate() {
            for (k, x) in (rect[0]..rect[2]).enumerate() {
                if !(own[0]..own[2]).contains(&x) || !(own[1]..own[3]).contains(&y) {
                    region.ids[j * rw + k] = before[j * rw + k];
                }
            }
        }
        for r in region.tile_changes(&before) {
            changes.push((r.into(), Arc::clone(&tile)));
        }
    }
    let (verb, n) = (if grow { "Grow" } else { "Shrink" }, present.len());
    let label = if n == 1 { format!("{verb} cell {}", present.first().unwrap()) } else { format!("{verb} {n} cells") };
    Ok(Plan::Edit { changes, label, note: None, empty: "Nothing to change" })
}

/// The labels of `rect` (inside level-0 tile `(tx, ty)`'s own pixels grown
/// by its 1-pixel apron, clipped to the image) from that tile alone.
fn region_with_apron(tile: &LabelTile, tx: u32, ty: u32, rect: [u32; 4]) -> Region {
    let mut region = Region::new(rect);
    let (ox, oy) = (tx * TILE, ty * TILE);
    let (stride, w) = (tile.w as usize + 2, region.w as usize);
    for (j, y) in (rect[1]..rect[3]).enumerate() {
        let src = (y + 1 - oy) as usize * stride + (rect[0] + 1 - ox) as usize;
        region.ids[j * w..(j + 1) * w].copy_from_slice(&tile.ids[src..src + w]);
    }
    region
}

/// The wand ([`raster::flood`] on `channel`'s level-0 plane), as
/// `mask_utils.add_cell_from_click`: a click on a cell does nothing, and the
/// flood is written on background only, as a new cell `max_id + 1`.
fn flood_add(store: &Store, x: u32, y: u32, threshold: f32, channel: u8) -> Result<Plan, EditorError> {
    let (width, height) = (store.labels.width(), store.labels.height());
    if x >= width || y >= height {
        return Ok(Plan::Nothing("Click inside the image".into()));
    }
    if !(threshold.is_finite() && threshold >= 0.0) {
        return Err(EditorError::Invalid(format!("a wand threshold of {threshold} (it must be a number of at least 0)")));
    }
    let Some(pyr) = store.channels.get(channel as usize) else {
        return Ok(Plan::Nothing(format!("The wand needs image channel {}, which this image does not have", u32::from(channel) + 1)));
    };
    if pyr.levels.first().map(|l| (l.width, l.height)) != Some((width, height)) {
        return Ok(Plan::Nothing("The wand needs the full-resolution image, which this image does not have".into()));
    }
    if Tiles::new(store).value(x, y)? != 0 {
        return Ok(Plan::Nothing("Click on the background to add a cell".into()));
    }
    let t = raster::threshold_f64(threshold);
    let search = |window: [u32; 4]| -> Result<raster::Flood, EditorError> {
        Ok(match pyr.dtype {
            PixelType::U16 => {
                let plane = window_plane(pyr, window, |d| match d {
                    TileData::U16(v) => Some(v),
                    TileData::F32(_) => None,
                })?;
                raster::flood(&plane, window, (x, y), t, width, height)
            }
            PixelType::F32 => {
                let plane = window_plane(pyr, window, |d| match d {
                    TileData::F32(v) => Some(v),
                    TileData::U16(_) => None,
                })?;
                raster::flood(&plane, window, (x, y), t, width, height)
            }
        })
    };
    // A small window first: a flood that never reaches its inner edges is the
    // whole connected region, exactly what the full window gives.
    let full = raster::flood_window(x, y, width, height);
    let first = raster::flood_window_sized(x, y, width, height, raster::FLOOD_FIRST);
    let mut found = search(first)?;
    if found.cut_off && first != full {
        found = search(full)?;
    }
    let Some(bbox) = raster::spans_bbox(&found.spans) else {
        return Ok(Plan::Nothing("Nothing to add here".into()));
    };
    let Some(id) = new_id(store) else { return Ok(Plan::Nothing(NO_FREE_ID.into())) };
    let changes = over_tiles(store, bbox, |r| {
        raster::fill_background(r, &found.spans, id);
    })?;
    let note = found.cut_off.then(|| format!("Region was larger than {} px and was cut off", raster::FLOOD_BOUND));
    Ok(Plan::Edit { changes, label: format!("Add cell {id}"), note, empty: "Nothing to add here" })
}

/// The pixels of `window` (`[x0, y0, x1, y1)`) of a pyramid's level 0, row-major.
fn window_plane<T: Copy + Default>(
    pyr: &Pyramid,
    window: [u32; 4],
    typed: impl Fn(TileData) -> Option<Vec<T>>,
) -> Result<Vec<T>, EditorError> {
    let [wx0, wy0, wx1, wy1] = window;
    let ww = (wx1 - wx0) as usize;
    let mut plane = vec![T::default(); ww * (wy1 - wy0) as usize];
    for ((tx, ty), [x0, y0, x1, y1]) in tiles_of(window) {
        let (tw, _) = pyr.tile_size(0, tx, ty)?;
        let data = typed(pyr.read_tile(0, tx, ty)?).ok_or_else(|| EditorError::Invalid("the channel's tile has the wrong type".into()))?;
        let (ox, oy) = (tx * TILE, ty * TILE);
        for y in y0..y1 {
            let src = y as usize * tw as usize + x0 as usize;
            let dst = (oy + y - wy0) as usize * ww + (ox + x0 - wx0) as usize;
            plane[dst..dst + (x1 - x0) as usize].copy_from_slice(&data[src..src + (x1 - x0) as usize]);
        }
    }
    Ok(plane)
}

// ── whole-image menu operations ──────────────────────────

/// Pixels of changes written into the store at a time while a staged result
/// is applied (32 MB of old and new values): memory stays at this and one
/// 256-row band of the result however large the image is.
pub static STAGE_BATCH_PX: AtomicUsize = AtomicUsize::new(4 << 20);
/// Pixels of patches an edit result carries to the webview at most (16 MB).
/// Past this a result carries none and says `resync`. (Both are variables
/// only so that tests can make small images take the large-image paths.)
pub static STAGE_PATCH_PX: AtomicUsize = AtomicUsize::new(4 << 20);

/// A whole mask the engine computed, opened for reading. Closed when dropped.
pub(crate) struct StagedMask {
    file: File,
    hdr: NpyHeader,
}

/// Open the staged result at `path` for an image of `width` x `height`: a
/// 2-D integer `.npy` of exactly that size whose file is exactly as long as
/// its header says. Anything else is `Invalid`.
pub(crate) fn open_staged(path: &Path, width: u32, height: u32) -> Result<StagedMask, EditorError> {
    let file = File::open(path)?;
    let hdr = npy::read_header(&file)?;
    if (hdr.width, hdr.height) != (width, height) {
        return Err(EditorError::Invalid(format!(
            "the operation's result is {}x{} but the image is {width}x{height}",
            hdr.width, hdr.height
        )));
    }
    let needed = u64::from(width) * u64::from(height) * hdr.dtype.size() as u64 + hdr.data_offset;
    if file.metadata()?.len() != needed {
        return Err(EditorError::Invalid("the operation's result file is not the size its header says".into()));
    }
    Ok(StagedMask { file, hdr })
}

/// What a whole-image result adds up to over its batches.
#[derive(Default)]
struct Merged {
    diffs: Vec<TileDiff>,
    patches: Vec<LabelPatch>,
    patch_px: usize,
    /// Patches were dropped: the webview refetches.
    resync: bool,
    ids: BTreeSet<u32>,
    coarse: BTreeSet<(u8, u32, u32)>,
}

impl Merged {
    fn add(&mut self, batch: Applied) {
        self.ids.extend(batch.set.iter().map(|c| c.id));
        self.ids.extend(&batch.removed);
        self.coarse.extend(batch.coarse_invalid);
        self.diffs.extend(batch.diffs);
        for p in batch.patches {
            self.patch_px += p.data.len();
            if self.patch_px > STAGE_PATCH_PX.load(Ordering::Relaxed) {
                self.resync = true;
            }
            if !self.resync {
                self.patches.push(p);
            }
        }
        if self.resync {
            self.patches = Vec::new();
        }
    }
}

/// Make the store's labels the staged mask `staged`, as ONE undoable edit
/// named `label`: one change per level-0 tile, covering the pixels that
/// differ. The result must have been computed from the file the store reads
/// (`base`; `None`: there is no mask file yet) with nothing unsaved on it, which is checked here under the
/// history lock: if the person edited meanwhile, nothing is changed.
/// `empty` is the message when the result equals the labels.
///
/// The changes are written in batches (so memory does not follow the image),
/// and a failure part-way takes the batches already written back, leaving
/// the store, its cell index and the history as they were. Nothing is
/// journalled or pushed to the history until every batch is in.
pub(crate) fn apply_staged(
    store: &Store,
    history: &mut History,
    staged: &StagedMask,
    base: Option<super::engine_api::Fingerprint>,
    label: String,
    empty: &str,
    edit_ids: &AtomicU64,
) -> Result<Edited, EditorError> {
    store.end_stroke();
    if history.is_dirty() || store.labels.fingerprint() != base {
        return Err(EditorError::Invalid(
            "The image changed while the operation ran, so its result was not applied. Run it again.".into(),
        ));
    }
    let mut merged = Merged::default();
    match diff_into(store, staged, &mut merged) {
        Ok(()) if merged.diffs.is_empty() => return Ok(Edited { result: nothing(store, history, empty), segment: None }),
        Ok(()) => {}
        Err(e) => {
            let written = HistoryEntry::new(label, std::mem::take(&mut merged.diffs));
            if !written.diffs.is_empty() {
                if let Err(second) = replay(store, &written, true) {
                    return Err(EditorError::Invalid(format!(
                        "{}; the part already written could not be taken back ({}): close and reopen this image",
                        super::save::message_of(&e),
                        super::save::message_of(&second)
                    )));
                }
                // Taken back, those tiles equal the file again (nothing was unsaved before: checked
                // above): unpin them, or a refused operation would keep its memory until a save.
                let tiles: Vec<(u32, u32)> = written.diffs.iter().map(|d| (d.tx, d.ty)).collect();
                store.labels.unpin_restored(&tiles);
            }
            return Err(e);
        }
    }
    // The cell index after the last batch: an id that lost its pixels in one
    // batch may have gained others in a later one (a relabel).
    let (mut set, mut removed) = (Vec::new(), Vec::new());
    for &id in &merged.ids {
        match store.stats.get(id) {
            Some(c) => set.push(c),
            None => removed.push(id),
        }
    }
    let mut applied = Applied {
        diffs: std::mem::take(&mut merged.diffs),
        patches: std::mem::take(&mut merged.patches),
        set,
        removed,
        coarse_invalid: merged.coarse.iter().copied().collect(),
    };
    history.push(applied.entry(label.clone()));
    let mut result = applied.finish(store, history, edit_ids, label);
    result.meta.resync = merged.resync;
    Ok(Edited { result, segment: None })
}

/// Compare the staged mask with the store tile by tile, a 256-row band of the
/// result at a time, and apply the differences in batches, adding each batch
/// to `merged`. On an error `merged.diffs` holds what was written.
fn diff_into(store: &Store, staged: &StagedMask, merged: &mut Merged) -> Result<(), EditorError> {
    let (width, height) = (store.labels.width(), store.labels.height());
    let (cols, rows) = store.labels.tile_grid(0);
    let mut band: Vec<u32> = Vec::new();
    let mut pending: Vec<(TileChange, Arc<LabelTile>)> = Vec::new();
    let mut pending_px = 0usize;
    // Changed tiles are pinned in memory until saved, and the undo record keeps each change's old
    // and new pixels. Refuse before the two would pass the label memory cap, rather than hold more
    // than it (the caller takes back what was written): counting the pins alone let a refused 16k
    // Dilate reach 3.2 GB.
    let room = store.labels.pin_room();
    let mut held = 0u64;
    for ty in 0..rows {
        let (y0, bh) = (ty * TILE, (height - ty * TILE).min(TILE));
        band.resize(width as usize * bh as usize, 0);
        npy::read_rect(&staged.file, &staged.hdr, 0, y0, width, bh, &mut band)?;
        for tx in 0..cols {
            let tile = store.labels.tile(0, tx, ty)?;
            let Some(change) = tile_change(&tile, tx, ty, &band, width as usize)? else { continue };
            if !store.labels.is_dirty(tx, ty) {
                held += tile.bytes();
            }
            held += (change.old.len() + change.new.len()) as u64 * 4;
            if held > room {
                return Err(EditorError::Invalid(too_big_message(room)));
            }
            pending_px += change.old.len();
            pending.push((change, tile));
            if pending_px >= STAGE_BATCH_PX.load(Ordering::Relaxed) {
                flush(store, &mut pending, merged)?;
                pending_px = 0;
            }
        }
    }
    flush(store, &mut pending, merged)
}

/// A whole-image result that would pin more label memory than the cap allows.
pub const TOO_BIG: &str = "changes more of this image than the editor can hold unsaved";

fn too_big_message(room: u64) -> String {
    format!(
        "This operation {TOO_BIG} (more than {} MB), so nothing was changed. Select the cells to change and run it on them.",
        room / (1024 * 1024)
    )
}

fn flush(store: &Store, pending: &mut Vec<(TileChange, Arc<LabelTile>)>, merged: &mut Merged) -> Result<(), EditorError> {
    if pending.is_empty() {
        return Ok(());
    }
    merged.add(apply(store, std::mem::take(pending))?);
    Ok(())
}

/// The one change that turns `tile` into the staged pixels of `band` (the
/// 256-row band of the result this tile's row of tiles lies in, `stride`
/// pixels wide), covering the pixels that differ; `None` when none does.
fn tile_change(tile: &LabelTile, tx: u32, ty: u32, band: &[u32], stride: usize) -> Result<Option<TileChange>, EditorError> {
    let (tw, th) = (tile.w as usize, tile.h as usize);
    let apron = tw + 2;
    let at = |r: usize, c: usize| (r + 1) * apron + c + 1;
    let staged = |r: usize, c: usize| band[r * stride + tx as usize * TILE as usize + c];
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for r in 0..th {
        for c in 0..tw {
            let new = staged(r, c);
            if new != tile.ids[at(r, c)] {
                if new > MAX_NEW_ID {
                    return Err(EditorError::Invalid("the operation's result has a cell id this editor cannot keep".into()));
                }
                (x0, y0, x1, y1) = (x0.min(c), y0.min(r), x1.max(c + 1), y1.max(r + 1));
            }
        }
    }
    if x0 >= x1 {
        return Ok(None);
    }
    let (w, h) = (x1 - x0, y1 - y0);
    let (mut old, mut new) = (Vec::with_capacity(w * h), Vec::with_capacity(w * h));
    for r in y0..y1 {
        old.extend_from_slice(&tile.ids[at(r, x0)..at(r, x1)]);
        new.extend((x0..x1).map(|c| staged(r, c)));
    }
    Ok(Some(TileChange { tx, ty, x: x0 as u32, y: y0 as u32, w: w as u32, h: h as u32, old, new }))
}

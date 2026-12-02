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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::history::{History, HistoryEntry, TileDiff};
use super::labels::LabelTile;
use super::protocol::{self, LabelPatch};
use super::pyramid::TILE;
use super::stats::CellStat;
use super::{rle, CellStatIdx, EditorError, Store};

/// An edit the webview asks for: `{"op": "delete", "ids": [...]}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum EditOp {
    /// Set every pixel of these cells to 0 (`mask_utils.remove_cell`, for each id).
    Delete { ids: Vec<u32> },
    /// Relabel these cells to the smallest of the ids (`mask_utils.merge_cells`).
    /// Fewer than 2 ids is a no-op.
    Merge { ids: Vec<u32> },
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
    /// Why nothing changed, for the person; `None` when something did.
    pub message: Option<String>,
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

/// Run an edit on a store whose cell index is ready, with its history and
/// tile-batch locks held by the caller.
pub(crate) fn edit(store: &Store, history: &mut History, op: &EditOp, edit_ids: &AtomicU64) -> Result<EditResult, EditorError> {
    let (map, label) = match op {
        EditOp::Delete { ids } => {
            let present: BTreeSet<u32> = ids.iter().copied().filter(|&id| id != 0 && store.stats.get(id).is_some()).collect();
            if present.is_empty() {
                return Ok(nothing(store, history, "No cell to delete"));
            }
            let label = match present.len() {
                1 => format!("Delete cell {}", present.first().unwrap()),
                n => format!("Delete {n} cells"),
            };
            (present.into_iter().map(|id| (id, 0)).collect::<BTreeMap<u32, u32>>(), label)
        }
        EditOp::Merge { ids } => {
            if ids.len() < 2 {
                return Ok(nothing(store, history, "Select at least two cells to merge"));
            }
            let target = *ids.iter().min().unwrap();
            let distinct: BTreeSet<u32> = ids.iter().copied().collect();
            let map = distinct.iter().filter(|&&id| id != target).map(|&id| (id, target)).collect();
            (map, format!("Merge {} cells into cell {target}", distinct.len()))
        }
    };
    let changes = relabel(store, &map)?;
    if changes.is_empty() {
        return Ok(nothing(store, history, "Nothing to change"));
    }
    let mut result = apply(store, changes)?;
    history.push(result.entry(label.clone()));
    Ok(result.finish(store, history, edit_ids, label))
}

/// Undo the last edit.
pub(crate) fn undo(store: &Store, history: &mut History, edit_ids: &AtomicU64) -> Result<EditResult, EditorError> {
    let Some(entry) = history.pop_undo() else { return Ok(nothing(store, history, "Nothing to undo")) };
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
            message: Some(message.into()),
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

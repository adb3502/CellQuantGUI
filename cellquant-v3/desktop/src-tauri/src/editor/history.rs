//! Undo and redo of label edits, per image.
//!
//! An entry is the list of tile rectangles one edit changed, each with the
//! old and the new values run-length encoded ([`super::rle`]). Undo writes the
//! old values back, redo the new ones. A history is bound to the mask file it
//! was built on (`base`): `EditorHost` keeps one per store key for the app's
//! lifetime and drops it when the file on disk is no longer that one.

use super::engine_api::Fingerprint;

/// One changed rectangle of a level-0 tile, in the tile's own pixel
/// coordinates (no apron): `[x, x + w) × [y, y + h)`. `old` and `new` are its
/// values row by row, run-length encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileDiff {
    pub tx: u32,
    pub ty: u32,
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
    pub old: Vec<(u32, u32)>,
    pub new: Vec<(u32, u32)>,
}

/// One undoable edit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryEntry {
    /// What the edit did, for the person ("Delete cell 12").
    pub label: String,
    pub diffs: Vec<TileDiff>,
    /// Unique within its history; set by [`History::push`].
    pub serial: u64,
}

impl HistoryEntry {
    pub fn new(label: String, diffs: Vec<TileDiff>) -> HistoryEntry {
        HistoryEntry { label, diffs, serial: 0 }
    }
}

/// A state of the image in its history: the undo depth, and the entry that
/// made it (`serial` 0 for depth 0, the file it was opened on). Taken with
/// [`History::save_point`] when a save snapshots the store; the state is
/// still the same one later only if that entry is still at that depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SavePoint {
    pub depth: usize,
    pub serial: u64,
}

/// The undo and redo stacks of one image. Unbounded.
#[derive(Debug)]
pub struct History {
    /// The mask file the diffs apply to (`None`: there was no file).
    pub base: Option<Fingerprint>,
    undo: Vec<HistoryEntry>,
    /// Next to redo last.
    redo: Vec<HistoryEntry>,
    /// The state equal to the file on disk; `None` once that state can no
    /// longer be reached by undo or redo.
    saved: Option<SavePoint>,
    next_serial: u64,
}

impl History {
    /// An empty history whose state is the file `base`.
    pub fn new(base: Option<Fingerprint>) -> History {
        History { base, undo: Vec::new(), redo: Vec::new(), saved: Some(SavePoint { depth: 0, serial: 0 }), next_serial: 1 }
    }

    /// Record a new edit. It clears redo (and with it any saved state there).
    pub fn push(&mut self, mut entry: HistoryEntry) {
        entry.serial = self.next_serial;
        self.next_serial += 1;
        self.redo.clear();
        self.undo.push(entry);
        if self.saved.is_some_and(|s| !self.reachable(s)) {
            self.saved = None;
        }
    }

    /// Change the last edit in place (a brush stroke growing by a segment).
    /// The image is in a new state, so the entry gets a new serial: a save
    /// point taken before no longer matches it. Returns whether there was
    /// an entry.
    pub fn extend_last(&mut self, f: impl FnOnce(&mut HistoryEntry)) -> bool {
        let serial = self.next_serial;
        let Some(entry) = self.undo.last_mut() else { return false };
        f(entry);
        entry.serial = serial;
        self.next_serial += 1;
        if self.saved.is_some_and(|s| !self.reachable(s)) {
            self.saved = None;
        }
        true
    }

    /// Take the last edit off the undo stack. The caller applies its old
    /// values and then calls [`History::undone`] (or [`History::push_back_undo`]
    /// if applying failed).
    pub fn pop_undo(&mut self) -> Option<HistoryEntry> {
        self.undo.pop()
    }

    /// The entry from [`History::pop_undo`] was applied.
    pub fn undone(&mut self, entry: HistoryEntry) {
        self.redo.push(entry);
    }

    /// Applying the entry from [`History::pop_undo`] failed: put it back.
    pub fn push_back_undo(&mut self, entry: HistoryEntry) {
        self.undo.push(entry);
    }

    /// Take the next edit off the redo stack (see [`History::pop_undo`]).
    pub fn pop_redo(&mut self) -> Option<HistoryEntry> {
        self.redo.pop()
    }

    /// The entry from [`History::pop_redo`] was applied.
    pub fn redone(&mut self, entry: HistoryEntry) {
        self.undo.push(entry);
    }

    /// Applying the entry from [`History::pop_redo`] failed: put it back.
    pub fn push_back_redo(&mut self, entry: HistoryEntry) {
        self.redo.push(entry);
    }

    pub fn undo_len(&self) -> usize {
        self.undo.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo.len()
    }

    /// The edit an undo would undo next (the one just made or redone).
    pub fn last_undo(&self) -> Option<&HistoryEntry> {
        self.undo.last()
    }

    /// The edit a redo would redo next (the one just undone).
    pub fn last_redo(&self) -> Option<&HistoryEntry> {
        self.redo.last()
    }

    /// No state of the history is known to be the file any more: the store
    /// is dirty until its next save (edits replayed from a journal).
    pub fn mark_unsaved(&mut self) {
        self.saved = None;
    }

    /// The entry at position `i` of the whole timeline (undo, then redo in redo order).
    fn entry_at(&self, i: usize) -> Option<&HistoryEntry> {
        if i < self.undo.len() {
            return self.undo.get(i);
        }
        let k = i - self.undo.len();
        self.redo.len().checked_sub(k + 1).map(|j| &self.redo[j])
    }

    fn reachable(&self, p: SavePoint) -> bool {
        match p.depth {
            0 => p.serial == 0,
            d => self.entry_at(d - 1).is_some_and(|e| e.serial == p.serial),
        }
    }

    /// The current state, for a save that snapshots the store now.
    pub fn save_point(&self) -> SavePoint {
        SavePoint { depth: self.undo.len(), serial: self.undo.last().map_or(0, |e| e.serial) }
    }

    /// The store differs from the file on disk.
    pub fn is_dirty(&self) -> bool {
        self.saved != Some(self.save_point())
    }

    /// The state `point` (taken when the save's snapshot was) is now the file
    /// on disk, `base`. Edits made since stay unsaved; if `point` can no
    /// longer be reached (undone past and replaced), no state is saved, and
    /// no state of this history is the file: `base` becomes `None`, so the
    /// history is not reused for that file after the store closes (it still
    /// serves the open store, whose labels it describes).
    pub fn mark_saved_at(&mut self, point: SavePoint, base: Option<Fingerprint>) {
        let reachable = self.reachable(point);
        self.base = if reachable { base } else { None };
        self.saved = reachable.then_some(point);
    }

    /// Forget every edit: the labels are the file `base` again (a discard).
    /// Serials keep counting, so a save point taken before never matches.
    pub fn reset(&mut self, base: Option<Fingerprint>) {
        self.base = base;
        self.undo.clear();
        self.redo.clear();
        self.saved = Some(SavePoint { depth: 0, serial: 0 });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(label: &str) -> HistoryEntry {
        HistoryEntry::new(label.into(), Vec::new())
    }

    #[test]
    fn dirty_follows_the_saved_state() {
        let mut h = History::new(None);
        assert!(!h.is_dirty());
        h.push(entry("a"));
        assert!(h.is_dirty());
        let a = h.pop_undo().unwrap();
        h.undone(a);
        assert!(!h.is_dirty(), "undone back to the file");
        let a = h.pop_redo().unwrap();
        h.redone(a);
        let saved = h.save_point();
        h.mark_saved_at(saved, None);
        assert!(!h.is_dirty());
        let a = h.pop_undo().unwrap();
        h.undone(a);
        assert!(h.is_dirty());
        // A new edit drops the redo stack, which held the saved state.
        h.push(entry("b"));
        assert_eq!((h.undo_len(), h.redo_len()), (1, 0));
        let b = h.pop_undo().unwrap();
        h.undone(b);
        assert!(h.is_dirty(), "the saved state is gone for good");
        let b = h.pop_redo().unwrap();
        h.redone(b);
        assert!(h.is_dirty(), "depth 1 again, but not the saved state");
    }

    #[test]
    fn a_save_point_marks_only_the_snapshotted_state_saved() {
        let mut h = History::new(None);
        h.push(entry("a"));
        let at_save = h.save_point();
        h.push(entry("b")); // during the save
        h.mark_saved_at(at_save, None);
        assert!(h.is_dirty(), "b is not in the file");
        let b = h.pop_undo().unwrap();
        h.undone(b);
        assert!(!h.is_dirty(), "undoing b is the file");

        // Undone past the save point and replaced while saving: nothing saved.
        let mut h = History::new(None);
        h.push(entry("a"));
        let at_save = h.save_point();
        let a = h.pop_undo().unwrap();
        h.undone(a);
        h.push(entry("c")); // same depth, another state
        let fp = Some(Fingerprint { size: 1, mtime_ns: 2 });
        h.mark_saved_at(at_save, fp);
        assert!(h.is_dirty());
        assert_eq!(h.base, None, "no state of the history is the file");
        let c = h.pop_undo().unwrap();
        h.undone(c);
        assert!(h.is_dirty(), "the file holds a, which is gone");

        // Reachable: the base is the committed file.
        let mut h = History::new(None);
        h.push(entry("a"));
        let at_save = h.save_point();
        h.mark_saved_at(at_save, fp);
        assert_eq!(h.base, fp);
    }

    #[test]
    fn extending_the_last_edit_makes_a_new_state() {
        let mut h = History::new(None);
        assert!(!h.extend_last(|_| {}), "nothing to extend");
        h.push(entry("stroke"));
        let at_save = h.save_point();
        h.mark_saved_at(at_save, None);
        assert!(!h.is_dirty());
        assert!(h.extend_last(|e| e.label = "longer stroke".into()));
        assert_eq!((h.undo_len(), h.last_undo().unwrap().label.as_str()), (1, "longer stroke"));
        assert!(h.is_dirty(), "the file holds the shorter stroke");
        assert_ne!(h.save_point(), at_save);
        // A save of the shorter stroke that finishes now saves nothing.
        h.mark_saved_at(at_save, None);
        assert!(h.is_dirty());
    }

    #[test]
    fn reset_forgets_every_edit_and_old_save_points() {
        let mut h = History::new(None);
        h.push(entry("a"));
        let old = h.save_point();
        let fp = Some(Fingerprint { size: 3, mtime_ns: 4 });
        h.reset(fp);
        assert_eq!((h.undo_len(), h.redo_len(), h.base, h.is_dirty()), (0, 0, fp, false));
        h.push(entry("b"));
        assert_ne!(h.save_point(), old, "serials keep counting");
        h.mark_saved_at(old, fp);
        assert!(h.is_dirty());
    }
}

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
}

/// The undo and redo stacks of one image. Unbounded.
#[derive(Debug)]
pub struct History {
    /// The mask file the diffs apply to (`None`: there was no file).
    pub base: Option<Fingerprint>,
    undo: Vec<HistoryEntry>,
    redo: Vec<HistoryEntry>,
    /// The undo depth at which the store equals the file on disk; `None`
    /// once that state can no longer be reached by undo or redo.
    saved: Option<usize>,
}

impl History {
    /// An empty history whose state is the file `base`.
    pub fn new(base: Option<Fingerprint>) -> History {
        History { base, undo: Vec::new(), redo: Vec::new(), saved: Some(0) }
    }

    /// Record a new edit. It clears redo.
    pub fn push(&mut self, entry: HistoryEntry) {
        if self.saved.is_some_and(|s| s > self.undo.len()) {
            self.saved = None; // the saved state was in the redo stack
        }
        self.redo.clear();
        self.undo.push(entry);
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

    /// The store differs from the file on disk.
    pub fn is_dirty(&self) -> bool {
        self.saved != Some(self.undo.len())
    }

    /// The store's current state is now the file on disk, `base` (Task 5
    /// calls this after a commit).
    pub fn mark_saved(&mut self, base: Option<Fingerprint>) {
        self.base = base;
        self.saved = Some(self.undo.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(label: &str) -> HistoryEntry {
        HistoryEntry { label: label.into(), diffs: Vec::new() }
    }

    #[test]
    fn dirty_follows_the_saved_depth() {
        let mut h = History::new(None);
        assert!(!h.is_dirty());
        h.push(entry("a"));
        assert!(h.is_dirty());
        let a = h.pop_undo().unwrap();
        h.undone(a);
        assert!(!h.is_dirty(), "undone back to the file");
        let a = h.pop_redo().unwrap();
        h.redone(a);
        h.mark_saved(None);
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
    }
}

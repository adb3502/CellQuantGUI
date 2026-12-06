//! Undo and redo of label edits, per image.
//!
//! An entry is the list of tile rectangles one edit changed, each with the
//! old and the new values run-length encoded ([`super::rle`]). Undo writes the
//! old values back, redo the new ones. A history is bound to the mask file it
//! was built on (`base`): `EditorHost` keeps one per store key
//! ([`HistoryCache`]) and drops it when the file on disk is no longer that one.
//!
//! Memory is bounded. Each history holds at most [`HISTORY_BUDGET`] bytes of
//! diffs: past it, its oldest undo steps are let go (the newest is always
//! kept), and the person is told once. The histories of closed images are
//! kept for a reopen only while they fit: at most [`CLOSED_KEEP`] of them, and
//! all histories together within [`TOTAL_BUDGET`]; the least recently closed
//! goes first. None of this touches unsaved data: the journal and the labels
//! are separate; only how far back undo reaches changes.

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::engine_api::Fingerprint;

/// Bytes of diffs one image's undo history may hold.
pub const HISTORY_BUDGET: usize = 512 << 20;
/// Histories of closed images kept for a reopen.
pub const CLOSED_KEEP: usize = 8;
/// Bytes all histories together may hold before closed ones are let go.
pub const TOTAL_BUDGET: usize = 1 << 30;

/// What the person reads when undo steps were let go to keep memory in check.
pub const TRIMMED_NOTE: &str =
    "Older undo steps of this image were let go to keep memory in check: undo now reaches back only to the most recent edits";
/// "Nothing to undo" when steps were let go before the oldest one left.
pub const NOTHING_LEFT_TRIMMED: &str =
    "Nothing more to undo: older undo steps of this image were let go to keep memory in check";
/// "Nothing to undo" when the history of a closed image was let go before it was opened again.
pub const NOTHING_LEFT_EVICTED: &str =
    "Nothing to undo: the earlier undo steps of this image were let go while it was closed, to keep memory in check";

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

    /// The memory the entry holds, about: its runs, its rectangles and its label.
    pub fn bytes(&self) -> usize {
        let runs: usize = self.diffs.iter().map(|d| (d.old.len() + d.new.len()) * std::mem::size_of::<(u32, u32)>()).sum();
        runs + self.diffs.len() * std::mem::size_of::<TileDiff>() + self.label.len() + std::mem::size_of::<HistoryEntry>()
    }
}

/// Why undo cannot reach as far back as the image's first edit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dropped {
    /// Every step is still there.
    None,
    /// The oldest steps were let go past [`HISTORY_BUDGET`].
    Trimmed,
    /// The image's history was let go while it was closed ([`HistoryCache`]).
    Evicted,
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

/// The undo and redo stacks of one image, within [`HISTORY_BUDGET`] bytes.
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
    /// The state below the oldest undo entry: depth 0 until steps are let go,
    /// then the state the last entry let go made. Depths count from the
    /// image's first state, so save points stay comparable after a trim.
    floor: SavePoint,
    /// Bytes held by the undo and redo entries.
    bytes: usize,
    /// `bytes`, readable without this history's lock ([`HistoryCache`]
    /// sums it while an edit may hold the lock for seconds).
    shared_bytes: Arc<AtomicUsize>,
    budget: usize,
    dropped: Dropped,
    /// Steps were let go and the person has not been told yet.
    untold: bool,
}

impl History {
    /// An empty history whose state is the file `base`.
    pub fn new(base: Option<Fingerprint>) -> History {
        History::with_budget(base, HISTORY_BUDGET)
    }

    /// [`History::new`] holding at most `budget` bytes of diffs.
    pub fn with_budget(base: Option<Fingerprint>, budget: usize) -> History {
        let floor = SavePoint { depth: 0, serial: 0 };
        History {
            base,
            undo: Vec::new(),
            redo: Vec::new(),
            saved: Some(floor),
            next_serial: 1,
            floor,
            bytes: 0,
            shared_bytes: Arc::default(),
            budget,
            dropped: Dropped::None,
            untold: false,
        }
    }

    /// Record a new edit. It clears redo (and with it any saved state there).
    pub fn push(&mut self, mut entry: HistoryEntry) {
        entry.serial = self.next_serial;
        self.next_serial += 1;
        self.bytes -= self.redo.iter().map(HistoryEntry::bytes).sum::<usize>();
        self.redo.clear();
        self.bytes += entry.bytes();
        self.undo.push(entry);
        self.trim();
        self.shared_bytes.store(self.bytes, Ordering::Relaxed);
        if self.saved.is_some_and(|s| !self.reachable(s)) {
            self.saved = None;
        }
    }

    /// Let the oldest undo steps go while the history is over its budget,
    /// keeping the newest. A saved state let go is no longer reachable: no
    /// state of the history is the file then (`base` `None`), so it is not
    /// reused for that file after the store closes.
    fn trim(&mut self) {
        let mut gone = 0;
        while self.bytes > self.budget && self.undo.len() > 1 {
            let oldest = self.undo.remove(0);
            self.bytes -= oldest.bytes();
            self.floor = SavePoint { depth: self.floor.depth + 1, serial: oldest.serial };
            gone += 1;
        }
        if gone > 0 {
            self.dropped = Dropped::Trimmed;
            self.untold = true;
            if self.saved.is_some_and(|s| !self.reachable(s)) {
                self.saved = None;
                self.base = None;
            }
        }
    }

    /// Bytes held by the undo and redo entries.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Whether undo can still reach the image's first edit, and if not, why.
    pub fn dropped(&self) -> Dropped {
        self.dropped
    }

    /// The history of a closed image was let go before this one replaced it.
    pub fn mark_evicted(&mut self) {
        self.dropped = Dropped::Evicted;
    }

    /// The note for the person if steps were let go since the last call
    /// (said once per trim, not on every edit after it).
    pub fn take_trim_note(&mut self) -> Option<&'static str> {
        std::mem::take(&mut self.untold).then_some(TRIMMED_NOTE)
    }

    /// What "Nothing to undo" says: why undo stops here when steps were let go.
    pub fn nothing_to_undo(&self) -> &'static str {
        match self.dropped {
            Dropped::None => "Nothing to undo",
            Dropped::Trimmed => NOTHING_LEFT_TRIMMED,
            Dropped::Evicted => NOTHING_LEFT_EVICTED,
        }
    }

    /// Change the last edit in place (a brush stroke growing by a segment).
    /// The image is in a new state, so the entry gets a new serial: a save
    /// point taken before no longer matches it. Returns whether there was
    /// an entry.
    pub fn extend_last(&mut self, f: impl FnOnce(&mut HistoryEntry)) -> bool {
        let serial = self.next_serial;
        let Some(entry) = self.undo.last_mut() else { return false };
        let before = entry.bytes();
        f(entry);
        entry.serial = serial;
        self.bytes = self.bytes - before + entry.bytes();
        self.next_serial += 1;
        self.trim();
        self.shared_bytes.store(self.bytes, Ordering::Relaxed);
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

    /// Undo steps left (those let go are not counted).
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

    /// The entry at position `i` of the timeline above the floor (undo, then redo in redo order).
    fn entry_at(&self, i: usize) -> Option<&HistoryEntry> {
        if i < self.undo.len() {
            return self.undo.get(i);
        }
        let k = i - self.undo.len();
        self.redo.len().checked_sub(k + 1).map(|j| &self.redo[j])
    }

    fn reachable(&self, p: SavePoint) -> bool {
        if p == self.floor {
            return true;
        }
        p.depth > self.floor.depth && self.entry_at(p.depth - self.floor.depth - 1).is_some_and(|e| e.serial == p.serial)
    }

    /// The current state, for a save that snapshots the store now.
    pub fn save_point(&self) -> SavePoint {
        SavePoint { depth: self.floor.depth + self.undo.len(), serial: self.undo.last().map_or(self.floor.serial, |e| e.serial) }
    }

    /// Some state of the history is known to be the file on disk.
    pub fn knows_saved_state(&self) -> bool {
        self.saved.is_some()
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
        self.bytes = 0;
        self.shared_bytes.store(0, Ordering::Relaxed);
        self.floor = SavePoint { depth: 0, serial: 0 };
        self.saved = Some(self.floor);
        self.dropped = Dropped::None;
        self.untold = false;
    }
}

/// The undo histories of one window, by store key, within [`CLOSED_KEEP`]
/// closed ones and [`TOTAL_BUDGET`] bytes over all.
#[derive(Debug)]
pub struct HistoryCache<K: Eq + Hash + Clone> {
    histories: HashMap<K, (Arc<Mutex<History>>, Arc<AtomicUsize>)>,
    /// Keys whose store is closed, least recently closed first.
    closed: VecDeque<K>,
    /// Keys let go while closed, with the file their history was built on:
    /// a reopen on that file is told why there is nothing to undo.
    evicted: HashMap<K, Option<Fingerprint>>,
    keep: usize,
    total: usize,
    budget: usize,
}

impl<K: Eq + Hash + Clone> Default for HistoryCache<K> {
    fn default() -> Self {
        HistoryCache::with_limits(CLOSED_KEEP, TOTAL_BUDGET, HISTORY_BUDGET)
    }
}

impl<K: Eq + Hash + Clone> HistoryCache<K> {
    /// A cache keeping `keep` closed histories, `total` bytes over all, and
    /// making histories of `budget` bytes each.
    pub fn with_limits(keep: usize, total: usize, budget: usize) -> HistoryCache<K> {
        HistoryCache { histories: HashMap::new(), closed: VecDeque::new(), evicted: HashMap::new(), keep, total, budget }
    }

    /// The history of `key` (its store opens), kept if it was built on the
    /// mask file `base` and started afresh otherwise: diffs of another file
    /// must never be applied.
    pub fn open(&mut self, key: &K, base: Option<Fingerprint>) -> Arc<Mutex<History>> {
        self.closed.retain(|k| k != key);
        if let Some((h, _)) = self.histories.get(key) {
            if lock(h).base == base {
                return Arc::clone(h);
            }
        }
        let mut history = History::with_budget(base, self.budget);
        if self.evicted.remove(key).is_some_and(|b| b == base) {
            history.mark_evicted();
        }
        let bytes = Arc::clone(&history.shared_bytes);
        let h = Arc::new(Mutex::new(history));
        self.histories.insert(key.clone(), (Arc::clone(&h), bytes));
        self.fit();
        h
    }

    /// The store of `key` was removed: its history is kept for a reopen
    /// while it fits, the least recently closed going first.
    pub fn close(&mut self, key: &K) {
        if !self.histories.contains_key(key) {
            return;
        }
        self.closed.retain(|k| k != key);
        self.closed.push_back(key.clone());
        self.fit();
    }

    /// Bytes held by every history.
    pub fn bytes(&self) -> usize {
        self.histories.values().map(|(_, b)| b.load(Ordering::Relaxed)).sum()
    }

    /// How many histories are kept (open and closed).
    pub fn len(&self) -> usize {
        self.histories.len()
    }

    fn fit(&mut self) {
        let mut total = self.bytes();
        while let Some(key) = self.closed.front().cloned() {
            if self.closed.len() <= self.keep && total <= self.total {
                break;
            }
            self.closed.pop_front();
            if let Some((h, bytes)) = self.histories.remove(&key) {
                total -= bytes.load(Ordering::Relaxed);
                let h = lock(&h);
                if h.undo_len() + h.redo_len() > 0 {
                    if self.evicted.len() >= 1024 {
                        self.evicted.clear();
                    }
                    self.evicted.insert(key, h.base);
                }
            }
        }
    }
}

fn lock(h: &Mutex<History>) -> std::sync::MutexGuard<'_, History> {
    h.lock().unwrap_or_else(|e| e.into_inner())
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

    /// An entry of about `kb` KiB.
    fn sized(label: &str, kb: usize) -> HistoryEntry {
        let runs = vec![(0u32, 1u32); kb * 1024 / 16];
        HistoryEntry::new(label.into(), vec![TileDiff { tx: 0, ty: 0, x: 0, y: 0, w: 1, h: 1, old: runs.clone(), new: runs }])
    }

    #[test]
    fn past_its_budget_a_history_lets_its_oldest_steps_go_and_says_so_once() {
        let one = sized("a", 64).bytes();
        let mut h = History::with_budget(None, one * 3);
        assert_eq!(h.nothing_to_undo(), "Nothing to undo");
        for label in ["a", "b", "c"] {
            h.push(sized(label, 64));
        }
        assert_eq!((h.undo_len(), h.dropped(), h.take_trim_note()), (3, Dropped::None, None));
        h.push(sized("d", 64));
        assert_eq!(h.undo_len(), 3, "the oldest step went");
        assert!(h.bytes() <= one * 3);
        assert_eq!(h.dropped(), Dropped::Trimmed);
        assert_eq!(h.take_trim_note(), Some(TRIMMED_NOTE));
        assert_eq!(h.take_trim_note(), None, "said once");
        // Undo reaches back to b's result, no further, and says why.
        let labels: Vec<String> = std::iter::from_fn(|| h.pop_undo().map(|e| e.label)).collect();
        assert_eq!(labels, ["d", "c", "b"]);
        assert_eq!(h.nothing_to_undo(), NOTHING_LEFT_TRIMMED);
        // The file held the first state, which is gone: dirty, and the history no longer names the file.
        assert!(h.is_dirty());
        // A single step larger than the budget is still kept.
        let mut h = History::with_budget(None, one / 2);
        h.push(sized("big", 64));
        assert_eq!(h.undo_len(), 1);
    }

    #[test]
    fn save_points_stay_right_after_steps_are_let_go() {
        let one = sized("a", 64).bytes();
        let fp = Some(Fingerprint { size: 9, mtime_ns: 9 });
        let mut h = History::with_budget(fp, one * 2);
        h.push(sized("a", 64));
        h.push(sized("b", 64));
        let at_b = h.save_point();
        h.mark_saved_at(at_b, fp);
        h.push(sized("c", 64)); // a goes; b's state is still reachable
        assert_eq!(h.base, fp);
        assert!(h.is_dirty());
        let c = h.pop_undo().unwrap();
        h.undone(c);
        assert!(!h.is_dirty(), "back at the saved state b");
        let c = h.pop_redo().unwrap();
        h.redone(c);
        h.push(sized("d", 64)); // b goes, but its state is the floor: still reachable
        assert_eq!(h.base, fp);
        h.push(sized("e", 64)); // c goes: the saved state b is let go
        assert!(h.is_dirty());
        assert_eq!(h.base, None, "no state of the history is the file any more");
        // A save of the current state still marks it saved.
        let now = h.save_point();
        h.mark_saved_at(now, fp);
        assert!(!h.is_dirty());
        assert_eq!(h.base, fp);
        // A brush stroke that grows past the budget trims too.
        let mut h = History::with_budget(None, one * 2);
        h.push(sized("a", 64));
        h.push(sized("stroke", 64));
        assert!(h.extend_last(|e| e.diffs.extend(sized("more", 64).diffs)));
        assert_eq!((h.undo_len(), h.dropped()), (1, Dropped::Trimmed));
    }

    #[test]
    fn closed_histories_are_kept_while_they_fit_least_recently_closed_first() {
        let one = sized("a", 64).bytes();
        let fp = |n| Some(Fingerprint { size: n, mtime_ns: n as i64 });
        let mut cache: HistoryCache<u32> = HistoryCache::with_limits(2, one * 3, one * 10);
        for k in 1..=3u32 {
            let h = cache.open(&k, fp(k.into()));
            lock(&h).push(sized("edit", 64));
        }
        assert_eq!(cache.len(), 3, "open histories are never let go");
        cache.close(&1);
        cache.close(&2);
        cache.close(&3);
        assert_eq!(cache.len(), 2, "two closed ones kept");
        // 1 was closed first and let go: a reopen on its file starts afresh and says why.
        let h1 = cache.open(&1, fp(1));
        {
            let h1 = lock(&h1);
            assert_eq!((h1.undo_len(), h1.nothing_to_undo()), (0, NOTHING_LEFT_EVICTED));
        }
        // 3 is still there for a reopen.
        let h3 = cache.open(&3, fp(3));
        assert_eq!(lock(&h3).undo_len(), 1);
        // Over the total: closed histories go until it fits.
        lock(&h3).push(sized("edit", 64));
        lock(&h3).push(sized("edit", 64));
        cache.close(&3);
        assert!(cache.bytes() <= one * 3, "{} > {}", cache.bytes(), one * 3);
        // Another file under the same key: a fresh history, no eviction note.
        let other = cache.open(&2, fp(99));
        assert_eq!(lock(&other).nothing_to_undo(), "Nothing to undo");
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

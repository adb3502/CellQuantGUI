//! Dense display indices for label ids.
//!
//! The webview's label textures carry a small dense index per cell instead of
//! the raw id, so per-cell state costs one texel per cell however large or
//! sparse the ids are. Indices are assigned in first-seen order per store;
//! 0 (background) is always index 0.

use std::collections::HashMap;

#[derive(Debug)]
pub struct DisplayIndex {
    by_id: HashMap<u32, u32>,
    /// `ids[index]` is the id of `index`; `ids[0] == 0`.
    ids: Vec<u32>,
    /// Pairs assigned since the last `take_new`.
    new: Vec<(u32, u32)>,
}

impl Default for DisplayIndex {
    fn default() -> Self {
        DisplayIndex { by_id: HashMap::new(), ids: vec![0], new: Vec::new() }
    }
}

impl DisplayIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// The index of `id`, assigning the next one on first sight.
    pub fn index_of(&mut self, id: u32) -> u32 {
        if id == 0 {
            return 0;
        }
        if let Some(&index) = self.by_id.get(&id) {
            return index;
        }
        let index = self.ids.len() as u32;
        self.ids.push(id);
        self.by_id.insert(id, index);
        self.new.push((index, id));
        index
    }

    /// The id of `index`; 0 for background or an index never assigned.
    pub fn id_of(&self, index: u32) -> u32 {
        self.ids.get(index as usize).copied().unwrap_or(0)
    }

    /// Drain the `(index, id)` pairs assigned since the last call.
    pub fn take_new(&mut self) -> Vec<(u32, u32)> {
        std::mem::take(&mut self.new)
    }

    /// Write the index of each id in `ids` to `out`, assigning new ones as needed.
    pub fn map_into(&mut self, ids: &[u32], out: &mut Vec<u32>) {
        out.clear();
        out.reserve(ids.len());
        let (mut last_id, mut last_index) = (0u32, 0u32);
        for &id in ids {
            if id != last_id {
                last_id = id;
                last_index = self.index_of(id);
            }
            out.push(last_index);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assigns_in_first_seen_order_and_reports_each_pair_once() {
        let mut ix = DisplayIndex::new();
        assert_eq!(ix.index_of(0), 0);
        assert_eq!(ix.index_of(4_000_000_000), 1);
        assert_eq!(ix.index_of(7), 2);
        assert_eq!(ix.index_of(4_000_000_000), 1);
        assert_eq!((ix.id_of(1), ix.id_of(2), ix.id_of(0), ix.id_of(99)), (4_000_000_000, 7, 0, 0));
        assert_eq!(ix.take_new(), vec![(1, 4_000_000_000), (2, 7)]);
        assert!(ix.take_new().is_empty());
        let mut out = Vec::new();
        ix.map_into(&[0, 7, 7, 9, 0], &mut out);
        assert_eq!(out, vec![0, 2, 2, 3, 0]);
        assert_eq!(ix.take_new(), vec![(3, 9)]);
    }
}

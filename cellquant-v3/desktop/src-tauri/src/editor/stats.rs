//! The cell index: area and bounding box of every label, and the largest id.
//!
//! This is the only code that reads a whole mask file. The scan runs on a
//! background thread so opening an image never waits for it; viewing and
//! picking work meanwhile, and edits wait for [`CellStats::wait_ready`].
//!
//! A scan ends in exactly one of two states: ready (the index is complete) or
//! failed (an error, and no index at all: no cells and no `max_id`). Closing
//! the store cancels its scan, which then fails with [`cancelled`].
//! [`CellStats::rescan`] starts over on the same handle (a discard reloads the
//! labels from disk); a scan it replaced can no longer finish anything.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::labels::{LabelStore, MaskSource};
use super::npy::{self, NpyHeader};
use super::EditorError;

/// One cell. `bbox` is `[x0, y0, x1, y1]` with exclusive ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct CellStat {
    pub id: u32,
    pub area: u64,
    pub bbox: [u32; 4],
}

#[derive(Default)]
enum Phase {
    #[default]
    Scanning,
    Ready {
        cells: HashMap<u32, CellStat>,
        max_id: u32,
    },
    Failed(EditorError),
}

#[derive(Default)]
struct Inner {
    phase: Mutex<Phase>,
    done: Condvar,
    /// The running scan's cancel flag (each scan has its own).
    cancel: Mutex<Arc<AtomicBool>>,
    /// Which scan may finish: a replaced scan's result is dropped.
    generation: AtomicU64,
}

/// A handle on one store's cell index; clones share it.
#[derive(Clone, Default)]
pub struct CellStats {
    inner: Arc<Inner>,
}

/// The error a cancelled scan fails with.
pub fn cancelled() -> EditorError {
    EditorError::Invalid("the cell scan was cancelled".into())
}

/// Bytes read per scan step; the mask is opened and checked once per step and
/// not held open between steps.
const BAND_BYTES: usize = 8 << 20;

/// Ends the scan as failed if its thread stops without finishing (a panic).
struct FinishGuard(CellStats, u64);

impl Drop for FinishGuard {
    fn drop(&mut self) {
        let mut phase = self.0.lock();
        if matches!(*phase, Phase::Scanning) && self.0.inner.generation.load(Ordering::SeqCst) == self.1 {
            *phase = Phase::Failed(EditorError::Io("the cell scan stopped unexpectedly".into()));
            self.0.inner.done.notify_all();
        }
    }
}

impl CellStats {
    /// Start scanning `store`'s mask on a background thread and return at once.
    pub fn scan(store: &LabelStore) -> CellStats {
        let stats = CellStats::default();
        stats.start(store);
        stats
    }

    /// Start again from the store's file as it is now: the index is not ready
    /// until this scan ends, and the scan it replaces is cancelled.
    pub fn rescan(&self, store: &LabelStore) {
        self.cancel();
        self.start(store);
    }

    fn start(&self, store: &LabelStore) {
        let cancel = Arc::new(AtomicBool::new(false));
        let generation = {
            // Under the phase lock, so no old scan finishes in between.
            let mut phase = self.lock();
            *phase = Phase::Scanning;
            *self.inner.cancel.lock().unwrap_or_else(|e| e.into_inner()) = Arc::clone(&cancel);
            self.inner.generation.fetch_add(1, Ordering::SeqCst) + 1
        };
        let source = store.source();
        if source.header.is_none() {
            self.finish(generation, Ok(HashMap::new()));
            return;
        }
        let guard = FinishGuard(self.clone(), generation);
        let spawned = std::thread::Builder::new().name("editor cell scan".into()).spawn(move || {
            let mut cells = HashMap::new();
            let result = scan_file(&source, &cancel, &mut cells).map(|()| cells);
            if let Err(e) = &result {
                if *e != cancelled() {
                    eprintln!("editor: cell scan failed: {e}");
                }
            }
            guard.0.finish(guard.1, result);
        });
        if let Err(e) = spawned {
            self.finish(generation, Err(EditorError::Io(format!("could not start the cell scan: {e}"))));
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Phase> {
        self.inner.phase.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn finish(&self, generation: u64, result: Result<HashMap<u32, CellStat>, EditorError>) {
        let mut phase = self.lock();
        if self.inner.generation.load(Ordering::SeqCst) != generation {
            return; // replaced by a newer scan
        }
        *phase = match result {
            Ok(cells) => Phase::Ready { max_id: cells.keys().copied().max().unwrap_or(0), cells },
            Err(e) => Phase::Failed(e),
        };
        self.inner.done.notify_all();
    }

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.inner.cancel.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Stop the scan at its next step; it then fails with [`cancelled`].
    pub fn cancel(&self) {
        self.cancel_flag().store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag().load(Ordering::SeqCst)
    }

    /// The scan finished and the index is complete.
    pub fn ready(&self) -> bool {
        matches!(*self.lock(), Phase::Ready { .. })
    }

    /// Why the scan failed, if it did. A failed scan has no index.
    pub fn error(&self) -> Option<EditorError> {
        match &*self.lock() {
            Phase::Failed(e) => Some(e.clone()),
            _ => None,
        }
    }

    /// Block until the scan ends: `Ok` when the index is complete, the scan's
    /// error when it failed (edits must not proceed then).
    pub fn wait_ready(&self) -> Result<(), EditorError> {
        let mut phase = self.lock();
        loop {
            match &*phase {
                Phase::Scanning => phase = self.inner.done.wait(phase).unwrap_or_else(|e| e.into_inner()),
                Phase::Ready { .. } => return Ok(()),
                Phase::Failed(e) => return Err(e.clone()),
            }
        }
    }

    /// One cell; `None` if absent or the index is not ready.
    pub fn get(&self, id: u32) -> Option<CellStat> {
        match &*self.lock() {
            Phase::Ready { cells, .. } => cells.get(&id).copied(),
            _ => None,
        }
    }

    /// The largest id in the mask; 0 when empty or the index is not ready.
    pub fn max_id(&self) -> u32 {
        match &*self.lock() {
            Phase::Ready { max_id, .. } => *max_id,
            _ => 0,
        }
    }

    /// Record an edit: each of `set` replaces (or adds) its cell, and each id
    /// in `removed` is dropped. `max_id` stays the largest id present. Only a
    /// ready index is updated (edits wait for the scan).
    pub(crate) fn update(&self, set: &[CellStat], removed: &[u32]) {
        let mut phase = self.lock();
        let Phase::Ready { cells, max_id } = &mut *phase else { return };
        let mut lost_max = false;
        for id in removed {
            if cells.remove(id).is_some() && *id == *max_id {
                lost_max = true;
            }
        }
        for c in set {
            cells.insert(c.id, *c);
        }
        *max_id = if lost_max {
            cells.keys().copied().max().unwrap_or(0)
        } else {
            set.iter().map(|c| c.id).fold(*max_id, u32::max)
        };
    }

    /// Every cell, by id; empty when the index is not ready.
    pub fn cells(&self) -> Vec<CellStat> {
        let mut cells: Vec<CellStat> = match &*self.lock() {
            Phase::Ready { cells, .. } => cells.values().copied().collect(),
            _ => Vec::new(),
        };
        cells.sort_unstable_by_key(|c| c.id);
        cells
    }
}

/// Add a run of `len` pixels of `id` along a line to `cells`. `(x, y)` is the
/// run's first pixel; `along_x` says whether the run extends in x or in y.
fn add_run(cells: &mut HashMap<u32, CellStat>, id: u32, x: u32, y: u32, len: u32, along_x: bool) {
    let (x1, y1) = if along_x { (x + len, y + 1) } else { (x + 1, y + len) };
    let c = cells.entry(id).or_insert(CellStat { id, area: 0, bbox: [x, y, x1, y1] });
    c.area += len as u64;
    c.bbox[0] = c.bbox[0].min(x);
    c.bbox[1] = c.bbox[1].min(y);
    c.bbox[2] = c.bbox[2].max(x1);
    c.bbox[3] = c.bbox[3].max(y1);
}

/// Read the whole file line by line (rows, or columns in Fortran order),
/// skipping all-zero lines without decoding them. Each band is one checked
/// read (see [`MaskSource::read`]), so a replaced file fails the scan with
/// `Conflict` and the file is never held open between bands.
fn scan_file(source: &MaskSource, cancel: &AtomicBool, cells: &mut HashMap<u32, CellStat>) -> Result<(), EditorError> {
    let hdr: NpyHeader = source.header.expect("a scanned store has a mask file");
    let (lines, line_len) = if hdr.fortran { (hdr.width, hdr.height) } else { (hdr.height, hdr.width) };
    let line_bytes = line_len as usize * hdr.dtype.size();
    let lines_per_band = (BAND_BYTES / line_bytes.max(1)).max(1) as u32;
    let zeros = vec![0u8; line_bytes];
    let mut raw = Vec::new();
    let mut line = vec![0u32; line_len as usize];
    let mut first = 0u32;
    while first < lines {
        if cancel.load(Ordering::SeqCst) {
            return Err(cancelled());
        }
        let n = lines_per_band.min(lines - first);
        raw.resize(n as usize * line_bytes, 0);
        let offset = hdr.data_offset + first as u64 * line_bytes as u64;
        source.read(|file, _| npy::read_exact_at(file, offset, &mut raw))?;
        for (k, bytes) in raw.chunks_exact(line_bytes).enumerate() {
            // Slice equality is a memcmp: cheap even in debug builds.
            if bytes == &zeros[..] {
                continue;
            }
            npy::decode(hdr.dtype, bytes, &mut line)?;
            let l = first + k as u32;
            let mut i = 0usize;
            while i < line.len() {
                let id = line[i];
                let start = i;
                while i < line.len() && line[i] == id {
                    i += 1;
                }
                if id != 0 {
                    let (s, len) = (start as u32, (i - start) as u32);
                    if hdr.fortran {
                        add_run(cells, id, l, s, len, false);
                    } else {
                        add_run(cells, id, s, l, len, true);
                    }
                }
            }
        }
        first += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scan_thread_that_dies_still_ends_the_scan() {
        let stats = CellStats::default();
        let guard = FinishGuard(stats.clone(), 0);
        let died = std::thread::spawn(move || {
            let _guard = guard;
            panic!("scan thread died");
        })
        .join();
        assert!(died.is_err());
        assert_eq!(stats.wait_ready(), Err(EditorError::Io("the cell scan stopped unexpectedly".into())));
        assert!(!stats.ready());
    }
}

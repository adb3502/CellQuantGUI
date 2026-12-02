//! The cell index: area and bounding box of every label, and the largest id.
//!
//! This is the only code that reads a whole mask file. The scan runs on a
//! background thread so opening an image never waits for it; viewing and
//! picking work meanwhile, and edits wait for [`CellStats::wait_ready`].

use std::collections::HashMap;
use std::fs::File;
use std::sync::{Arc, Condvar, Mutex};

use super::labels::{open_mask, LabelStore};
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
struct State {
    ready: bool,
    cells: HashMap<u32, CellStat>,
    max_id: u32,
    error: Option<EditorError>,
}

/// A handle on one store's cell index; clones share it.
#[derive(Clone, Default)]
pub struct CellStats {
    inner: Arc<(Mutex<State>, Condvar)>,
}

/// Bytes read per scan step.
const BAND_BYTES: usize = 8 << 20;

impl CellStats {
    /// Start scanning `store`'s mask on a background thread and return at once.
    pub fn scan(store: &LabelStore) -> CellStats {
        let stats = CellStats::default();
        match store.source() {
            Some((path, header)) => {
                let (path, header, done) = (path.clone(), *header, stats.clone());
                std::thread::Builder::new()
                    .name("editor cell scan".into())
                    .spawn(move || {
                        let mut cells = HashMap::new();
                        // Its own handle, closed when the scan ends.
                        let error = open_mask(&path, &header)
                            .and_then(|file| scan_file(&file, &header, &mut cells))
                            .err();
                        if let Some(e) = &error {
                            eprintln!("editor: cell scan failed: {e}");
                        }
                        done.finish(cells, error);
                    })
                    .expect("spawn the cell scan thread");
            }
            None => stats.finish(HashMap::new(), None),
        }
        stats
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.inner.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn finish(&self, cells: HashMap<u32, CellStat>, error: Option<EditorError>) {
        let mut s = self.lock();
        s.max_id = cells.keys().copied().max().unwrap_or(0);
        s.cells = cells;
        s.error = error;
        s.ready = true;
        self.inner.1.notify_all();
    }

    pub fn ready(&self) -> bool {
        self.lock().ready
    }

    /// Block until the scan has finished.
    pub fn wait_ready(&self) {
        let mut s = self.lock();
        while !s.ready {
            s = self.inner.1.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Why the scan failed, if it did. A failed scan is ready but incomplete,
    /// and must not be trusted for edits.
    pub fn error(&self) -> Option<EditorError> {
        self.lock().error.clone()
    }

    pub fn get(&self, id: u32) -> Option<CellStat> {
        self.lock().cells.get(&id).copied()
    }

    /// The largest id in the mask; 0 before the scan is ready or when empty.
    pub fn max_id(&self) -> u32 {
        self.lock().max_id
    }

    /// Every cell, by id.
    pub fn cells(&self) -> Vec<CellStat> {
        let mut cells: Vec<CellStat> = self.lock().cells.values().copied().collect();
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
/// skipping all-zero lines without decoding them.
fn scan_file(file: &File, hdr: &NpyHeader, cells: &mut HashMap<u32, CellStat>) -> Result<(), EditorError> {
    let (lines, line_len) = if hdr.fortran { (hdr.width, hdr.height) } else { (hdr.height, hdr.width) };
    let line_bytes = line_len as usize * hdr.dtype.size();
    let lines_per_band = (BAND_BYTES / line_bytes.max(1)).max(1) as u32;
    let zeros = vec![0u8; line_bytes];
    let mut raw = Vec::new();
    let mut line = vec![0u32; line_len as usize];
    let mut first = 0u32;
    while first < lines {
        let n = lines_per_band.min(lines - first);
        raw.resize(n as usize * line_bytes, 0);
        npy::read_exact_at(file, hdr.data_offset + first as u64 * line_bytes as u64, &mut raw)?;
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

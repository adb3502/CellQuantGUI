//! Reader for the engine's image pyramids (format v1, written by
//! `cellquant.editor.pyramid`).
//!
//! `<dir>/meta.json` describes the levels; `L{n}.bin` holds level n's tiles in
//! row-major order, each a full 512×512 little-endian slot zero-padded past
//! the image edge, row 0 at the top. Tiles are read with positioned reads and
//! cropped to the image.
//!
//! A pyramid still being built (coarse levels first) has `meta.partial.json`
//! instead of `meta.json`, and only the levels already written: an `L{n}.bin`
//! appears whole (the engine renames it into place). Such a pyramid opens; a
//! level that is not there yet reads as [`EditorError::NotFound`] and
//! [`Pyramid::level_ready`] says when it is.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Deserialize;

use super::npy::read_exact_at;
use super::EditorError;

/// Tile edge in pixels, for images and labels alike.
pub const TILE: u32 = 512;

/// Number of levels for a `width`×`height` plane: level n+1 halves level n
/// (rounding up) and the last level is the first whose longer side is at most
/// one tile. Same rule as the engine's pyramid builder.
pub fn level_count(width: u32, height: u32) -> u8 {
    let (mut w, mut h, mut n) = (width.max(1), height.max(1), 1u8);
    while w.max(h) > TILE {
        w = w.div_ceil(2);
        h = h.div_ceil(2);
        n += 1;
    }
    n
}

/// Pixel element type of a pyramid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PixelType {
    U16,
    F32,
}

impl PixelType {
    pub fn size(self) -> usize {
        match self {
            Self::U16 => 2,
            Self::F32 => 4,
        }
    }

    /// The name the engine and the webview use: `"u16"` or `"f32"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::U16 => "u16",
            Self::F32 => "f32",
        }
    }
}

/// One tile's pixels, cropped to the tile's real width and height, row-major.
#[derive(Debug, Clone, PartialEq)]
pub enum TileData {
    U16(Vec<u16>),
    F32(Vec<f32>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct PyramidLevel {
    pub width: u32,
    pub height: u32,
    pub cols: u32,
    pub rows: u32,
}

#[derive(Deserialize)]
struct Meta {
    version: u32,
    width: u32,
    height: u32,
    dtype: PixelType,
    tile: u32,
    levels: Vec<PyramidLevel>,
    display_min: f64,
    display_max: f64,
}

/// An open pyramid. Holding the level files open also keeps the engine's
/// cache pruning from deleting the directory while it is displayed (the
/// engine does not prune a pyramid it is building).
pub struct Pyramid {
    pub dir: PathBuf,
    pub width: u32,
    pub height: u32,
    pub dtype: PixelType,
    pub levels: Vec<PyramidLevel>,
    pub display_min: f64,
    pub display_max: f64,
    /// Each level's file, opened once it is there.
    files: Vec<OnceLock<File>>,
}

fn invalid(dir: &Path, what: impl std::fmt::Display) -> EditorError {
    EditorError::Invalid(format!("pyramid {}: {what}", dir.display()))
}

impl Pyramid {
    /// Open a finished pyramid, or one being built (its `meta.partial.json`,
    /// with the levels written so far).
    pub fn open(dir: &Path) -> Result<Pyramid, EditorError> {
        let (raw, complete) = match std::fs::read(dir.join("meta.json")) {
            Ok(raw) => (raw, true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => match std::fs::read(dir.join("meta.partial.json")) {
                Ok(raw) => (raw, false),
                Err(_) => return Err(e.into()),
            },
            Err(e) => return Err(e.into()),
        };
        let name = if complete { "meta.json" } else { "meta.partial.json" };
        let meta: Meta = serde_json::from_slice(&raw).map_err(|e| invalid(dir, format!("bad {name}: {e}")))?;
        if meta.version != 1 {
            return Err(invalid(dir, format!("unsupported version {}", meta.version)));
        }
        if meta.tile != TILE {
            return Err(invalid(dir, format!("unsupported tile size {}", meta.tile)));
        }
        if meta.levels.is_empty() || meta.levels[0].width != meta.width || meta.levels[0].height != meta.height {
            return Err(invalid(dir, "level 0 does not match the image size"));
        }
        for (n, level) in meta.levels.iter().enumerate() {
            if level.cols != level.width.div_ceil(TILE) || level.rows != level.height.div_ceil(TILE) {
                return Err(invalid(dir, format!("level {n} has a wrong tile grid")));
            }
        }
        let pyr = Pyramid {
            dir: dir.to_path_buf(),
            width: meta.width,
            height: meta.height,
            dtype: meta.dtype,
            files: meta.levels.iter().map(|_| OnceLock::new()).collect(),
            levels: meta.levels,
            display_min: meta.display_min,
            display_max: meta.display_max,
        };
        for n in 0..pyr.levels.len() {
            match pyr.open_level(n) {
                Ok(_) => {}
                // Not written yet: only a pyramid still being built may lack a level.
                Err(e) if !complete && matches!(e, EditorError::NotFound(_)) => {}
                Err(e) => return Err(e),
            }
        }
        if !pyr.level_ready(pyr.coarsest()) {
            return Err(EditorError::NotFound(format!("pyramid {}: no level is written yet", dir.display())));
        }
        Ok(pyr)
    }

    fn coarsest(&self) -> u8 {
        (self.levels.len() - 1) as u8
    }

    /// The file of level `n`, opened the first time it is there (whole).
    fn open_level(&self, n: usize) -> Result<&File, EditorError> {
        if let Some(f) = self.files[n].get() {
            return Ok(f);
        }
        let path = self.dir.join(format!("L{n}.bin"));
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(EditorError::NotFound(format!("pyramid level {n} of {} is not built yet", self.dir.display())))
            }
            Err(e) => return Err(e.into()),
        };
        let l = &self.levels[n];
        let slot = (TILE * TILE) as u64 * self.dtype.size() as u64;
        if file.metadata()?.len() < slot * l.cols as u64 * l.rows as u64 {
            return Err(invalid(&self.dir, format!("L{n}.bin is truncated")));
        }
        let _ = self.files[n].set(file);
        Ok(self.files[n].get().expect("set above"))
    }

    /// Whether level `n` can be read (it is written whole).
    pub fn level_ready(&self, level: u8) -> bool {
        (level as usize) < self.levels.len() && self.open_level(level as usize).is_ok()
    }

    /// The finest level from which every coarser one is written: 0 once the
    /// pyramid is complete.
    pub fn ready_from(&self) -> u8 {
        let mut from = self.coarsest();
        while from > 0 && self.level_ready(from - 1) {
            from -= 1;
        }
        from
    }

    /// Real (cropped) width and height of a tile.
    pub fn tile_size(&self, level: u8, tx: u32, ty: u32) -> Result<(u32, u32), EditorError> {
        let l = self
            .levels
            .get(level as usize)
            .ok_or_else(|| EditorError::Invalid(format!("no pyramid level {level}")))?;
        if tx >= l.cols || ty >= l.rows {
            return Err(EditorError::Invalid(format!("no tile ({tx}, {ty}) at level {level}")));
        }
        Ok(((l.width - tx * TILE).min(TILE), (l.height - ty * TILE).min(TILE)))
    }

    pub fn read_tile(&self, level: u8, tx: u32, ty: u32) -> Result<TileData, EditorError> {
        let (w, h) = self.tile_size(level, tx, ty)?;
        let l = &self.levels[level as usize];
        let size = self.dtype.size();
        let slot_bytes = (TILE * TILE) as u64 * size as u64;
        let offset = (ty as u64 * l.cols as u64 + tx as u64) * slot_bytes;
        // Only the rows that hold image pixels; each row is cropped below.
        let mut raw = vec![0u8; h as usize * TILE as usize * size];
        read_exact_at(self.open_level(level as usize)?, offset, &mut raw)?;
        let rows = raw.chunks_exact(TILE as usize * size).map(|row| &row[..w as usize * size]);
        Ok(match self.dtype {
            PixelType::U16 => TileData::U16(
                rows.flat_map(|r| r.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]))).collect(),
            ),
            PixelType::F32 => TileData::F32(
                rows.flat_map(|r| r.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect(),
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/editor/pyramid_small")
    }

    /// The fixture pyramid as a build in progress: only `levels` written.
    fn partial_copy(levels: &[u8]) -> tempfile::TempDir {
        let dir = tempfile::Builder::new().prefix("cq partial pyramid ").tempdir().unwrap();
        std::fs::copy(fixture().join("meta.json"), dir.path().join("meta.partial.json")).unwrap();
        for n in levels {
            std::fs::copy(fixture().join(format!("L{n}.bin")), dir.path().join(format!("L{n}.bin"))).unwrap();
        }
        dir
    }

    #[test]
    fn a_pyramid_being_built_opens_and_its_levels_become_readable_as_they_land() {
        let dir = partial_copy(&[2]);
        std::fs::write(dir.path().join("L1.bin.part-77-abc"), b"half a level").unwrap();
        let pyr = Pyramid::open(dir.path()).unwrap();
        let whole = Pyramid::open(&fixture()).unwrap();
        assert_eq!((pyr.width, pyr.height, pyr.levels.len()), (1300, 700, 3));
        assert_eq!(pyr.ready_from(), 2);
        assert!(pyr.level_ready(2) && !pyr.level_ready(1) && !pyr.level_ready(0) && !pyr.level_ready(9));
        assert_eq!(pyr.read_tile(2, 0, 0).unwrap(), whole.read_tile(2, 0, 0).unwrap());
        assert!(matches!(pyr.read_tile(0, 0, 0), Err(EditorError::NotFound(_))));

        // The engine renames each level into place once it is whole.
        std::fs::copy(fixture().join("L1.bin"), dir.path().join("L1.bin")).unwrap();
        assert_eq!(pyr.ready_from(), 1);
        std::fs::copy(fixture().join("L0.bin"), dir.path().join("L0.bin")).unwrap();
        assert_eq!(pyr.ready_from(), 0);
        assert_eq!(pyr.read_tile(0, 2, 1).unwrap(), whole.read_tile(0, 2, 1).unwrap());
    }

    #[test]
    fn a_finished_pyramid_must_have_every_level_and_an_unstarted_one_does_not_open() {
        let dir = partial_copy(&[2, 1]);
        std::fs::rename(dir.path().join("meta.partial.json"), dir.path().join("meta.json")).unwrap();
        assert!(Pyramid::open(dir.path()).is_err(), "meta.json promises every level");

        let none = partial_copy(&[]);
        assert!(matches!(Pyramid::open(none.path()), Err(EditorError::NotFound(_))));
        let empty = tempfile::Builder::new().prefix("cq no pyramid ").tempdir().unwrap();
        assert!(Pyramid::open(empty.path()).is_err());
    }

    #[test]
    fn level_count_matches_the_engine_rule() {
        assert_eq!(level_count(1300, 700), 3);
        assert_eq!(level_count(512, 512), 1);
        assert_eq!(level_count(513, 10), 2);
        assert_eq!(level_count(20_000, 20_000), 7);
        assert_eq!(level_count(4096, 4096), 4);
    }
}

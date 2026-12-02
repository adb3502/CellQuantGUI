//! Reader for the engine's image pyramids (format v1, written by
//! `cellquant.editor.pyramid`).
//!
//! `<dir>/meta.json` describes the levels; `L{n}.bin` holds level n's tiles in
//! row-major order, each a full 512×512 little-endian slot zero-padded past
//! the image edge, row 0 at the top. Tiles are read with positioned reads and
//! cropped to the image.

use std::fs::File;
use std::path::{Path, PathBuf};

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
/// cache pruning from deleting the directory while it is displayed.
pub struct Pyramid {
    pub dir: PathBuf,
    pub width: u32,
    pub height: u32,
    pub dtype: PixelType,
    pub levels: Vec<PyramidLevel>,
    pub display_min: f64,
    pub display_max: f64,
    files: Vec<File>,
}

fn invalid(dir: &Path, what: impl std::fmt::Display) -> EditorError {
    EditorError::Invalid(format!("pyramid {}: {what}", dir.display()))
}

impl Pyramid {
    pub fn open(dir: &Path) -> Result<Pyramid, EditorError> {
        let raw = std::fs::read(dir.join("meta.json"))?;
        let meta: Meta = serde_json::from_slice(&raw).map_err(|e| invalid(dir, format!("bad meta.json: {e}")))?;
        if meta.version != 1 {
            return Err(invalid(dir, format!("unsupported version {}", meta.version)));
        }
        if meta.tile != TILE {
            return Err(invalid(dir, format!("unsupported tile size {}", meta.tile)));
        }
        if meta.levels.is_empty() || meta.levels[0].width != meta.width || meta.levels[0].height != meta.height {
            return Err(invalid(dir, "level 0 does not match the image size"));
        }
        let slot = (TILE * TILE) as u64 * meta.dtype.size() as u64;
        let mut files = Vec::with_capacity(meta.levels.len());
        for (n, level) in meta.levels.iter().enumerate() {
            if level.cols != level.width.div_ceil(TILE) || level.rows != level.height.div_ceil(TILE) {
                return Err(invalid(dir, format!("level {n} has a wrong tile grid")));
            }
            let file = File::open(dir.join(format!("L{n}.bin")))?;
            if file.metadata()?.len() < slot * level.cols as u64 * level.rows as u64 {
                return Err(invalid(dir, format!("L{n}.bin is truncated")));
            }
            files.push(file);
        }
        Ok(Pyramid {
            dir: dir.to_path_buf(),
            width: meta.width,
            height: meta.height,
            dtype: meta.dtype,
            levels: meta.levels,
            display_min: meta.display_min,
            display_max: meta.display_max,
            files,
        })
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
        read_exact_at(&self.files[level as usize], offset, &mut raw)?;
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

    #[test]
    fn level_count_matches_the_engine_rule() {
        assert_eq!(level_count(1300, 700), 3);
        assert_eq!(level_count(512, 512), 1);
        assert_eq!(level_count(513, 10), 2);
        assert_eq!(level_count(20_000, 20_000), 7);
        assert_eq!(level_count(4096, 4096), 4);
    }
}

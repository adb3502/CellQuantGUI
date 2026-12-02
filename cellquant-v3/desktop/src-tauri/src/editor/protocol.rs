//! Binary wire format of `editor_tiles`.
//!
//! A batch is a sequence of records. Each record is a 20-byte little-endian
//! header followed by `len` payload bytes:
//!
//! ```text
//! [layer u8][level u8][dtype u8][apron u8][tx u32][ty u32][w u16][h u16][len u32]
//! ```
//!
//! * `layer` 0 is labels, as dense display indices (`dtype` 3 = u32) with a
//!   1-pixel apron (`apron` 1): the payload is `(w+2)·(h+2)` values, row-major.
//! * `layer` 1+i is image channel i, `dtype` 1 = u16 or 2 = f32, `apron` 0,
//!   `w·h` values, row-major, row 0 at the top.
//! * Every batch ends with one record of `layer` 255 (`dtype` 3, all other
//!   header fields 0) whose payload is the `(index u32, id u32)` pairs first
//!   assigned while encoding this batch (empty when there are none).
//!
//! `w` and `h` are the tile's real size, cropped at the image edge.

pub const DTYPE_U16: u8 = 1;
pub const DTYPE_F32: u8 = 2;
pub const DTYPE_U32: u8 = 3;
/// Layer of the closing `(index, id)` record.
pub const LAYER_INDEX_PAIRS: u8 = 255;
pub const HEADER_BYTES: usize = 20;

#[allow(clippy::too_many_arguments)]
fn push_header(out: &mut Vec<u8>, layer: u8, level: u8, dtype: u8, apron: u8, tx: u32, ty: u32, w: u16, h: u16, len: usize) {
    out.extend([layer, level, dtype, apron]);
    out.extend(tx.to_le_bytes());
    out.extend(ty.to_le_bytes());
    out.extend(w.to_le_bytes());
    out.extend(h.to_le_bytes());
    out.extend(u32::try_from(len).expect("tile payload fits in u32").to_le_bytes());
}

/// A label tile: `indices` holds `(w+2)·(h+2)` dense indices including the apron.
pub fn push_label_tile(out: &mut Vec<u8>, level: u8, tx: u32, ty: u32, w: u16, h: u16, indices: &[u32]) {
    assert_eq!(indices.len(), (w as usize + 2) * (h as usize + 2));
    push_header(out, 0, level, DTYPE_U32, 1, tx, ty, w, h, indices.len() * 4);
    out.reserve(indices.len() * 4);
    indices.iter().for_each(|v| out.extend(v.to_le_bytes()));
}

#[allow(clippy::too_many_arguments)]
pub fn push_u16_tile(out: &mut Vec<u8>, layer: u8, level: u8, tx: u32, ty: u32, w: u16, h: u16, data: &[u16]) {
    assert_eq!(data.len(), w as usize * h as usize);
    push_header(out, layer, level, DTYPE_U16, 0, tx, ty, w, h, data.len() * 2);
    out.reserve(data.len() * 2);
    data.iter().for_each(|v| out.extend(v.to_le_bytes()));
}

#[allow(clippy::too_many_arguments)]
pub fn push_f32_tile(out: &mut Vec<u8>, layer: u8, level: u8, tx: u32, ty: u32, w: u16, h: u16, data: &[f32]) {
    assert_eq!(data.len(), w as usize * h as usize);
    push_header(out, layer, level, DTYPE_F32, 0, tx, ty, w, h, data.len() * 4);
    out.reserve(data.len() * 4);
    data.iter().for_each(|v| out.extend(v.to_le_bytes()));
}

/// The closing record of a batch.
pub fn push_index_pairs(out: &mut Vec<u8>, pairs: &[(u32, u32)]) {
    push_header(out, LAYER_INDEX_PAIRS, 0, DTYPE_U32, 0, 0, 0, 0, 0, pairs.len() * 8);
    for (index, id) in pairs {
        out.extend(index.to_le_bytes());
        out.extend(id.to_le_bytes());
    }
}

/// One changed rectangle of a level-0 label tile, as an edit returns it:
/// `[x, x + w) × [y, y + h)` in the tile's apron coordinates ((0, 0) is the
/// apron's corner, (1, 1) the tile's first own pixel), and the dense indices
/// now there, row-major.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelPatch {
    pub tx: u32,
    pub ty: u32,
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
    pub data: Vec<u32>,
}

/// An edit result (`editor_edit`, `editor_undo`, `editor_redo`):
///
/// ```text
/// [json_len u32][json: json_len bytes, UTF-8]
/// then per patch: [tx u32][ty u32][x u16][y u16][w u16][h u16][w·h × u32]
/// ```
///
/// little-endian; the patches run to the end of the message.
pub fn encode_edit_result(json: &[u8], patches: &[LabelPatch]) -> Vec<u8> {
    let bytes: usize = patches.iter().map(|p| 16 + p.data.len() * 4).sum();
    let mut out = Vec::with_capacity(4 + json.len() + bytes);
    out.extend(u32::try_from(json.len()).expect("edit result JSON fits in u32").to_le_bytes());
    out.extend(json);
    for p in patches {
        assert_eq!(p.data.len(), p.w as usize * p.h as usize);
        out.extend(p.tx.to_le_bytes());
        out.extend(p.ty.to_le_bytes());
        for v in [p.x, p.y, p.w, p.h] {
            out.extend(v.to_le_bytes());
        }
        p.data.iter().for_each(|v| out.extend(v.to_le_bytes()));
    }
    out
}

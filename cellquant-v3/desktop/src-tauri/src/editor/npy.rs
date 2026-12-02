//! Positioned reads of 2-D integer label masks in NumPy's `.npy` format.
//!
//! Only the header is parsed up front; pixels are read on demand with
//! `seek_read`, never memory-mapped (Windows cannot replace a mapped file,
//! and the engine commits saves by replacing it).

use std::fs::File;
use std::os::windows::fs::FileExt;

use super::EditorError;

/// Element types a label mask may have. All are little-endian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabelDtype {
    U8,
    U16,
    I16,
    I32,
    U32,
    I64,
    U64,
}

impl LabelDtype {
    fn parse(descr: &str) -> Option<Self> {
        Some(match descr {
            "|u1" | "<u1" => Self::U8,
            "<u2" => Self::U16,
            "<i2" => Self::I16,
            "<i4" => Self::I32,
            "<u4" => Self::U32,
            "<i8" => Self::I64,
            "<u8" => Self::U64,
            _ => return None,
        })
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::I32 | Self::U32 => 4,
            Self::I64 | Self::U64 => 8,
        }
    }
}

/// What `read_header` learns: enough to locate any pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NpyHeader {
    pub dtype: LabelDtype,
    pub width: u32,
    pub height: u32,
    /// Column-major storage (`fortran_order: True`).
    pub fortran: bool,
    /// Byte offset of the first element.
    pub data_offset: u64,
}

impl NpyHeader {
    /// File offset of pixel (x, y).
    fn offset(&self, x: u32, y: u32) -> u64 {
        let linear = if self.fortran {
            x as u64 * self.height as u64 + y as u64
        } else {
            y as u64 * self.width as u64 + x as u64
        };
        self.data_offset + linear * self.dtype.size() as u64
    }
}

fn invalid(msg: impl Into<String>) -> EditorError {
    EditorError::Invalid(msg.into())
}

fn out_of_range() -> EditorError {
    invalid("label value out of range")
}

/// Fill `buf` from `offset`, looping over short reads.
pub(crate) fn read_exact_at(f: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<(), EditorError> {
    while !buf.is_empty() {
        match f.seek_read(buf, offset) {
            Ok(0) => return Err(EditorError::Io("unexpected end of file".into())),
            Ok(n) => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

/// Parse a version 1.0, 2.0 or 3.0 header of a 2-D integer array.
pub fn read_header(f: &File) -> Result<NpyHeader, EditorError> {
    let mut pre = [0u8; 12];
    let got = f.seek_read(&mut pre, 0)?;
    if got < 10 || &pre[..6] != b"\x93NUMPY" {
        return Err(invalid("not a .npy file"));
    }
    let (len, start) = match pre[6] {
        1 => (u16::from_le_bytes([pre[8], pre[9]]) as usize, 10u64),
        2 | 3 if got >= 12 => (u32::from_le_bytes([pre[8], pre[9], pre[10], pre[11]]) as usize, 12),
        v => return Err(invalid(format!("unsupported .npy version {v}"))),
    };
    if len > 1 << 20 {
        return Err(invalid("the .npy header is too long"));
    }
    let mut raw = vec![0u8; len];
    read_exact_at(f, start, &mut raw)?;
    let text = std::str::from_utf8(&raw).map_err(|_| invalid("the .npy header is not text"))?;

    let descr = dict_value(text, "descr")
        .and_then(|v| v.strip_prefix('\'').and_then(|v| v.split('\'').next()))
        .ok_or_else(|| invalid("the .npy header has no descr"))?;
    let dtype = LabelDtype::parse(descr)
        .ok_or_else(|| invalid(format!("labels must be integers, not {descr}")))?;
    let fortran = match dict_value(text, "fortran_order") {
        Some(v) if v.starts_with("True") => true,
        Some(v) if v.starts_with("False") => false,
        _ => return Err(invalid("the .npy header has no fortran_order")),
    };
    let shape = dict_value(text, "shape")
        .and_then(|v| v.strip_prefix('('))
        .and_then(|v| v.split(')').next())
        .ok_or_else(|| invalid("the .npy header has no shape"))?;
    let dims: Vec<u64> = shape
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('L').parse::<u64>())
        .collect::<Result<_, _>>()
        .map_err(|_| invalid("bad .npy shape"))?;
    let [height, width] = dims[..] else {
        return Err(invalid(format!("a mask must be 2-D, not {}-D", dims.len())));
    };
    let (Ok(width), Ok(height)) = (u32::try_from(width), u32::try_from(height)) else {
        return Err(invalid("the mask is too large"));
    };

    let hdr = NpyHeader { dtype, width, height, fortran, data_offset: start + len as u64 };
    let needed = (width as u64)
        .checked_mul(height as u64)
        .and_then(|n| n.checked_mul(dtype.size() as u64))
        .and_then(|n| n.checked_add(hdr.data_offset))
        .ok_or_else(|| invalid("the mask is too large"))?;
    if f.metadata()?.len() < needed {
        return Err(invalid("the mask file is truncated"));
    }
    Ok(hdr)
}

/// The text after `'key':` in a Python dict literal.
fn dict_value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let at = text.find(&format!("'{key}'"))?;
    let rest = &text[at + key.len() + 2..];
    Some(rest.trim_start().strip_prefix(':')?.trim_start())
}

/// Convert little-endian elements to labels. Fails on a negative value or one
/// above `u32::MAX`.
pub(crate) fn decode(dtype: LabelDtype, bytes: &[u8], out: &mut [u32]) -> Result<(), EditorError> {
    debug_assert_eq!(bytes.len(), out.len() * dtype.size());
    match dtype {
        LabelDtype::U8 => out.iter_mut().zip(bytes).for_each(|(o, &b)| *o = b as u32),
        LabelDtype::U16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = u16::from_le_bytes([c[0], c[1]]) as u32;
            }
        }
        LabelDtype::I16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = u32::try_from(i16::from_le_bytes([c[0], c[1]])).map_err(|_| out_of_range())?;
            }
        }
        LabelDtype::U32 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        LabelDtype::I32 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = u32::try_from(i32::from_le_bytes([c[0], c[1], c[2], c[3]])).map_err(|_| out_of_range())?;
            }
        }
        LabelDtype::I64 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(8)) {
                *o = u32::try_from(i64::from_le_bytes(c.try_into().unwrap())).map_err(|_| out_of_range())?;
            }
        }
        LabelDtype::U64 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(8)) {
                *o = u32::try_from(u64::from_le_bytes(c.try_into().unwrap())).map_err(|_| out_of_range())?;
            }
        }
    }
    Ok(())
}

/// Read the `w`×`h` rectangle at (x0, y0) into `out`, row-major
/// (`out[y * w + x]`).
pub fn read_rect(f: &File, hdr: &NpyHeader, x0: u32, y0: u32, w: u32, h: u32, out: &mut [u32]) -> Result<(), EditorError> {
    read_sampled(f, hdr, x0, y0, 1, w, h, out)
}

/// Read `w`×`h` pixels sampled every `step` pixels from (x0, y0): `out[j * w + i]`
/// is pixel (x0 + i·step, y0 + j·step).
#[allow(clippy::too_many_arguments)]
pub fn read_sampled(
    f: &File,
    hdr: &NpyHeader,
    x0: u32,
    y0: u32,
    step: u32,
    w: u32,
    h: u32,
    out: &mut [u32],
) -> Result<(), EditorError> {
    assert!(step >= 1);
    if out.len() != w as usize * h as usize {
        return Err(invalid("output buffer does not match the rectangle"));
    }
    if w == 0 || h == 0 {
        return Ok(());
    }
    let last_x = x0 as u64 + (w as u64 - 1) * step as u64;
    let last_y = y0 as u64 + (h as u64 - 1) * step as u64;
    if last_x >= hdr.width as u64 || last_y >= hdr.height as u64 {
        return Err(invalid("rectangle outside the mask"));
    }
    let size = hdr.dtype.size();
    // Lines are rows (C order) or columns (Fortran order); each sampled line is
    // one contiguous read spanning its sampled elements.
    let (lines, along, line0, along0, line_len) = if hdr.fortran {
        (w, h, x0, y0, hdr.height)
    } else {
        (h, w, y0, x0, hdr.width)
    };
    let span = (along as usize - 1) * step as usize + 1;

    // A contiguous block (step 1, full lines): one read for everything.
    if step == 1 && along == line_len {
        let mut raw = vec![0u8; out.len() * size];
        let start = if hdr.fortran { hdr.offset(x0, 0) } else { hdr.offset(0, y0) };
        read_exact_at(f, start, &mut raw)?;
        if hdr.fortran {
            let mut col = vec![0u32; h as usize];
            for i in 0..w as usize {
                decode(hdr.dtype, &raw[i * h as usize * size..(i + 1) * h as usize * size], &mut col)?;
                for (j, &v) in col.iter().enumerate() {
                    out[j * w as usize + i] = v;
                }
            }
            return Ok(());
        }
        return decode(hdr.dtype, &raw, out);
    }

    let mut raw = vec![0u8; span * size];
    let mut line = vec![0u32; along as usize];
    let mut one = [0u8; 8];
    for l in 0..lines as usize {
        let line_idx = line0 + l as u32 * step;
        let start = if hdr.fortran { hdr.offset(line_idx, along0) } else { hdr.offset(along0, line_idx) };
        read_exact_at(f, start, &mut raw)?;
        if step == 1 {
            decode(hdr.dtype, &raw, &mut line)?;
        } else {
            for (k, v) in line.iter_mut().enumerate() {
                let at = k * step as usize * size;
                one[..size].copy_from_slice(&raw[at..at + size]);
                let mut value = [0u32];
                decode(hdr.dtype, &one[..size], &mut value)?;
                *v = value[0];
            }
        }
        for (k, &v) in line.iter().enumerate() {
            let at = if hdr.fortran { k * w as usize + l } else { l * w as usize + k };
            out[at] = v;
        }
    }
    Ok(())
}

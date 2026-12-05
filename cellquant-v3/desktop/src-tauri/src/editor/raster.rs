//! Pure rasterisation for the drawing tools: polygon fill, brush and eraser
//! strokes, the split line, grow / shrink by one pixel, and the wand's flood.
//!
//! Nothing here touches the store, the history or Tauri. The shapes come out
//! as row [`Span`]s in level-0 image pixels, clipped to the image; the label
//! work happens on a [`Region`], a dense copy of a rectangle of the label
//! image that the caller fills from level-0 tiles
//! ([`Region::copy_from_tile`]) and turns back into one change per tile
//! ([`Region::tile_changes`]).
//!
//! Coordinates: `x` = column, `y` = row, row 0 at the top. A pixel's centre
//! is at its integer coordinates, as in `skimage.draw.polygon` (Python's
//! `(row, col)` is `(y, x)` here).

use std::collections::{BTreeMap, BTreeSet, HashSet};

use super::pyramid::TILE;

/// The wand's flood is searched inside a square of this side around the click.
pub const FLOOD_BOUND: u32 = 4096;

/// Pixels `x0..x1` of row `y` (`x1` exclusive).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Span {
    pub y: u32,
    pub x0: u32,
    pub x1: u32,
}

/// Sort spans by row then column and merge the ones that overlap or touch.
pub fn normalize(mut spans: Vec<Span>) -> Vec<Span> {
    spans.retain(|s| s.x0 < s.x1);
    spans.sort_unstable();
    let mut out: Vec<Span> = Vec::with_capacity(spans.len());
    for s in spans {
        match out.last_mut() {
            Some(last) if last.y == s.y && s.x0 <= last.x1 => last.x1 = last.x1.max(s.x1),
            _ => out.push(s),
        }
    }
    out
}

/// `[x0, y0, x1, y1)` around the spans, or `None` when there are none.
pub fn spans_bbox(spans: &[Span]) -> Option<[u32; 4]> {
    spans.iter().filter(|s| s.x0 < s.x1).fold(None, |b, s| {
        Some(match b {
            None => [s.x0, s.y, s.x1, s.y + 1],
            Some([x0, y0, x1, y1]) => [x0.min(s.x0), y0.min(s.y), x1.max(s.x1), y1.max(s.y + 1)],
        })
    })
}

/// The number of pixels in (normalized) spans.
pub fn spans_area(spans: &[Span]) -> u64 {
    spans.iter().map(|s| u64::from(s.x1.saturating_sub(s.x0))).sum()
}

/// `bbox` grown by `by` pixels on every side, clipped to the image.
pub fn grow_bbox(bbox: [u32; 4], by: u32, width: u32, height: u32) -> [u32; 4] {
    let [x0, y0, x1, y1] = bbox;
    [x0.saturating_sub(by), y0.saturating_sub(by), x1.saturating_add(by).min(width), y1.saturating_add(by).min(height)]
}

// ---------------------------------------------------------------------------
// Polygon

/// The pixels of `skimage.draw.polygon(rows, cols, shape=(height, width))`
/// for `points` `[x, y]`, exactly: the point-in-polygon test of scikit-image
/// 0.26 (O'Rourke's crossing test in f64, where a pixel on an edge or within
/// 1e-12 of a vertex is inside) over the same bounding box.
///
/// Fewer than 3 points, or a non-finite coordinate, gives no pixels.
pub fn polygon_spans(points: &[[f32; 2]], width: u32, height: u32) -> Vec<Span> {
    if points.len() < 3 || width == 0 || height == 0 || points.iter().flatten().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let xs: Vec<f64> = points.iter().map(|p| f64::from(p[0])).collect();
    let ys: Vec<f64> = points.iter().map(|p| f64::from(p[1])).collect();
    // skimage: min = int(max(0, v.min())), max = min(shape - 1, int(ceil(v.max()))).
    let lo = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min).max(0.0).trunc();
    let hi = |v: &[f64], n: u32| v.iter().copied().fold(f64::NEG_INFINITY, f64::max).ceil().min(f64::from(n) - 1.0);
    let (minr, maxr) = (lo(&ys), hi(&ys, height));
    let (minc, maxc) = (lo(&xs), hi(&xs, width));
    if minr > maxr || minc > maxc {
        return Vec::new();
    }
    let (minr, maxr, minc, maxc) = (minr as i64, maxr as i64, minc as i64, maxc as i64);
    let n = xs.len();
    const EPS: f64 = 1e-12;

    let mut spans = Vec::new();
    // Positions (in minc..=maxc+1) where the right- / left-crossing parity flips.
    let mut flips_r: Vec<i64> = Vec::new();
    let mut flips_l: Vec<i64> = Vec::new();
    for r in minr..=maxr {
        let y = r as f64;
        flips_r.clear();
        flips_l.clear();
        for i in 0..n {
            let j = if i == 0 { n - 1 } else { i - 1 };
            let (y0, y1) = (ys[i] - y, ys[j] - y);
            // skimage's (x0 * y1 - x1 * y0) / (y1 - y0) with x0 = xp[i] - x,
            // x1 = xp[j] - x. Where the edge straddles the row it is
            // non-increasing in x (every rounding step is monotone), so each
            // test holds on a prefix (> 0) or a suffix (< 0) of the row.
            let f = |x: i64| {
                let x = x as f64;
                let (x0, x1) = (xs[i] - x, xs[j] - x);
                (x0 * y1 - x1 * y0) / (y1 - y0)
            };
            if (y0 > 0.0) != (y1 > 0.0) {
                let end = first_true(minc, maxc + 1, |x| !(f(x) > 0.0));
                if end > minc {
                    flips_r.push(minc);
                    flips_r.push(end);
                }
            }
            if (y0 < 0.0) != (y1 < 0.0) {
                let start = first_true(minc, maxc + 1, |x| f(x) < 0.0);
                if start <= maxc {
                    flips_l.push(start);
                    flips_l.push(maxc + 1);
                }
            }
            // A pixel within eps of a vertex.
            if -EPS < y0 && y0 < EPS && xs[i] > minc as f64 - 2.0 && xs[i] < maxc as f64 + 2.0 {
                let x = xs[i].round() as i64;
                for x in [x - 1, x, x + 1] {
                    let x0 = xs[i] - x as f64;
                    if (minc..=maxc).contains(&x) && -EPS < x0 && x0 < EPS {
                        spans.push(Span { y: r as u32, x0: x as u32, x1: x as u32 + 1 });
                    }
                }
            }
        }
        flips_r.sort_unstable();
        flips_l.sort_unstable();
        // Inside where either parity is odd (odd right: inside; parities
        // that differ: on an edge).
        let (mut a, mut b) = (0, 0);
        let (mut odd_r, mut odd_l) = (false, false);
        let mut start: Option<i64> = None;
        loop {
            let next = match (flips_r.get(a), flips_l.get(b)) {
                (None, None) => break,
                (Some(&p), None) => p,
                (None, Some(&q)) => q,
                (Some(&p), Some(&q)) => p.min(q),
            };
            while flips_r.get(a) == Some(&next) {
                odd_r = !odd_r;
                a += 1;
            }
            while flips_l.get(b) == Some(&next) {
                odd_l = !odd_l;
                b += 1;
            }
            let inside = odd_r || odd_l;
            match (start, inside) {
                (None, true) => start = Some(next),
                (Some(s), false) => {
                    spans.push(Span { y: r as u32, x0: s as u32, x1: next as u32 });
                    start = None;
                }
                _ => {}
            }
        }
        debug_assert!(start.is_none(), "every flip run ends at maxc + 1");
    }
    normalize(spans)
}

/// The first `x` in `lo..hi` where `pred` holds, `pred` being false then true
/// along the range; `hi` if it never holds.
fn first_true(mut lo: i64, mut hi: i64, pred: impl Fn(i64) -> bool) -> i64 {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if pred(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

// ---------------------------------------------------------------------------
// Brush

/// The disk centres of a stroke through `points`: along each segment, evenly
/// spaced at most `radius / 2` apart (at most 0.25 px apart below a radius of
/// 0.5), both ends included. A single point is one disk. Segments are first
/// clipped to the image grown by `radius + 1`, so a stroke far outside costs
/// nothing and stamps nothing.
pub fn stamp_centres(points: &[[f32; 2]], radius: f32, width: u32, height: u32) -> Vec<[f64; 2]> {
    let r = f64::from(radius);
    if !(r >= 0.0) || !r.is_finite() || points.iter().flatten().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let step = (r / 2.0).max(0.25);
    let pad = r + 1.0;
    let rect = [-pad, -pad, f64::from(width) - 1.0 + pad, f64::from(height) - 1.0 + pad];
    let pts: Vec<[f64; 2]> = points.iter().map(|p| [f64::from(p[0]), f64::from(p[1])]).collect();
    let mut out = Vec::new();
    if pts.len() == 1 {
        let [x, y] = pts[0];
        if (rect[0]..=rect[2]).contains(&x) && (rect[1]..=rect[3]).contains(&y) {
            out.push(pts[0]);
        }
        return out;
    }
    for w in pts.windows(2) {
        let Some((a, b)) = clip_segment(w[0], w[1], rect) else { continue };
        let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        let n = (len / step).ceil().max(1.0) as u64;
        for k in 0..=n {
            let t = k as f64 / n as f64;
            out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    out
}

/// The pixels a brush or eraser stroke covers: the union of the disks of
/// [`stamp_centres`]. A disk at `c` covers each pixel whose centre is within
/// `radius` of `c` (`dx² + dy² <= radius²`), and always the pixel nearest `c`,
/// so a stroke of any radius paints at least that pixel.
pub fn stroke_spans(points: &[[f32; 2]], radius: f32, width: u32, height: u32) -> Vec<Span> {
    let r = f64::from(radius).max(0.0);
    let r2 = r * r;
    let (w, h) = (i64::from(width), i64::from(height));
    let mut spans = Vec::new();
    for [cx, cy] in stamp_centres(points, radius, width, height) {
        let (nx, ny) = (cx.round() as i64, cy.round() as i64);
        if (0..w).contains(&nx) && (0..h).contains(&ny) {
            spans.push(Span { y: ny as u32, x0: nx as u32, x1: nx as u32 + 1 });
        }
        let (ya, yb) = (((cy - r).ceil() as i64).max(0), ((cy + r).floor() as i64).min(h - 1));
        for y in ya..=yb {
            let dy = y as f64 - cy;
            let rest = r2 - dy * dy;
            if rest < 0.0 {
                continue;
            }
            let s = rest.sqrt();
            let inside = |x: i64| (x as f64 - cx).powi(2) + dy * dy <= r2;
            // From the sqrt bounds, then made exact against the test itself.
            let mut a = (cx - s).ceil() as i64;
            let mut b = (cx + s).floor() as i64;
            while inside(a - 1) {
                a -= 1;
            }
            while a <= b && !inside(a) {
                a += 1;
            }
            while inside(b + 1) {
                b += 1;
            }
            while b >= a && !inside(b) {
                b -= 1;
            }
            let (a, b) = (a.max(0), b.min(w - 1));
            if a <= b {
                spans.push(Span { y: y as u32, x0: a as u32, x1: b as u32 + 1 });
            }
        }
    }
    normalize(spans)
}

/// The label a brush stroke paints with: `label` when the UI gives one (the
/// single selected id), else the id under the stroke's first point if it is
/// not background, else a new id `max_id + 1`.
pub fn brush_label(label: Option<u32>, under_first_point: u32, max_id: u32) -> u32 {
    match label {
        Some(id) => id,
        None if under_first_point != 0 => under_first_point,
        None => max_id + 1,
    }
}

/// Liang–Barsky: the part of segment `a`–`b` inside `rect` (`[x0, y0, x1, y1]`, inclusive).
fn clip_segment(a: [f64; 2], b: [f64; 2], rect: [f64; 4]) -> Option<([f64; 2], [f64; 2])> {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (p, q) in [(-dx, a[0] - rect[0]), (dx, rect[2] - a[0]), (-dy, a[1] - rect[1]), (dy, rect[3] - a[1])] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
        }
    }
    if t0 > t1 {
        return None;
    }
    let at = |t: f64| [a[0] + dx * t, a[1] + dy * t];
    Some((if t0 > 0.0 { at(t0) } else { a }, if t1 < 1.0 { at(t1) } else { b }))
}

// ---------------------------------------------------------------------------
// Region: a dense rectangle of the label image

/// One changed rectangle of level-0 tile `(tx, ty)`: `[x, x + w) × [y, y + h)`
/// in the tile's own pixels (no apron), with its values before and after,
/// row-major. [`Region::tile_changes`] gives at most one per tile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileRect {
    pub tx: u32,
    pub ty: u32,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub old: Vec<u32>,
    pub new: Vec<u32>,
}

/// The labels of the image rectangle `[x0, x0 + w) × [y0, y0 + h)`, row-major.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Region {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
    pub ids: Vec<u32>,
}

impl Region {
    /// An all-background region over `bbox` (`[x0, y0, x1, y1)`).
    pub fn new(bbox: [u32; 4]) -> Region {
        let [x0, y0, x1, y1] = bbox;
        let (w, h) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        Region { x0, y0, w, h, ids: vec![0; w as usize * h as usize] }
    }

    /// `[x0, y0, x1, y1)`.
    pub fn bbox(&self) -> [u32; 4] {
        [self.x0, self.y0, self.x0 + self.w, self.y0 + self.h]
    }

    fn index(&self, x: u32, y: u32) -> Option<usize> {
        let (dx, dy) = (x.checked_sub(self.x0)?, y.checked_sub(self.y0)?);
        (dx < self.w && dy < self.h).then(|| dy as usize * self.w as usize + dx as usize)
    }

    /// The label at image pixel `(x, y)`, or `None` outside the region.
    pub fn get(&self, x: u32, y: u32) -> Option<u32> {
        self.index(x, y).map(|i| self.ids[i])
    }

    /// Level-0 tiles `(tx, ty)` the region overlaps, row by row.
    pub fn tiles(&self) -> Vec<(u32, u32)> {
        if self.w == 0 || self.h == 0 {
            return Vec::new();
        }
        let [x0, y0, x1, y1] = self.bbox();
        (y0 / TILE..y1.div_ceil(TILE)).flat_map(|ty| (x0 / TILE..x1.div_ceil(TILE)).map(move |tx| (tx, ty))).collect()
    }

    /// Copy the part of level-0 tile `(tx, ty)` that falls in the region.
    /// `ids` is the tile as stored: `(w + 2)·(h + 2)` labels with the 1-pixel
    /// apron, its own pixel `(x, y)` at `(y + 1)·(w + 2) + x + 1`.
    pub fn copy_from_tile(&mut self, tx: u32, ty: u32, tile_w: u32, tile_h: u32, ids: &[u32]) {
        let stride = tile_w as usize + 2;
        assert_eq!(ids.len(), stride * (tile_h as usize + 2), "a tile with its apron");
        let (ox, oy) = (tx * TILE, ty * TILE);
        let [x0, y0, x1, y1] = self.bbox();
        let (ax, bx) = (x0.max(ox), x1.min(ox + tile_w));
        let (ay, by) = (y0.max(oy), y1.min(oy + tile_h));
        if ax >= bx || ay >= by {
            return;
        }
        let n = (bx - ax) as usize;
        for y in ay..by {
            let src = (y - oy + 1) as usize * stride + (ax - ox + 1) as usize;
            let dst = (y - y0) as usize * self.w as usize + (ax - x0) as usize;
            self.ids[dst..dst + n].copy_from_slice(&ids[src..src + n]);
        }
    }

    /// The changes from `before` (this region's labels before the edit, same
    /// shape) to the region now: per level-0 tile, the bounding rectangle of
    /// its changed pixels. At most one per tile, in row-major tile order.
    pub fn tile_changes(&self, before: &[u32]) -> Vec<TileRect> {
        assert_eq!(before.len(), self.ids.len(), "before has the region's shape");
        let stride = self.w as usize;
        let mut out = Vec::new();
        for (tx, ty) in self.tiles() {
            let (ox, oy) = (tx * TILE, ty * TILE);
            let [x0, y0, x1, y1] = self.bbox();
            let (ax, bx) = (x0.max(ox), x1.min(ox + TILE));
            let (ay, by) = (y0.max(oy), y1.min(oy + TILE));
            let (mut cx0, mut cy0, mut cx1, mut cy1) = (u32::MAX, u32::MAX, 0, 0);
            for y in ay..by {
                let row = (y - y0) as usize * stride;
                let (a, b) = (row + (ax - x0) as usize, row + (bx - x0) as usize);
                let (old, new) = (&before[a..b], &self.ids[a..b]);
                if let Some(first) = old.iter().zip(new).position(|(o, n)| o != n) {
                    let last = old.iter().zip(new).rposition(|(o, n)| o != n).unwrap();
                    cx0 = cx0.min(ax + first as u32);
                    cx1 = cx1.max(ax + last as u32 + 1);
                    cy0 = cy0.min(y);
                    cy1 = cy1.max(y + 1);
                }
            }
            if cx0 >= cx1 {
                continue;
            }
            let (w, h) = (cx1 - cx0, cy1 - cy0);
            let mut old = Vec::with_capacity((w * h) as usize);
            let mut new = Vec::with_capacity((w * h) as usize);
            for y in cy0..cy1 {
                let a = (y - y0) as usize * stride + (cx0 - x0) as usize;
                old.extend_from_slice(&before[a..a + w as usize]);
                new.extend_from_slice(&self.ids[a..a + w as usize]);
            }
            out.push(TileRect { tx, ty, x: cx0 - ox, y: cy0 - oy, w, h, old, new });
        }
        out
    }

    /// Apply `f(old) -> new` to every region pixel under `spans`; returns how
    /// many pixels changed. Span pixels outside the region are ignored.
    fn map_spans(&mut self, spans: &[Span], mut f: impl FnMut(u32) -> u32) -> u64 {
        let [x0, y0, x1, y1] = self.bbox();
        let mut changed = 0;
        for s in spans {
            if s.y < y0 || s.y >= y1 {
                continue;
            }
            let (a, b) = (s.x0.max(x0), s.x1.min(x1));
            if a >= b {
                continue;
            }
            let row = (s.y - y0) as usize * self.w as usize;
            for v in &mut self.ids[row + (a - x0) as usize..row + (b - x0) as usize] {
                let n = f(*v);
                if n != *v {
                    *v = n;
                    changed += 1;
                }
            }
        }
        changed
    }
}

/// Write `label` on the background pixels under `spans` (Draw cell and the
/// wand: `mask_utils.add_cell(..., overwrite_existing=False)`). Returns the
/// number of pixels written.
pub fn fill_background(region: &mut Region, spans: &[Span], label: u32) -> u64 {
    region.map_spans(spans, |v| if v == 0 { label } else { v })
}

/// Paint `label` under `spans`. Without `overwrite` only pixels that are
/// background or already `label` change (so nothing is taken from other
/// cells); with it every pixel does. Returns the number of pixels changed.
pub fn paint(region: &mut Region, spans: &[Span], label: u32, overwrite: bool) -> u64 {
    region.map_spans(spans, |v| if overwrite || v == 0 { label } else { v })
}

/// Erase under `spans`: every label, or only `only` when it is given.
/// Returns the number of pixels cleared.
pub fn erase(region: &mut Region, spans: &[Span], only: Option<u32>) -> u64 {
    region.map_spans(spans, |v| match only {
        Some(id) if v != id => v,
        _ => 0,
    })
}

// ---------------------------------------------------------------------------
// Grow / shrink

/// Grow the cells `ids` by one pixel with the cross structuring element, as
/// the engine's selected-cell `dilate` with `iterations=1`: each background
/// pixel 4-adjacent to one of the cells takes the smallest such id. Other
/// cells are never overwritten. Returns the number of pixels gained.
///
/// The region must cover each selected cell's bbox grown by 1 pixel and
/// clipped to the image ([`grow_bbox`]). Id 0 in `ids` is ignored.
pub fn grow(region: &mut Region, ids: &BTreeSet<u32>) -> u64 {
    let (w, h) = (region.w as usize, region.h as usize);
    let before = region.ids.clone();
    let selected = |v: u32| v != 0 && ids.contains(&v);
    let mut changed = 0;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if before[i] != 0 {
                continue;
            }
            let mut best: Option<u32> = None;
            let mut consider = |j: usize| {
                let v = before[j];
                if selected(v) {
                    best = Some(best.map_or(v, |b: u32| b.min(v)));
                }
            };
            if x > 0 {
                consider(i - 1);
            }
            if x + 1 < w {
                consider(i + 1);
            }
            if y > 0 {
                consider(i - w);
            }
            if y + 1 < h {
                consider(i + w);
            }
            if let Some(v) = best {
                region.ids[i] = v;
                changed += 1;
            }
        }
    }
    changed
}

/// Shrink the cells `ids` by one pixel with the cross structuring element, as
/// the engine's selected-cell `erode` with `iterations=1`: a pixel of one of
/// the cells becomes background unless all its 4-neighbours inside the image
/// have the same id (the image border does not erode, skimage's
/// `mode='ignore'`). Returns the number of pixels cleared.
///
/// The region must cover each selected cell's bbox grown by 1 pixel and
/// clipped to the image ([`grow_bbox`]): a neighbour outside the region is
/// taken to be outside the image. Id 0 in `ids` is ignored.
pub fn shrink(region: &mut Region, ids: &BTreeSet<u32>) -> u64 {
    let (w, h) = (region.w as usize, region.h as usize);
    let before = region.ids.clone();
    let mut changed = 0;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let v = before[i];
            if v == 0 || !ids.contains(&v) {
                continue;
            }
            let keeps = (x == 0 || before[i - 1] == v)
                && (x + 1 == w || before[i + 1] == v)
                && (y == 0 || before[i - w] == v)
                && (y + 1 == h || before[i + w] == v);
            if !keeps {
                region.ids[i] = 0;
                changed += 1;
            }
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Split

/// The pixels of the polyline through `points`, 4-connected (consecutive
/// pixels share an edge), in path order without repeats, inside the image.
/// Each vertex is the pixel nearest it (`round`); segments are clipped to
/// the image grown by 1 pixel first, so far-off points cost nothing.
pub fn polyline_pixels(points: &[[f32; 2]], width: u32, height: u32) -> Vec<(u32, u32)> {
    if points.iter().flatten().any(|v| !v.is_finite()) || width == 0 || height == 0 {
        return Vec::new();
    }
    let rect = [-1.0, -1.0, f64::from(width), f64::from(height)];
    let pts: Vec<[f64; 2]> = points.iter().map(|p| [f64::from(p[0]), f64::from(p[1])]).collect();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut push = |x: i64, y: i64| {
        if (0..i64::from(width)).contains(&x) && (0..i64::from(height)).contains(&y) && seen.insert((x, y)) {
            out.push((x as u32, y as u32));
        }
    };
    let segments: Vec<([f64; 2], [f64; 2])> = match pts.len() {
        0 => Vec::new(),
        1 => vec![(pts[0], pts[0])],
        _ => pts.windows(2).map(|w| (w[0], w[1])).collect(),
    };
    for (a, b) in segments {
        let Some((a, b)) = clip_segment(a, b, rect) else { continue };
        let (mut x, mut y) = (a[0].round() as i64, a[1].round() as i64);
        let (x1, y1) = (b[0].round() as i64, b[1].round() as i64);
        // 4-connected Bresenham: one axis step at a time.
        let (dx, dy) = ((x1 - x).abs(), -(y1 - y).abs());
        let (sx, sy) = (if x < x1 { 1 } else { -1 }, if y < y1 { 1 } else { -1 });
        let mut err = dx + dy;
        loop {
            push(x, y);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 - dy > dx - e2 {
                err += dy;
                x += sx;
            } else {
                err += dx;
                y += sy;
            }
        }
    }
    out
}

/// What a split did to one cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitCell {
    /// The cell that was cut; it keeps its largest piece.
    pub id: u32,
    /// The ids given to its other pieces, in the order they were assigned.
    pub new_ids: Vec<u32>,
}

/// Cut every cell that `line` (from [`polyline_pixels`]) separates.
///
/// For each cell under the line, the cell minus the line pixels is split into
/// 4-connected pieces. A cell left in one piece (or none) is unchanged.
/// Otherwise the largest piece keeps the id (the first found, in row-major
/// order of each piece's first pixel, among equals) and the others get new
/// ids from `next_id` up, cells in ascending id, pieces in that order. Each
/// line pixel of a cut cell then goes back to the adjacent piece with the
/// most 4-neighbours, ties to the smaller id, in rounds outward from the
/// pieces (all pixels of a round decided from the labels before it); a line
/// pixel no piece reaches keeps the cell's id. So the cell's pixel count is
/// kept: `area(id) + Σ area(new)` equals its area before.
///
/// The region must cover the whole bbox of every cell under the line. Line
/// pixels outside the region are ignored. Returns the cut cells (empty: no
/// cell was cut, "The line does not cut any cell in two").
pub fn split(region: &mut Region, line: &[(u32, u32)], next_id: u32) -> Vec<SplitCell> {
    let (w, h) = (region.w as usize, region.h as usize);
    let mut on_line = vec![false; w * h];
    let mut crossed = BTreeSet::new();
    for &(x, y) in line {
        if let Some(i) = region.index(x, y) {
            on_line[i] = true;
            if region.ids[i] != 0 {
                crossed.insert(region.ids[i]);
            }
        }
    }
    if crossed.is_empty() {
        return Vec::new();
    }

    // Pieces: 4-connected components of each crossed cell off the line, in
    // row-major order of their first pixel. piece[i] = component number + 1.
    let mut piece = vec![0u32; w * h];
    let mut sizes: Vec<u64> = Vec::new();
    let mut owner: Vec<u32> = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        let v = region.ids[start];
        if piece[start] != 0 || on_line[start] || v == 0 || !crossed.contains(&v) {
            continue;
        }
        sizes.push(0);
        owner.push(v);
        let k = sizes.len() as u32;
        piece[start] = k;
        stack.push(start);
        while let Some(i) = stack.pop() {
            sizes[k as usize - 1] += 1;
            for j in neighbours(i, w, h) {
                if piece[j] == 0 && !on_line[j] && region.ids[j] == v {
                    piece[j] = k;
                    stack.push(j);
                }
            }
        }
    }

    // New id per piece for each cell in two or more pieces.
    let mut by_cell: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (p, &cell) in owner.iter().enumerate() {
        by_cell.entry(cell).or_default().push(p);
    }
    let mut piece_id: Vec<u32> = owner.clone();
    let mut cut = Vec::new();
    let mut next = next_id;
    for (&cell, pieces) in &by_cell {
        if pieces.len() < 2 {
            continue;
        }
        let largest = *pieces.iter().max_by(|&&a, &&b| sizes[a].cmp(&sizes[b]).then(b.cmp(&a))).unwrap();
        let mut new_ids = Vec::new();
        for &p in pieces {
            if p != largest {
                piece_id[p] = next;
                new_ids.push(next);
                next += 1;
            }
        }
        cut.push(SplitCell { id: cell, new_ids });
    }
    if cut.is_empty() {
        return Vec::new();
    }
    let is_cut: BTreeSet<u32> = cut.iter().map(|c| c.id).collect();

    // Relabel the pieces; the cut cells' line pixels wait for their rounds.
    // origin[i] is the cut cell a pixel belongs to (0: none).
    let mut origin = vec![0u32; w * h];
    let mut pending = Vec::new();
    for i in 0..w * h {
        let v = region.ids[i];
        if !is_cut.contains(&v) {
            continue;
        }
        origin[i] = v;
        if piece[i] != 0 {
            region.ids[i] = piece_id[piece[i] as usize - 1];
        } else {
            pending.push(i);
        }
    }
    let mut waiting = vec![false; w * h];
    for &i in &pending {
        waiting[i] = true;
    }
    while !pending.is_empty() {
        let mut decided = Vec::new();
        let mut rest = Vec::new();
        for &i in &pending {
            let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
            for j in neighbours(i, w, h) {
                if !waiting[j] && origin[j] == origin[i] {
                    *counts.entry(region.ids[j]).or_default() += 1;
                }
            }
            // Most neighbours; BTreeMap order makes the smaller id win ties.
            match counts.into_iter().fold(None, |best: Option<(u32, u32)>, (id, n)| match best {
                Some((_, bn)) if bn >= n => best,
                _ => Some((id, n)),
            }) {
                Some((id, _)) => decided.push((i, id)),
                None => rest.push(i),
            }
        }
        if decided.is_empty() {
            // Unreachable from any piece: keep the cell's id.
            for i in rest {
                region.ids[i] = origin[i];
            }
            break;
        }
        for (i, id) in decided {
            region.ids[i] = id;
            waiting[i] = false;
        }
        pending = rest;
    }
    cut
}

/// The in-bounds 4-neighbours of pixel `i` of a `w × h` grid.
fn neighbours(i: usize, w: usize, h: usize) -> impl Iterator<Item = usize> {
    let (x, y) = (i % w, i / w);
    [
        (x > 0).then(|| i - 1),
        (x + 1 < w).then(|| i + 1),
        (y > 0).then(|| i - w),
        (y + 1 < h).then(|| i + w),
    ]
    .into_iter()
    .flatten()
}

// ---------------------------------------------------------------------------
// Flood (the wand)

/// A channel sample the wand can flood: the tolerance arithmetic of
/// `mask_utils.add_cell_from_click` (`skimage.segmentation.flood` with
/// `tolerance = value · threshold`) for this dtype, under NumPy 2.
pub trait FloodSample: Copy {
    /// The inclusive range `[low, high]` that pixels must fall in.
    fn tolerance_range(seed: Self, threshold: f64) -> (Self, Self);
    fn within(self, low: Self, high: Self) -> bool;
}

impl FloodSample for u16 {
    /// `uint16 · float` is float64; the bounds are clamped to the dtype and
    /// then cast to uint16 (truncated) by skimage's Cython.
    fn tolerance_range(seed: u16, threshold: f64) -> (u16, u16) {
        let s = f64::from(seed);
        let tol = (s * threshold).abs();
        ((s - tol).max(0.0) as u16, (s + tol).min(65535.0) as u16)
    }
    fn within(self, low: u16, high: u16) -> bool {
        low <= self && self <= high
    }
}

impl FloodSample for f32 {
    /// `float32 · float` stays float32 (NumPy 2's weak Python scalars), so
    /// the threshold is rounded to f32 and every step is f32 arithmetic.
    fn tolerance_range(seed: f32, threshold: f64) -> (f32, f32) {
        let tol = (seed * threshold as f32).abs();
        ((seed - tol).max(f32::MIN), (seed + tol).min(f32::MAX))
    }
    fn within(self, low: f32, high: f32) -> bool {
        low <= self && self <= high
    }
}

/// The f64 threshold Python would use for an `f32` threshold from the
/// webview: its shortest decimal form, so `0.3f32` is Python's `0.3`.
pub fn threshold_f64(threshold: f32) -> f64 {
    threshold.to_string().parse().unwrap_or(f64::from(threshold))
}

/// The search window of a wand click: [`FLOOD_BOUND`] square around
/// `(x, y)`, shifted to fit inside the image (`[x0, y0, x1, y1)`).
pub fn flood_window(x: u32, y: u32, width: u32, height: u32) -> [u32; 4] {
    flood_window_sized(x, y, width, height, FLOOD_BOUND)
}

/// The first window a wand click searches: a cell is far smaller than
/// [`FLOOD_BOUND`], and reading and searching that whole window cost tens of
/// ms per click. A flood that reaches this window's edge is searched again in
/// [`flood_window`].
pub const FLOOD_FIRST: u32 = 512;

/// A `bound`-pixel square around `(x, y)`, shifted to fit inside the image.
pub fn flood_window_sized(x: u32, y: u32, width: u32, height: u32, bound: u32) -> [u32; 4] {
    let axis = |c: u32, n: u32| {
        let a = c.saturating_sub(bound / 2);
        let b = a.saturating_add(bound).min(n);
        (b.saturating_sub(bound), b)
    };
    let ((x0, x1), (y0, y1)) = (axis(x, width), axis(y, height));
    [x0, y0, x1, y1]
}

/// The wand's flood before it is limited to background.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Flood {
    /// The connected pixels within tolerance, in image pixels.
    pub spans: Vec<Span>,
    /// The flood reached a window edge that is not an image edge, so it was
    /// cut off ("Region was larger than 4096 px and was cut off").
    pub cut_off: bool,
}

/// The 4-connected pixels around `seed` whose value is within
/// `seed · threshold` of the seed's, as `skimage.segmentation.flood(plane,
/// seed, tolerance=seed·threshold, connectivity=1)` but searched only inside
/// `window` (from [`flood_window`]). `plane` is that window of the channel's
/// level-0 plane, row-major. The caller writes the result on background only
/// ([`fill_background`]) and does nothing for a click on a cell.
pub fn flood<T: FloodSample>(plane: &[T], window: [u32; 4], seed: (u32, u32), threshold: f64, width: u32, height: u32) -> Flood {
    let [x0, y0, x1, y1] = window;
    let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    assert_eq!(plane.len(), w * h, "the plane is the window");
    assert!((x0..x1).contains(&seed.0) && (y0..y1).contains(&seed.1), "the seed is in the window");
    let start = (seed.1 - y0) as usize * w + (seed.0 - x0) as usize;
    let (low, high) = T::tolerance_range(plane[start], threshold);
    let mut filled = vec![false; w * h];
    let mut cut_off = false;
    let mut spans = Vec::new();
    if plane[start].within(low, high) {
        filled[start] = true;
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            cut_off |= (x == 0 && x0 > 0)
                || (x + 1 == w && x1 < width)
                || (y == 0 && y0 > 0)
                || (y + 1 == h && y1 < height);
            for j in neighbours(i, w, h) {
                if !filled[j] && plane[j].within(low, high) {
                    filled[j] = true;
                    stack.push(j);
                }
            }
        }
        for (y, row) in filled.chunks_exact(w).enumerate() {
            let mut x = 0;
            while x < w {
                if !row[x] {
                    x += 1;
                    continue;
                }
                let a = x;
                while x < w && row[x] {
                    x += 1;
                }
                spans.push(Span { y: y0 + y as u32, x0: x0 + a as u32, x1: x0 + x as u32 });
            }
        }
    }
    Flood { spans, cut_off }
}

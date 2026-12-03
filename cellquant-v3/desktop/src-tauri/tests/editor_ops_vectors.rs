//! The drawing tools' rasterisation (`editor::raster`) against the Python
//! reference vectors of `scripts/make_editor_fixtures.py` (polygon, flood,
//! grow / shrink), bit for bit, plus the cases the vectors do not cover:
//! degenerate polygons, strokes leaving the image, zero-length strokes, 1-px
//! cells, tile seams, ids above 65535 and empty results.
//!
//! Coordinates are `x` = column, `y` = row, row 0 at the top; Python's
//! `(row, col)` is `(y, x)`.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use cellquant_desktop_lib::editor::pyramid::TILE;
use cellquant_desktop_lib::editor::raster::{
    brush_label, erase, fill_background, flood, flood_window, grow, grow_bbox, paint, polygon_spans,
    polyline_pixels, shrink, spans_area, spans_bbox, split, stamp_centres, stroke_spans, threshold_f64, Region, Span,
    TileRect, FLOOD_BOUND,
};
use serde_json::Value;

// ---------------------------------------------------------------------------
// Fixture helpers

fn vectors(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/editor/vectors").join(name)
}

fn cases(name: &str) -> Value {
    let text = std::fs::read_to_string(vectors(name).join("cases.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// A 2-D `.npy` (C order, little-endian): its descr, (rows, cols) and raw data.
fn npy(name: &str, file: &str) -> (String, usize, usize, Vec<u8>) {
    let bytes = std::fs::read(vectors(name).join(file)).unwrap();
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let (len, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        _ => (u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize, 12),
    };
    let header = std::str::from_utf8(&bytes[start..start + len]).unwrap();
    let field = |key: &str| {
        let at = header.find(key).unwrap() + key.len();
        header[at..].trim_start_matches([':', ' ']).to_string()
    };
    let descr = field("'descr'").split('\'').nth(1).unwrap().to_string();
    assert!(field("'fortran_order'").starts_with("False"));
    let shape = field("'shape'");
    let dims: Vec<usize> =
        shape[1..shape.find(')').unwrap()].split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().unwrap()).collect();
    (descr, dims[0], dims[1], bytes[start + len..].to_vec())
}

/// A label mask `.npy` (`<i4`) as u32, with its width and height.
fn mask(name: &str) -> (Vec<u32>, u32, u32) {
    let (descr, rows, cols, data) = npy(name, "mask.npy");
    assert_eq!(descr, "<i4");
    let ids = data.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32).collect();
    (ids, cols as u32, rows as u32)
}

fn unrle(runs: &Value) -> Vec<u32> {
    runs.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| std::iter::repeat_n(r[0].as_u64().unwrap() as u32, r[1].as_u64().unwrap() as usize))
        .collect()
}

fn points(v: &Value) -> Vec<[f32; 2]> {
    v.as_array().unwrap().iter().map(|p| [p[0].as_f64().unwrap() as f32, p[1].as_f64().unwrap() as f32]).collect()
}

/// The whole image as a region.
fn whole(ids: &[u32], w: u32, h: u32) -> Region {
    let mut r = Region::new([0, 0, w, h]);
    r.ids.copy_from_slice(ids);
    r
}

/// A copy of the image rectangle `bbox` as a region.
fn crop(ids: &[u32], w: u32, bbox: [u32; 4]) -> Region {
    let mut r = Region::new(bbox);
    for y in bbox[1]..bbox[3] {
        let a = (y * w + bbox[0]) as usize;
        let dst = ((y - bbox[1]) * r.w) as usize;
        r.ids[dst..dst + r.w as usize].copy_from_slice(&ids[a..a + r.w as usize]);
    }
    r
}

/// Write a region back into the image.
fn paste(ids: &mut [u32], w: u32, r: &Region) {
    for y in 0..r.h {
        let a = ((r.y0 + y) * w + r.x0) as usize;
        ids[a..a + r.w as usize].copy_from_slice(&r.ids[(y * r.w) as usize..((y + 1) * r.w) as usize]);
    }
}

fn spans_to_mask(spans: &[Span], w: u32, h: u32) -> Vec<u32> {
    let mut m = vec![0; (w * h) as usize];
    for s in spans {
        assert!(s.y < h && s.x0 < s.x1 && s.x1 <= w, "span {s:?} inside the image");
        for x in s.x0..s.x1 {
            m[(s.y * w + x) as usize] = 1;
        }
    }
    m
}

/// Bbox `[x0, y0, x1, y1)` of the pixels with an id in `ids`.
fn bbox_of(ids: &[u32], w: u32, wanted: &BTreeSet<u32>) -> Option<[u32; 4]> {
    let mut b: Option<[u32; 4]> = None;
    for (i, v) in ids.iter().enumerate() {
        if *v != 0 && wanted.contains(v) {
            let (x, y) = (i as u32 % w, i as u32 / w);
            b = Some(match b {
                None => [x, y, x + 1, y + 1],
                Some([x0, y0, x1, y1]) => [x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1)],
            });
        }
    }
    b
}

fn first_diff(a: &[u32], b: &[u32], w: u32) -> String {
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(i) => format!("first difference at (x {}, y {}): {} vs {}", i as u32 % w, i as u32 / w, a[i], b[i]),
        None => "equal".into(),
    }
}

// ---------------------------------------------------------------------------
// Reference vectors

#[test]
fn polygon_matches_skimage_vectors() {
    let doc = cases("polygon");
    let (input, w, h) = mask("polygon");
    assert_eq!((w as u64, h as u64), (doc["width"].as_u64().unwrap(), doc["height"].as_u64().unwrap()));
    let max_id = *input.iter().max().unwrap();
    assert!(max_id > 65535, "the vectors cover ids above 65535");
    let all = doc["cases"].as_array().unwrap();
    assert!(all.len() >= 15);
    for case in all {
        let name = case["name"].as_str().unwrap();
        let pts = points(&case["points"]);
        let spans = polygon_spans(&pts, w, h);
        let inside = spans_to_mask(&spans, w, h);
        let want_inside = unrle(&case["inside"]);
        assert!(inside == want_inside, "{name}: inside: {}", first_diff(&inside, &want_inside, w));

        let mut region = whole(&input, w, h);
        fill_background(&mut region, &spans, max_id + 1);
        let want = unrle(&case["output"]);
        assert!(region.ids == want, "{name}: output: {}", first_diff(&region.ids, &want, w));
    }
}

#[test]
fn grow_shrink_match_engine_vectors() {
    let doc = cases("grow_shrink");
    let (input, w, h) = mask("grow_shrink");
    for case in doc["cases"].as_array().unwrap() {
        let op = case["op"].as_str().unwrap();
        let ids: BTreeSet<u32> = case["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let mut out = input.clone();
        // As Task 7's ops will: only the selected cells' bboxes grown by 1 px.
        if let Some(b) = bbox_of(&input, w, &ids) {
            let mut region = crop(&input, w, grow_bbox(b, 1, w, h));
            match op {
                "grow" => grow(&mut region, &ids),
                "shrink" => shrink(&mut region, &ids),
                _ => unreachable!(),
            };
            paste(&mut out, w, &region);
        }
        let want = unrle(&case["output"]);
        assert!(out == want, "{op} {ids:?}: {}", first_diff(&out, &want, w));
    }
}

#[test]
fn flood_matches_add_cell_from_click_u16_and_f32() {
    let doc = cases("flood");
    let (input, w, h) = mask("flood");
    let max_id = *input.iter().max().unwrap();
    let (d16, r16, c16, b16) = npy("flood", "plane_u16.npy");
    let (d32, r32, c32, b32) = npy("flood", "plane_f32.npy");
    assert_eq!((d16.as_str(), d32.as_str()), ("<u2", "<f4"));
    assert_eq!((r16, c16, r32, c32), (h as usize, w as usize, h as usize, w as usize));
    let u16s: Vec<u16> = b16.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let f32s: Vec<f32> = b32.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut seen = BTreeSet::new();
    for case in doc["cases"].as_array().unwrap() {
        let ch = case["channel"].as_str().unwrap();
        let (x, y) = (case["x"].as_u64().unwrap() as u32, case["y"].as_u64().unwrap() as u32);
        // The op carries an f32 threshold; Python's is the decimal one.
        let threshold = threshold_f64(case["threshold"].as_f64().unwrap() as f32);
        assert_eq!(threshold, case["threshold"].as_f64().unwrap());
        let mut region = whole(&input, w, h);
        if region.get(x, y) == Some(0) {
            let window = flood_window(x, y, w, h);
            assert_eq!(window, [0, 0, w, h]);
            let f = match ch {
                "u16" => flood(&u16s, window, (x, y), threshold, w, h),
                "f32" => flood(&f32s, window, (x, y), threshold, w, h),
                _ => unreachable!(),
            };
            assert!(!f.cut_off);
            assert!(!f.spans.is_empty(), "the seed passes its own tolerance");
            fill_background(&mut region, &f.spans, max_id + 1);
            seen.insert((ch, "flood"));
        } else {
            seen.insert((ch, "on a cell"));
        }
        let want = unrle(&case["output"]);
        assert!(region.ids == want, "{ch} ({x}, {y}) x{threshold}: {}", first_diff(&region.ids, &want, w));
    }
    assert_eq!(seen.len(), 4, "both channels, flooded and clicked on a cell: {seen:?}");
}

// ---------------------------------------------------------------------------
// Polygon edge cases

#[test]
fn polygon_with_fewer_than_three_or_non_finite_points_is_empty() {
    assert!(polygon_spans(&[], 50, 50).is_empty());
    assert!(polygon_spans(&[[1.0, 1.0], [20.0, 20.0]], 50, 50).is_empty());
    assert!(polygon_spans(&[[1.0, 1.0], [f32::NAN, 20.0], [5.0, 30.0]], 50, 50).is_empty());
    assert!(polygon_spans(&[[1.0, 1.0], [f32::INFINITY, 20.0], [5.0, 30.0]], 50, 50).is_empty());
    assert!(polygon_spans(&[[1.0, 1.0], [20.0, 1.0], [5.0, 30.0]], 0, 0).is_empty());
}

#[test]
fn polygon_degenerate_on_a_pixel_is_a_one_pixel_cell() {
    // skimage puts a pixel on a vertex inside, so three equal integer points are one pixel.
    let spans = polygon_spans(&[[7.0, 3.0]; 3], 20, 10);
    assert_eq!(spans, vec![Span { y: 3, x0: 7, x1: 8 }]);
    let mut r = Region::new([0, 0, 20, 10]);
    r.ids[3 * 20 + 7] = 0;
    assert_eq!(fill_background(&mut r, &spans, 70_001), 1);
    assert_eq!(r.get(7, 3), Some(70_001));
}

#[test]
fn polygon_with_far_off_vertices_is_clipped_and_quick() {
    let t = Instant::now();
    let spans = polygon_spans(&[[-1e30, -1e30], [1e30, -1e30], [1e30, 1e30], [-1e30, 1e30]], 300, 200);
    assert!(t.elapsed().as_millis() < 200);
    assert_eq!(spans_area(&spans), 300 * 200);
    assert_eq!(spans_bbox(&spans), Some([0, 0, 300, 200]));
}

#[test]
fn self_intersecting_polygon_follows_even_odd_and_its_edges() {
    // A pentagram: the centre pentagon is outside by parity (two crossings).
    let pts: Vec<[f32; 2]> = (0..5)
        .map(|k| {
            let a = std::f32::consts::PI * 2.0 * (2 * k) as f32 / 5.0;
            [50.0 + 40.0 * a.sin(), 50.0 - 40.0 * a.cos()]
        })
        .collect();
    let spans = polygon_spans(&pts, 100, 100);
    let m = spans_to_mask(&spans, 100, 100);
    assert_eq!(m[50 * 100 + 50], 0, "the centre of a pentagram is outside");
    assert_eq!(m[(50 - 30) * 100 + 50], 1, "a point is inside");
}

// ---------------------------------------------------------------------------
// Brush and eraser

#[test]
fn stamps_are_at_most_half_a_radius_apart() {
    for radius in [1.0f32, 3.0, 7.5, 200.0] {
        let c = stamp_centres(&[[10.0, 10.0], [210.0, 95.0], [30.0, 150.0]], radius, 1000, 1000);
        for p in c.windows(2) {
            let d = ((p[1][0] - p[0][0]).powi(2) + (p[1][1] - p[0][1]).powi(2)).sqrt();
            assert!(d <= f64::from(radius) / 2.0 + 1e-9, "radius {radius}: gap {d}");
        }
        assert_eq!(c.first(), Some(&[10.0, 10.0]));
        assert_eq!(c.last(), Some(&[30.0, 150.0]));
    }
}

#[test]
fn zero_length_stroke_is_one_disk() {
    let single = stroke_spans(&[[20.0, 20.0]], 3.0, 100, 100);
    let twice = stroke_spans(&[[20.0, 20.0], [20.0, 20.0]], 3.0, 100, 100);
    assert_eq!(single, twice);
    // dx² + dy² <= 9 around (20, 20): 29 pixels.
    assert_eq!(spans_area(&single), 29);
    assert_eq!(spans_bbox(&single), Some([17, 17, 24, 24]));
}

#[test]
fn tiny_brush_paints_the_nearest_pixel() {
    assert_eq!(stroke_spans(&[[4.4, 6.6]], 0.1, 10, 10), vec![Span { y: 7, x0: 4, x1: 5 }]);
    assert_eq!(stroke_spans(&[[4.4, 6.6]], 0.0, 10, 10), vec![Span { y: 7, x0: 4, x1: 5 }]);
}

#[test]
fn stroke_leaving_the_image_is_clipped_and_far_points_cost_nothing() {
    let (w, h) = (64, 48);
    let spans = stroke_spans(&[[30.0, 20.0], [-500.0, 20.0]], 4.0, w, h);
    for s in &spans {
        assert!(s.x1 <= w && s.y < h);
    }
    assert_eq!(spans_bbox(&spans), Some([0, 16, 35, 25]));

    let t = Instant::now();
    let far = stroke_spans(&[[-1e9, -1e9], [1e9, -1e9]], 10.0, w, h);
    assert!(far.is_empty());
    assert!(t.elapsed().as_millis() < 50);
    assert!(stroke_spans(&[[1e9, 1e9]], 10.0, w, h).is_empty());
    assert!(stroke_spans(&[[1.0, 1.0], [f32::NAN, 2.0]], 10.0, w, h).is_empty());

    // Crossing the image corner to corner and out again.
    let across = stroke_spans(&[[-30.0, -30.0], [100.0, 80.0]], 2.0, w, h);
    assert!(spans_area(&across) > 0);
    for s in &across {
        assert!(s.x1 <= w && s.y < h);
    }
}

#[test]
fn brush_does_not_take_pixels_from_other_cells_without_overwrite() {
    let mut r = Region::new([0, 0, 20, 10]);
    for x in 10..20 {
        for y in 0..10 {
            r.ids[y * 20 + x] = 70_000; // another cell, id above 65535
        }
    }
    r.ids[5 * 20 + 2] = 9; // the painted cell's own pixel
    let spans = stroke_spans(&[[2.0, 5.0], [17.0, 5.0]], 2.0, 20, 10);
    let mut a = r.clone();
    let n = paint(&mut a, &spans, 9, false);
    assert!(n > 0);
    for x in 10..20 {
        for y in 0..10 {
            assert_eq!(a.get(x, y), Some(70_000));
        }
    }
    let mut b = r.clone();
    paint(&mut b, &spans, 9, true);
    assert_eq!(b.get(15, 5), Some(9), "overwrite takes them");
    // Painting the same again changes nothing.
    assert_eq!(paint(&mut b, &spans, 9, true), 0);
}

#[test]
fn eraser_clears_any_id_or_only_the_given_one() {
    let mut r = Region::new([0, 0, 10, 1]);
    r.ids.copy_from_slice(&[1, 1, 2, 2, 70_000, 70_000, 0, 3, 3, 3]);
    let spans = vec![Span { y: 0, x0: 0, x1: 10 }];
    let mut only = r.clone();
    assert_eq!(erase(&mut only, &spans, Some(70_000)), 2);
    assert_eq!(only.ids, vec![1, 1, 2, 2, 0, 0, 0, 3, 3, 3]);
    let mut any = r.clone();
    assert_eq!(erase(&mut any, &spans, None), 9);
    assert!(any.ids.iter().all(|&v| v == 0));
}

#[test]
fn brush_label_prefers_the_given_id_then_the_cell_under_the_first_point() {
    assert_eq!(brush_label(Some(4), 7, 100), 4);
    assert_eq!(brush_label(None, 70_000, 70_000), 70_000);
    assert_eq!(brush_label(None, 0, 70_000), 70_001);
}

// ---------------------------------------------------------------------------
// Regions across tile seams

/// A level-0 tile with its apron, every own pixel `f(x, y)` in image pixels.
fn tile(tx: u32, ty: u32, tw: u32, th: u32, f: impl Fn(u32, u32) -> u32) -> Vec<u32> {
    let stride = tw + 2;
    let mut ids = vec![0xDEAD; (stride * (th + 2)) as usize]; // apron junk must never be read
    for y in 0..th {
        for x in 0..tw {
            ids[((y + 1) * stride + x + 1) as usize] = f(tx * TILE + x, ty * TILE + y);
        }
    }
    ids
}

#[test]
fn brush_across_tile_seam_patches_both_tiles() {
    let (w, h) = (TILE + 100, TILE + 50);
    let label = |x: u32, y: u32| if x > TILE - 20 && x < TILE + 20 && y < 30 { 80_000 } else { 0 };
    // A stroke over the vertical seam and the corner.
    let spans = stroke_spans(&[[(TILE - 10) as f32, (TILE - 6) as f32], [(TILE + 10) as f32, (TILE + 6) as f32]], 5.0, w, h);
    let bbox = spans_bbox(&spans).unwrap();
    let mut region = Region::new(bbox);
    assert_eq!(region.tiles(), vec![(0, 0), (1, 0), (0, 1), (1, 1)]);
    for (tx, ty) in region.tiles() {
        let (tw, th) = ((w - tx * TILE).min(TILE), (h - ty * TILE).min(TILE));
        region.copy_from_tile(tx, ty, tw, th, &tile(tx, ty, tw, th, label));
    }
    assert!(region.ids.iter().all(|&v| v == 0));
    let before = region.ids.clone();
    let n = paint(&mut region, &spans, 7, false);
    let changes: Vec<TileRect> = region.tile_changes(&before);
    assert_eq!(changes.iter().map(|c| (c.tx, c.ty)).collect::<Vec<_>>(), vec![(0, 0), (1, 0), (0, 1), (1, 1)]);
    let mut total = 0;
    for c in &changes {
        assert!(c.x + c.w <= TILE && c.y + c.h <= TILE, "{c:?} inside its tile");
        assert_eq!(c.old.len(), (c.w * c.h) as usize);
        assert_eq!(c.new.len(), c.old.len());
        total += c.old.iter().zip(&c.new).filter(|(o, n)| o != n).count() as u64;
        // Each rectangle is exactly the changed pixels' bounds.
        let cols = |k: u32| (0..c.h).any(|j| c.old[(j * c.w + k) as usize] != c.new[(j * c.w + k) as usize]);
        assert!(cols(0) && cols(c.w - 1));
    }
    assert_eq!(total, n);
    // The tile coordinates are the tile's own: (1, 1) starts at its pixel 0.
    let br = &changes[3];
    assert_eq!((br.x, br.y), (0, 0));
}

#[test]
fn region_copies_only_its_part_of_each_tile() {
    let (w, h) = (TILE * 2, TILE + 3);
    let f = |x: u32, y: u32| x * 3 + y * 7 + 1;
    let mut region = Region::new([TILE - 2, TILE - 1, TILE + 3, TILE + 3]);
    for (tx, ty) in region.tiles() {
        let (tw, th) = ((w - tx * TILE).min(TILE), (h - ty * TILE).min(TILE));
        region.copy_from_tile(tx, ty, tw, th, &tile(tx, ty, tw, th, f));
    }
    for y in TILE - 1..TILE + 3 {
        for x in TILE - 2..TILE + 3 {
            assert_eq!(region.get(x, y), Some(f(x, y)));
        }
    }
    assert_eq!(region.get(TILE + 3, TILE), None);
    assert!(region.tile_changes(&region.ids.clone()).is_empty(), "no change, no tile rect");
}

// ---------------------------------------------------------------------------
// Grow / shrink edge cases

#[test]
fn grow_with_no_ids_is_noop() {
    let mut r = Region::new([0, 0, 5, 5]);
    r.ids[12] = 3;
    let before = r.clone();
    assert_eq!(grow(&mut r, &BTreeSet::new()), 0);
    assert_eq!(shrink(&mut r, &BTreeSet::new()), 0);
    assert_eq!(grow(&mut r, &BTreeSet::from([0])), 0);
    assert_eq!(r, before);
}

#[test]
fn one_pixel_cell_grows_to_a_cross_and_shrinks_away() {
    let mut r = Region::new([0, 0, 3, 3]);
    r.ids[4] = 70_000;
    assert_eq!(grow(&mut r, &BTreeSet::from([70_000])), 4);
    assert_eq!(r.ids, vec![0, 70_000, 0, 70_000, 70_000, 70_000, 0, 70_000, 0]);
    let mut one = Region::new([0, 0, 3, 3]);
    one.ids[4] = 70_000;
    assert_eq!(shrink(&mut one, &BTreeSet::from([70_000])), 1);
    assert!(one.ids.iter().all(|&v| v == 0), "an empty result");
}

// ---------------------------------------------------------------------------
// Split

fn rect_cell(w: u32, h: u32, id: u32, [x0, y0, x1, y1]: [u32; 4]) -> Region {
    let mut r = Region::new([0, 0, w, h]);
    for y in y0..y1 {
        for x in x0..x1 {
            r.ids[(y * w + x) as usize] = id;
        }
    }
    r
}

fn count(r: &Region, id: u32) -> usize {
    r.ids.iter().filter(|&&v| v == id).count()
}

#[test]
fn split_line_across_cell_makes_two_cells_and_keeps_area() {
    let id = 70_000;
    let mut r = rect_cell(40, 20, id, [5, 4, 35, 16]);
    let area = count(&r, id);
    let line = polyline_pixels(&[[14.0, -3.0], [14.0, 30.0]], 40, 20);
    let cut = split(&mut r, &line, 70_001);
    assert_eq!(cut.len(), 1);
    assert_eq!(cut[0].id, id);
    assert_eq!(cut[0].new_ids, vec![70_001]);
    assert_eq!(count(&r, id) + count(&r, 70_001), area);
    // The larger right piece keeps the id; the line column joins one side.
    assert_eq!(r.get(30, 10), Some(id));
    assert_eq!(r.get(6, 10), Some(70_001));
    // Line pixels have one neighbour on each side: ties go to the smaller id.
    assert_eq!(r.get(14, 10), Some(id));
}

#[test]
fn split_line_pixels_go_to_the_side_with_more_neighbours() {
    // A diagonal 4-connected line: each line pixel touches one side more.
    let id = 5;
    let mut r = rect_cell(30, 30, id, [2, 2, 28, 28]);
    let area = count(&r, id);
    let line = polyline_pixels(&[[0.0, 0.0], [29.0, 29.0]], 30, 30);
    for p in line.windows(2) {
        let d = p[0].0.abs_diff(p[1].0) + p[0].1.abs_diff(p[1].1);
        assert_eq!(d, 1, "4-connected");
    }
    let cut = split(&mut r, &line, 6);
    assert_eq!(cut, vec![cellquant_desktop_lib::editor::raster::SplitCell { id: 5, new_ids: vec![6] }]);
    assert_eq!(count(&r, 5) + count(&r, 6), area);
    // Both pieces stay 4-connected and every pixel of the old cell is labelled.
    for (i, v) in r.ids.iter().enumerate() {
        let (x, y) = (i as u32 % 30, i as u32 / 30);
        if (2..28).contains(&x) && (2..28).contains(&y) {
            assert!(*v == 5 || *v == 6);
        }
    }
}

#[test]
fn split_line_missing_cells_is_noop_with_message() {
    let mut r = rect_cell(40, 20, 3, [5, 4, 15, 16]);
    let before = r.clone();
    let line = polyline_pixels(&[[25.0, 0.0], [25.0, 19.0]], 40, 20);
    assert!(split(&mut r, &line, 4).is_empty());
    assert_eq!(r, before);
    // A line ending inside the cell does not cut it in two either.
    let partial = polyline_pixels(&[[10.0, 0.0], [10.0, 9.0]], 40, 20);
    assert!(split(&mut r, &partial, 4).is_empty());
    assert_eq!(r, before);
    // Off the image entirely, or empty.
    assert!(polyline_pixels(&[[-50.0, -50.0], [-10.0, -40.0]], 40, 20).is_empty());
    assert!(split(&mut r, &[], 4).is_empty());
}

#[test]
fn split_leaves_other_cells_and_numbers_pieces_in_order() {
    // Two cells cut by one horizontal line; a third not under it.
    let mut r = rect_cell(50, 30, 9, [2, 2, 12, 28]);
    for y in 2..28 {
        for x in 20..30 {
            r.ids[y * 50 + x] = 4;
        }
    }
    for y in 2..10 {
        for x in 40..48 {
            r.ids[y * 50 + x] = 77;
        }
    }
    let other = count(&r, 77);
    let line = polyline_pixels(&[[0.0, 8.0], [35.0, 8.0]], 50, 30);
    let cut = split(&mut r, &line, 100);
    // Cells in ascending id: 4 first, then 9; the bottom (larger) pieces keep the ids.
    assert_eq!(cut.iter().map(|c| (c.id, c.new_ids.clone())).collect::<Vec<_>>(), vec![(4, vec![100]), (9, vec![101])]);
    assert_eq!(r.get(25, 20), Some(4));
    assert_eq!(r.get(25, 3), Some(100));
    assert_eq!(r.get(5, 3), Some(101));
    assert_eq!(count(&r, 77), other);
}

#[test]
fn split_across_a_tile_seam_changes_both_tiles() {
    let (w, h) = (TILE + 40, 40);
    let cell = |x: u32, y: u32| if (TILE - 20..TILE + 20).contains(&x) && (5..35).contains(&y) { 66_000 } else { 0 };
    let mut region = Region::new([TILE - 20, 5, TILE + 20, 35]);
    for (tx, ty) in region.tiles() {
        let (tw, th) = ((w - tx * TILE).min(TILE), (h - ty * TILE).min(TILE));
        region.copy_from_tile(tx, ty, tw, th, &tile(tx, ty, tw, th, cell));
    }
    let before = region.ids.clone();
    let line = polyline_pixels(&[[(TILE - 30) as f32, 20.0], [(TILE + 30) as f32, 20.0]], w, h);
    let cut = split(&mut region, &line, 66_001);
    assert_eq!(cut.len(), 1);
    let changes = region.tile_changes(&before);
    assert_eq!(changes.iter().map(|c| (c.tx, c.ty)).collect::<Vec<_>>(), vec![(0, 0), (1, 0)]);
}

// ---------------------------------------------------------------------------
// Flood edge cases

#[test]
fn flood_window_is_bounded_and_fits_the_image() {
    assert_eq!(flood_window(10, 20, 300, 200), [0, 0, 300, 200]);
    assert_eq!(flood_window(5000, 100, 10_000, 9000), [5000 - 2048, 0, 5000 + 2048, FLOOD_BOUND]);
    assert_eq!(flood_window(9999, 8999, 10_000, 9000), [10_000 - FLOOD_BOUND, 9000 - FLOOD_BOUND, 10_000, 9000]);
}

#[test]
fn flood_larger_than_the_bound_is_cut_off() {
    let (w, h) = (FLOOD_BOUND + 300, 3);
    let window = flood_window(100, 1, w, h);
    assert_eq!(window, [0, 0, FLOOD_BOUND, 3]);
    let plane = vec![500u16; (FLOOD_BOUND * 3) as usize];
    let f = flood(&plane, window, (100, 1), 0.3, w, h);
    assert!(f.cut_off);
    assert_eq!(spans_area(&f.spans), u64::from(FLOOD_BOUND) * 3);
    // The same flood in an image exactly the bound wide is not cut off.
    let f = flood(&plane, window, (100, 1), 0.3, FLOOD_BOUND, h);
    assert!(!f.cut_off);
}

#[test]
fn flood_u16_bounds_are_truncated_like_skimage() {
    // seed 1001 x 0.3: [700.7, 1301.3] -> u16 [700, 1301]; 700 is in, 699 and 1302 out.
    let plane: Vec<u16> = vec![699, 700, 1001, 1301, 1302];
    let f = flood(&plane, [0, 0, 5, 1], (2, 0), 0.3, 5, 1);
    assert_eq!(f.spans, vec![Span { y: 0, x0: 1, x1: 4 }]);
    // Zero tolerance: equal values only; a zero seed floods zeros.
    let plane: Vec<u16> = vec![0, 0, 1, 0];
    let f = flood(&plane, [0, 0, 4, 1], (0, 0), 0.3, 4, 1);
    assert_eq!(f.spans, vec![Span { y: 0, x0: 0, x1: 2 }]);
}

#[test]
fn flood_f32_handles_negative_and_nan_seeds() {
    // seed -1 x 0.3: [-1.3, -0.7]; -1.29 is in, -0.6 is out.
    let plane = vec![-1.0f32, -1.2, -1.29, -0.6];
    let f = flood(&plane, [0, 0, 4, 1], (0, 0), 0.3, 4, 1);
    assert_eq!(f.spans, vec![Span { y: 0, x0: 0, x1: 3 }], "|tolerance| around a negative seed");
    let nan = vec![f32::NAN, 1.0];
    assert!(flood(&nan, [0, 0, 2, 1], (0, 0), 0.3, 2, 1).spans.is_empty());
}

// ---------------------------------------------------------------------------
// Performance (release): `cargo test --release --test editor_ops_vectors -- --ignored perf_ --nocapture`

#[test]
#[ignore]
fn perf_raster_ops() {
    fn p95(mut f: impl FnMut()) -> f64 {
        let mut t: Vec<f64> = (0..60)
            .map(|_| {
                let s = Instant::now();
                f();
                s.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        t.sort_by(f64::total_cmp);
        t[56]
    }
    let (w, h) = (2048u32, 2048u32);
    // Brush: one 40-px segment at radius 20, painted into its region.
    let brush = p95(|| {
        let spans = stroke_spans(&[[1000.0, 1000.0], [1030.0, 1027.0]], 20.0, w, h);
        let mut r = Region::new(spans_bbox(&spans).unwrap());
        let before = r.ids.clone();
        paint(&mut r, &spans, 5, false);
        std::hint::black_box(r.tile_changes(&before));
    });
    // Split: a 300x300 cell cut by a diagonal line.
    let split_ms = p95(|| {
        let mut r = rect_cell(320, 320, 9, [10, 10, 310, 310]);
        let line = polyline_pixels(&[[0.0, 0.0], [319.0, 300.0]], 320, 320);
        std::hint::black_box(split(&mut r, &line, 10));
    });
    // Grow and shrink one 200x200 cell.
    let morph = p95(|| {
        let mut r = rect_cell(202, 202, 9, [1, 1, 201, 201]);
        grow(&mut r, &BTreeSet::from([9]));
        shrink(&mut r, &BTreeSet::from([9]));
    });
    // A 200-point polygon about 600 px across.
    let pts: Vec<[f32; 2]> = (0..200)
        .map(|k| {
            let a = k as f32 * std::f32::consts::TAU / 200.0;
            let rad = 300.0 + 40.0 * (5.0 * a).sin();
            [1024.0 + rad * a.cos(), 1024.0 + rad * a.sin()]
        })
        .collect();
    let poly = p95(|| {
        std::hint::black_box(polygon_spans(&pts, w, h));
    });
    println!("p95 ms: brush segment {brush:.3}, split {split_ms:.3}, grow+shrink {morph:.3}, 200-point polygon {poly:.3}");
    assert!(brush <= 1.0 && split_ms <= 10.0 && morph <= 5.0 && poly <= 10.0);
}

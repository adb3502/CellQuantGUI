//! Run-length coding of label values, for undo/redo diffs.
//!
//! A run is `(value, count)`: `count` consecutive copies of `value`, with
//! `count >= 1`. Label rectangles are mostly long runs of one id, so a diff
//! of a cell costs a few runs per row instead of one value per pixel.

/// The runs of `values`, in order.
pub fn encode(values: &[u32]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &v in values {
        match runs.last_mut() {
            Some((last, n)) if *last == v => *n += 1,
            _ => runs.push((v, 1)),
        }
    }
    runs
}

/// The values `runs` stand for.
pub fn decode(runs: &[(u32, u32)]) -> Vec<u32> {
    let mut out = Vec::with_capacity(runs.iter().map(|&(_, n)| n as usize).sum());
    for &(v, n) in runs {
        out.extend(std::iter::repeat_n(v, n as usize));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_merges_equal_neighbours() {
        assert!(encode(&[]).is_empty());
        assert!(decode(&[]).is_empty());
        let values = [0, 0, 7, 7, 7, 4_000_000_000, 0, 0];
        let runs = encode(&values);
        assert_eq!(runs, vec![(0, 2), (7, 3), (4_000_000_000, 1), (0, 2)]);
        assert_eq!(decode(&runs), values);
    }
}

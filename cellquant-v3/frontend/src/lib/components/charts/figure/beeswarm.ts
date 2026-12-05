/**
 * Column-scatter packing, the way Prism lays out a scatter dot plot: every point keeps its exact
 * value (y) and moves sideways only as far as it must to clear the points already placed, taking
 * the free spot nearest the centre line and alternating sides on ties so the column is symmetric.
 * Points are placed in value order, so equal or close values form rows, as in Prism. No
 * randomness: the same data always give the same figure.
 */

export interface SwarmResult {
	/** Horizontal offset of each input point, same unit as the input (index order). */
	x: number[];
	/** Widest |offset| plus a radius: half the swarm's width. */
	halfWidth: number;
}

/**
 * Offsets for points at `y` (drawing units) so that no two centres are closer than `d`
 * (symbol diameter plus the gap between symbols).
 */
export function beeswarm(y: number[], d: number): SwarmResult {
	const n = y.length;
	const x = new Array<number>(n).fill(0);
	if (n === 0 || !(d > 0)) return { x, halfWidth: 0 };
	const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => y[a] - y[b] || a - b);
	const px: number[] = [];
	const py: number[] = [];
	let lo = 0; // first placed point that can still be within d of the next one
	let left = 0;
	let right = 0;
	const d2 = d * d - 1e-9;
	let widest = 0;
	for (const i of order) {
		const yi = y[i];
		while (lo < py.length && yi - py[lo] >= d) lo++;
		// Candidate offsets: the centre, and both sides of each near neighbour.
		const cand: number[] = [0];
		for (let k = lo; k < py.length; k++) {
			const dy = yi - py[k];
			const dx = Math.sqrt(Math.max(0, d * d - dy * dy));
			cand.push(px[k] + dx, px[k] - dx);
		}
		// Nearest the centre first; on a tie, the side with fewer points.
		const preferRight = right <= left;
		cand.sort((a, b) => {
			const da = Math.abs(a) - Math.abs(b);
			if (Math.abs(da) > 1e-9) return da;
			return preferRight ? b - a : a - b;
		});
		let chosen = cand[0];
		for (const c of cand) {
			let ok = true;
			for (let k = lo; k < py.length; k++) {
				const dx = c - px[k];
				const dy = yi - py[k];
				if (dx * dx + dy * dy < d2) {
					ok = false;
					break;
				}
			}
			if (ok) {
				chosen = c;
				break;
			}
		}
		if (chosen > 1e-9) right++;
		else if (chosen < -1e-9) left++;
		x[i] = chosen;
		px.push(chosen);
		py.push(yi);
		widest = Math.max(widest, Math.abs(chosen));
	}
	return { x, halfWidth: widest + d / 2 };
}

/**
 * Which points to draw when a column has more than `cap`: every k-th point in value order
 * (k = n / cap), so the drawn points keep the distribution's shape exactly and the choice never
 * changes between redraws. Returns indices into `values`, ascending.
 */
export function strideSample(values: number[], cap: number): number[] {
	const n = values.length;
	const all = Array.from({ length: n }, (_, i) => i);
	if (n <= cap || cap <= 0) return all;
	const byValue = [...all].sort((a, b) => values[a] - values[b] || a - b);
	const out: number[] = [];
	for (let j = 0; j < cap; j++) out.push(byValue[Math.floor(((j + 0.5) * n) / cap)]);
	return out.sort((a, b) => a - b);
}

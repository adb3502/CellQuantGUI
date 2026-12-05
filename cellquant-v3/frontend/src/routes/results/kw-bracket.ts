/**
 * Where the two-group Kruskal-Wallis bracket and its label go on the distribution charts.
 *
 * The bracket sits above everything drawn (a violin's density outline reaches past the
 * largest value, so the data maximum is not enough), and the label sits on top of the
 * bracket, anchored at its bottom edge, so the line never runs through the text.
 */

function finite(y: ArrayLike<unknown>): number[] {
	const out: number[] = [];
	for (let i = 0; i < y.length; i++) {
		const v = Number(y[i]);
		if (Number.isFinite(v)) out.push(v);
	}
	return out;
}

/**
 * An upper bound on the top of a Plotly violin with the default spanmode "soft": the outline
 * runs to max + 2 x bandwidth, where Plotly's bandwidth is
 * max(1.059 x min(sd, IQR / 1.349) x n^-0.2, range / 100). min(sd, ...) <= sd, so using sd
 * can only place the bracket a little higher, never into the outline.
 */
export function violinTop(values: number[]): number {
	const n = values.length;
	if (n === 0) return -Infinity;
	const max = Math.max(...values);
	const range = max - Math.min(...values);
	if (n < 2 || range === 0) return max;
	const mean = values.reduce((a, b) => a + b, 0) / n;
	const sd = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1));
	const bw = Math.max(1.059 * sd * Math.pow(n, -0.2), range / 100);
	return max + 2 * bw;
}

/** The highest y any trace draws (violin outlines, box whiskers, points). */
export function plottedTop(traces: { type?: string; spanmode?: string; y?: ArrayLike<unknown> }[]): number {
	let top = -Infinity;
	for (const t of traces) {
		if (!t.y) continue;
		const ys = finite(t.y);
		const traceTop = t.type === 'violin' && (t.spanmode ?? 'soft') === 'soft' ? violinTop(ys) : Math.max(-Infinity, ...ys);
		if (traceTop > top) top = traceTop;
	}
	return top;
}

/** The bracket's height: a little above the plotted top (6 % of the range drawn from 0). */
export function bracketY(top: number, bottom = 0): number {
	if (!Number.isFinite(top)) return 1;
	const span = top - Math.min(0, bottom);
	return top + (span > 0 ? span : Math.abs(top) || 1) * 0.06;
}

export function kwLayout(
	xs: [number, number],
	y: number,
	label: string,
	color: string
): { annotation: Record<string, unknown>; shape: Record<string, unknown> } {
	return {
		annotation: {
			xref: 'x', yref: 'y', x: (xs[0] + xs[1]) / 2, y,
			yanchor: 'bottom', yshift: 3,
			text: label, showarrow: false,
			font: { size: 11, color }
		},
		shape: {
			type: 'line', xref: 'x', yref: 'y',
			x0: xs[0], x1: xs[1], y0: y, y1: y,
			line: { color, width: 1 }
		}
	};
}

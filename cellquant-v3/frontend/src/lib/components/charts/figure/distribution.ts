/**
 * The Results distribution figure, as a pure function of the data: a SuperPlot (Lord et al.,
 * J Cell Biol 2020) by default. Cells are small low-opacity points, the distribution shape sits
 * quietly behind them, each field of view's median is a larger outlined marker, and the mean of
 * the field medians with its SEM sits on top: the same numbers as the summary table.
 *
 * The screen and the export call this with different metrics and inks; the marks, order,
 * colours, statistics and caption are the same, so the two are the same figure.
 */
import {
	figureAxis, figureColors, figureLayout, withAlpha, yTitleAnnotation,
	type FigureColors, type FigureMetrics, type FigureMode
} from './theme';
import { formatMeanError, formatP, formatSig, formatTicks, logTicksWithin, niceTicks, plural } from './format';
import { dunnVsReference, fieldMedians, kruskalWallis, mean, quantile, sem, type FieldSummary } from './stats';

/** 'fields': field medians and their mean ± SEM only (a Prism scatter-dot plot of the fields). */
export type DistributionKind = 'violin' | 'half-violin' | 'box' | 'density' | 'histogram' | 'fields';

export interface Cell {
	value: number;
	field: string;
}

export interface FigureGroup {
	name: string;
	color: string;
	cells: Cell[];
}

export interface DistributionOptions {
	kind: DistributionKind;
	/** Axis title with its unit, e.g. "Mito CTCF (a.u.)". */
	valueTitle: string;
	log: boolean;
	/** Draw cells beyond the 1.5 x IQR fences (statistics always use every cell). */
	showOutliers: boolean;
	showPoints: boolean;
	reference: string | null;
	mode: FigureMode;
	metrics: FigureMetrics;
	/** Transparent paper (on screen the panel is the surface); an export paints its own. */
	transparent: boolean;
	/** WebGL points (screen, large n). Exports always draw SVG points. */
	gl: boolean;
	/** Most points drawn per condition; above it a fixed random sample is drawn. */
	maxPoints?: number;
	/** Plot width in layout units, so markers and labels can adapt to crowding. */
	width?: number;
}

export interface GroupStats {
	name: string;
	color: string;
	nCells: number;
	fields: FieldSummary[];
	meanOfMedians: number;
	semOfMedians: number;
}

export interface DistributionFigure {
	data: Record<string, unknown>[];
	layout: Record<string, unknown>;
	caption: string;
	stats: GroupStats[];
}

export const MAX_POINTS = 2000;
export const GL_THRESHOLD = 3000;

/** A stable pseudo-random number in [0, 1) from two integers (no Math.random: same figure every time). */
export function hash01(a: number, b: number): number {
	let h = (Math.imul(a ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(b + 0x632be5ab, 0xc2b2ae35)) >>> 0;
	h ^= h >>> 16;
	h = Math.imul(h, 0x7feb352d) >>> 0;
	h ^= h >>> 15;
	return (h >>> 0) / 4294967296;
}

/** Point opacity falls as n grows so dense clouds still show their shape. */
export function pointOpacity(n: number): number {
	return Math.min(0.6, Math.max(0.18, 0.78 - 0.16 * Math.log10(Math.max(1, n))));
}

function kde(values: number[], lo: number, hi: number, nPoints = 80): { y: number[]; d: number[] } {
	const n = values.length;
	if (n === 0) return { y: [], d: [] };
	if (n < 2 || hi <= lo) return { y: [lo, hi], d: [1, 1] };
	const s = [...values].sort((a, b) => a - b);
	const m = mean(s);
	const sdv = Math.sqrt(s.reduce((a, v) => a + (v - m) ** 2, 0) / (n - 1));
	const iqr = quantile(s, 0.75) - quantile(s, 0.25);
	const spread = Math.min(sdv, iqr > 0 ? iqr / 1.34 : sdv) || sdv || (hi - lo) / 4;
	const bw = Math.max(0.9 * spread * n ** -0.2, (hi - lo) / 200);
	const ys: number[] = [];
	const ds: number[] = [];
	for (let i = 0; i < nPoints; i++) {
		const y = lo + ((hi - lo) * i) / (nPoints - 1);
		let sum = 0;
		for (const v of s) {
			const z = (y - v) / bw;
			if (z > -5 && z < 5) sum += Math.exp(-0.5 * z * z);
		}
		ys.push(y);
		ds.push(sum / (n * bw * Math.sqrt(2 * Math.PI)));
	}
	return { y: ys, d: ds };
}

function interp(xs: number[], ys: number[], x: number): number {
	if (!xs.length) return 0;
	if (x <= xs[0]) return ys[0];
	if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
	let lo = 0;
	let hi = xs.length - 1;
	while (hi - lo > 1) {
		const mid = (lo + hi) >> 1;
		if (xs[mid] <= x) lo = mid;
		else hi = mid;
	}
	const t = (x - xs[lo]) / (xs[hi] - xs[lo] || 1);
	return ys[lo] + t * (ys[hi] - ys[lo]);
}

/** Per-condition statistics on every cell: what the summary table reports. */
export function groupStats(groups: FigureGroup[]): GroupStats[] {
	return groups.map((g) => {
		const fields = fieldMedians(g.cells);
		const meds = fields.map((f) => f.median);
		return {
			name: g.name,
			color: g.color,
			nCells: g.cells.filter((c) => Number.isFinite(c.value)).length,
			fields,
			meanOfMedians: mean(meds),
			semOfMedians: sem(meds)
		};
	});
}

interface Prepared {
	g: FigureGroup;
	/** Values on the drawing scale (log10 on a log axis). */
	t: number[];
	cells: Cell[];
	hiddenOutliers: number;
	hiddenNonPositive: number;
}

function prepare(g: FigureGroup, o: DistributionOptions): Prepared {
	let cells = g.cells.filter((c) => Number.isFinite(c.value));
	let hiddenNonPositive = 0;
	if (o.log) {
		const before = cells.length;
		cells = cells.filter((c) => c.value > 0);
		hiddenNonPositive = before - cells.length;
	}
	const tf = (v: number) => (o.log ? Math.log10(v) : v);
	let hiddenOutliers = 0;
	if (!o.showOutliers && cells.length >= 4) {
		const s = cells.map((c) => tf(c.value)).sort((a, b) => a - b);
		const q1 = quantile(s, 0.25);
		const q3 = quantile(s, 0.75);
		const f = 1.5 * (q3 - q1);
		const before = cells.length;
		cells = cells.filter((c) => tf(c.value) >= q1 - f && tf(c.value) <= q3 + f);
		hiddenOutliers = before - cells.length;
	}
	return { g, t: cells.map((c) => tf(c.value)), cells, hiddenOutliers, hiddenNonPositive };
}

/** Indices of at most `max` items, a fixed random sample (stable between redraws). */
export function sampleIndices(n: number, max: number, seed: number): number[] {
	const idx = Array.from({ length: n }, (_, i) => i);
	if (n <= max) return idx;
	return idx
		.map((i) => [hash01(i, seed), i] as const)
		.sort((a, b) => a[0] - b[0])
		.slice(0, max)
		.map(([, i]) => i)
		.sort((a, b) => a - b);
}

/** Stats line for the caption: test, statistic, p, effect size. */
function testSentence(groups: FigureGroup[], refIndex: number, stats: ReturnType<typeof kruskalWallis>): string {
	if (!stats) return '';
	const parts = [`Kruskal-Wallis test on cells: H(${stats.df}) = ${formatSig(stats.H, 3)}, ${formatP(stats.p)}, ε² = ${stats.epsilon2.toFixed(2)}.`];
	if (groups.length > 2 && refIndex >= 0) parts.push(`Brackets: Dunn's test against ${groups[refIndex].name}, Bonferroni-adjusted.`);
	return parts.join(' ');
}

/** Build the distribution figure. */
export function buildDistribution(groupsIn: FigureGroup[], o: DistributionOptions): DistributionFigure {
	const c = figureColors(o.mode);
	const m = o.metrics;
	const groups = groupsIn.filter((g) => g.cells.some((x) => Number.isFinite(x.value)));
	const stats = groupStats(groups);
	const prepared = groups.map((g) => prepare(g, o));
	const refIndex = o.reference ? groups.findIndex((g) => g.name === o.reference) : -1;
	const kw = kruskalWallis(groups.map((g) => g.cells.map((x) => x.value).filter(Number.isFinite)));

	const fromT = (t: number) => (o.log ? 10 ** t : t);
	const hidden = prepared.reduce((a, p) => a + p.hiddenOutliers, 0);
	const nonPos = prepared.reduce((a, p) => a + p.hiddenNonPositive, 0);
	const totalCells = stats.reduce((a, s) => a + s.nCells, 0);

	const notes: string[] = [];
	if (hidden) notes.push(`${plural(hidden, 'cell')} beyond 1.5 × IQR not drawn.`);
	if (nonPos) notes.push(`${plural(nonPos, 'cell')} at or below 0 cannot sit on a log axis and are not drawn.`);
	notes.push('Statistics use every cell.');

	const result =
		o.kind === 'density' || o.kind === 'histogram'
			? buildCurves(prepared, stats, o, c, m, fromT)
			: buildCategorical(prepared, stats, o, c, m, fromT, refIndex);

	const head =
		o.kind === 'density' || o.kind === 'histogram'
			? `${o.kind === 'density' ? 'Kernel density' : 'Histogram'} of cells per condition (n = ${totalCells.toLocaleString('en-US')}); ticks under the curves mark field medians.`
			: result.pointNote;
	const caption = [head, testSentence(groups, refIndex, kw), ...notes].filter(Boolean).join(' ');
	return { data: result.data, layout: result.layout, caption, stats };
}

interface Built {
	data: Record<string, unknown>[];
	layout: Record<string, unknown>;
	pointNote: string;
}

function buildCategorical(
	prepared: Prepared[],
	stats: GroupStats[],
	o: DistributionOptions,
	c: FigureColors,
	m: FigureMetrics,
	fromT: (t: number) => number,
	refIndex: number
): Built {
	const data: Record<string, unknown>[] = [];
	const shapes: Record<string, unknown>[] = [];
	const annotations: Record<string, unknown>[] = [];
	const half = o.kind === 'half-violin';
	const W = half ? 0.36 : 0.36;
	const maxPts = o.maxPoints ?? MAX_POINTS;
	const dark = o.mode === 'dark';
	// WebGL only pays off for big clouds; small ones stay SVG (crisper, same as the export).
	const useGl = o.gl && prepared.reduce((a, p) => a + Math.min(p.t.length, maxPts), 0) > GL_THRESHOLD;

	// One density scale for all violins: each violin's widest point is W (ggplot scale = "width").
	const dens = prepared.map((p) => {
		const lo = Math.min(...p.t);
		const hi = Math.max(...p.t);
		const k = kde(p.t, lo, hi);
		const peak = Math.max(...k.d, 1e-300);
		return { ...k, peak };
	});

	let top = -Infinity;
	let bottom = Infinity;
	const sampled: number[] = [];

	prepared.forEach((p, i) => {
		const col = p.g.color;
		if (!p.t.length || o.kind === 'fields') return;
		top = Math.max(top, ...p.t);
		bottom = Math.min(bottom, ...p.t);
		const dk = dens[i];
		const halfWidthAt = (t: number) => (W * interp(dk.y, dk.d, t)) / dk.peak;

		// The shape, quiet behind the points.
		if (o.kind === 'violin' || half) {
			const right = dk.y.map((t, j) => i + (W * dk.d[j]) / dk.peak);
			const xs = half ? [i, ...right, i] : [...right, ...dk.y.map((_, j) => i - (W * dk.d[j]) / dk.peak).reverse()];
			const ys = half
				? [fromT(dk.y[0]), ...dk.y.map(fromT), fromT(dk.y[dk.y.length - 1])]
				: [...dk.y.map(fromT), ...[...dk.y].reverse().map(fromT)];
			data.push({
				type: 'scatter', mode: 'lines', x: [...xs, xs[0]], y: [...ys, ys[0]],
				fill: 'toself', fillcolor: withAlpha(col, dark ? 0.16 : 0.12),
				line: { color: withAlpha(col, dark ? 0.55 : 0.6), width: m.line },
				hoverinfo: 'skip', showlegend: false
			});
		} else if (o.kind === 'box') {
			const s = [...p.t].sort((a, b) => a - b);
			const q1 = quantile(s, 0.25);
			const q2 = quantile(s, 0.5);
			const q3 = quantile(s, 0.75);
			const f = 1.5 * (q3 - q1);
			const lo = s.find((v) => v >= q1 - f) ?? s[0];
			const hi = [...s].reverse().find((v) => v <= q3 + f) ?? s[s.length - 1];
			const bw = 0.26;
			data.push({
				type: 'scatter', mode: 'lines',
				x: [i - bw, i + bw, i + bw, i - bw, i - bw],
				y: [q1, q1, q3, q3, q1].map(fromT),
				fill: 'toself', fillcolor: withAlpha(col, dark ? 0.14 : 0.1),
				line: { color: withAlpha(col, 0.7), width: m.line },
				hoverinfo: 'skip', showlegend: false
			});
			data.push({
				type: 'scatter', mode: 'lines',
				x: [i - bw, i + bw, null, i, i, null, i, i, null, i - bw * 0.4, i + bw * 0.4, null, i - bw * 0.4, i + bw * 0.4],
				y: [q2, q2, null, q3, hi, null, q1, lo, null, hi, hi, null, lo, lo].map((v) => (v === null ? null : fromT(v))),
				line: { color: withAlpha(col, 0.85), width: m.line }, hoverinfo: 'skip', showlegend: false
			});
		}

		// Cells: jittered within the shape's width at their value (a sina plot).
		if (o.showPoints) {
			const idx = sampleIndices(p.t.length, maxPts, i + 1);
			sampled.push(p.t.length > maxPts ? maxPts : p.t.length);
			const xs: number[] = [];
			const ys: number[] = [];
			const text: string[] = [];
			for (const j of idx) {
				const t = p.t[j];
				const u = hash01(j, i + 7) * 2 - 1;
				let x: number;
				if (half) x = i - 0.05 - Math.abs(u) * 0.27;
				else if (o.kind === 'box') x = i + u * Math.max(0.05, Math.min(0.24, halfWidthAt(t) * 0.8));
				else x = i + u * Math.max(0.02, halfWidthAt(t) * 0.82);
				xs.push(x);
				ys.push(fromT(t));
				text.push(`${p.g.name}, ${p.cells[j].field}<br>${formatSig(p.cells[j].value, 4)}`);
			}
			data.push({
				type: useGl ? 'scattergl' : 'scatter', mode: 'markers', x: xs, y: ys, text,
				marker: { color: col, size: m.point, opacity: pointOpacity(p.t.length), line: { width: 0 } },
				hovertemplate: '%{text}<extra></extra>', showlegend: false
			});
		}
	});

	// Field medians and the mean ± SEM of field medians, on every cell.
	stats.forEach((s, i) => {
		const fx = s.fields.map((_, j) => {
			const n = s.fields.length;
			const spread = Math.min(0.2, 0.06 * (n - 1));
			return (half ? i - 0.16 : i) + (n > 1 ? -spread / 2 + (spread * j) / (n - 1) : 0);
		});
		const meds = s.fields.map((f) => f.median);
		const drawable = meds.map((v) => (o.log && !(v > 0) ? null : v));
		for (const v of drawable) if (v !== null) {
			const t = o.log ? Math.log10(v) : v;
			top = Math.max(top, t);
			bottom = Math.min(bottom, t);
		}
		data.push({
			type: useGl ? 'scattergl' : 'scatter', mode: 'markers', x: fx, y: drawable,
			text: s.fields.map((f) => `${s.name}, field ${f.field}<br>median ${formatSig(f.median, 4)} (${plural(f.n, 'cell')})`),
			marker: { color: s.color, size: m.fieldMarker, symbol: 'circle', line: { color: c.ink, width: m.axisWidth } },
			hovertemplate: '%{text}<extra></extra>', showlegend: false
		});
		if (Number.isFinite(s.meanOfMedians) && (!o.log || s.meanOfMedians > 0)) {
			const lo = s.meanOfMedians - s.semOfMedians;
			const hi = s.meanOfMedians + s.semOfMedians;
			const cx = half ? i - 0.16 : i;
			const hw = 0.2;
			const cap = 0.07;
			const yv = (v: number) => (o.log ? (v > 0 ? v : null) : v);
			top = Math.max(top, o.log ? Math.log10(hi) : hi);
			const line = (x0: number, x1: number, y0: number | null, y1: number | null, w: number) =>
				y0 === null || y1 === null ? null : { type: 'line', xref: 'x', yref: 'y', x0, x1, y0, y1, layer: 'above', line: { color: c.ink, width: w } };
			for (const sh of [
				line(cx - hw, cx + hw, yv(s.meanOfMedians), yv(s.meanOfMedians), m.meanWidth),
				s.semOfMedians > 0 ? line(cx, cx, yv(lo), yv(hi), m.errorWidth) : null,
				s.semOfMedians > 0 ? line(cx - cap, cx + cap, yv(hi), yv(hi), m.errorWidth) : null,
				s.semOfMedians > 0 ? line(cx - cap, cx + cap, yv(lo), yv(lo), m.errorWidth) : null
			]) if (sh) shapes.push(sh);
			// An invisible point so the summary has a tooltip.
			data.push({
				type: 'scatter', mode: 'markers', x: [cx], y: [s.meanOfMedians],
				marker: { size: 14, color: 'rgba(0,0,0,0)' },
				text: [`${s.name}<br>mean of ${plural(s.fields.length, 'field')} medians<br>${formatMeanError(s.meanOfMedians, s.semOfMedians)} (SEM)`],
				hovertemplate: '%{text}<extra></extra>', showlegend: false
			});
		}
	});

	if (!Number.isFinite(top)) {
		top = o.log ? 1 : 1;
		bottom = 0;
	}

	// Range and ticks on the drawing scale.
	const allPositive = bottom >= 0;
	let lo = o.log ? bottom : allPositive ? 0 : bottom;
	const span = top - lo || Math.abs(top) || 1;
	if (o.log) lo -= span * 0.04;

	// Brackets: two groups -> the omnibus p; more, with a reference -> Dunn vs the reference.
	const comparisons: { a: number; b: number; p: number }[] = [];
	const values = prepared.map((p) => p.g.cells.map((x) => x.value).filter(Number.isFinite));
	if (prepared.length === 2) {
		const kw = kruskalWallis(values);
		if (kw) comparisons.push({ a: 0, b: 1, p: kw.p });
	} else if (prepared.length > 2 && refIndex >= 0) {
		for (const d of dunnVsReference(values, refIndex)) comparisons.push({ a: d.a, b: d.b, p: d.p });
	}
	const step = span * 0.09;
	const tick = span * 0.025;
	let level = top + span * 0.06;
	comparisons
		.sort((x, y) => Math.abs(x.b - x.a) - Math.abs(y.b - y.a))
		.forEach((cmp) => {
			const y0 = level;
			const x0 = Math.min(cmp.a, cmp.b) + (half ? -0.16 : 0);
			const x1 = Math.max(cmp.a, cmp.b) + (half ? -0.16 : 0);
			const Y = (t: number) => fromT(t);
			shapes.push({
				type: 'path', xref: 'x', yref: 'y', layer: 'above',
				path: `M ${x0} ${Y(y0 - tick)} L ${x0} ${Y(y0)} L ${x1} ${Y(y0)} L ${x1} ${Y(y0 - tick)}`,
				line: { color: c.ink, width: m.bracketWidth }
			});
			annotations.push({
				xref: 'x', yref: 'y', x: (x0 + x1) / 2, y: o.log ? y0 : y0, yanchor: 'bottom', yshift: 1,
				text: formatP(cmp.p), showarrow: false,
				font: { family: m.font, size: m.label, color: c.ink }
			});
			level += step;
		});
	const rangeTop = comparisons.length ? level - step + span * 0.08 : top + span * 0.04;

	const yTicks = o.log
		? (() => {
				// Ticks up to the first one above the data; the bracket headroom gets none.
				const t = logTicksWithin(fromT(lo), fromT(rangeTop));
				const keep = t.values.findIndex((v) => v >= fromT(top));
				const n = keep < 0 ? t.values.length : keep + 1;
				return { values: t.values.slice(0, n), labels: t.labels.slice(0, n) };
			})()
		: (() => {
				const v = niceTicks(lo, top, 4).filter((t) => t <= rangeTop + 1e-9);
				return { values: v, labels: formatTicks(v) };
			})();
	const tickLo = o.log ? lo : Math.min(lo, yTicks.values[0] ?? lo);
	const yRange: [number, number] = o.log ? [tickLo, rangeTop] : [tickLo, Math.max(rangeTop, top)];
	// Prism's axis: the line stops at the last tick, so the bracket floats above it.
	const lastTick = yTicks.values[yTicks.values.length - 1];
	// (Linear only: on a log axis the minor ticks run the full height, so the line does too.)
	const trimAxis = lastTick !== undefined && !o.log;
	if (trimAxis)
		shapes.push({ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 0, y0: fromT(yRange[0]), y1: lastTick, layer: 'above', line: { color: c.axis, width: m.axisWidth } });

	// x labels: the name, then n in the secondary ink.
	const k = prepared.length;
	const crowded = k > 4 || (o.width !== undefined && o.width / Math.max(1, k) < 120);
	const ticktext = stats.map((s) => {
		const n = crowded ? `n = ${s.nCells.toLocaleString('en-US')}` : `${plural(s.nCells, 'cell')}, ${plural(s.fields.length, 'field')}`;
		return `${s.name}<br><span style="font-size:${m.small}px;color:${c.muted}">${n}</span>`;
	});

	annotations.push(yTitleAnnotation(o.valueTitle, c, m));

	const layout = {
		...figureLayout(c, m, o.transparent),
		xaxis: {
			...figureAxis(c, m, { ticks: { values: stats.map((_, i) => i), labels: ticktext }, range: [-0.6, k - 0.4] }),
			ticks: '', tickfont: { family: m.font, size: m.label, color: c.ink }
		},
		yaxis: { ...figureAxis(c, m, { type: o.log ? 'log' : 'linear', ticks: yTicks, range: yRange, minorLog: o.log }), showline: !trimAxis },
		shapes,
		annotations
	};

	const nFields = stats.map((s) => s.fields.length);
	const fieldsText = new Set(nFields).size === 1 ? `n = ${nFields[0]} fields per condition` : `n = ${nFields.join(', ')} fields`;
	const anySampled = prepared.some((p) => p.t.length > maxPts);
	const pointNote = [
		o.showPoints && o.kind !== 'fields' ? 'Small points: cells.' : '',
		anySampled ? `Above ${maxPts.toLocaleString('en-US')} cells per condition a fixed random ${maxPts.toLocaleString('en-US')} are drawn.` : '',
		'Large circles: field-of-view medians.',
		`Bar: mean ± SEM of field medians (${fieldsText}).`
	].filter(Boolean).join(' ');
	return { data, layout, pointNote };
}

function buildCurves(
	prepared: Prepared[],
	stats: GroupStats[],
	o: DistributionOptions,
	c: FigureColors,
	m: FigureMetrics,
	fromT: (t: number) => number
): Built {
	const data: Record<string, unknown>[] = [];
	const shapes: Record<string, unknown>[] = [];
	const all = prepared.flatMap((p) => p.t);
	const lo = all.length ? Math.min(...all) : 0;
	const hi = all.length ? Math.max(...all) : 1;
	let ymax = 0;
	const dark = o.mode === 'dark';

	if (o.kind === 'density') {
		const pad = (hi - lo) * 0.05;
		prepared.forEach((p) => {
			if (!p.t.length) return;
			const k = kde(p.t, lo - pad, hi + pad, 160);
			ymax = Math.max(ymax, ...k.d);
			data.push({
				type: 'scatter', mode: 'lines', name: p.g.name, x: k.y.map(fromT), y: k.d,
				fill: 'tozeroy', fillcolor: withAlpha(p.g.color, dark ? 0.12 : 0.08),
				line: { color: p.g.color, width: m.line * 1.4 },
				hovertemplate: `${p.g.name}<extra></extra>`
			});
		});
	} else {
		// Shared bins (Freedman-Diaconis on everything drawn, 10 to 60 bins); y = % of the condition's cells.
		const s = [...all].sort((a, b) => a - b);
		const iqr = quantile(s, 0.75) - quantile(s, 0.25);
		let width = iqr > 0 ? (2 * iqr) / Math.cbrt(s.length) : (hi - lo) / 20 || 1;
		const nb = Math.min(60, Math.max(10, Math.ceil((hi - lo) / width)));
		width = (hi - lo) / nb || 1;
		prepared.forEach((p) => {
			if (!p.t.length) return;
			const counts = new Array(nb).fill(0);
			for (const t of p.t) counts[Math.min(nb - 1, Math.max(0, Math.floor((t - lo) / width)))]++;
			const pct = counts.map((n) => (100 * n) / p.t.length);
			ymax = Math.max(ymax, ...pct);
			const xs: number[] = [];
			const ys: number[] = [];
			pct.forEach((v, b) => {
				xs.push(fromT(lo + b * width), fromT(lo + (b + 1) * width));
				ys.push(v, v);
			});
			data.push({
				type: 'scatter', mode: 'lines', name: p.g.name,
				x: [fromT(lo), ...xs, fromT(hi)], y: [0, ...ys, 0],
				fill: 'tozeroy', fillcolor: withAlpha(p.g.color, dark ? 0.12 : 0.08),
				line: { color: p.g.color, width: m.line * 1.2, shape: 'linear' },
				hovertemplate: `${p.g.name}: %{y:.1f}%<extra></extra>`
			});
		});
	}

	// A rug of field medians under the curves.
	const rug = ymax * 0.06;
	stats.forEach((s) => {
		for (const f of s.fields) {
			if (o.log && !(f.median > 0)) continue;
			shapes.push({ type: 'line', xref: 'x', yref: 'y', x0: f.median, x1: f.median, y0: 0, y1: rug, layer: 'above', line: { color: s.color, width: m.meanWidth } });
		}
	});

	const yTop = ymax * 1.08 || 1;
	const yv = niceTicks(0, ymax || 1, 4).filter((t) => t <= yTop + 1e-12);
	const xT = o.log ? logTicksWithin(fromT(lo), fromT(hi)) : (() => {
		const v = niceTicks(Math.min(0, lo), hi, 5);
		return { values: v, labels: formatTicks(v) };
	})();
	const xRange: [number, number] = o.log
		? [lo, hi]
		: [Math.min(0, lo, xT.values[0] ?? lo), Math.max(hi, xT.values[xT.values.length - 1] ?? hi)];

	const layout = {
		...figureLayout(c, m, o.transparent),
		margin: { ...m.margin, b: m.margin.b + m.title * 0.4 },
		showlegend: true,
		legend: {
			orientation: 'v', x: 1, xanchor: 'right', y: 1, yanchor: 'top',
			bgcolor: 'rgba(0,0,0,0)', borderwidth: 0,
			font: { family: m.font, size: m.label, color: c.ink }, itemwidth: 30, tracegroupgap: 2
		},
		xaxis: {
			...figureAxis(c, m, { type: o.log ? 'log' : 'linear', ticks: xT, range: xRange, minorLog: o.log }),
			title: { text: o.valueTitle, font: { family: m.font, size: m.title, color: c.ink }, standoff: m.tick * 0.6 }
		},
		yaxis: {
			...figureAxis(c, m, { ticks: { values: yv, labels: o.kind === 'density' ? yv.map(() => '') : formatTicks(yv) }, range: [0, yTop] }),
			...(o.kind === 'density' ? { ticks: '', showticklabels: false } : {})
		},
		shapes,
		annotations: [yTitleAnnotation(o.kind === 'density' ? 'Density' : 'Cells (%)', c, m)]
	};
	return { data, layout, pointNote: '' };
}

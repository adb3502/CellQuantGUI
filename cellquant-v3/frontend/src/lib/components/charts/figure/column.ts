/**
 * Column graphs the way GraphPad Prism draws them, as a Scene of SVG primitives:
 *
 * - scatter dot plot (default): solid symbols packed in a symmetric column scatter, a black
 *   mean (or median) line and error bars with caps on top;
 * - bar with points: a mean bar, filled or outlined, error bar, points over it;
 * - box and whiskers: Tukey, min to max, or 5-95 percentile whiskers;
 * - violin: a smooth kernel density of the cells drawn, truncated at the data with rounded ends;
 *   the median dashed and the quartiles dotted, both of every cell;
 * - SuperPlot (Lord et al., J Cell Biol 2020): cells coloured and shaped by field of view, field
 *   medians as large outlined symbols, mean ± SEM of the field medians.
 *
 * Significance is drawn Prism-style as brackets with asterisks (or exact P), stacked so they never
 * collide; the test is named in the caption, not in the figure. The P values come from the engine
 * (`engine-stats.ts`): this file draws them and never computes a test. Every size is in points at final
 * print size; the screen scales the same scene.
 */
import { axisTitleRuns, exactP, formatSig, linearAxis, logAxis, plural, stars, STAR_LEGEND, type AxisTicks } from './format';
import { quantile, median } from './stats';
import type { BracketStats } from './engine-stats';
import { beeswarm, strideSample } from './beeswarm';
import { axisTop, centredBaseline, drawAxes, yAxisLayout } from './axes';
import { runsWidth, FIGURE_FONT, type Element, type Hit, type Scene, type SymbolShape, type TextRun } from './scene';
import { CAP_HEIGHT, textWidth, X_HEIGHT } from './textmetrics';
import { METRICS, mmToPt, SYMBOLS, type FigureSize, type Metrics } from './style';
import { hexToOklab, inks, replicateColour, type FigureMode, type PaletteId } from './palettes';
import { errorName, summarise, type Cell, type Statistic, type SummaryTable } from './summary';

export type GraphKind = 'scatter' | 'bar' | 'box' | 'violin' | 'superplot';
export type ErrorKind = 'sem' | 'sd' | 'ci95' | 'median-iqr';
export type WhiskerKind = 'tukey' | 'minmax' | 'p5-95';
export type SigMode = 'stars' | 'exact' | 'off';

export interface ColumnGroup {
	name: string;
	fill: string;
	stroke: string;
	cells: Cell[];
}

export interface ColumnOptions {
	graph: GraphKind;
	error: ErrorKind;
	whiskers: WhiskerKind;
	barFill: 'solid' | 'outline';
	/** Points over bar, box and violin (the scatter and SuperPlot always draw them). */
	points: boolean;
	significance: SigMode;
	showN: boolean;
	varySymbols: boolean;
	log: boolean;
	/** Draw cells beyond the 1.5 × IQR fences (statistics always use every cell). */
	showOutliers: boolean;
	reference: string | null;
	/**
	 * The engine's P values for the brackets and the caption's sentence about them, at the level
	 * and with the tests chosen (`bracketStats`); null while they are being computed.
	 */
	stats?: BracketStats | null;
	/** "Mito CTCF (a.u.)". */
	valueTitle: string;
	/** What one point is: "cells" or "field medians". */
	noun?: string;
	palette: PaletteId;
	mode: FigureMode;
	size: FigureSize;
	/** Most points drawn per column before every k-th in value order is drawn instead. */
	maxPoints?: number;
	/** Paint the page (exports); the screen shows the page too, so this is normally true. */
	background?: boolean;
}

export interface FigureResult {
	scene: Scene;
	caption: string;
	summary: SummaryTable;
}

export const MAX_POINTS = 500;

/** The statistic a graph shows. */
export function statisticFor(graph: GraphKind, error: ErrorKind): Statistic {
	if (graph === 'superplot') return 'fields-sem';
	if (graph === 'box' || graph === 'violin') return 'median-iqr';
	return error;
}

interface Prepared {
	g: ColumnGroup;
	/** Every finite cell (positive on a log axis): what statistics use. */
	all: Cell[];
	/** What is drawn (outliers beyond the fences hidden unless asked). */
	drawn: Cell[];
	hiddenOutliers: number;
	hiddenNonPositive: number;
}

function prepare(g: ColumnGroup, o: ColumnOptions): Prepared {
	let all = g.cells.filter((c) => Number.isFinite(c.value));
	let hiddenNonPositive = 0;
	if (o.log) {
		const before = all.length;
		all = all.filter((c) => c.value > 0);
		hiddenNonPositive = before - all.length;
	}
	const tf = (v: number) => (o.log ? Math.log10(v) : v);
	let drawn = all;
	if (!o.showOutliers && all.length >= 4) {
		const s = all.map((c) => tf(c.value)).sort((a, b) => a - b);
		const q1 = quantile(s, 0.25);
		const q3 = quantile(s, 0.75);
		const f = 1.5 * (q3 - q1);
		drawn = all.filter((c) => tf(c.value) >= q1 - f && tf(c.value) <= q3 + f);
	}
	return { g, all, drawn, hiddenOutliers: all.length - drawn.length, hiddenNonPositive };
}

/** Is a fill dark enough that black lines on it vanish? */
const isDark = (hex: string) => /^#[0-9a-f]{6}$/i.test(hex) && hexToOklab(hex)[0] < 0.5;

/** Gaussian KDE of `t` at `n` points from its min to its max (Silverman's bandwidth). */
export function kde(t: number[], n = 96): { y: number[]; d: number[] } {
	const s = [...t].sort((a, b) => a - b);
	const N = s.length;
	const lo = s[0];
	const hi = s[N - 1];
	if (N < 2 || hi <= lo) return { y: [lo, hi], d: [1, 1] };
	const m = s.reduce((a, b) => a + b, 0) / N;
	const sdv = Math.sqrt(s.reduce((a, v) => a + (v - m) ** 2, 0) / (N - 1));
	const iqr = quantile(s, 0.75) - quantile(s, 0.25);
	const spread = Math.min(sdv, iqr > 0 ? iqr / 1.34 : sdv) || sdv || (hi - lo) / 4;
	const bw = Math.max(0.9 * spread * N ** -0.2, (hi - lo) / 200);
	const y: number[] = [];
	const d: number[] = [];
	for (let i = 0; i < n; i++) {
		const yy = lo + ((hi - lo) * i) / (n - 1);
		let sum = 0;
		for (const v of s) {
			const z = (yy - v) / bw;
			if (z > -5 && z < 5) sum += Math.exp(-0.5 * z * z);
		}
		y.push(yy);
		d.push(sum);
	}
	return { y, d };
}

/** A smooth path through points (Catmull-Rom as cubic Béziers). */
function smooth(pts: [number, number][]): string {
	if (pts.length < 2) return '';
	const f = (v: number) => Math.round(v * 100) / 100;
	let d = `M${f(pts[0][0])} ${f(pts[0][1])}`;
	for (let i = 0; i < pts.length - 1; i++) {
		const p0 = pts[Math.max(0, i - 1)];
		const p1 = pts[i];
		const p2 = pts[i + 1];
		const p3 = pts[Math.min(pts.length - 1, i + 2)];
		const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6];
		const c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
		d += `C${f(c1[0])} ${f(c1[1])} ${f(c2[0])} ${f(c2[1])} ${f(p2[0])} ${f(p2[1])}`;
	}
	return d;
}

/**
 * A violin outline centred on x = 0: half-widths from the density, scaled to `halfMax`, with the
 * ends rounded inside the data range (a quarter-ellipse over the last stretch) instead of cut flat.
 */
export function violinPath(yPx: number[], dens: number[], halfMax: number): { d: string; widthAt: (y: number) => number } {
	const peak = Math.max(...dens, 1e-300);
	const w = dens.map((v) => (halfMax * v) / peak);
	const top = yPx[yPx.length - 1];
	const bottom = yPx[0];
	const height = Math.abs(bottom - top);
	const round = (endW: number) => Math.max(0.5, Math.min(endW * 1.1, height * 0.16));
	const rb = round(w[0]);
	const rt = round(w[w.length - 1]);
	const ww = w.map((v, i) => {
		const fromBottom = Math.abs(yPx[i] - bottom);
		const fromTop = Math.abs(yPx[i] - top);
		let k = 1;
		if (fromBottom < rb) k = Math.min(k, Math.sqrt(1 - ((rb - fromBottom) / rb) ** 2));
		if (fromTop < rt) k = Math.min(k, Math.sqrt(1 - ((rt - fromTop) / rt) ** 2));
		return v * k;
	});
	const right: [number, number][] = yPx.map((y, i) => [ww[i], y]);
	const left: [number, number][] = yPx.map((y, i) => [-ww[i], y] as [number, number]).reverse();
	const d = smooth([...right, ...left.slice(1)]) + 'Z';
	const widthAt = (y: number) => {
		for (let i = 0; i < yPx.length - 1; i++) {
			const a = yPx[i];
			const b = yPx[i + 1];
			if ((y - a) * (y - b) <= 0) {
				const t = b === a ? 0 : (y - a) / (b - a);
				return ww[i] + t * (ww[i + 1] - ww[i]);
			}
		}
		return 0;
	};
	return { d, widthAt };
}

export interface Bracket {
	a: number;
	b: number;
	label: string;
	/** Bracket line y. */
	y: number;
}

/**
 * Stack brackets so none collides: each sits just above the tallest column it spans, and above
 * every bracket already placed whose span it overlaps. Shorter spans go first (closest to data).
 * `base(a, b)` is the lowest y allowed for a bracket from column a to b; `step` its height.
 */
export function stackBrackets(cmp: { a: number; b: number; label: string }[], base: (a: number, b: number) => number, step: (label: string) => number): Bracket[] {
	const placed: Bracket[] = [];
	const sorted = [...cmp].sort((x, y) => Math.abs(x.b - x.a) - Math.abs(y.b - y.a) || Math.min(x.a, x.b) - Math.min(y.a, y.b));
	for (const c of sorted) {
		const lo = Math.min(c.a, c.b);
		const hi = Math.max(c.a, c.b);
		let y = base(lo, hi);
		for (const p of [...placed].sort((u, v) => v.y - u.y)) {
			const overlaps = Math.min(p.a, p.b) <= hi && Math.max(p.a, p.b) >= lo;
			if (overlaps && y > p.y - step(c.label)) y = p.y - step(c.label);
		}
		placed.push({ a: lo, b: hi, label: c.label, y });
	}
	return placed;
}

interface Column {
	cx: number;
	/** Highest y used by the column's marks. */
	top: number;
}

/** Build a Prism column graph. */
export function buildColumnFigure(groupsIn: ColumnGroup[], o: ColumnOptions): FigureResult {
	const M: Metrics = METRICS;
	const ink = inks(o.mode);
	const noun = o.noun ?? 'cells';
	const groups = groupsIn.filter((g) => g.cells.some((c) => Number.isFinite(c.value) && (!o.log || c.value > 0)));
	const prepared = groups.map((g) => prepare(g, o));
	const statistic = statisticFor(o.graph, o.error);
	const summary = summarise(
		prepared.map((p) => ({ name: p.g.name, color: p.g.fill, cells: p.all })),
		statistic,
		noun
	);
	const k = groups.length;

	// ── value extents (data units) ──
	const tf = (v: number) => (o.log ? Math.log10(v) : v);
	let dLo = Infinity;
	let dHi = -Infinity;
	const take = (v: number) => {
		if (!Number.isFinite(v) || (o.log && !(v > 0))) return;
		dLo = Math.min(dLo, v);
		dHi = Math.max(dHi, v);
	};
	const boxes = prepared.map((p) => boxStats(p.all.map((c) => c.value), o.whiskers));
	prepared.forEach((p, i) => {
		const s = summary.rows[i];
		const drawsPoints = o.graph === 'scatter' || o.graph === 'superplot' || o.points;
		if (drawsPoints || o.graph === 'violin') for (const c of p.drawn) take(c.value);
		if (o.graph === 'box') {
			take(boxes[i].lo);
			take(boxes[i].hi);
			if (o.showOutliers) for (const v of boxes[i].outliers) take(v);
		} else if (o.graph !== 'violin') {
			take(s.lo);
			take(s.hi);
			take(s.center);
		}
		if (o.graph === 'superplot') for (const f of s.fields) take(f.median);
	});
	if (!Number.isFinite(dLo)) [dLo, dHi] = o.log ? [1, 10] : [0, 1];

	const ticks: AxisTicks = o.log ? logAxis(dLo, dHi) : linearAxis(Math.min(0, dLo), dHi, 5);
	const [r0, r1] = ticks.range;
	const H = o.size.plotHeight;
	const Y = (v: number) => H * (1 - (tf(v) - tf(r0)) / (tf(r1) - tf(r0) || 1));
	const title = axisTitleRuns(o.valueTitle, ticks.exponent) as TextRun[];
	const yl = yAxisLayout(ticks, title, H, M);

	// ── columns ──
	const legendW = o.graph === 'superplot' ? superLegendWidth(prepared, M) : 0;
	const right = 6 + legendW;
	const maxW = mmToPt(o.size.maxWidthMm);
	const basePitch = o.size.pitch;
	const roomPitch = (maxW - yl.left - right) / Math.max(1, k);
	const pMax = Math.max(14, Math.min(basePitch * 3, roomPitch));
	// Columns widen (up to 1.7x) so horizontal labels fit before they rotate, as Prism's do.
	const labelNeed = Math.max(0, ...prepared.map((p) => textWidth(p.g.name, M.label))) + 5;
	let P = Math.max(14, Math.min(roomPitch, Math.max(basePitch, Math.min(labelNeed, basePitch * 1.7))));
	const symbolOf = (i: number): SymbolShape => (o.varySymbols ? SYMBOLS[i % SYMBOLS.length] : 'circle');

	// ── points: one symbol size for the figure, packed without overlap ──
	// Fit order: a slightly smaller symbol, then wider columns, then the smallest symbol, and only
	// then fewer points (every k-th in value order, stated in the caption).
	const drawsPoints = o.graph === 'scatter' || o.graph === 'superplot' || o.points;
	const frac = o.graph === 'scatter' || o.graph === 'superplot' ? 0.44 : o.graph === 'bar' ? 0.27 : o.graph === 'violin' ? 0.2 : 0.24;
	const full = o.graph === 'superplot' ? M.symbol * 0.85 : o.graph === 'scatter' ? M.symbol : M.symbol * 0.8;
	let symbol = full;
	let cap = o.maxPoints ?? MAX_POINTS;
	let swarms: { idx: number[]; x: number[] }[] = [];
	if (drawsPoints) {
		for (let guard = 0; guard < 60; guard++) {
			swarms = prepared.map((p) => {
				const vals = p.drawn.map((c) => c.value);
				const idx = strideSample(vals, cap);
				return { idx, x: beeswarm(idx.map((j) => Y(vals[j])), symbol + M.symbolGap).x };
			});
			const widest = Math.max(0, ...swarms.map((s) => Math.max(0, ...s.x.map(Math.abs)))) + symbol / 2;
			if (widest <= frac * P) break;
			if (symbol > full * 0.75 + 1e-6) symbol = Math.max(full * 0.75, symbol * 0.93);
			else if (P < pMax - 0.01) P = Math.min(pMax, widest / frac + 0.5);
			else if (symbol > M.symbolMin * 1.001) symbol = Math.max(M.symbolMin, symbol * 0.9);
			else if (cap > 40) cap = Math.floor(cap * 0.85);
			else break;
		}
	}
	const plotW = k * P;
	const cols: Column[] = prepared.map((_, i) => ({ cx: (i + 0.5) * P, top: H }));
	const sampled = prepared.map((p, i) => (drawsPoints ? p.drawn.length - swarms[i].idx.length : 0));

	const els: Element[] = [];
	const hits: Hit[] = [];
	const valueLine = (v: number) => formatSig(v, 4);

	prepared.forEach((p, i) => {
		const g = p.g;
		const s = summary.rows[i];
		const cx = cols[i].cx;
		const bump = (y: number) => (cols[i].top = Math.min(cols[i].top, y));
		const darkFill = isDark(g.fill) && o.mode === 'light';
		const lineOnFill = darkFill ? ink.page : ink.ink;

		// Shapes behind the points.
		if (o.graph === 'bar') {
			const base = o.log ? r0 : Math.max(r0, Math.min(0, r1));
			const yT = Y(s.center);
			const yB = Y(base);
			const bw = 0.62 * P;
			if (o.barFill === 'solid') els.push({ t: 'rect', x: cx - bw / 2, y: Math.min(yT, yB), w: bw, h: Math.abs(yB - yT), fill: g.fill, stroke: ink.ink, sw: M.outline });
			else els.push({ t: 'rect', x: cx - bw / 2, y: Math.min(yT, yB), w: bw, h: Math.abs(yB - yT), stroke: g.fill, sw: M.outline * 1.5 });
			bump(Math.min(yT, yB));
		} else if (o.graph === 'box') {
			const b = boxes[i];
			const bw = 0.56 * P;
			const solid = o.barFill === 'solid';
			const line = solid ? ink.ink : g.fill;
			const yq1 = Y(b.q1);
			const yq3 = Y(b.q3);
			const capW = 0.26 * P;
			for (const [from, to] of [[b.q3, b.hi], [b.q1, b.lo]] as const) {
				els.push({ t: 'line', x1: cx, y1: Y(from), x2: cx, y2: Y(to), stroke: line, w: M.errorLine });
				els.push({ t: 'line', x1: cx - capW / 2, y1: Y(to), x2: cx + capW / 2, y2: Y(to), stroke: line, w: M.errorLine });
			}
			els.push({ t: 'rect', x: cx - bw / 2, y: yq3, w: bw, h: yq1 - yq3, fill: solid ? g.fill : ink.page, stroke: line, sw: solid ? M.outline : M.outline * 1.4 });
			els.push({ t: 'line', x1: cx - bw / 2, y1: Y(b.median), x2: cx + bw / 2, y2: Y(b.median), stroke: solid ? lineOnFill : g.fill, w: M.meanLine * 1.15 });
			bump(Y(b.hi));
			if (!o.points && o.showOutliers)
				for (const v of b.outliers) {
					const y = Y(v);
					els.push({ t: 'sym', shape: symbolOf(i), x: cx, y, d: M.symbol * 0.8, fill: g.fill, stroke: g.stroke, sw: 0.4 });
					bump(y - M.symbol / 2);
				}
			hits.push({ x: cx, y: Y(b.median), r: bw / 2, lines: [g.name, `Median ${valueLine(b.median)}`, `IQR ${valueLine(b.q1)} to ${valueLine(b.q3)}`] });
		} else if (o.graph === 'violin' && p.drawn.length) {
			const t = p.drawn.map((c) => tf(c.value));
			const dk = kde(t);
			const yPx = dk.y.map((v) => Y(o.log ? 10 ** v : v));
			const vp = violinPath(yPx, dk.d, 0.42 * P);
			els.push({ t: 'group', transform: `translate(${Math.round(cx * 100) / 100} 0)`, children: [{ t: 'path', d: vp.d, fill: g.fill, fillOpacity: 0.82, stroke: ink.ink, w: M.outline * 0.8, join: 'round' }] });
			// The lines describe every cell of the condition (as the table and caption do), not only
			// the cells drawn; the quartiles of all cells always lie inside the fences.
			const sorted = p.all.map((c) => c.value).sort((a, b) => a - b);
			const line = (v: number, dash: string, w: number) => {
				const y = Y(v);
				const half = vp.widthAt(y);
				if (half > 0.5) els.push({ t: 'line', x1: cx - half, y1: y, x2: cx + half, y2: y, stroke: lineOnFill, w, dash });
			};
			line(median(sorted), '3.2 1.8', M.meanLine);
			line(quantile(sorted, 0.25), '0.9 1.3', M.errorLine * 0.9);
			line(quantile(sorted, 0.75), '0.9 1.3', M.errorLine * 0.9);
			bump(Math.min(...yPx));
			hits.push({ x: cx, y: Y(s.center), r: 0.3 * P, lines: [g.name, `Median ${valueLine(s.center)}`, `IQR ${valueLine(s.lo)} to ${valueLine(s.hi)}`] });
		}

		// Points.
		if (drawsPoints && swarms[i]) {
			const hollow = (o.graph === 'bar' && o.barFill === 'solid') || (o.graph === 'box' && o.barFill === 'solid') || o.graph === 'violin';
			const fieldIndex = new Map(s.fields.map((f, j) => [f.field, j]));
			swarms[i].idx.forEach((j, n) => {
				const c = p.drawn[j];
				const x = cx + swarms[i].x[n];
				const y = Y(c.value);
				if (o.graph === 'superplot') {
					const r = fieldIndex.get(c.field) ?? 0;
					els.push({ t: 'sym', shape: SYMBOLS[r % SYMBOLS.length], x, y, d: symbol, fill: replicateColour(r, o.palette, o.mode), fillOpacity: 0.65 });
				} else if (hollow) els.push({ t: 'sym', shape: symbolOf(i), x, y, d: symbol, fill: ink.page, stroke: ink.ink, sw: 0.45 });
				else els.push({ t: 'sym', shape: symbolOf(i), x, y, d: symbol, fill: g.fill, stroke: g.stroke, sw: 0.4 });
				bump(y - symbol / 2);
				hits.push({
					x,
					y,
					r: Math.max(symbol / 2, 2.2),
					row: c.row,
					lines: [`${g.name}${c.field ? ` · ${c.field}` : ''}`, ...(c.id !== undefined ? [`Cell ${c.id}`] : []), valueLine(c.value)]
				});
			});
		}

		// SuperPlot: field medians as large outlined symbols, packed so they never hide each other.
		if (o.graph === 'superplot') {
			const big = M.symbol * 2.3;
			const meds = s.fields.map((f) => f.median);
			const sw = beeswarm(meds.map(Y), big + 0.6);
			s.fields.forEach((f, r) => {
				const y = Y(f.median);
				els.push({ t: 'sym', shape: SYMBOLS[r % SYMBOLS.length], x: cx + sw.x[r], y, d: big, fill: replicateColour(r, o.palette, o.mode), stroke: ink.ink, sw: 0.75 });
				bump(y - big / 2);
				hits.push({ x: cx + sw.x[r], y, r: big / 2, lines: [`${g.name} · field ${f.field}`, `Median ${valueLine(f.median)}`, plural(f.n, 'cell')] });
			});
		}

		// Mean (or median) line and error bars: black, on top.
		if (o.graph === 'scatter' || o.graph === 'superplot' || o.graph === 'bar') {
			const yC = Y(s.center);
			const lines: { x1: number; y1: number; x2: number; y2: number; w: number }[] = [];
			if (o.graph !== 'bar') lines.push({ x1: cx - 0.29 * P, y1: yC, x2: cx + 0.29 * P, y2: yC, w: M.meanLine });
			if (s.hi > s.lo && Number.isFinite(s.hi)) {
				const capW = o.graph === 'bar' ? 0.3 * P : 0.32 * P;
				const yHi = Y(s.hi);
				const openLow = o.log && !(s.lo > 0);
				const yLo = openLow ? Y(r0) : Y(s.lo);
				lines.push({ x1: cx, y1: yHi, x2: cx, y2: yLo, w: M.errorLine });
				lines.push({ x1: cx - capW / 2, y1: yHi, x2: cx + capW / 2, y2: yHi, w: M.errorLine });
				if (!openLow) lines.push({ x1: cx - capW / 2, y1: yLo, x2: cx + capW / 2, y2: yLo, w: M.errorLine });
				bump(yHi);
			}
			// Over points, a thin ring of the page keeps the black lines readable on black symbols.
			if (drawsPoints) for (const l of lines) els.push({ t: 'line', ...l, stroke: ink.page, w: l.w + 1.3, cap: 'square' });
			for (const l of lines) els.push({ t: 'line', ...l, stroke: ink.ink });
			const what = statistic === 'median-iqr' ? 'Median' : 'Mean';
			hits.push({ x: cx, y: yC, r: 0.29 * P, lines: [g.name, `${what} ${s.text}`, summary.label] });
		}
	});

	// ── axes ──
	els.push(...drawAxes(ticks, title, Y, plotW, H, yl, M, ink.ink));
	// Short ticks under each column, as Prism draws them.
	for (const c of cols) els.push({ t: 'line', x1: c.cx, y1: H, x2: c.cx, y2: H + M.tickLen, stroke: ink.ink, w: M.axis });

	// ── group labels ──
	const labelW = prepared.map((p) => textWidth(p.g.name, M.label));
	const rotate = labelW.some((w) => w > P - 3);
	const labelTop = H + M.tickLen + M.pad;
	let bottom = labelTop;
	prepared.forEach((p, i) => {
		const cx = cols[i].cx;
		const n = summary.rows[i].nCells;
		const nText = `n = ${n.toLocaleString('en-US')}`;
		if (!rotate) {
			const yb = labelTop + CAP_HEIGHT * M.label;
			els.push({ t: 'text', x: cx, y: yb, runs: [{ text: p.g.name }], size: M.label, fill: ink.ink, anchor: 'middle' });
			bottom = Math.max(bottom, yb + 2);
			if (o.showN) {
				const yn = yb + M.small * 1.25;
				els.push({ t: 'text', x: cx, y: yn, runs: [{ text: nText }], size: M.small, fill: ink.muted, anchor: 'middle' });
				bottom = Math.max(bottom, yn + 2);
			}
		} else {
			const runs: TextRun[] = [{ text: p.g.name }];
			if (o.showN) runs.push({ text: `  ${nText}`, fill: ink.muted });
			const w = runsWidth(runs, M.label);
			const x = cx + (X_HEIGHT * M.label) / 2;
			const y = labelTop + 1;
			els.push({ t: 'text', x, y, runs, size: M.label, fill: ink.ink, anchor: 'end', rotate: -45 });
			bottom = Math.max(bottom, y + w * Math.SQRT1_2 + M.label * 0.75);
		}
	});
	// A rotated first label can reach left past the y axis title; widen the left margin if so.
	const rotatedReach = rotate ? Math.max(0, ...prepared.map((p, i) => runsWidth([{ text: p.g.name }, ...(o.showN ? [{ text: `  n = ${summary.rows[i].nCells}` }] : [])], M.label) * Math.SQRT1_2 - cols[i].cx)) : 0;

	// ── significance: the engine's P values, drawn between the named columns ──
	const comparisons: { a: number; b: number; p: number }[] = [];
	for (const c of o.stats?.comparisons ?? []) {
		const a = groups.findIndex((g) => g.name === c.a);
		const b = groups.findIndex((g) => g.name === c.b);
		if (a >= 0 && b >= 0) comparisons.push({ a: Math.min(a, b), b: Math.max(a, b), p: c.p });
	}
	const testSentence = o.stats?.caption ?? '';
	const brackets: Bracket[] = [];
	if (o.significance !== 'off' && comparisons.length) {
		const labelOf = (p: number) => (o.significance === 'stars' ? stars(p) : exactP(p));
		const textH = (label: string) => (/^\*+$/.test(label) ? M.star * 0.32 + 1.2 : M.small * CAP_HEIGHT + 1.6);
		const step = (label: string) => textH(label) + M.bracketLeg + 3;
		const base = (a: number, b: number) => Math.min(...cols.slice(a, b + 1).map((c) => c.top)) - 5;
		brackets.push(...stackBrackets(comparisons.map((c) => ({ a: c.a, b: c.b, label: labelOf(c.p) })), base, step));
		for (const br of brackets) {
			const x0 = cols[br.a].cx;
			const x1 = cols[br.b].cx;
			els.push({ t: 'path', d: `M${x0} ${br.y + M.bracketLeg}V${br.y}H${x1}V${br.y + M.bracketLeg}`, stroke: ink.ink, w: M.bracket, join: 'miter' });
			const isStars = /^\*+$/.test(br.label);
			const size = isStars ? M.star : M.small;
			// Asterisks sit high in the em box: their baseline goes below the line so they rest on it.
			const yb = isStars ? br.y + 0.42 * size - 1.6 : br.y - 1.8;
			els.push({ t: 'text', x: (x0 + x1) / 2, y: yb, runs: [{ text: br.label }], size, fill: ink.ink, anchor: 'middle' });
		}
	}

	// ── SuperPlot legend ──
	if (o.graph === 'superplot') {
		const nRep = Math.max(0, ...summary.rows.map((r) => r.fields.length));
		const lx = plotW + 10;
		els.push({ t: 'text', x: lx, y: CAP_HEIGHT * M.small, runs: [{ text: 'Field' }], size: M.small, bold: true, fill: ink.ink });
		for (let r = 0; r < nRep; r++) {
			const y = CAP_HEIGHT * M.small + 4 + (r + 0.5) * (M.small * 1.35);
			els.push({ t: 'sym', shape: SYMBOLS[r % SYMBOLS.length], x: lx + 3, y, d: M.symbol * 1.5, fill: replicateColour(r, o.palette, o.mode), stroke: ink.ink, sw: 0.6 });
			els.push({ t: 'text', x: lx + 8, y: centredBaseline(y, M.small), runs: [{ text: String(r + 1) }], size: M.small, fill: ink.ink });
		}
	}

	// ── page ──
	const textTops = brackets.map((b) => b.y - (/^\*+$/.test(b.label) ? M.star * 0.35 : M.small * CAP_HEIGHT) - 3);
	const topY = Math.min(axisTop(M), ...cols.map((c) => c.top - 2), ...textTops, -2);
	const top = Math.ceil(-topY + 2);
	const left = Math.ceil(yl.left + Math.max(0, rotatedReach - yl.left + 4));
	const width = Math.ceil(left + plotW + right);
	const height = Math.ceil(top + bottom + 3);

	const scene: Scene = {
		width,
		height,
		background: o.background === false ? null : ink.page,
		font: FIGURE_FONT,
		elements: [{ t: 'group', transform: `translate(${left} ${top})`, children: els }],
		hits: hits.map((h) => ({ ...h, x: h.x + left, y: h.y + top }))
	};

	// ── caption ──
	const nList = summary.rows.map((r) => r.nCells.toLocaleString('en-US'));
	const nSentence =
		k <= 4
			? `n = ${summary.rows.map((r) => `${r.nCells.toLocaleString('en-US')} (${r.name})`).join(', ')} ${noun}.`
			: `n = ${nList.join(', ')} ${noun} per condition, in the order shown.`;
	const what = describe(o, statistic, summary, noun, prepared.some((p) => p.hiddenOutliers > 0));
	const notes: string[] = [];
	const hidden = prepared.reduce((a, p) => a + p.hiddenOutliers, 0);
	const nonPos = prepared.reduce((a, p) => a + p.hiddenNonPositive, 0);
	const sampledTotal = sampled.reduce((a, b) => a + b, 0);
	if (hidden) notes.push(`${plural(hidden, noun === 'cells' ? 'cell' : 'value')} beyond 1.5 × IQR not drawn.`);
	if (nonPos) notes.push(nonPositiveNote(nonPos, noun));
	if (sampledTotal) notes.push(`Where a condition has more than ${cap.toLocaleString('en-US')} points to draw, every k-th in value order is drawn (${cap.toLocaleString('en-US')} per condition), keeping the distribution's shape.`);
	// Cells that are drawn or not drawn alike count; cells at or below 0 on a log axis do not.
	if (hidden || sampledTotal) notes.push(`Statistics use every ${noun === 'cells' ? 'cell' : 'value'}${nonPos ? ' above 0' : ''}.`);
	const sig = o.significance === 'stars' && brackets.length ? STAR_LEGEND + '.' : '';
	const caption = [what, nSentence, testSentence, sig, ...notes].filter(Boolean).join(' ');
	return { scene, caption, summary };
}

/** On a log axis, cells at or below 0 are left out of the figure and, by the same rule, of the
 * engine's tests (`positive_only`) and of the summary table. */
export function nonPositiveNote(n: number, noun: string): string {
	return `${plural(n, noun === 'cells' ? 'cell' : 'value')} at or below 0 cannot sit on a log axis and ${n === 1 ? 'is' : 'are'} left out of the figure and the statistics.`;
}

function describe(o: ColumnOptions, s: Statistic, summary: SummaryTable, noun: string, trimmed: boolean): string {
	const err = errorName(s);
	const one = noun === 'cells' ? 'one cell' : `one ${noun.replace(/s$/, '')}`;
	switch (o.graph) {
		case 'scatter':
			return s === 'median-iqr' ? `Each symbol is ${one}; line, median; error bars, interquartile range.` : `Each symbol is ${one}; line, mean; error bars, ${err}.`;
		case 'bar':
			return s === 'median-iqr'
				? `Bars, median; error bars, interquartile range${o.points ? `; symbols, individual ${noun}` : ''}.`
				: `Bars, mean; error bars, ${err}${o.points ? `; symbols, individual ${noun}` : ''}.`;
		case 'box': {
			const w = o.whiskers === 'tukey' ? 'whiskers, Tukey (furthest values within 1.5 × IQR of the box)' : o.whiskers === 'minmax' ? 'whiskers, minimum to maximum' : 'whiskers, 5th to 95th percentile';
			return `Boxes, 25th to 75th percentile; line, median; ${w}${o.points ? `; symbols, individual ${noun}` : o.whiskers !== 'minmax' && o.showOutliers ? '; values beyond the whiskers drawn individually' : ''}.`;
		}
		case 'violin':
			return `Violins, kernel density of ${noun}, truncated at ${trimmed ? `the most extreme ${noun} drawn` : 'the data range'}; dashed line, median; dotted lines, quartiles${trimmed ? ` (of every ${noun === 'cells' ? 'cell' : 'value'}, drawn or not)` : ''}${o.points ? `; symbols, individual ${noun}` : ''}.`;
		case 'superplot': {
			const nf = summary.rows.map((r) => r.fields.length);
			const fields = new Set(nf).size === 1 ? `${nf[0]} fields of view per condition` : `${nf.join(', ')} fields of view`;
			return `SuperPlot (Lord et al., 2020): small symbols, cells, coloured and shaped by field of view; large symbols, field medians; line and error bars, mean ± SEM of the field medians (n = ${fields}).`;
		}
	}
}

interface BoxStats {
	q1: number;
	median: number;
	q3: number;
	lo: number;
	hi: number;
	outliers: number[];
}

export function boxStats(values: number[], whiskers: WhiskerKind): BoxStats {
	const s = values.filter(Number.isFinite).sort((a, b) => a - b);
	if (!s.length) return { q1: NaN, median: NaN, q3: NaN, lo: NaN, hi: NaN, outliers: [] };
	const q1 = quantile(s, 0.25);
	const q3 = quantile(s, 0.75);
	let lo: number;
	let hi: number;
	if (whiskers === 'minmax') [lo, hi] = [s[0], s[s.length - 1]];
	else if (whiskers === 'p5-95') [lo, hi] = [quantile(s, 0.05), quantile(s, 0.95)];
	else {
		const f = 1.5 * (q3 - q1);
		lo = s.find((v) => v >= q1 - f) ?? s[0];
		hi = [...s].reverse().find((v) => v <= q3 + f) ?? s[s.length - 1];
	}
	return { q1, median: quantile(s, 0.5), q3, lo, hi, outliers: s.filter((v) => v < lo || v > hi) };
}

function superLegendWidth(prepared: Prepared[], M: Metrics): number {
	void prepared;
	return 10 + Math.max(textWidth('Field', M.small, true), 8 + textWidth('8', M.small));
}


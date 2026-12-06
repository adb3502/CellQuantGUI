/**
 * Frequency distributions in the same Prism language as the column graphs: the value on x, the
 * percentage of each condition's cells per bin on y, axes as solid lines with outside ticks,
 * bold titles. One condition is drawn as touching bars; several as overlaid step outlines (or,
 * for the density, smooth lines) with a legend, because colour then carries identity.
 */
import { axisTitleRuns, formatSig, linearAxis, logAxis, plural, type AxisTicks } from './format';
import { quantile } from './stats';
import { centredBaseline, drawAxes, yAxisLayout, axisTop } from './axes';
import { FIGURE_FONT, runsWidth, type Element, type Scene, type TextRun } from './scene';
import { CAP_HEIGHT, textWidth } from './textmetrics';
import { METRICS, mmToPt, type FigureSize } from './style';
import { inks, type FigureMode } from './palettes';
import { summarise, type Cell } from './summary';
import { kde, nonPositiveNote, type FigureResult } from './column';

export interface FrequencyGroup {
	name: string;
	fill: string;
	stroke: string;
	cells: Cell[];
}

export interface FrequencyOptions {
	kind: 'histogram' | 'density';
	valueTitle: string;
	log: boolean;
	showOutliers: boolean;
	mode: FigureMode;
	size: FigureSize;
	noun?: string;
	background?: boolean;
}

/**
 * Each condition's cells, binned on shared bins. `all` is every finite cell (above 0 on a log
 * axis): the summary table and the percentages are of these. `t` is what is drawn (cells beyond
 * the 1.5 × IQR fences hidden unless asked), so hidden cells leave the bars short of 100 %.
 */
export function frequencySeries(groupsIn: FrequencyGroup[], o: FrequencyOptions) {
	const tf = (v: number) => (o.log ? Math.log10(v) : v);
	const groups = groupsIn
		.map((g) => {
			const finite = g.cells.filter((c) => Number.isFinite(c.value));
			const all = finite.filter((c) => !o.log || c.value > 0);
			let t = all.map((c) => tf(c.value));
			if (!o.showOutliers && t.length >= 4) {
				const s = [...t].sort((a, b) => a - b);
				const q1 = quantile(s, 0.25);
				const q3 = quantile(s, 0.75);
				const f = 1.5 * (q3 - q1);
				t = t.filter((v) => v >= q1 - f && v <= q3 + f);
			}
			return { g, all, t, nonPositive: finite.length - all.length };
		})
		.filter((x) => x.t.length > 0);

	const allT = groups.flatMap((x) => x.t);
	const lo = allT.length ? Math.min(...allT) : 0;
	const hi = allT.length ? Math.max(...allT) : 1;
	// Shared bins: Freedman-Diaconis on everything drawn, 8 to 40 bins.
	const s = [...allT].sort((a, b) => a - b);
	const iqr = s.length ? quantile(s, 0.75) - quantile(s, 0.25) : 0;
	let bw = iqr > 0 ? (2 * iqr) / Math.cbrt(s.length) : (hi - lo) / 12 || 1;
	const nb = Math.min(40, Math.max(8, Math.ceil((hi - lo) / bw)));
	bw = (hi - lo) / nb || 1;

	const series = groups.map((x) => {
		const counts = new Array<number>(nb).fill(0);
		for (const v of x.t) counts[Math.min(nb - 1, Math.max(0, Math.floor((v - lo) / bw)))]++;
		const pct = counts.map((c) => (100 * c) / x.all.length);
		const dens = o.kind === 'density' ? kde(x.t, 120) : null;
		let curve: { t: number[]; y: number[] } | null = null;
		if (dens) {
			// Density scaled to the same unit as the bars: % of the condition's cells per bin width,
			// so its area is the share of cells drawn.
			const step = dens.y.length > 1 ? dens.y[1] - dens.y[0] : 1;
			const area = dens.d.reduce((a, b) => a + b, 0) * step || 1;
			const share = x.t.length / x.all.length;
			curve = { t: dens.y, y: dens.d.map((d) => (100 * share * d * bw) / area) };
		}
		return { ...x, pct, curve };
	});
	return Object.assign(series, { lo, hi, bw });
}

export function buildFrequencyFigure(groupsIn: FrequencyGroup[], o: FrequencyOptions): FigureResult {
	const M = METRICS;
	const ink = inks(o.mode);
	const noun = o.noun ?? 'cells';
	const tf = (v: number) => (o.log ? Math.log10(v) : v);
	const fromT = (t: number) => (o.log ? 10 ** t : t);
	const series = frequencySeries(groupsIn, o);
	const { lo, hi, bw } = series;
	const summary = summarise(series.map((x) => ({ name: x.g.name, color: x.g.fill, cells: x.all })), 'median-iqr', noun);
	const nonPos = groupsIn.reduce((a, g) => a + g.cells.filter((c) => Number.isFinite(c.value) && o.log && c.value <= 0).length, 0);
	const hidden = series.reduce((a, x) => a + x.all.length - x.t.length, 0);
	const yMax = Math.max(1, ...series.map((x) => Math.max(...(x.curve ? x.curve.y : x.pct))));

	const yTicks: AxisTicks = linearAxis(0, yMax, 4);
	const xTicks: AxisTicks = o.log ? logAxis(fromT(lo), fromT(hi)) : linearAxis(Math.min(0, lo), hi, 5);
	const H = o.size.plotHeight;
	const yTitle: TextRun[] = [{ text: 'Relative frequency (%)' }];
	const yl = yAxisLayout(yTicks, yTitle, H, M);
	const legendW = series.length > 1 ? 0 : 0;
	const maxW = mmToPt(o.size.maxWidthMm);
	const W = Math.min(o.size.plotWidth, maxW - yl.left - 8 - legendW);
	const [x0, x1] = [tf(xTicks.range[0]), tf(xTicks.range[1])];
	const X = (t: number) => (W * (t - x0)) / (x1 - x0 || 1);
	const Y = (v: number) => H * (1 - v / (yTicks.range[1] || 1));

	const els: Element[] = [];
	const single = series.length === 1;
	series.forEach((x) => {
		if (x.curve) {
			const d = x.curve.t.map((t, i) => `${i ? 'L' : 'M'}${X(t).toFixed(2)} ${Y(x.curve!.y[i]).toFixed(2)}`).join('');
			if (single) els.push({ t: 'path', d: `${d}L${X(x.curve.t[x.curve.t.length - 1]).toFixed(2)} ${H}L${X(x.curve.t[0]).toFixed(2)} ${H}Z`, fill: x.g.fill, fillOpacity: 0.85 });
			els.push({ t: 'path', d, stroke: single ? ink.ink : x.g.fill, w: single ? M.outline : M.meanLine * 1.2, join: 'round' });
		} else if (single) {
			x.pct.forEach((p, b) => {
				if (p > 0) els.push({ t: 'rect', x: X(lo + b * bw), y: Y(p), w: X(lo + (b + 1) * bw) - X(lo + b * bw), h: H - Y(p), fill: x.g.fill, stroke: ink.ink, sw: M.outline * 0.75 });
			});
		} else {
			let d = `M${X(lo).toFixed(2)} ${H}`;
			x.pct.forEach((p, b) => (d += `L${X(lo + b * bw).toFixed(2)} ${Y(p).toFixed(2)}L${X(lo + (b + 1) * bw).toFixed(2)} ${Y(p).toFixed(2)}`));
			d += `L${X(hi).toFixed(2)} ${H}`;
			els.push({ t: 'path', d, fill: x.g.fill, fillOpacity: 0.12, stroke: x.g.fill, w: M.meanLine, join: 'miter' });
		}
	});

	els.push(...drawAxes(yTicks, yTitle, Y, W, H, yl, M, ink.ink));
	// The x axis: ticks, labels and a bold title centred under the plot.
	for (const v of xTicks.minor) {
		const x = X(tf(v));
		if (x >= -0.01 && x <= W + 0.01) els.push({ t: 'line', x1: x, y1: H, x2: x, y2: H + M.minorLen, stroke: ink.ink, w: M.axis * 0.75 });
	}
	xTicks.values.forEach((v, i) => {
		const x = X(tf(v));
		els.push({ t: 'line', x1: x, y1: H, x2: x, y2: H + M.tickLen, stroke: ink.ink, w: M.axis });
		els.push({ t: 'text', x, y: H + M.tickLen + M.pad + CAP_HEIGHT * M.tick, runs: xTicks.labels[i], size: M.tick, fill: ink.ink, anchor: 'middle' });
	});
	const xTitle = axisTitleRuns(o.valueTitle, xTicks.exponent) as TextRun[];
	const xTitleY = H + M.tickLen + M.pad + CAP_HEIGHT * M.tick + M.pad * 2 + CAP_HEIGHT * M.title + 2;
	els.push({ t: 'text', x: W / 2, y: xTitleY, runs: xTitle, size: M.title, bold: true, fill: ink.ink, anchor: 'middle' });

	// Legend, top right inside the plot (several conditions only).
	if (!single) {
		const lw = Math.max(...series.map((x) => textWidth(x.g.name, M.small))) + 12;
		series.forEach((x, i) => {
			const y = 4 + i * M.small * 1.4;
			const lx = W - lw;
			if (x.curve) els.push({ t: 'line', x1: lx, y1: y, x2: lx + 8, y2: y, stroke: x.g.fill, w: M.meanLine * 1.2 });
			else els.push({ t: 'rect', x: lx + 1, y: y - 3, w: 6, h: 6, fill: x.g.fill, stroke: x.g.fill, sw: 0.5 });
			els.push({ t: 'text', x: lx + 11, y: centredBaseline(y, M.small), runs: [{ text: x.g.name }], size: M.small, fill: ink.ink });
		});
	}

	const top = Math.ceil(-axisTop(M) + 4);
	const left = Math.ceil(yl.left);
	const width = Math.ceil(left + W + Math.max(8, runsWidth(xTicks.labels[xTicks.labels.length - 1] ?? [], M.tick) / 2 + 2));
	const height = Math.ceil(top + xTitleY + 5);
	const scene: Scene = {
		width,
		height,
		background: o.background === false ? null : ink.page,
		font: FIGURE_FONT,
		elements: [{ t: 'group', transform: `translate(${left} ${top})`, children: els }],
		hits: []
	};
	const binText = o.log ? `bins of ${formatSig(bw, 2)} log₁₀ units` : `bins of width ${formatSig(bw, 3)}`;
	const caption = [
		o.kind === 'density'
			? `Kernel density of ${noun} per condition, scaled to the percentage of each condition's ${noun} per bin (${binText}).`
			: `Frequency distribution: percentage of each condition's ${noun} per bin (${binText}, shared by all conditions).`,
		`n = ${summary.rows.map((r) => `${r.nCells.toLocaleString('en-US')} (${r.name})`).join(', ')} ${noun}.`,
		hidden > 0 ? `${plural(hidden, noun === 'cells' ? 'cell' : 'value')} beyond 1.5 × IQR not drawn; percentages are still of every ${noun === 'cells' ? 'cell' : 'value'}${nonPos ? ' above 0' : ''}.` : '',
		nonPos > 0 ? nonPositiveNote(nonPos, noun) : ''
	]
		.filter(Boolean)
		.join(' ');
	return { scene, caption, summary };
}

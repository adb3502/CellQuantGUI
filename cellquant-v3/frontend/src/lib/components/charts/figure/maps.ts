/**
 * The other Results figures in the same visual language: a two-measure scatter (cells coloured
 * by condition) and a spatial map (cells at their centroids, coloured by value on the one-hue
 * sequential ramp with a labelled scale).
 */
import { colorscale, figureAxis, figureColors, figureLayout, yTitleAnnotation, type FigureMetrics, type FigureMode } from './theme';
import { formatSig, formatTicks, niceTicks } from './format';

/** Most cells drawn per condition in the scatter, above which a fixed sample is drawn. */
const MAX_POINTS = 2000;

/** A stable pseudo-random number in [0, 1) from two integers (no Math.random: same figure every time). */
function hash01(a: number, b: number): number {
	let h = (Math.imul(a ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(b + 0x632be5ab, 0xc2b2ae35)) >>> 0;
	h ^= h >>> 16;
	h = Math.imul(h, 0x7feb352d) >>> 0;
	h ^= h >>> 15;
	return (h >>> 0) / 4294967296;
}

/** Point opacity falls as n grows so dense clouds still show their shape. */
function pointOpacity(n: number): number {
	return Math.min(0.6, Math.max(0.18, 0.78 - 0.16 * Math.log10(Math.max(1, n))));
}

/** Indices of at most `max` items, a fixed random sample (stable between redraws). */
function sampleIndices(n: number, max: number, seed: number): number[] {
	const idx = Array.from({ length: n }, (_, i) => i);
	if (n <= max) return idx;
	return idx
		.map((i) => [hash01(i, seed), i] as const)
		.sort((a, b) => a[0] - b[0])
		.slice(0, max)
		.map(([, i]) => i)
		.sort((a, b) => a - b);
}

interface Base {
	mode: FigureMode;
	metrics: FigureMetrics;
	transparent: boolean;
	gl: boolean;
}

export interface ScatterGroup {
	name: string;
	color: string;
	x: number[];
	y: number[];
}

function ticksFor(values: number[], zero = true) {
	const fin = values.filter(Number.isFinite);
	const lo = fin.length ? Math.min(...fin) : 0;
	const hi = fin.length ? Math.max(...fin) : 1;
	const v = niceTicks(zero ? Math.min(0, lo) : lo, hi, 4);
	return { values: v, labels: formatTicks(v), range: [v[0], v[v.length - 1]] as [number, number] };
}

/** Area vs a measure, one colour per condition, a legend because colour carries identity here. */
export function buildScatter(groups: ScatterGroup[], o: Base & { xTitle: string; yTitle: string }) {
	const c = figureColors(o.mode);
	const m = o.metrics;
	const n = groups.reduce((a, g) => a + g.x.length, 0);
	const gl = o.gl && n > 3000;
	const data = groups.map((g, gi) => {
		const idx = sampleIndices(g.x.length, MAX_POINTS * 2, gi + 101);
		return {
			type: gl ? 'scattergl' : 'scatter', mode: 'markers', name: g.name,
			x: idx.map((i) => g.x[i]), y: idx.map((i) => g.y[i]),
			marker: { color: g.color, size: m.point + 0.5, opacity: Math.max(0.3, pointOpacity(g.x.length)), line: { width: 0 } },
			hovertemplate: `${g.name}<br>${o.xTitle}: %{x:,.0f}<br>${o.yTitle}: %{y:,.4~s}<extra></extra>`
		};
	});
	const xt = ticksFor(groups.flatMap((g) => g.x));
	const yt = ticksFor(groups.flatMap((g) => g.y));
	return {
		data,
		layout: {
			...figureLayout(c, m, o.transparent),
			margin: { ...m.margin, b: m.margin.b },
			showlegend: groups.length > 1,
			legend: {
				orientation: 'h', x: 1, xanchor: 'right', y: 1, yanchor: 'bottom',
				bgcolor: 'rgba(0,0,0,0)', font: { family: m.font, size: m.label, color: c.ink }, itemsizing: 'constant'
			},
			xaxis: {
				...figureAxis(c, m, { ticks: xt, range: xt.range }),
				title: { text: o.xTitle, font: { family: m.font, size: m.title, color: c.ink }, standoff: m.tick * 0.6 }
			},
			yaxis: figureAxis(c, m, { ticks: yt, range: yt.range }),
			annotations: [yTitleAnnotation(o.yTitle, c, m)]
		},
		caption: `Each point is one cell (n = ${n.toLocaleString('en-US')}).${n > MAX_POINTS * 2 * groups.length ? ' Above 4,000 cells per condition a fixed random sample is drawn.' : ''}`
	};
}

/** Cells at their centroids in image coordinates, coloured by `value`. */
export function buildSpatial(
	x: number[], y: number[], value: number[], labels: string[],
	o: Base & { valueTitle: string }
) {
	const c = figureColors(o.mode);
	const m = o.metrics;
	const fin = value.filter(Number.isFinite).sort((a, b) => a - b);
	// Clip the scale to the 2nd-98th percentile so a few bright cells do not flatten the rest.
	const q = (p: number) => fin[Math.min(fin.length - 1, Math.max(0, Math.round(p * (fin.length - 1))))] ?? 0;
	const cmin = q(0.02);
	const cmax = Math.max(q(0.98), cmin + 1e-9);
	const ticks = niceTicks(cmin, cmax, 4).filter((t) => t >= cmin && t <= cmax);
	const data = [{
		type: o.gl && x.length > 3000 ? 'scattergl' : 'scatter', mode: 'markers', x, y, text: labels,
		marker: {
			color: value, colorscale: colorscale(c.sequential), cmin, cmax, size: m.point + 2, opacity: 0.95,
			line: { width: 0 },
			colorbar: {
				thickness: m.tick, len: 0.7, outlinewidth: 0, x: 1.02, xpad: 0,
				tickmode: 'array', tickvals: ticks, ticktext: formatTicks(ticks),
				tickfont: { family: m.font, size: m.tick, color: c.ink },
				ticks: 'outside', ticklen: m.tickLen * 0.7, tickcolor: c.axis,
				title: { text: o.valueTitle, side: 'right', font: { family: m.font, size: m.small, color: c.ink } }
			}
		},
		hovertemplate: `%{text}<br>${o.valueTitle}: %{marker.color:,.4~s}<extra></extra>`,
		showlegend: false
	}];
	const xt = ticksFor(x);
	const yt = ticksFor(y);
	return {
		data,
		layout: {
			...figureLayout(c, m, o.transparent),
			margin: { ...m.margin, r: m.margin.r + m.tick * 5.5 },
			xaxis: { ...figureAxis(c, m, { ticks: xt, range: xt.range }), scaleanchor: 'y', title: { text: 'x (px)', font: { family: m.font, size: m.title, color: c.ink }, standoff: m.tick * 0.6 } },
			yaxis: { ...figureAxis(c, m, { ticks: yt, range: [yt.range[1], yt.range[0]] }) },
			annotations: [yTitleAnnotation('y (px)', c, m)]
		},
		caption: `Each point is one cell at its centroid, coloured by ${o.valueTitle}; the scale is clipped to the 2nd to 98th percentile (${formatSig(cmin)} to ${formatSig(cmax)}).`
	};
}

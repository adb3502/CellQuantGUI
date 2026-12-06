import { describe, expect, it } from 'vitest';
import { beeswarm, strideSample } from './beeswarm';
import { axisTitleRuns, exactP, linearAxis, logAxis, stars } from './format';
import { ci95, t975 } from './stats';
import { buildColumnFigure, boxStats, stackBrackets, type ColumnGroup, type ColumnOptions } from './column';
import { buildFrequencyFigure, frequencySeries } from './frequency';
import { colourConditions, forDark, hexToOklab, isOrderedSeries, PALETTES, resolvePalette } from './palettes';
import { sceneToSvg, type Element, type Scene } from './scene';
import { SIZES, ptToMm, sizeById } from './style';
import { sceneSvgFile, scenePngPixels } from './export';
import { summarise } from './summary';
import { textWidth } from './textmetrics';

/** Deterministic pseudo-random numbers for fixtures. */
function rng(seed: number) {
	let s = seed >>> 0;
	return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}
function cells(n: number, centre: number, seed: number, fields = 3) {
	const r = rng(seed);
	return Array.from({ length: n }, (_, i) => {
		const g = Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
		return { value: centre * Math.exp(0.35 * g), field: `f${(i % fields) + 1}`, row: i, id: i + 1 };
	});
}
function groups(names: string[], n = 120): ColumnGroup[] {
	const col = colourConditions(names, [...names].sort(), names[0], 'classic', 'light');
	return names.map((name, i) => ({ name, fill: col.fill.get(name)!, stroke: col.stroke.get(name)!, cells: cells(n, 30000 + 9000 * i, i + 1) }));
}
const base: ColumnOptions = {
	graph: 'scatter', error: 'sem', whiskers: 'tukey', barFill: 'solid', points: false, significance: 'stars', showN: false,
	varySymbols: false, log: false, showOutliers: true, reference: 'DMSO', valueTitle: 'Mito CTCF (a.u.)', palette: 'classic',
	mode: 'light', size: sizeById('single')
};

/** Every element, groups flattened. */
function flat(els: Element[]): Element[] {
	return els.flatMap((e) => (e.t === 'group' ? flat(e.children) : [e]));
}
const texts = (s: Scene) => flat(s.elements).filter((e): e is Extract<Element, { t: 'text' }> => e.t === 'text');
const textOf = (e: Extract<Element, { t: 'text' }>) => e.runs.map((r) => r.text).join('');

describe('column scatter packing (beeswarm)', () => {
	const y = cells(400, 50, 7).map((c) => c.value);

	it('is deterministic', () => {
		expect(beeswarm(y, 3)).toEqual(beeswarm([...y], 3));
	});

	it('never overlaps: every pair of centres is at least one diameter apart', () => {
		for (const d of [2, 3.6, 6]) {
			const { x } = beeswarm(y, d);
			for (let i = 0; i < y.length; i++)
				for (let j = i + 1; j < y.length; j++) expect(Math.hypot(x[i] - x[j], y[i] - y[j])).toBeGreaterThanOrEqual(d - 1e-6);
		}
	});

	it('is symmetric about the column centre', () => {
		const { x, halfWidth } = beeswarm(y, 3);
		const left = x.filter((v) => v < -1e-9).length;
		const right = x.filter((v) => v > 1e-9).length;
		expect(Math.abs(left - right)).toBeLessThanOrEqual(Math.ceil(y.length * 0.05));
		expect(Math.abs(Math.max(...x) + Math.min(...x))).toBeLessThanOrEqual(3);
		expect(Math.abs(x.reduce((a, b) => a + b, 0) / x.length)).toBeLessThan(0.5);
		expect(halfWidth).toBeCloseTo(Math.max(...x.map(Math.abs)) + 1.5, 9);
	});

	it('equal values form a symmetric row; a lone point sits on the centre line', () => {
		expect(beeswarm([5, 5, 5], 2).x.sort((a, b) => a - b)).toEqual([-2, 0, 2]);
		expect(beeswarm([7], 2).x).toEqual([0]);
	});

	it('large n: every k-th point in value order, deterministic, keeping the shape', () => {
		const v = cells(5000, 100, 3).map((c) => c.value);
		const idx = strideSample(v, 500);
		expect(idx).toHaveLength(500);
		expect(strideSample(v, 500)).toEqual(idx);
		const sorted = [...v].sort((a, b) => a - b);
		const drawn = idx.map((i) => v[i]).sort((a, b) => a - b);
		// Quartiles of the drawn points match those of all points within a stride.
		for (const q of [0.25, 0.5, 0.75]) expect(Math.abs(drawn[Math.floor(q * 500)] - sorted[Math.floor(q * 5000)])).toBeLessThan((sorted[4999] - sorted[0]) * 0.01);
		expect(strideSample([1, 2, 3], 10)).toEqual([0, 1, 2]);
	});
});

describe('Prism numbers', () => {
	it('linear ticks: nice steps, axis ends on a tick, a power of ten in the title, never "50k"', () => {
		const a = linearAxis(0, 143000);
		expect(a.values).toEqual([0, 50000, 100000, 150000]);
		expect(a.exponent).toBe(3);
		expect(a.labels.map((l) => l[0].text)).toEqual(['0', '50', '100', '150']);
		expect(a.range).toEqual([0, 150000]);
		const b = linearAxis(0, 2600);
		expect(b.exponent).toBe(0);
		expect(b.labels.map((l) => l[0].text)).toEqual(['0', '1,000', '2,000', '3,000']);
		expect(linearAxis(0, 1.4).labels.map((l) => l[0].text)).toEqual(['0', '0.5', '1.0', '1.5']);
		expect(linearAxis(0, 2.4e6).labels.map((l) => l[0].text)).toEqual(['0', '0.5', '1.0', '1.5', '2.0', '2.5']);
		expect(linearAxis(0, 2.4e6).exponent).toBe(6);
		expect(linearAxis(-1200, 3000).labels[0][0].text).toBe('−2,000');
		expect(linearAxis(0, 0.0042).exponent).toBe(-3);
		for (const ax of [a, b]) expect(ax.labels.flat().some((r) => /[kM]$/.test(r.text))).toBe(false);
	});

	it('the multiplier goes into the title with a real superscript', () => {
		expect(axisTitleRuns('Mito CTCF (a.u.)', 3)).toEqual([{ text: 'Mito CTCF (×10' }, { text: '3', sup: true }, { text: ' a.u.)' }]);
		expect(axisTitleRuns('Cells', 3)).toEqual([{ text: 'Cells (×10' }, { text: '3', sup: true }, { text: ')' }]);
		expect(axisTitleRuns('Mito CTCF (a.u.)', 0)).toEqual([{ text: 'Mito CTCF (a.u.)' }]);
	});

	it('log axes: decades as 10 with a superscript exponent, minor ticks 2 to 9', () => {
		const a = logAxis(3200, 180000);
		expect(a.values).toEqual([1000, 10000, 100000, 1000000]);
		expect(a.labels[0]).toEqual([{ text: '10' }, { text: '3', sup: true }]);
		expect(a.minor).toContain(2000);
		expect(a.minor).toContain(900000);
		expect(logAxis(0.5, 20).labels[0]).toEqual([{ text: '10' }, { text: '−1', sup: true }]);
		// Under two decades: 1-2-5 steps written in full.
		expect(logAxis(15000, 90000).labels.map((l) => l[0].text)).toEqual(['10,000', '20,000', '50,000', '100,000']);
	});

	it('stars at Prism thresholds; exact P as Prism prints it', () => {
		expect([0.2, 0.05, 0.0499, 0.01, 0.0099, 0.001, 0.00099, 0.0001, 0.000099, 1e-20].map(stars)).toEqual(['ns', 'ns', '*', '*', '**', '**', '***', '***', '****', '****']);
		expect(stars(NaN)).toBe('ns');
		expect(exactP(0.0032)).toBe('P = 0.0032');
		expect(exactP(2e-9)).toBe('P < 0.0001');
		expect(exactP(0.123)).toBe('P = 0.12');
	});

	it('t quantiles for the 95% CI error bar', () => {
		expect(t975(1)).toBe(12.706);
		expect(t975(30)).toBe(2.042);
		expect(t975(120)).toBeCloseTo(1.9799, 3);
		expect(ci95([1, 2, 3, 4, 5])).toBeCloseTo(2.776 * Math.sqrt(2.5) / Math.sqrt(5), 9);
	});
});

describe('significance brackets', () => {
	const step = () => 10;

	it('brackets against one reference stack upward without colliding', () => {
		const b = stackBrackets(
			[{ a: 0, b: 3, label: '*' }, { a: 0, b: 1, label: '****' }, { a: 0, b: 2, label: '**' }],
			() => 100,
			step
		);
		const ys = b.sort((x, y) => x.b - y.b).map((x) => x.y);
		expect(ys).toEqual([100, 90, 80]);
	});

	it('brackets over separate columns share a level; each starts above the tallest column it spans', () => {
		const tops = [100, 40, 90, 95];
		const b = stackBrackets([{ a: 0, b: 1, label: '*' }, { a: 2, b: 3, label: 'ns' }], (a, z) => Math.min(...tops.slice(a, z + 1)) - 5, step);
		expect(b.find((x) => x.a === 0)!.y).toBe(35);
		expect(b.find((x) => x.a === 2)!.y).toBe(85);
	});

	it('in a figure: the given P values as stars by default, exact P on request, none when off; the test is in the caption only', () => {
		const g = groups(['DMSO', 'FCCP', 'Oligomycin', 'Rotenone']);
		const stats = {
			comparisons: [
				{ a: 'DMSO', b: 'FCCP', p: 2e-7 },
				{ a: 'DMSO', b: 'Oligomycin', p: 0.003 },
				{ a: 'DMSO', b: 'Rotenone', p: 0.2 }
			],
			caption: "Kruskal-Wallis test on cells: H(3) = 42.1, P < 0.0001. Brackets on cells: Dunn's multiple comparisons test against DMSO, Bonferroni-adjusted."
		};
		const fig = buildColumnFigure(g, { ...base, stats });
		const t = texts(fig.scene).map(textOf);
		expect(t.filter((s) => /^(\*+|ns)$/.test(s)).sort()).toEqual(['**', '****', 'ns']);
		expect(t.some((s) => /Dunn|Kruskal|Mann/.test(s))).toBe(false);
		expect(fig.caption).toContain(stats.caption);
		expect(fig.caption).toContain('****P < 0.0001');
		const exact = buildColumnFigure(g, { ...base, stats, significance: 'exact' });
		expect(texts(exact.scene).map(textOf).filter((s) => /^P [<=] /.test(s)).sort()).toEqual(['P < 0.0001', 'P = 0.0030', 'P = 0.20']);
		const off = buildColumnFigure(g, { ...base, stats, significance: 'off' });
		expect(texts(off.scene).map(textOf).filter((s) => /^(\*+|ns|P [<=].*)$/.test(s))).toHaveLength(0);
		// While the engine is computing (or with no reference): no brackets, nothing invented.
		const none = buildColumnFigure(g, { ...base, stats: null });
		expect(texts(none.scene).map(textOf).filter((s) => /^(\*+|ns)$/.test(s))).toHaveLength(0);
		expect(none.caption).not.toMatch(/Dunn|Kruskal|Mann/);
	});
});

describe('palettes', () => {
	const categorical = PALETTES.filter((p) => !p.ordered && p.id !== 'greyscale');
	const dE = (a: string, b: string) => {
		const [x, y] = [hexToOklab(a), hexToOklab(b)];
		return 100 * Math.hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
	};

	it('the validated sets (dataviz validate_palette.js, figures-2-report.md), unchanged', () => {
		expect(PALETTES.map((p) => p.id)).toEqual(['classic', 'okabe-ito', 'darjeeling', 'zissou', 'budapest', 'journal', 'greyscale', 'viridis']);
		expect(PALETTES[0].series).toEqual(['#D7261E', '#1F5FBF', '#16963C', '#7E3FA6', '#E66B00', '#0097A7', '#9A7B00', '#C2187C']);
		expect(PALETTES[1].series).toEqual(['#D55E00', '#0072B2', '#009E73', '#E69F00', '#56B4E9', '#CC79A7']);
	});

	it('neighbours are told apart with normal vision (OKLab ΔE ≥ 15); the reference is darker than every slot', () => {
		for (const p of categorical) {
			for (let i = 1; i < p.series.length; i++) expect(dE(p.series[i - 1], p.series[i]), `${p.id} ${i}`).toBeGreaterThanOrEqual(15);
			expect(new Set(p.series).size).toBe(p.series.length);
			expect(p.series.length).toBeGreaterThanOrEqual(5);
		}
		const grey = PALETTES.find((p) => p.id === 'greyscale')!;
		const L = [grey.reference, ...grey.series].map((h) => hexToOklab(h)[0]);
		for (let i = 0; i < L.length; i++) for (let j = i + 1; j < L.length; j++) expect(Math.abs(L[i] - L[j])).toBeGreaterThan(0.07);
	});

	it('dark steps are the same hues, lifted in lightness', () => {
		for (const p of categorical)
			for (const c of p.series) {
				const [L, a, b] = hexToOklab(forDark(c));
				const [, a0, b0] = hexToOklab(c);
				// The dataviz validator's dark band (OKLCH L 0.48 to 0.7); lifted from the light step.
				expect(L).toBeGreaterThanOrEqual(0.595);
				expect(L).toBeLessThanOrEqual(0.705);
				expect(Math.abs(Math.atan2(b, a) - Math.atan2(b0, a0))).toBeLessThan(0.25);
			}
		expect(hexToOklab(forDark('#1A1A1A'))[0]).toBeGreaterThan(0.85);
		// Every reference (Prism's black column) becomes a near-white ink on the dark page.
		for (const p of categorical) expect(hexToOklab(forDark(p.reference, true))[0]).toBeGreaterThan(0.85);
	});

	it('viridis for a dose or time series, Classic otherwise; colours follow names, not rank', () => {
		expect(isOrderedSeries(['0 nM', '10 nM', '100 nM'])).toBe(true);
		expect(isOrderedSeries(['Day 1', 'Day 3', 'Day 7'])).toBe(true);
		expect(isOrderedSeries(['DMSO', 'FCCP', 'Rotenone'])).toBe(false);
		expect(resolvePalette('auto', ['0h', '2h', '6h'])).toBe('viridis');
		expect(resolvePalette('auto', ['DMSO', 'FCCP'])).toBe('classic');
		expect(resolvePalette('journal', ['0h', '2h', '6h'])).toBe('journal');
		const a = colourConditions(['DMSO', 'B', 'A'], ['A', 'B', 'DMSO'], 'DMSO', 'classic', 'light');
		const b = colourConditions(['DMSO', 'A', 'B'], ['A', 'B', 'DMSO'], 'DMSO', 'classic', 'light');
		expect(a.fill).toEqual(b.fill);
		const v = colourConditions(['0 nM', '1 nM', '10 nM'], ['0 nM', '1 nM', '10 nM'], '0 nM', 'viridis', 'light');
		expect(v.fill.get('0 nM')).toBe('#440154');
	});
});

describe('the column figure (Prism conventions)', () => {
	const u2 = groups(['DMSO', 'BAY-87-2243'], 319);

	it('axes: one solid 1 pt path, left and bottom only, ticks outside, starting at 0; bold rotated y title with ×10³', () => {
		const fig = buildColumnFigure(u2, base);
		const els = flat(fig.scene.elements);
		const axis = els.find((e) => e.t === 'path' && e.d.startsWith('M0 0V')) as Extract<Element, { t: 'path' }>;
		expect(axis).toMatchObject({ stroke: '#000000', w: 1, cap: 'square' });
		const title = texts(fig.scene).find((e) => e.rotate === -90)!;
		expect(title.bold).toBe(true);
		expect(title.anchor).toBe('middle');
		expect(title.runs).toEqual([{ text: 'Mito CTCF (×10' }, { text: '3', sup: true }, { text: ' a.u.)' }]);
		const ticks = texts(fig.scene).filter((e) => e.anchor === 'end' && !e.rotate).map(textOf);
		expect(ticks[0]).toBe('0');
		expect(ticks.every((t) => !/k$/.test(t))).toBe(true);
		// Tick labels regular, group labels horizontal and regular.
		expect(texts(fig.scene).filter((e) => !e.rotate && e.anchor === 'middle' && /DMSO|BAY/.test(textOf(e))).every((e) => !e.bold)).toBe(true);
	});

	it('scatter dot plot: every cell drawn as a solid symbol, no two overlapping; black mean and SEM on top', () => {
		const fig = buildColumnFigure(u2, base);
		const syms = flat(fig.scene.elements).filter((e): e is Extract<Element, { t: 'sym' }> => e.t === 'sym');
		expect(syms).toHaveLength(319 * 2);
		for (const col of [syms.slice(0, 319)]) {
			const d = col[0].d;
			for (let i = 0; i < col.length; i++) for (let j = i + 1; j < col.length; j++) expect(Math.hypot(col[i].x - col[j].x, col[i].y - col[j].y)).toBeGreaterThanOrEqual(d - 1e-6);
		}
		expect(syms[0].fill).toBe(PALETTES[0].reference);
		expect(syms[400].fill).toBe(PALETTES[0].series[0]);
		// The summary drawn equals the summary table: mean ± SEM of cells.
		expect(fig.summary.label).toBe('Mean ± SEM of cells');
		expect(fig.summary.rows[0].nCells).toBe(319);
		expect(fig.caption).toMatch(/^Each symbol is one cell; line, mean; error bars, SEM\. n = 319 \(DMSO\), 319 \(BAY-87-2243\) cells\.$/);
		// Hits carry the row so a click selects the cell in the table.
		expect(fig.scene.hits.filter((h) => h.row !== undefined)).toHaveLength(638);
	});

	it('every graph type builds in the same language; the table follows the graph', () => {
		const stat = (o: Partial<ColumnOptions>) => buildColumnFigure(u2, { ...base, ...o }).summary.label;
		expect(stat({ graph: 'scatter', error: 'sd' })).toBe('Mean ± SD of cells');
		expect(stat({ graph: 'scatter', error: 'ci95' })).toBe('Mean (95% CI) of cells');
		expect(stat({ graph: 'bar', error: 'median-iqr' })).toBe('Median (IQR) of cells');
		expect(stat({ graph: 'box' })).toBe('Median (IQR) of cells');
		expect(stat({ graph: 'violin' })).toBe('Median (IQR) of cells');
		expect(stat({ graph: 'superplot' })).toBe('Mean ± SEM of field medians');
		const sp = buildColumnFigure(u2, { ...base, graph: 'superplot' });
		const s = summarise([{ name: 'x', color: '#000', cells: u2[0].cells }], 'fields-sem').rows[0];
		expect(sp.summary.rows[0].center).toBeCloseTo(s.center, 9);
		expect(sp.caption).toContain('Lord et al., 2020');
		const violin = buildColumnFigure(u2, { ...base, graph: 'violin' });
		const lines = flat(violin.scene.elements).filter((e) => e.t === 'line' && e.dash);
		expect(lines.filter((e) => e.t === 'line' && e.dash!.startsWith('3.2'))).toHaveLength(2); // dashed medians
		expect(lines.filter((e) => e.t === 'line' && e.dash!.startsWith('0.9'))).toHaveLength(4); // dotted quartiles
		const bar = buildColumnFigure(u2, { ...base, graph: 'bar', points: true });
		expect(flat(bar.scene.elements).filter((e) => e.t === 'rect')).toHaveLength(2);
		expect(boxStats([1, 2, 3, 4, 100], 'tukey')).toMatchObject({ q1: 2, median: 3, q3: 4, lo: 1, hi: 4, outliers: [100] });
		expect(boxStats([1, 2, 3, 4, 100], 'minmax').hi).toBe(100);
	});

	it('compact Prism proportions: width grows with the groups at a fixed pitch, never past the column', () => {
		const w = (n: number) => buildColumnFigure(groups(['DMSO', 'A', 'B', 'C', 'D', 'E', 'F', 'G'].slice(0, n), 40), base).scene.width;
		expect(w(3) - w(2)).toBeCloseTo(w(4) - w(3), 0);
		expect(w(4)).toBeGreaterThan(w(2));
		for (const size of SIZES) {
			const fig = buildColumnFigure(groups(['DMSO', 'A', 'B', 'C', 'D', 'E', 'F', 'G'], 200), { ...base, size });
			expect(ptToMm(fig.scene.width)).toBeLessThanOrEqual(size.maxWidthMm + 0.5);
		}
	});

	it('labels rotate 45° only when they collide; n is an optional line', () => {
		const short = buildColumnFigure(groups(['DMSO', 'FCCP', 'Oligo']), { ...base, showN: true });
		expect(texts(short.scene).some((e) => e.rotate === -45)).toBe(false);
		expect(texts(short.scene).map(textOf)).toContain('n = 120');
		const long = buildColumnFigure(groups(['DMSO', '2-Deoxyglucose', 'Antimycin A', 'Oligomycin', 'Rotenone', 'FCCP']), base);
		expect(texts(long.scene).filter((e) => e.rotate === -45)).toHaveLength(6);
		expect(texts(long.scene).map(textOf)).not.toContain('n = 120');
	});

	it('large n is drawn in full up to the cap, then every k-th in value order, stated in the caption', () => {
		const big = groups(['DMSO', 'B'], 3000);
		const fig = buildColumnFigure(big, { ...base, maxPoints: 400 });
		expect(flat(fig.scene.elements).filter((e) => e.t === 'sym').length).toBeLessThanOrEqual(800);
		expect(fig.caption).toMatch(/every k-th in value order is drawn/);
		expect(fig.caption).toContain('Statistics use every cell.');
		expect(fig.summary.rows[0].nCells).toBe(3000);
	});

	it('hidden outliers and non-positive cells on a log axis are counted', () => {
		const g = groups(['DMSO', 'B'], 100);
		g[0].cells.push({ value: 5e7, field: 'f1', row: 999, id: 999 }, { value: -10, field: 'f2', row: 998, id: 998 });
		const fig = buildColumnFigure(g, { ...base, showOutliers: false });
		expect(fig.caption).toMatch(/cells? beyond 1\.5 × IQR not drawn/);
		const log = buildColumnFigure(g, { ...base, log: true });
		expect(log.caption).toContain('1 cell at or below 0 cannot sit on a log axis and is left out of the figure and the statistics.');
		expect(texts(log.scene).some((e) => e.runs.some((r) => r.sup))).toBe(true);
	});
});

describe('drawn statistics, caption and engine describe the same cells', () => {
	/** A right-skewed condition: the upper tail is beyond the fences, so hiding outliers trims it. */
	function skewed(): ColumnGroup[] {
		const g = groups(['DMSO', 'B'], 100);
		for (const x of g) for (let i = 0; i < 12; i++) x.cells.push({ value: 4e5 + i * 1e4, field: 'f1', row: 500 + i, id: 500 + i });
		return g;
	}
	const groupTop = (sc: Scene) => {
		const g = sc.elements[0];
		return g.t === 'group' ? Number(/translate\([\d.]+ ([\d.-]+)\)/.exec(g.transform ?? '')![1]) : 0;
	};

	it('violin median and quartile lines use every cell even when outliers are hidden', () => {
		const fig = buildColumnFigure(skewed(), { ...base, graph: 'violin', showOutliers: false });
		const top = groupTop(fig.scene);
		const dashed = flat(fig.scene.elements).filter((e): e is Extract<Element, { t: 'line' }> => e.t === 'line' && !!e.dash && e.dash.startsWith('3.2'));
		expect(dashed).toHaveLength(2);
		// The hit sits at the summary median (every cell); the drawn median line must sit there too.
		const hitYs = fig.scene.hits.map((h) => h.y - top);
		for (const [i, d] of dashed.entries()) expect(d.y1).toBeCloseTo(hitYs[i], 6);
		expect(fig.caption).toMatch(/cells? beyond 1\.5 × IQR not drawn/);
		expect(fig.caption).not.toContain('truncated at the data range');
		expect(fig.caption).toContain('Statistics use every cell.');
	});

	it('histogram percentages are of every cell of the condition, so hidden outliers leave bars short of 100 %', () => {
		const g = skewed();
		const opts = { kind: 'histogram' as const, valueTitle: 'x', log: false, showOutliers: false, mode: 'light' as const, size: sizeById('single') };
		const series = frequencySeries(g, opts);
		for (const x of series) {
			const sum = x.pct.reduce((a, b) => a + b, 0);
			expect(sum).toBeCloseTo((100 * x.t.length) / x.all.length, 6);
			expect(sum).toBeLessThan(100);
		}
		const all = frequencySeries(g, { ...opts, showOutliers: true });
		for (const x of all) expect(x.pct.reduce((a, b) => a + b, 0)).toBeCloseTo(100, 6);
	});

	it('on a log axis the caption says cells at or below 0 are left out of the statistics, and how many', () => {
		const g = groups(['DMSO', 'B'], 100);
		g[0].cells.push({ value: -10, field: 'f2', row: 998, id: 998 }, { value: 0, field: 'f2', row: 997, id: 997 });
		const fig = buildColumnFigure(g, { ...base, log: true });
		expect(fig.caption).toContain('2 cells at or below 0 cannot sit on a log axis and are left out of the figure and the statistics.');
		expect(fig.caption).not.toContain('Statistics use every cell.');
		expect(fig.summary.rows[0].nCells).toBe(100);
		const hist = buildFrequencyFigure(g, { kind: 'histogram', valueTitle: 'x', log: true, showOutliers: true, mode: 'light', size: sizeById('single') });
		expect(hist.caption).toContain('2 cells at or below 0 cannot sit on a log axis and are left out of the figure and the statistics.');
	});
});

describe('frequency figures', () => {
	it('histogram and density: value on x with the same number style, relative frequency on y, a legend for several', () => {
		const g = groups(['DMSO', 'B'], 200);
		for (const kind of ['histogram', 'density'] as const) {
			const fig = buildFrequencyFigure(g, { kind, valueTitle: 'Mito CTCF (a.u.)', log: false, showOutliers: true, mode: 'light', size: sizeById('single') });
			const t = texts(fig.scene).map(textOf);
			expect(t).toContain('Relative frequency (%)');
			expect(t).toContain('Mito CTCF (×103 a.u.)');
			expect(t).toContain('DMSO');
			expect(fig.summary.label).toBe('Median (IQR) of cells');
		}
	});
});

describe('the SVG and its export', () => {
	const fig = buildColumnFigure(groups(['DMSO', 'BAY-87-2243'], 50), base);

	it('text stays text, Arial first, alphabetic baselines, a real superscript', () => {
		const svg = sceneToSvg(fig.scene);
		expect(svg).toMatch(/^<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg"/);
		expect(svg).toContain('font-family="Arial, Helvetica,');
		expect(svg).not.toContain('dominant-baseline');
		expect(svg).toMatch(/<text[^>]*font-weight="bold"[^>]*transform="rotate\(-90 /);
		expect(svg).toMatch(/<tspan dy="-[\d.]+" font-size="[\d.]+">3<\/tspan><tspan dy="[\d.]+"> a\.u\.\)<\/tspan>/);
		expect(svg).toContain('<rect width="');
		expect(svg).toContain('fill="#FFFFFF"');
	});

	it('the SVG file has its physical size in mm with 1 unit = 1 pt; the PNG is 300 dpi of the same', () => {
		const file = sceneSvgFile(fig.scene);
		const w = fig.scene.width;
		const h = fig.scene.height;
		expect(file).toContain(`width="${Math.round(ptToMm(w) * 100) / 100}mm"`);
		expect(file).toContain(`height="${Math.round(ptToMm(h) * 100) / 100}mm"`);
		expect(file).toContain(`viewBox="0 0 ${w} ${h}"`);
		expect(scenePngPixels(fig.scene)).toEqual({ width: Math.round((w * 300) / 72), height: Math.round((h * 300) / 72), scale: 300 / 72 });
		expect(ptToMm(w)).toBeLessThanOrEqual(85);
	});

	it('Arial widths are Helvetica AFM widths', () => {
		expect(textWidth('0', 10)).toBeCloseTo(5.56, 9);
		expect(textWidth('DMSO', 8)).toBeCloseTo(((722 + 833 + 667 + 778) / 1000) * 8, 9);
		expect(textWidth('a', 10, true)).toBeCloseTo(5.56, 9);
	});

	it('a dark page is the same figure: same marks and layout, lighter inks', () => {
		const dark = buildColumnFigure(groups(['DMSO', 'BAY-87-2243'], 50), { ...base, mode: 'dark' });
		expect(dark.scene.width).toBe(fig.scene.width);
		expect(dark.scene.background).toBe('#26272B');
		expect(flat(dark.scene.elements).length).toBe(flat(fig.scene.elements).length);
	});
});

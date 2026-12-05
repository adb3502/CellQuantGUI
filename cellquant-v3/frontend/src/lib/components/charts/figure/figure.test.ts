import { describe, expect, it } from 'vitest';
import { formatMeanError, formatP, formatPercent, formatSig, formatTicks, logTicks, logTicksWithin, metricTitle, niceTicks, roundSig } from './format';
import { chiSquareSf, dunnVsReference, fieldMedians, kruskalWallis, median, sem } from './stats';
import { conditionColors, conditionSetKey, detectReference, moveCondition, orderConditions, resolveReference } from './conditions';
import { EXPORT_SIZES, figureAxis, figureColors, printMetrics, SCREEN_METRICS, sizePt, withAlpha } from './theme';
import { buildDistribution, hash01, pointOpacity, sampleIndices, type FigureGroup } from './distribution';
import { buildScatter, buildSpatial } from './maps';
import { crc32, exportFigure, physicalSvg, pngPixels, withPngDpi } from './export';

describe('number formatting', () => {
	it('significant figures, not false precision', () => {
		expect(roundSig(57652.81, 3)).toBe(57700);
		expect(formatSig(57652.81)).toBe('57,700');
		expect(formatSig(0.012345)).toBe('0.0123');
		expect(formatSig(-1234)).toBe('−1,230');
		expect(formatSig(NaN)).toBe('–');
	});

	it('mean ± error to the precision of the error', () => {
		expect(formatMeanError(57652.81, 10684.99)).toBe('57,700 ± 10,700');
		expect(formatMeanError(36192.06, 5450.98)).toBe('36,200 ± 5,500');
		expect(formatMeanError(1.2345, 0.0567)).toBe('1.235 ± 0.057');
		expect(formatMeanError(100, 0)).toBe('100');
	});

	it('percentages: one decimal under 10, whole numbers above', () => {
		expect(formatPercent(32.1)).toBe('32');
		expect(formatPercent(4.27)).toBe('4.3');
	});

	it('p values the way journals print them', () => {
		expect(formatP(1.66e-16)).toBe('p < 0.0001');
		expect(formatP(0.00009)).toBe('p < 0.0001');
		expect(formatP(0.0023456)).toBe('p = 0.0023');
		expect(formatP(0.04999)).toBe('p = 0.050');
		expect(formatP(0.12345)).toBe('p = 0.12');
		expect(formatP(0.6015)).toBe('p = 0.60');
		expect(formatP(0.999)).toBe('p > 0.99');
		expect(formatP(0.03, false)).toBe('= 0.030');
	});

	it('axis ticks: nice steps, one unit per axis', () => {
		expect(niceTicks(0, 163000, 4)).toEqual([0, 50000, 100000, 150000, 200000]);
		expect(formatTicks([0, 50000, 100000, 150000])).toEqual(['0', '50k', '100k', '150k']);
		expect(formatTicks([0, 0.5, 1, 1.5])).toEqual(['0', '0.5', '1.0', '1.5']);
		expect(formatTicks([0, 2500, 5000])).toEqual(['0', '2,500', '5,000']);
		expect(formatTicks([0, 1e6, 2e6, 3e6])).toEqual(['0', '1M', '2M', '3M']);
		expect(formatTicks([0, 1.5e6, 3e6])).toEqual(['0', '1.5M', '3.0M']);
		expect(formatTicks([0, 0.0001, 0.0002])).toEqual(['0', '1e−4', '2e−4']);
	});

	it('log ticks are decades with superscript exponents', () => {
		const t = logTicks(3200, 180000);
		expect(t.values).toEqual([1000, 10000, 100000, 1000000]);
		expect(t.labels).toEqual(['10<sup>3</sup>', '10<sup>4</sup>', '10<sup>5</sup>', '10<sup>6</sup>']);
		expect(logTicks(0.5, 20).labels).toEqual(['10<sup>−1</sup>', '1', '10', '10<sup>2</sup>']);
		expect(logTicks(0, 5).values).toEqual([]);
		expect(logTicksWithin(3200, 180000).labels).toEqual(['10<sup>4</sup>', '10<sup>5</sup>']);
		expect(logTicksWithin(15000, 90000)).toEqual({ values: [20000, 50000], labels: ['20k', '50k'] });
	});

	it('axis titles read as words with their unit', () => {
		expect(metricTitle('Mito_CTCF')).toBe('Mito CTCF (a.u.)');
		expect(metricTitle('TMRM_Background')).toBe('TMRM background (a.u.)');
		expect(metricTitle('Area')).toBe('Cell area (px²)');
	});
});

describe('statistics', () => {
	it('Kruskal-Wallis matches scipy.stats.kruskal', () => {
		const a = kruskalWallis([[1, 3, 5, 7, 9], [2, 4, 6, 8, 10]])!;
		expect(a.H).toBeCloseTo(0.272727, 5);
		expect(a.p).toBeCloseTo(0.601508, 5);
		const b = kruskalWallis([[2.9, 3.0, 2.5, 2.6, 3.2], [3.8, 2.7, 4.0, 2.4], [2.8, 3.4, 3.7, 2.2, 2.0]])!;
		expect(b.H).toBeCloseTo(0.771429, 5);
		expect(b.p).toBeCloseTo(0.679965, 5);
		// With ties (scipy applies the same tie correction).
		const c = kruskalWallis([[1, 2, 2, 3, 10, 11], [5, 5, 6, 7, 20, 21, 22], [30, 31, 33, 30, 40]])!;
		expect(c.H).toBeCloseTo(12.136153, 5);
		expect(c.p).toBeCloseTo(0.0023156, 6);
		expect(c.epsilon2).toBeCloseTo(12.136153 / 17, 5);
		expect(kruskalWallis([[1, 2, 3]])).toBeNull();
	});

	it('chi-square tail matches scipy.stats.chi2.sf', () => {
		expect(chiSquareSf(3.841458820694124, 1)).toBeCloseTo(0.05, 9);
		expect(chiSquareSf(5.991464547107979, 2)).toBeCloseTo(0.05, 9);
		expect(chiSquareSf(20, 7)).toBeCloseTo(0.0055697, 6);
		expect(chiSquareSf(61, 1) / 5.70748e-15).toBeCloseTo(1, 3);
	});

	it("Dunn's test against the reference: two groups give z^2 = H; Bonferroni over k - 1", () => {
		const g = [[1, 3, 5, 7, 9], [2, 4, 6, 8, 10]];
		const [d] = dunnVsReference(g, 0);
		expect(d.z ** 2).toBeCloseTo(kruskalWallis(g)!.H, 9);
		expect(d.p).toBeCloseTo(kruskalWallis(g)!.p, 9);
		const three = dunnVsReference([[1, 2, 3, 4], [5, 6, 7, 8], [2, 3, 4, 5]], 0);
		expect(three.map((x) => x.b)).toEqual([1, 2]);
		expect(three[0].z).toBeGreaterThan(0);
		expect(three[0].p).toBeLessThan(three[1].p);
	});

	it('field medians, then mean ± SEM of them (the engine hierarchical summary)', () => {
		const cells = [
			{ value: 1, field: 'a' }, { value: 3, field: 'a' }, { value: 100, field: 'a' },
			{ value: 10, field: 'b' }, { value: 20, field: 'b' },
			{ value: NaN, field: 'c' }
		];
		expect(fieldMedians(cells)).toEqual([{ field: 'a', n: 3, median: 3 }, { field: 'b', n: 2, median: 15 }]);
		expect(median([4, 1, 3, 2])).toBe(2.5);
		expect(sem([3, 15])).toBeCloseTo(6, 9);
	});
});

describe('condition order and colour', () => {
	it('finds the control by name', () => {
		expect(detectReference(['BAY-87-2243', 'DMSO'])).toBe('DMSO');
		expect(detectReference(['Rotenone 1uM', 'Vehicle'])).toBe('Vehicle');
		expect(detectReference(['siKRAS', 'siControl', 'siTP53'])).toBe('siControl');
		expect(detectReference(['KO-1', 'WT', 'KO-2'])).toBe('WT');
		expect(detectReference(['Treated', 'Untreated'])).toBe('Untreated');
		expect(detectReference(['sgNT', 'sgATG5'])).toBe('sgNT');
		expect(detectReference(['H2O2 100uM', 'Condition A'])).toBeNull();
		// An exact name beats a name that only contains the word.
		expect(detectReference(['DMSO + control peptide', 'DMSO'])).toBe('DMSO');
	});

	it('the reference comes first; the rest in natural order', () => {
		expect(orderConditions(['BAY-87-2243', 'DMSO'])).toEqual(['DMSO', 'BAY-87-2243']);
		expect(orderConditions(['Dose 10', 'Dose 2', 'Vehicle', 'Dose 1'])).toEqual(['Vehicle', 'Dose 1', 'Dose 2', 'Dose 10']);
		expect(orderConditions(['b', 'a'])).toEqual(['a', 'b']);
	});

	it('a dragged order stands; a picked reference wins over the detected one', () => {
		expect(orderConditions(['DMSO', 'A', 'B'], { order: ['B', 'DMSO', 'A'] })).toEqual(['B', 'DMSO', 'A']);
		expect(orderConditions(['DMSO', 'A', 'B', 'C'], { order: ['B', 'A'] })).toEqual(['DMSO', 'B', 'A', 'C']);
		expect(resolveReference(['DMSO', 'A'], { order: [], reference: 'A' })).toBe('A');
		expect(resolveReference(['DMSO', 'A'], { order: [], reference: '' })).toBeNull();
		expect(resolveReference(['DMSO', 'A'], { order: [], reference: 'gone' })).toBe('DMSO');
		expect(moveCondition(['a', 'b', 'c'], 'c', 'a')).toEqual(['c', 'a', 'b']);
		expect(moveCondition(['a', 'b', 'c'], 'a', null)).toEqual(['b', 'c', 'a']);
	});

	it('control in the neutral, treatments by name: stable under reorder and across modes', () => {
		const names = ['DMSO', 'Drug B', 'Drug A'];
		const light = conditionColors(names, 'DMSO', 'light');
		expect(light.get('DMSO')).toBe(figureColors('light').reference);
		expect(light.get('Drug A')).toBe(figureColors('light').series[0]);
		expect(light.get('Drug B')).toBe(figureColors('light').series[1]);
		const dark = conditionColors([...names].reverse(), 'DMSO', 'dark');
		expect(dark.get('Drug A')).toBe(figureColors('dark').series[0]);
		// Past eight treatments: the neutral, never a cycled hue.
		const many = conditionColors(Array.from({ length: 10 }, (_, i) => `T${i + 1}`), null, 'light');
		expect(many.get('T10')).toBe(figureColors('light').overflow);
		expect(new Set([...many.values()].slice(0, 8)).size).toBe(8);
		expect(conditionSetKey(['b', 'a', 'b'])).toBe(conditionSetKey(['a', 'b']));
	});
});

describe('theme', () => {
	it('Prism axes: a line, outside ticks, no grid, no zero line, ink text', () => {
		const c = figureColors('light');
		const ax = figureAxis(c, SCREEN_METRICS) as any;
		expect(ax).toMatchObject({ showline: true, ticks: 'outside', showgrid: false, zeroline: false, mirror: false });
		expect(ax.tickfont.color).toBe(c.ink);
		expect(ax.linecolor).toBe(c.axis);
	});

	it('the documented palette: eight slots per mode, validated hexes, no indigo default', () => {
		expect(figureColors('light').series).toEqual(['#2166C4', '#D4570F', '#00897B', '#B8860B', '#C2378A', '#2E8B2E', '#6A4CE2', '#C8312F']);
		expect(figureColors('dark').series).toEqual(['#4A8FE8', '#E8762E', '#1FAE9A', '#C29022', '#E060A8', '#4CAF50', '#9887EF', '#EC5F5C']);
		expect(withAlpha('#2166C4', 0.5)).toBe('rgba(33,102,196,0.5)');
	});

	it('export sizes are journal column widths in points; type stays 7-8 pt at every size', () => {
		expect(EXPORT_SIZES.map((s) => s.widthMm)).toEqual([85, 114, 180]);
		expect(sizePt(EXPORT_SIZES[0])).toEqual({ width: 241, height: 198 });
		for (const s of EXPORT_SIZES) {
			const m = printMetrics(s);
			expect(m.tick).toBeGreaterThanOrEqual(6);
			expect(m.title).toBeLessThanOrEqual(8);
			expect(m.font).toMatch(/^Arial/);
		}
	});
});

function groups(): FigureGroup[] {
	const mk = (n: number, base: number, fields: string[]) =>
		Array.from({ length: n }, (_, i) => ({ value: base * (0.5 + hash01(i, base)), field: fields[i % fields.length] }));
	return [
		{ name: 'DMSO', color: '#5F6368', cells: mk(319, 36000, ['u2os1', 'u2os2', 'u2os3']) },
		{ name: 'BAY-87-2243', color: '#2166C4', cells: mk(214, 57000, ['u2os1', 'u2os2', 'u2os3']) }
	];
}

const base = { valueTitle: 'Mito CTCF (a.u.)', log: false, showOutliers: false, showPoints: true, reference: 'DMSO', mode: 'dark' as const, metrics: SCREEN_METRICS, transparent: true, gl: false };

describe('distribution figure (SuperPlot)', () => {
	it('cells, field medians and mean ± SEM; labels with n; no legend; a p-value bracket', () => {
		const fig = buildDistribution(groups(), { ...base, kind: 'violin' });
		const layout = fig.layout as any;
		expect(layout.showlegend).toBe(false);
		expect(layout.xaxis.ticktext[0]).toContain('DMSO');
		expect(layout.xaxis.ticktext[0]).toContain('319 cells, 3 fields');
		const points = fig.data.filter((t: any) => t.mode === 'markers' && t.marker.size === SCREEN_METRICS.point);
		expect(points).toHaveLength(2);
		const fields = fig.data.filter((t: any) => t.marker?.size === SCREEN_METRICS.fieldMarker);
		expect(fields.map((t: any) => t.x.length)).toEqual([3, 3]);
		expect(layout.annotations.some((a: any) => /^p [<=]/.test(a.text))).toBe(true);
		expect(layout.annotations.some((a: any) => a.text === 'Mito CTCF (a.u.)')).toBe(true);
		expect(JSON.stringify(layout)).not.toMatch(/bgcolor":"#(?!0F1012)/);
		expect(fig.caption).toMatch(/Kruskal-Wallis test on cells: H\(1\) = [\d.,]+, p [<=] [\d.]+, ε² = 0\.\d\d\./);
		expect(fig.caption).toContain('mean ± SEM of field medians (n = 3 fields per condition)');
		// Statistics match the summary table: mean of field medians over every cell.
		expect(fig.stats[0].fields).toHaveLength(3);
		expect(fig.stats[0].nCells).toBe(319);
	});

	it('every shape option draws in the same language and the y axis starts at 0', () => {
		for (const kind of ['violin', 'half-violin', 'box', 'fields'] as const) {
			const fig = buildDistribution(groups(), { ...base, kind });
			const y = (fig.layout as any).yaxis;
			expect(y.range[0]).toBe(0);
			expect(y.ticktext[0]).toBe('0');
			// The axis line is drawn as a shape that stops at the last tick.
			expect(y.showline).toBe(false);
			expect((fig.layout as any).shapes.some((s: any) => s.xref === 'paper' && s.y1 === y.tickvals[y.tickvals.length - 1])).toBe(true);
			expect(y.ticktext.some((t: string) => t.endsWith('k'))).toBe(true);
		}
		const fields = buildDistribution(groups(), { ...base, kind: 'fields' });
		expect(fields.data.filter((t: any) => t.marker?.size === SCREEN_METRICS.point)).toHaveLength(0);
	});

	it('density and histogram: value on x, a legend because colour carries identity, field-median rug', () => {
		for (const kind of ['density', 'histogram'] as const) {
			const fig = buildDistribution(groups(), { ...base, kind });
			const layout = fig.layout as any;
			expect(layout.showlegend).toBe(true);
			expect(layout.xaxis.title.text).toBe('Mito CTCF (a.u.)');
			expect(layout.shapes).toHaveLength(6);
		}
		const hist = buildDistribution(groups(), { ...base, kind: 'histogram' });
		expect((hist.layout as any).annotations[0].text).toBe('Cells (%)');
	});

	it('three conditions with a reference: Dunn brackets against it', () => {
		const g = groups();
		g.push({ name: 'Rotenone', color: '#D4570F', cells: g[1].cells.map((c) => ({ ...c, value: c.value * 1.5 })) });
		const fig = buildDistribution(g, { ...base, kind: 'box' });
		expect((fig.layout as any).annotations.filter((a: any) => /^p /.test(a.text))).toHaveLength(2);
		expect(fig.caption).toContain("Dunn's test against DMSO, Bonferroni-adjusted");
		const none = buildDistribution(g, { ...base, kind: 'box', reference: null });
		expect((none.layout as any).annotations.filter((a: any) => /^p /.test(a.text))).toHaveLength(0);
	});

	it('outliers hidden from the drawing are counted in the caption; log axes drop non-positive cells', () => {
		const g = groups();
		g[0].cells.push({ value: 5e6, field: 'u2os1' }, { value: -50, field: 'u2os2' });
		const fig = buildDistribution(g, { ...base, kind: 'violin' });
		expect(fig.caption).toMatch(/\d+ cells? beyond 1\.5 × IQR not drawn\./);
		expect(fig.caption).toContain('Statistics use every cell.');
		const log = buildDistribution(g, { ...base, kind: 'violin', log: true, showOutliers: true });
		expect((log.layout as any).yaxis.type).toBe('log');
		expect(log.caption).toContain('1 cell at or below 0 cannot sit on a log axis');
		// Over two decades here (18k to 5M): decades from the first above the lowest cell to the first above the highest.
		expect((log.layout as any).yaxis.ticktext).toEqual(['10<sup>5</sup>', '10<sup>6</sup>', '10<sup>7</sup>']);
		const r = (log.layout as any).yaxis.range;
		expect(10 ** r[0]).toBeGreaterThan(1000);
	});

	it('large n: a fixed random sample is drawn and stated; WebGL only on screen', () => {
		const big: FigureGroup[] = [{ name: 'A', color: '#2166C4', cells: Array.from({ length: 5000 }, (_, i) => ({ value: hash01(i, 3) * 100, field: `f${i % 4}` })) }];
		const fig = buildDistribution(big, { ...base, kind: 'violin', reference: null, gl: true, maxPoints: 2000 });
		const pts = fig.data.find((t: any) => t.marker?.size === SCREEN_METRICS.point) as any;
		expect(pts.x).toHaveLength(2000);
		expect(pts.type).toBe('scatter'); // 2,000 drawn is under the WebGL threshold
		expect(fig.caption).toContain('Above 2,000 cells per condition a fixed random 2,000 are drawn.');
		expect(sampleIndices(10, 4, 1)).toEqual(sampleIndices(10, 4, 1));
		expect(pointOpacity(10)).toBeGreaterThan(pointOpacity(10000));
	});
});

describe('other figures', () => {
	const o = { mode: 'light' as const, metrics: SCREEN_METRICS, transparent: false, gl: false };
	it('scatter: one trace per condition with a legend; spatial: one-hue scale, clipped and stated', () => {
		const s = buildScatter([{ name: 'A', color: '#2166C4', x: [1, 2], y: [3, 4] }, { name: 'B', color: '#D4570F', x: [2], y: [5] }], { ...o, xTitle: 'Cell area (px²)', yTitle: 'Mito CTCF (a.u.)' });
		expect(s.data).toHaveLength(2);
		expect((s.layout as any).showlegend).toBe(true);
		const sp = buildSpatial([1, 2, 3], [1, 2, 3], [10, 20, 30], ['a', 'b', 'c'], { ...o, valueTitle: 'Mito CTCF (a.u.)' });
		expect((sp.data[0] as any).marker.colorscale[0][1]).toBe(figureColors('light').sequential[0]);
		expect(sp.caption).toContain('2nd to 98th percentile');
	});
});

describe('export', () => {
	const build = (x: any) => buildDistribution(groups(), { ...base, ...x, kind: 'violin' });

	it('exports the same figure on a white page at print metrics, SVG marks only', () => {
		const fig = exportFigure(build, { size: EXPORT_SIZES[0], mode: 'light' });
		expect(fig.layout).toMatchObject({ width: 241, height: 198, paper_bgcolor: '#FFFFFF', plot_bgcolor: '#FFFFFF' });
		expect((fig.layout as any).font.family).toMatch(/^Arial/);
		expect(fig.data.some((t: any) => t.type === 'scattergl')).toBe(false);
		expect(JSON.stringify(fig.layout)).not.toMatch(/"title":\{"text":"Mito/);
		const dark = exportFigure(build, { size: EXPORT_SIZES[2], mode: 'dark' });
		expect((dark.layout as any).paper_bgcolor).toBe(figureColors('dark').surface);
	});

	it('SVG carries its physical size; PNG is 300 dpi with the resolution in the file', () => {
		const svg = physicalSvg('<svg class="main-svg" xmlns="http://www.w3.org/2000/svg" width="241" height="198" style=""><g/></svg>', EXPORT_SIZES[0]);
		expect(svg).toMatch(/^<svg width="85mm" height="70mm" viewBox="0 0 241 198" class="main-svg"/);
		expect(pngPixels(EXPORT_SIZES[0])).toEqual({ width: 1004, height: 825, scale: 300 / 72 });
		expect(pngPixels(EXPORT_SIZES[2]).width).toBe(Math.round(Math.round(180 / (25.4 / 72)) * 300 / 72));

		// A minimal PNG: signature, IHDR, IEND.
		const chunk = (type: string, data: number[]) => {
			const body = new Uint8Array([...type].map((c) => c.charCodeAt(0)).concat(data));
			const len = data.length;
			const crc = crc32(body);
			return [len >>> 24, (len >>> 16) & 255, (len >>> 8) & 255, len & 255, ...body, crc >>> 24, (crc >>> 16) & 255, (crc >>> 8) & 255, crc & 255];
		};
		const png = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, ...chunk('IHDR', [0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0]), ...chunk('IEND', [])]);
		const out = withPngDpi(png, 300);
		const s = String.fromCharCode(...out);
		expect(s.indexOf('pHYs')).toBe(8 + 25 + 4);
		const dv = new DataView(out.buffer, 8 + 25 + 8, 9);
		expect(dv.getUint32(0)).toBe(11811); // 300 dpi in pixels per metre
		expect(dv.getUint8(8)).toBe(1);
		expect(withPngDpi(out, 300).length).toBe(out.length); // replaced, not added twice
		expect(crc32(new TextEncoder().encode('IEND'))).toBe(0xae426082);
	});
});

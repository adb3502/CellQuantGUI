import { describe, expect, it } from 'vitest';
import { bracketY, kwLayout, plottedTop, violinTop } from './kw-bracket';

describe('Kruskal-Wallis bracket placement', () => {
	const a = [1e6, 2e6, 3.5e6, 4e6, 6e6, 9.8e6, 2.2e6];
	const b = [0.5e6, 1e6, 1.4e6, 2e6, 2.6e6, 3e6, 8.4e6, 1.1e6];

	it('a violin reaches past its largest value, and the bracket clears it', () => {
		const traces = [
			{ type: 'violin', y: a },
			{ type: 'violin', y: b }
		];
		const top = plottedTop(traces);
		expect(top).toBeGreaterThan(Math.max(...a));
		expect(top).toBe(Math.max(violinTop(a), violinTop(b)));
		// Plotly's soft span: max + 2 x Silverman bandwidth (min(sd, IQR/1.349)); ours bounds it
		const n = a.length, mean = a.reduce((s, v) => s + v, 0) / n;
		const sd = Math.sqrt(a.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1));
		expect(violinTop(a)).toBeGreaterThanOrEqual(Math.max(...a) + 2 * 1.059 * sd * n ** -0.2 - 1e-6);
		expect(bracketY(top)).toBeGreaterThan(top);
	});

	it('box and point traces end at their largest value; hard-span violins too', () => {
		expect(plottedTop([{ type: 'box', y: a }, { type: 'scatter', y: b }])).toBe(9.8e6);
		expect(plottedTop([{ type: 'violin', spanmode: 'hard', y: a }])).toBe(9.8e6);
		expect(plottedTop([{ type: 'scatter', y: [NaN, 'x', 3] }])).toBe(3);
	});

	it('the label is anchored on top of the bracket, never centred on the line', () => {
		const { annotation, shape } = kwLayout([0, 1], 12, 'KW p=3.55e-1, ε²=0.06', '#999');
		expect(shape).toMatchObject({ type: 'line', x0: 0, x1: 1, y0: 12, y1: 12 });
		expect(annotation).toMatchObject({ x: 0.5, y: 12, yanchor: 'bottom', showarrow: false });
		expect(annotation.yshift as number).toBeGreaterThan(0);
	});

	it('degenerate inputs still give a finite height', () => {
		expect(bracketY(-Infinity)).toBe(1);
		expect(bracketY(0)).toBeCloseTo(0.06);
		expect(violinTop([5])).toBe(5);
		expect(violinTop([2, 2, 2])).toBe(2);
	});
});

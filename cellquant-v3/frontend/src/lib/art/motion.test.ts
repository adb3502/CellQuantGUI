import { describe, expect, it } from 'vitest';
import { bootProgress, stagger, traceAmounts } from './motion';
import { ART, PLATES, artImage, channelLine, scaleBar } from './catalog';

describe('art motion', () => {
	it('traceAmounts draws outlines one after another and all of them at 1', () => {
		expect(traceAmounts(0, 0.5)).toEqual([]);
		expect(traceAmounts(5, 0)).toEqual([0, 0, 0, 0, 0]);
		expect(traceAmounts(5, 1)).toEqual([1, 1, 1, 1, 1]);
		const mid = traceAmounts(10, 0.5);
		// Earlier outlines are never behind later ones.
		for (let i = 1; i < mid.length; i++) expect(mid[i]).toBeLessThanOrEqual(mid[i - 1]);
		expect(mid[0]).toBe(1);
		expect(mid[9]).toBe(0);
		expect(traceAmounts(3, 7)).toEqual([1, 1, 1]);
	});

	it('bootProgress never claims the engine is ready', () => {
		expect(bootProgress(0)).toBe(0);
		expect(bootProgress(6000)).toBeGreaterThan(0.75);
		expect(bootProgress(10 * 60_000)).toBeLessThanOrEqual(0.9);
		expect(bootProgress(3000)).toBeGreaterThan(bootProgress(1000));
	});

	it('stagger keeps a sweep inside its total', () => {
		expect(stagger(0, 1)).toBe(0);
		expect(stagger(99, 100, 1400)).toBeLessThanOrEqual(1400);
		expect(stagger(2, 4, 1400, 70)).toBe(140);
	});
});

describe('art catalog', () => {
	it('every plate a screen uses is in the catalog, with a licence that allows bundling', () => {
		for (const id of Object.values(PLATES)) expect(artImage(id).id).toBe(id);
		for (const a of ART) {
			expect(a.licence).toMatch(/^(Public domain|CC0|CC BY \d\.\d)$/);
			expect(a.source).toMatch(/^https:\/\/commons\.wikimedia\.org\/wiki\/File:/);
			expect(a.author.length).toBeGreaterThan(2);
			expect(a.cells).toBeGreaterThan(0);
		}
	});

	it('channel lines name structure and stain', () => {
		const line = channelLine(artImage(PLATES.setup));
		expect(line).toContain('Nuclei (');
	});

	it('scale bars are a round length near the target width', () => {
		const bar = scaleBar(0.1, 1, 90);
		expect([5, 10]).toContain(bar.um);
		expect(bar.px).toBeCloseTo(bar.um / 0.1);
	});
});

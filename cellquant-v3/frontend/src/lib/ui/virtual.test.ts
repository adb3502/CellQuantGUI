import { describe, it, expect } from 'vitest';
import { visibleRange } from './virtual';

describe('visibleRange', () => {
	it('visibleRange over 100 000 rows at scrollTop 1 575 000 covers row 75 000 ± overscan and pads the rest', () => {
		const r = visibleRange(1_575_000, 600, 21, 100_000);
		// Rows 75 000 … 75 028 are on screen (600 / 21 = 28.6); 10 rows of overscan either side.
		expect(r.start).toBe(74_990);
		expect(r.end).toBe(75_039);
		expect(r.padTop).toBe(74_990 * 21);
		expect(r.padBottom).toBe((100_000 - 75_039) * 21);
		expect(r.padTop + (r.end - r.start) * 21 + r.padBottom).toBe(100_000 * 21);
	});

	it('clamps at the top and the bottom', () => {
		expect(visibleRange(0, 210, 21, 1000)).toEqual({ start: 0, end: 20, padTop: 0, padBottom: 980 * 21 });
		const bottom = visibleRange(1000 * 21 - 210, 210, 21, 1000);
		expect(bottom.end).toBe(1000);
		expect(bottom.padBottom).toBe(0);
		// A scroll position past the end (the count just shrank) still yields a valid window.
		const past = visibleRange(5_000_000, 600, 21, 100);
		expect(past.start).toBeLessThanOrEqual(past.end);
		expect(past.end).toBe(100);
		expect(past.padTop + (past.end - past.start) * 21 + past.padBottom).toBe(100 * 21);
	});

	it('an empty table or zero viewport renders no rows beyond the overscan', () => {
		expect(visibleRange(0, 600, 21, 0)).toEqual({ start: 0, end: 0, padTop: 0, padBottom: 0 });
		const r = visibleRange(0, 0, 21, 100, 5);
		expect(r.end - r.start).toBeLessThanOrEqual(5);
	});

	it('keeps whole-pixel padding at any row index (crisp at 125 % and 150 %)', () => {
		for (const top of [0, 10.5, 33_333.3, 1_234_567]) {
			const r = visibleRange(top, 777, 21, 100_000);
			expect(Number.isInteger(r.padTop)).toBe(true);
			expect(Number.isInteger(r.padBottom)).toBe(true);
		}
	});
});

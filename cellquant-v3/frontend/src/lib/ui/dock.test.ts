import { describe, expect, it } from 'vitest';
import { clampSizes, COLLAPSED_SIZE, FILL_MIN, sanitizeLayout, type ColumnSpec } from './dock';

const L = (size: number, min: number, max: number): ColumnSpec => ({ id: 'left', size, min, max, collapsible: true });
const R = (size: number, min: number, max: number): ColumnSpec => ({ id: 'right', size, min, max, collapsible: true });
const C: ColumnSpec = { id: 'centre', size: 'fill', min: FILL_MIN };
// The Edit workspace's default columns (spec §14.4).
const EDIT = [L(220, 180, 360), C, R(300, 240, 420)];

describe('clampSizes', () => {
	it('restored sizes are clamped to min/max and to the window, centre ≥ 200 px', () => {
		// Review Focus 4: sizes saved on a 2560 px monitor, reopened at 1024 or over Remote Desktop.
		expect(clampSizes(EDIT, { left: 900, right: 700 }, 1024)).toEqual({ left: 360, right: 420 });
		expect(clampSizes(EDIT, { left: 360, right: 420 }, 700)).toEqual({ left: 180, right: 240 });
	});

	it('keeps the canvas usable at 1024×600 and at 150 % of 1920×1080 (1280 CSS px)', () => {
		for (const width of [1024, 1280, 1366]) {
			for (const saved of [{}, { left: 360, right: 420 }, { left: 9999, right: 9999 }] as Record<string, number>[]) {
				const s = clampSizes(EDIT, saved, width - 2); // two 1 px gutters
				expect(width - 2 - s.left - s.right).toBeGreaterThanOrEqual(FILL_MIN);
			}
		}
		// 1024 with defaults leaves the canvas half the window.
		const d = clampSizes(EDIT, {}, 1022);
		expect(1022 - d.left - d.right).toBe(502);
	});

	it('falls back to the defaults, then to the minimums, when saved sizes do not fit', () => {
		// 900: the saved 360 + 420 leave 120; the defaults 220 + 300 leave 380.
		expect(clampSizes(EDIT, { left: 360, right: 420 }, 900)).toEqual({ left: 220, right: 300 });
	});

	it('ignores saved values that are not finite numbers', () => {
		const saved = { left: 'wide', right: Number.NaN, other: 5 } as unknown as Record<string, number>;
		expect(clampSizes(EDIT, saved, 1366)).toEqual({ left: 220, right: 300 });
		expect(clampSizes(EDIT, { left: -50, right: Infinity }, 1366)).toEqual({ left: 180, right: 300 });
	});

	it('subtracts collapsed columns from the room the others have', () => {
		expect(clampSizes(EDIT, {}, 1022, new Set(['left']))).toEqual({ right: 300 });
		expect(COLLAPSED_SIZE).toBe(24);
	});
});

describe('sanitizeLayout', () => {
	it('a __proto__ key in stored JSON stays an ordinary entry', () => {
		const out = sanitizeLayout(JSON.parse('{"__proto__": {"size": 5}, "left": {"size": 250}}'));
		expect(Object.getPrototypeOf(out)).toBeNull();
		expect(Object.keys(out).sort()).toEqual(['__proto__', 'left']);
		expect(out.left).toEqual({ size: 250 });
	});

	it('keeps only finite sizes and boolean collapsed flags; anything else is ignored', () => {
		expect(sanitizeLayout(null)).toEqual({});
		expect(sanitizeLayout('garbage')).toEqual({});
		expect(sanitizeLayout([1, 2])).toEqual({});
		expect(
			sanitizeLayout({
				left: { size: 250, collapsed: true },
				right: { size: '300', collapsed: 'yes' },
				centre: 7,
				deep: { size: 1e9 },
				nan: { size: Number.NaN, collapsed: false }
			})
		).toEqual({ left: { size: 250, collapsed: true }, right: {}, deep: { size: 1e9 }, nan: { collapsed: false } });
	});
});

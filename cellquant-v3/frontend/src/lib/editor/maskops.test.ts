import { describe, expect, it } from 'vitest';
import { buildMenuOp, MASK_OP_DEFAULTS, MASK_OPS, paramError, scopeLabel, type MaskOpParams } from './maskops';

const p = (over: Partial<MaskOpParams> = {}): MaskOpParams => ({ ...MASK_OP_DEFAULTS, ...over });

describe('scopeLabel', () => {
	it('names what the menu acts on', () => {
		expect(scopeLabel(0)).toBe('all cells');
		expect(scopeLabel(1)).toBe('1 selected');
		expect(scopeLabel(3)).toBe('3 selected');
	});
});

describe('paramError', () => {
	it('accepts the defaults for every operation', () => {
		for (const o of MASK_OPS) expect(paramError(o.op, p())).toBeNull();
	});

	it('limits pixels to a whole number from 1 to 100', () => {
		for (const op of ['dilate', 'erode'] as const) {
			for (const bad of [null, 0, -1, 1.5, 101, NaN]) expect(paramError(op, p({ iterations: bad })), `${op} ${bad}`).not.toBeNull();
			for (const good of [1, 2, 100]) expect(paramError(op, p({ iterations: good }))).toBeNull();
		}
	});

	it('limits smoothing strength to 1..50', () => {
		for (const bad of [null, 0, 0.5, 51, NaN, Infinity]) expect(paramError('smooth', p({ sigma: bad })), `${bad}`).not.toBeNull();
		for (const good of [1, 2.5, 50]) expect(paramError('smooth', p({ sigma: good }))).toBeNull();
	});

	it('lets the largest hole be empty (every hole) but not fractional or negative', () => {
		expect(paramError('fill_holes', p({ maxHole: null }))).toBeNull();
		expect(paramError('fill_holes', p({ maxHole: 0 }))).toBeNull();
		for (const bad of [-1, 2.5]) expect(paramError('fill_holes', p({ maxHole: bad }))).not.toBeNull();
	});

	it('needs a whole, non-negative minimum size', () => {
		for (const bad of [null, -3, 1.2]) expect(paramError('clean_small', p({ minSize: bad }))).not.toBeNull();
		expect(paramError('clean_small', p({ minSize: 0 }))).toBeNull();
	});

	it('ignores parameters an operation does not use', () => {
		expect(paramError('dilate', p({ sigma: null, maxHole: -5, minSize: null }))).toBeNull();
	});
});

describe('buildMenuOp', () => {
	it('sends the selection sorted, or an empty list for every cell', () => {
		expect(buildMenuOp('dilate', p(), new Set([9, 2, 5])).cell_ids).toEqual([2, 5, 9]);
		expect(buildMenuOp('dilate', p(), new Set()).cell_ids).toEqual([]);
	});

	it('carries only the parameter its operation uses', () => {
		const params = p({ iterations: 3, sigma: 2, maxHole: 12, minSize: 80 });
		expect(buildMenuOp('dilate', params, [])).toEqual({ op: 'dilate', cell_ids: [], iterations: 3 });
		expect(buildMenuOp('erode', params, [1])).toEqual({ op: 'erode', cell_ids: [1], iterations: 3 });
		expect(buildMenuOp('smooth', params, [])).toEqual({ op: 'smooth', cell_ids: [], sigma: 2 });
		expect(buildMenuOp('fill_holes', params, [])).toEqual({ op: 'fill_holes', cell_ids: [], max_hole_size: 12 });
		expect(buildMenuOp('fill_holes', p(), [])).toEqual({ op: 'fill_holes', cell_ids: [], max_hole_size: null });
		expect(buildMenuOp('clean_small', params, [])).toEqual({ op: 'clean_small', cell_ids: [], min_size: 80 });
	});

	it('starts from the engine defaults', () => {
		expect(MASK_OP_DEFAULTS).toEqual({ iterations: 1, sigma: 1, maxHole: null, minSize: 50 });
	});
});

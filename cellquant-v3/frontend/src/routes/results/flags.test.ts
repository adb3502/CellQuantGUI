import { describe, expect, it } from 'vitest';
import { flagColumnsOf, isFlagColumn, isFlagged } from './flags';

describe('results table flags', () => {
	it('has_nucleus is a flag column, tagged when a cell has no nucleus', () => {
		expect(isFlagColumn('has_nucleus')).toBe(true);
		expect(isFlagged('has_nucleus', false)).toBe(true);
		expect(isFlagged('has_nucleus', true)).toBe(false);
	});

	it('the existing flags are tagged when true', () => {
		for (const col of ['is_outlier_GFP', 'is_saturated', 'is_dim']) {
			expect(isFlagColumn(col)).toBe(true);
			expect(isFlagged(col, true)).toBe(true);
			expect(isFlagged(col, false)).toBe(false);
		}
		expect(isFlagColumn('GFP_Nuc_CTCF')).toBe(false);
	});

	it('finds the flag columns of a table (low-confidence background counts for rows only)', () => {
		expect(flagColumnsOf(['CellID', 'is_dim', 'GFP_Cyto_Mean', 'has_nucleus', 'low_confidence_background']))
			.toEqual(['is_dim', 'has_nucleus', 'low_confidence_background']);
	});
});

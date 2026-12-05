import { describe, expect, it } from 'vitest';
import { maskCoverage } from './summary';

describe('maskCoverage', () => {
	it('counts image sets, not mask files: 6 sets with cell and nucleus masks are 6, not 12', () => {
		expect(maskCoverage({ total_masks: 6, expected_total: 6, has_nuclear: true })).toBe(
			'Masks for 6 of 6 image sets (cell and nucleus masks)'
		);
	});

	it('says how many sets are still missing a mask through "of"', () => {
		expect(maskCoverage({ total_masks: 4, expected_total: 6 })).toBe('Masks for 4 of 6 image sets');
	});

	it('uses the singular for one image set', () => {
		expect(maskCoverage({ total_masks: 1, expected_total: 1 })).toBe('Masks for 1 of 1 image set');
	});

	it('leaves out "of" when the experiment size is unknown', () => {
		expect(maskCoverage({ total_masks: 3, expected_total: 0 })).toBe('Masks for 3 image sets');
	});
});

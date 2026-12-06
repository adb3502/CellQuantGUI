import type { MaskStatusResponse } from '$lib/api/types';

type Counts = Pick<MaskStatusResponse, 'total_masks' | 'expected_total'> & { has_nuclear?: boolean };

/**
 * What the saved masks cover, counted in image sets: "Masks for 6 of 6 image sets".
 *
 * `total_masks` is the number of image sets with a saved cell mask; a nucleus
 * mask belongs to its image set and is never counted as one more mask, so a
 * nuclei pass is named once instead ("cell and nucleus masks").
 */
export function maskCoverage(s: Counts): string {
	const of = s.expected_total > 0 ? ` of ${s.expected_total}` : '';
	const sets = (s.expected_total > 0 ? s.expected_total : s.total_masks) === 1 ? 'image set' : 'image sets';
	const kinds = s.has_nuclear ? ' (cell and nucleus masks)' : '';
	return `Masks for ${s.total_masks}${of} ${sets}${kinds}`;
}

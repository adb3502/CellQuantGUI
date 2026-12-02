import { describe, expect, it } from 'vitest';
import { DEFAULT_QC_SETTINGS, qcFilterRequest } from './request';

describe('qcFilterRequest', () => {
	it('sends every value as shown and carries off/on by the checkbox', () => {
		const body = qcFilterRequest(DEFAULT_QC_SETTINGS);
		expect(body).toMatchObject({
			enabled: true,
			remove_border_objects: true,
			area_iqr_factor: 1.5,
			use_area_iqr: false,
			min_solidity: 0.8,
			use_solidity: false,
			max_eccentricity: 0.9,
			use_eccentricity: false,
			min_circularity: 0.4,
			use_circularity: false,
			max_aspect_ratio: 3.0,
			use_aspect_ratio: false
		});
	});

	it('a box ticked at its starting value is sent as ticked', () => {
		const body = qcFilterRequest({ ...DEFAULT_QC_SETTINGS, filterEccentricity: true });
		expect(body.use_eccentricity).toBe(true);
		expect(body.max_eccentricity).toBe(0.9);
	});
});

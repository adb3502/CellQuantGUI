import { describe, expect, it } from 'vitest';
import type { ChannelRole } from '$api/types';
import { DEFAULT_QC_SETTINGS, qcFilterRequest, quantChannels } from './request';

const role = (over: Partial<ChannelRole>): ChannelRole => ({
	suffix: 'w1', role: 'marker', name: '', color: '#fff', useForSegmentation: false, quantify: true,
	isMitochondrial: false, isNuclearQuant: false, isCytoQuant: false, excluded: false, ...over
});

describe('quantChannels', () => {
	it('takes markers, names and mitochondrial markers from the channel table', () => {
		const roles = [
			role({ suffix: 'w1', role: 'nuclear', name: 'DAPI', quantify: false }),
			role({ suffix: 'w2', name: 'TOM20', isMitochondrial: true }),
			role({ suffix: 'w3', name: 'GFP' }),
			role({ suffix: 'w4', name: '', isMitochondrial: true }), // unnamed: its suffix is its name
			role({ suffix: 'w5', name: 'Off', isMitochondrial: true, excluded: true })
		];
		expect(quantChannels(roles)).toEqual({
			marker_suffixes: ['w2', 'w3', 'w4'],
			marker_names: ['TOM20', 'GFP', 'w4'],
			mitochondrial_markers: ['TOM20', 'w4']
		});
	});

	it('falls back to the scan suggestions, uncorrected, without a channel table', () => {
		expect(quantChannels([], ['C1', 'C2'])).toEqual({
			marker_suffixes: ['C1', 'C2'], marker_names: ['C1', 'C2'], mitochondrial_markers: []
		});
	});
});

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

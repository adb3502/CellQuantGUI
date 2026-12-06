import { describe, expect, it } from 'vitest';
import type { ChannelRole } from '$api/types';
import { DEFAULT_QC_SETTINGS, qcFilterRequest, quantChannels, quantRunChoices, regionColumnsBlocked } from './request';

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
			mitochondrial_markers: ['TOM20', 'w4'],
			nuclear_quant_markers: [],
			cyto_quant_markers: []
		});
	});

	it('falls back to the scan suggestions, uncorrected, without a channel table', () => {
		expect(quantChannels([], ['C1', 'C2'])).toEqual({
			marker_suffixes: ['C1', 'C2'], marker_names: ['C1', 'C2'], mitochondrial_markers: [],
			nuclear_quant_markers: [], cyto_quant_markers: []
		});
	});
});

describe('nucleus and cytoplasm measurements', () => {
	const nuclear = role({ suffix: 'w1', role: 'nuclear', name: 'DAPI', quantify: false });

	it('both Run buttons send the ticked channels', () => {
		const roles = [
			nuclear,
			role({ suffix: 'w2', name: 'TOM20', isNuclearQuant: true }),
			role({ suffix: 'w3', name: 'GFP', isCytoQuant: true }),
			role({ suffix: 'w4', name: 'Off', isCytoQuant: true, quantify: false }), // not quantified: not measured
			role({ suffix: 'w5', name: 'Gone', isNuclearQuant: true, excluded: true })
		];
		const choices = quantRunChoices(roles, [], true);
		expect(choices.nuclear_quant_markers).toEqual(['TOM20']);
		expect(choices.cyto_quant_markers).toEqual(['GFP']);
		expect(choices.use_gpu).toBe(true);
	});

	it('both Run buttons measure background away from every segmented object', () => {
		expect(quantRunChoices([nuclear], [], false).background_scope).toBe('all_objects');
		expect(quantRunChoices([], [], true).background_scope).toBe('all_objects');
	});

	it('a channel ticked Nuc and Cyto appears in both lists, under its marker name', () => {
		const roles = [nuclear, role({ suffix: 'w2', name: '', isNuclearQuant: true, isCytoQuant: true })];
		const c = quantChannels(roles);
		expect(c.marker_names).toEqual(['w2']);
		expect(c.nuclear_quant_markers).toEqual(['w2']);
		expect(c.cyto_quant_markers).toEqual(['w2']);
	});

	it('nothing is sent without a nuclear channel, and the table says why', () => {
		const roles = [role({ suffix: 'w2', name: 'GFP', isNuclearQuant: true, isCytoQuant: true })];
		expect(quantChannels(roles)).toMatchObject({ nuclear_quant_markers: [], cyto_quant_markers: [] });
		expect(regionColumnsBlocked(roles)).toMatch(/nuclear channel/i);
		expect(regionColumnsBlocked([...roles, { ...nuclear, excluded: true }])).toMatch(/nuclear channel/i);
		expect(regionColumnsBlocked([...roles, nuclear])).toBeNull();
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

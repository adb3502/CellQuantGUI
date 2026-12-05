import { describe, expect, it } from 'vitest';
import { wholeCellChannelName } from './channel-name';

describe('wholeCellChannelName', () => {
	it('names a stained whole-cell channel after its file token', () => {
		for (const token of ['Actin', 'Phalloidin', 'WGA', 'CellMask', 'AGP']) {
			expect(wholeCellChannelName(token)).toBe(token);
		}
		// a fluorescence wavelength does not change that
		expect(wholeCellChannelName('Actin', 488)).toBe('Actin');
	});

	it('gives a transmitted-light name only when the token says transmitted light', () => {
		expect(wholeCellChannelName('TL')).toBe('TL');
		expect(wholeCellChannelName('trans')).toBe('TL');
		expect(wholeCellChannelName('BF')).toBe('Brightfield');
		expect(wholeCellChannelName('brightfield')).toBe('Brightfield');
		expect(wholeCellChannelName('Bright-field')).toBe('Brightfield');
		expect(wholeCellChannelName('DIC')).toBe('DIC');
		expect(wholeCellChannelName('phase')).toBe('Phase');
		// the stain names that only contain those letters are not transmitted light
		expect(wholeCellChannelName('Tubulin')).toBe('Tubulin');
		expect(wholeCellChannelName('BFP')).toBe('BFP');
	});

	it('falls back to "Whole cell" for a token that only numbers the channel', () => {
		for (const token of ['w2', 'C1', 'ch03', 'channel4', '2', 'c-1']) {
			expect(wholeCellChannelName(token)).toBe('Whole cell');
		}
		expect(wholeCellChannelName('w2', 561)).toBe('Whole cell');
	});

	it('uses the metadata only when the token says nothing: no emission wavelength is brightfield', () => {
		expect(wholeCellChannelName('w4', 0)).toBe('Brightfield');
		expect(wholeCellChannelName('Actin', 0)).toBe('Actin');
	});
});

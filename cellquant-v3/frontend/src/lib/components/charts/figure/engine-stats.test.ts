import { describe, expect, it } from 'vitest';
import { statsExport } from './engine-stats';

describe('figure export while the statistics are missing', () => {
	it('is held back while the engine has not answered, when the figure draws brackets', () => {
		expect(statsExport({ wanted: true, loading: true, error: null, ready: false })).toEqual({ exportable: false, note: '' });
		expect(statsExport({ wanted: true, loading: false, error: null, ready: false })).toEqual({ exportable: false, note: '' });
	});

	it('says in the caption that the statistics are unavailable when the request failed', () => {
		expect(statsExport({ wanted: true, loading: false, error: 'The engine refused the request', ready: false })).toEqual({
			exportable: true,
			note: 'Statistics unavailable: The engine refused the request.'
		});
		expect(statsExport({ wanted: true, loading: false, error: 'Timed out.', ready: false }).note).toBe('Statistics unavailable: Timed out.');
	});

	it('changes nothing once the statistics are in, or when the figure draws no brackets', () => {
		expect(statsExport({ wanted: true, loading: false, error: null, ready: true })).toEqual({ exportable: true, note: '' });
		expect(statsExport({ wanted: false, loading: true, error: 'x', ready: false })).toEqual({ exportable: true, note: '' });
	});
});

import { describe, expect, it } from 'vitest';
import { exportRefusal } from './client';

describe('exportRefusal: what an export toast says when the engine refuses', () => {
	it('uses the engine sentence, not the JSON body', () => {
		const body = JSON.stringify({ detail: 'Excel export is not available in this installation. Export as CSV instead.' });
		expect(exportRefusal(503, body)).toBe('Excel export is not available in this installation. Export as CSV instead.');
	});

	it('never shows a bare status code or raw text when there is no sentence', () => {
		expect(exportRefusal(503, '')).toBe('this export is not available in this installation');
		expect(exportRefusal(404, '{"detail": []}')).toBe('there is nothing to export yet');
		expect(exportRefusal(500, 'Internal Server Error')).toBe('the engine could not make the file (error 500)');
	});
});

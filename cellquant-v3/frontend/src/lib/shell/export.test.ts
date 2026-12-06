import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';

const { invokeMock, desktop } = vi.hoisted(() => ({ invokeMock: vi.fn(), desktop: { on: true } }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: invokeMock }));
vi.mock('$api/base', async (orig) => ({ ...(await orig<typeof import('$api/base')>()), isDesktop: () => desktop.on }));

import { toasts } from '$stores/toast';
import { saveExport, suggestedName, FILTERS } from './export';

const tick = () => new Promise((r) => setTimeout(r, 0));
const chosen = { token: 7, file_name: 'my data_results.csv', display_path: 'C:\\Saini Lab\\my data_results.csv' };

beforeEach(() => {
	invokeMock.mockReset();
	toasts.set([]);
	desktop.on = true;
});
afterEach(() => toasts.set([]));

describe('saveExport', () => {
	it('cancel in the dialog fetches nothing and shows nothing', async () => {
		invokeMock.mockResolvedValueOnce(null);
		const bytes = vi.fn();
		expect(await saveExport({ suggestedName: 'a.csv', filters: FILTERS.csv, bytes })).toBe('cancelled');
		expect(bytes).not.toHaveBeenCalled();
		expect(get(toasts)).toEqual([]);
		expect(invokeMock).toHaveBeenCalledTimes(1);
		expect(invokeMock.mock.calls[0][0]).toBe('export_choose');
	});

	it('success shows "Saved {name}" with Show in folder, which reveals that token', async () => {
		invokeMock.mockResolvedValueOnce(chosen).mockResolvedValueOnce(14).mockResolvedValueOnce(undefined);
		const out = await saveExport({ suggestedName: 'my data_results.csv', filters: FILTERS.csv, bytes: async () => new TextEncoder().encode('a,b\n').buffer as ArrayBuffer });
		expect(out).toBe('saved');
		const [cmd, body, opts] = invokeMock.mock.calls[1];
		expect(cmd).toBe('export_write');
		expect(new TextDecoder().decode(body)).toBe('a,b\n');
		expect(opts).toEqual({ headers: { 'x-cq-token': '7' } });
		const [t] = get(toasts);
		expect(t.message).toBe('Saved my data_results.csv');
		expect(t.action!.label).toBe('Show in folder');
		t.action!.run();
		await tick();
		expect(invokeMock.mock.calls[2]).toEqual(['export_reveal', { token: 7 }]);
	});

	it('a write error shows the reason and Retry, which writes again without a second dialog', async () => {
		invokeMock
			.mockResolvedValueOnce(chosen)
			.mockRejectedValueOnce('the file is open in another program (close it, then Retry)')
			.mockResolvedValueOnce(4);
		const bytes = vi.fn(async () => new Uint8Array([1, 2, 3, 4]).buffer as ArrayBuffer);
		expect(await saveExport({ suggestedName: 'x.csv', filters: FILTERS.csv, bytes })).toBe('failed');
		const [t] = get(toasts);
		expect(t.message).toBe('Could not save my data_results.csv: the file is open in another program (close it, then Retry)');
		expect(t.action!.label).toBe('Retry');
		t.action!.run();
		await tick();
		expect(invokeMock.mock.calls.map((c) => c[0])).toEqual(['export_choose', 'export_write', 'export_write']);
		expect(invokeMock.mock.calls[2][2]).toEqual({ headers: { 'x-cq-token': '7' } });
		expect(bytes).toHaveBeenCalledTimes(1);
		expect(get(toasts).some((x) => x.message === 'Saved my data_results.csv')).toBe(true);
	});

	it('suggested names follow the project and kind', () => {
		expect(suggestedName('csv', { project: 'my data' })).toBe('my data_results.csv');
		expect(suggestedName('xlsx', { project: null })).toBe('cellquant_results.xlsx');
		expect(suggestedName('rois', { project: 'p', base: 'H2O2_s04' })).toBe('H2O2_s04_rois.zip');
		expect(suggestedName('video', { project: 'p', videoKind: 'per_cell' })).toBe('p_video_per_cell.csv');
		expect(suggestedName('video-all', { project: 'p' })).toBe('p_video_all.zip');
		expect(suggestedName('svg', { project: 'p', title: 'TMRM by condition' })).toBe('TMRM_by_condition.svg');
	});

	it('browser mode falls back to a download', async () => {
		desktop.on = false;
		const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
		URL.createObjectURL = vi.fn(() => 'blob:x');
		URL.revokeObjectURL = vi.fn();
		expect(await saveExport({ suggestedName: 'a.csv', filters: FILTERS.csv, bytes: async () => new ArrayBuffer(2) })).toBe('saved');
		expect(click).toHaveBeenCalledTimes(1);
		expect(invokeMock).not.toHaveBeenCalled();
		click.mockRestore();
	});
});

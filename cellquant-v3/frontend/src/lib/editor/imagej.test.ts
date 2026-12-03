import { get } from 'svelte/store';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { writeRoiset, save, pickFile } = vi.hoisted(() => ({ writeRoiset: vi.fn(), save: vi.fn(), pickFile: vi.fn() }));
vi.mock('$lib/desktop', () => ({ pickFile }));
vi.mock('$api/client', () => ({
	writeRoiset,
	apiErrorMessage: (e: unknown, fallback: string) => (e instanceof Error ? e.message : fallback)
}));
vi.mock('./core', () => ({ save }));

import {
	afterLeaving,
	FIJI_PATH_KEY,
	pickRoiFile,
	rememberFijiPath,
	ROISET_AUTO_MAX_CELLS,
	roisetStatus,
	setCurrentImage,
	storedFijiPath,
	writeCurrentRoiset,
	writeRoisetFor,
	type ImageRef
} from './imagej';

const ref: ImageRef = { session_id: 's 1', condition: 'ctrl', base_name: 'A1', kind: 'cell' };
const report = (over = {}) => ({ n_cells: 5, lossy_ids: [], reused: 0, written: true, roiset_path: 'C:\\o\\A1_RoiSet.zip', ...over });

describe('RoiSet writing', () => {
	beforeEach(() => {
		writeRoiset.mockReset().mockResolvedValue(report());
		save.mockReset().mockResolvedValue({ state: 'saved', saved_at: null, fingerprint: null });
		roisetStatus.set(null);
		setCurrentImage(null);
	});

	it('writes on its own only up to 20 000 known cells, on demand at any count', async () => {
		expect(ROISET_AUTO_MAX_CELLS).toBe(20000);
		expect(await writeRoisetFor(ref, true, 20001)).toBeNull();
		expect(await writeRoisetFor(ref, true, null)).toBeNull();
		expect(writeRoiset).not.toHaveBeenCalled();
		await writeRoisetFor(ref, true, 20000);
		expect(writeRoiset).toHaveBeenLastCalledWith('s 1', { condition: 'ctrl', base_name: 'A1', kind: 'cell', auto: true });
		await writeRoisetFor(ref, false, 50000);
		expect(writeRoiset).toHaveBeenLastCalledWith('s 1', { condition: 'ctrl', base_name: 'A1', kind: 'cell', auto: false });
	});

	it('reports lossy cells and failures in the status, and never throws', async () => {
		writeRoiset.mockResolvedValueOnce(report({ lossy_ids: [3, 9] }));
		await writeRoisetFor(ref, false);
		expect(get(roisetStatus)).toContain('2 with holes or several pieces');
		expect(get(roisetStatus)).toContain('cells 3, 9');
		writeRoiset.mockRejectedValueOnce(new Error('disk full'));
		expect(await writeRoisetFor(ref, false)).toBeNull();
		expect(get(roisetStatus)).toBe('RoiSet of ctrl/A1 not written: disk full');
		await writeRoisetFor(ref, false);
		expect(get(roisetStatus)).toBeNull();
	});

	it('after leaving an image, waits for its save and writes only if it saved', async () => {
		await afterLeaving(7, ref, 10, true);
		expect(save).toHaveBeenCalledWith(7);
		expect(writeRoiset).toHaveBeenCalledTimes(1);

		save.mockResolvedValueOnce({ state: 'conflict', saved_at: null, fingerprint: null });
		await afterLeaving(7, ref, 10, true);
		save.mockRejectedValueOnce({ kind: 'Conflict', message: 'changed' });
		await afterLeaving(7, ref, 10, true);
		expect(writeRoiset).toHaveBeenCalledTimes(1);

		// Already closed: it had nothing unsaved.
		save.mockRejectedValueOnce({ kind: 'NotFound', message: 'no open editor store 7' });
		await afterLeaving(7, ref, 10, true);
		expect(writeRoiset).toHaveBeenCalledTimes(2);

		await afterLeaving(7, ref, 10, false);
		await afterLeaving(7, ref, ROISET_AUTO_MAX_CELLS + 1, true);
		await afterLeaving(7, ref, null, true);
		expect(writeRoiset).toHaveBeenCalledTimes(2);
		expect(save).toHaveBeenCalledTimes(4);
	});

	it('at window close writes the open image, counted then', async () => {
		let cells: number | null = null;
		setCurrentImage(ref, () => cells, true);
		await writeCurrentRoiset();
		expect(writeRoiset).not.toHaveBeenCalled();
		cells = 12;
		await writeCurrentRoiset();
		expect(writeRoiset).toHaveBeenCalledTimes(1);
		setCurrentImage(ref, () => 12, false);
		await writeCurrentRoiset();
		setCurrentImage(null);
		await writeCurrentRoiset();
		expect(writeRoiset).toHaveBeenCalledTimes(1);
	});
});

describe('the remembered Fiji', () => {
	afterEach(() => localStorage.removeItem(FIJI_PATH_KEY));

	it('is kept under cq.fijiPath and can be forgotten', () => {
		expect(FIJI_PATH_KEY).toBe('cq.fijiPath');
		expect(storedFijiPath()).toBe('');
		rememberFijiPath('C:\\Program Files\\Fiji.app\\fiji-windows-x64.exe');
		expect(localStorage.getItem('cq.fijiPath')).toBe('C:\\Program Files\\Fiji.app\\fiji-windows-x64.exe');
		expect(storedFijiPath()).toBe('C:\\Program Files\\Fiji.app\\fiji-windows-x64.exe');
		rememberFijiPath(null);
		expect(storedFijiPath()).toBe('');
	});
});

describe('file dialogs in live tests', () => {
	const w = window as Window & { __cqPickFile?: (o: unknown) => string | null };
	afterEach(() => {
		delete w.__cqPickFile;
		localStorage.removeItem('cq.perf');
	});

	it('answer from window.__cqPickFile only with the test hooks on', async () => {
		pickFile.mockReset().mockResolvedValue('C:\native.zip');
		w.__cqPickFile = () => 'C:\hooked.zip';
		expect(await pickRoiFile({ title: 't' })).toBe('C:\native.zip');
		localStorage.setItem('cq.perf', '1');
		expect(await pickRoiFile({ title: 't' })).toBe('C:\hooked.zip');
		delete w.__cqPickFile;
		expect(await pickRoiFile({ title: 't' })).toBe('C:\native.zip');
		expect(pickFile).toHaveBeenCalledTimes(2);
	});
});

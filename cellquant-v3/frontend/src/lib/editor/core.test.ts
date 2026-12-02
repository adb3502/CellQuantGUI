import { beforeEach, describe, expect, it, vi } from 'vitest';

const { invoke, desktop } = vi.hoisted(() => ({ invoke: vi.fn(), desktop: { on: true } }));
vi.mock('@tauri-apps/api/core', () => ({ invoke }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn(async () => () => {}) }));
vi.mock('$api/base', () => ({ isDesktop: () => desktop.on }));

import { closeAll, runOp } from './core';
import type { MenuOp } from './protocol';

beforeEach(() => {
	invoke.mockReset();
	desktop.on = true;
});

describe('closeAll (the session changed)', () => {
	it('saves every store first, then closes them all', async () => {
		const calls: string[] = [];
		invoke.mockImplementation(async (cmd: string) => {
			calls.push(cmd);
			return cmd === 'editor_flush_all' ? { saved: 2, failed: [] } : undefined;
		});
		expect(await closeAll()).toEqual({ saved: 2, failed: [] });
		expect(calls).toEqual(['editor_flush_all', 'editor_close_all']);
	});

	it('closes them even when saving fails (their journals keep the edits)', async () => {
		const calls: string[] = [];
		invoke.mockImplementation(async (cmd: string) => {
			calls.push(cmd);
			if (cmd === 'editor_flush_all') throw { kind: 'EngineUnavailable', message: 'down' };
		});
		await expect(closeAll()).rejects.toMatchObject({ kind: 'EngineUnavailable' });
		expect(calls).toEqual(['editor_flush_all', 'editor_close_all']);
	});

	it('does nothing in the browser', async () => {
		desktop.on = false;
		expect(await closeAll()).toEqual({ saved: 0, failed: [] });
		expect(invoke).not.toHaveBeenCalled();
	});
});

describe('runOp (a Mask-menu operation)', () => {
	it('sends the handle and the request to editor_run_op and decodes the edit result', async () => {
		const json = new TextEncoder().encode(
			JSON.stringify({ edit_id: 3, label: 'Dilate 2 px (all cells)', changed: [], removed: [], new_indices: [], max_id: 2, dirty: true, coarse_invalid: [], message: null, resync: true })
		);
		const bytes = new Uint8Array(4 + json.length);
		new DataView(bytes.buffer).setUint32(0, json.length, true);
		bytes.set(json, 4);
		invoke.mockResolvedValue(bytes.buffer);
		const req: MenuOp = { op: 'dilate', cell_ids: [2, 5], iterations: 2 };
		const result = await runOp(7, req);
		expect(invoke).toHaveBeenCalledWith('editor_run_op', { handle: 7, req });
		expect(result.meta.label).toBe('Dilate 2 px (all cells)');
		expect(result.meta.resync).toBe(true);
		expect(result.patches).toEqual([]);
	});

	it('rejects with the engine error kind', async () => {
		invoke.mockRejectedValue({ kind: 'ViewOnly', message: 'this mask cannot be edited' });
		await expect(runOp(7, { op: 'smooth' })).rejects.toMatchObject({ kind: 'ViewOnly' });
	});
});

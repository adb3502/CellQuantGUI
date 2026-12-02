import { beforeEach, describe, expect, it, vi } from 'vitest';

const { invoke, desktop } = vi.hoisted(() => ({ invoke: vi.fn(), desktop: { on: true } }));
vi.mock('@tauri-apps/api/core', () => ({ invoke }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn(async () => () => {}) }));
vi.mock('$api/base', () => ({ isDesktop: () => desktop.on }));

import { closeAll, openImage, runOp, undoRecovery } from './core';
import type { MenuOp } from './protocol';

const req = (session_id: string, base_name = 'img1') => ({ session_id, condition: 'c1', base_name, kind: 'cell' as const, preview: false });

function deferred<T>() {
	let resolve!: (v: T) => void;
	const promise = new Promise<T>((r) => (resolve = r));
	return { promise, resolve };
}

/**
 * A fake Rust host: its open stores by handle, with their session. The flush
 * can be held open (`hold`) so the canvas can reopen meanwhile.
 */
function fakeHost(hold?: Promise<unknown>) {
	const stores = new Map<number, string>();
	let next = 1;
	const calls: string[] = [];
	invoke.mockImplementation(async (cmd: string, args: { req?: { session_id: string }; sessionId?: string; handle?: number }) => {
		calls.push(cmd);
		switch (cmd) {
			case 'editor_open':
				stores.set(next, args.req!.session_id);
				return { handle: next++ };
			case 'editor_flush_all':
				await hold;
				return { saved: 1, failed: [] };
			case 'editor_close_session':
				for (const [h, s] of stores) if (s === args.sessionId) stores.delete(h);
				return undefined;
			case 'editor_close_all':
				stores.clear();
				return undefined;
		}
	});
	return { stores, calls };
}

beforeEach(() => {
	invoke.mockReset();
	desktop.on = true;
});

describe('closeAll (the session changed)', () => {
	it('saves every store first, then gives up exactly the old session’s stores', async () => {
		const host = fakeHost();
		await openImage(req('old'));
		await openImage(req('old', 'img2'));
		const other = await openImage(req('other'));
		expect(await closeAll('old')).toEqual({ saved: 1, failed: [] });
		expect(host.calls.slice(3)).toEqual(['editor_flush_all', 'editor_close_session']);
		expect(invoke).toHaveBeenLastCalledWith('editor_close_session', { sessionId: 'old' });
		expect([...host.stores.keys()]).toEqual([other.handle]);
	});

	it('a store the canvas reopens under the new session during the flush stays open', async () => {
		const flush = deferred<void>();
		const host = fakeHost(flush.promise);
		await openImage(req('old'));
		const closing = closeAll('old');
		// The canvas reopens the same image under the new session while the save runs.
		const reopened = await openImage(req('new'));
		flush.resolve();
		await closing;
		expect([...host.stores.keys()]).toEqual([reopened.handle]);
		expect(host.calls).not.toContain('editor_close_all');
	});

	it('gives the session up even when saving fails (their journals keep the edits)', async () => {
		const calls: string[] = [];
		invoke.mockImplementation(async (cmd: string) => {
			calls.push(cmd);
			if (cmd === 'editor_flush_all') throw { kind: 'EngineUnavailable', message: 'down' };
		});
		await expect(closeAll('old')).rejects.toMatchObject({ kind: 'EngineUnavailable' });
		expect(calls).toEqual(['editor_flush_all', 'editor_close_session']);
	});

	it('does nothing in the browser', async () => {
		desktop.on = false;
		expect(await closeAll('old')).toEqual({ saved: 0, failed: [] });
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

describe('undoRecovery', () => {
	it('asks Rust to take the recovered edits back', async () => {
		invoke.mockResolvedValue(3);
		expect(await undoRecovery(5)).toBe(3);
		expect(invoke).toHaveBeenCalledWith('editor_undo_recovery', { handle: 5 });
	});
});

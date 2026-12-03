import { beforeEach, describe, expect, it, vi } from 'vitest';

const { invoke, desktop } = vi.hoisted(() => ({ invoke: vi.fn(), desktop: { on: true } }));
vi.mock('@tauri-apps/api/core', () => ({ invoke }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn(async () => () => {}) }));
vi.mock('$api/base', () => ({ isDesktop: () => desktop.on }));

import { closeAll } from './core';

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

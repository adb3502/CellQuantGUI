import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { closeHandler, destroyMock, askMock } = vi.hoisted(() => ({
	askMock: vi.fn(),
	closeHandler: { current: null as null | ((e: { preventDefault: () => void }) => Promise<void>) },
	destroyMock: vi.fn()
}));

vi.mock('@tauri-apps/plugin-dialog', () => ({ open: vi.fn(), ask: askMock }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));
vi.mock('@tauri-apps/api/webview', () => ({ getCurrentWebview: () => ({}) }));
vi.mock('@tauri-apps/api/window', () => ({
	getCurrentWindow: () => ({
		onCloseRequested: async (h: typeof closeHandler.current) => {
			closeHandler.current = h;
			return () => {};
		},
		destroy: destroyMock
	})
}));

import { EXIT_CLEANUP_TIMEOUT_MS, onExitRequested } from './desktop';

const flush = () => new Promise((r) => setTimeout(r, 0));

describe('onExitRequested', () => {
	beforeEach(() => {
		closeHandler.current = null;
		destroyMock.mockReset();
		askMock.mockReset();
		(window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ = {};
	});
	afterEach(() => {
		vi.useRealTimers();
		delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
	});

	it('lets the window close untouched when there is nothing to clean up', async () => {
		const cleanup = vi.fn();
		onExitRequested({ pending: () => false, cleanup });
		await flush();
		const preventDefault = vi.fn();
		await closeHandler.current!({ preventDefault });
		expect(preventDefault).not.toHaveBeenCalled();
		expect(cleanup).not.toHaveBeenCalled();
		expect(destroyMock).not.toHaveBeenCalled();
	});

	it('cleans up, then closes the window', async () => {
		const order: string[] = [];
		const cleanup = vi.fn(async () => void order.push('cleanup'));
		destroyMock.mockImplementation(async () => void order.push('destroy'));
		onExitRequested({ pending: () => true, cleanup });
		await flush();
		const preventDefault = vi.fn();
		await closeHandler.current!({ preventDefault });
		expect(preventDefault).toHaveBeenCalled();
		expect(order).toEqual(['cleanup', 'destroy']);
	});

	it('closes anyway when cleanup hangs (engine down), after about a second', async () => {
		vi.useFakeTimers();
		onExitRequested({ pending: () => true, cleanup: () => new Promise(() => {}) });
		await vi.advanceTimersByTimeAsync(0);
		const closing = closeHandler.current!({ preventDefault: vi.fn() });
		await vi.advanceTimersByTimeAsync(EXIT_CLEANUP_TIMEOUT_MS - 1);
		expect(destroyMock).not.toHaveBeenCalled();
		await vi.advanceTimersByTimeAsync(2);
		await closing;
		expect(destroyMock).toHaveBeenCalledTimes(1);
	});

	it('closes anyway when cleanup throws', async () => {
		onExitRequested({ pending: () => true, cleanup: async () => { throw new Error('409'); } });
		await flush();
		await closeHandler.current!({ preventDefault: vi.fn() });
		expect(destroyMock).toHaveBeenCalledTimes(1);
	});

	describe('when a job is still running (409 from the engine)', () => {
		const busy = async () => {
			throw Object.assign(new Error('tasks'), { status: 409 });
		};

		it('asks, and closes only when the person says yes', async () => {
			askMock.mockResolvedValue(true);
			onExitRequested({ pending: () => true, cleanup: busy });
			await flush();
			await closeHandler.current!({ preventDefault: vi.fn() });
			expect(askMock).toHaveBeenCalledWith('A job is still running. Close anyway?', expect.anything());
			expect(destroyMock).toHaveBeenCalledTimes(1);
		});

		it('keeps the window open when the person says no', async () => {
			askMock.mockResolvedValue(false);
			onExitRequested({ pending: () => true, cleanup: busy });
			await flush();
			await closeHandler.current!({ preventDefault: vi.fn() });
			expect(destroyMock).not.toHaveBeenCalled();
		});

		it('does not time out the question', async () => {
			vi.useFakeTimers();
			let answer!: (v: boolean) => void;
			askMock.mockReturnValue(new Promise<boolean>((r) => (answer = r)));
			onExitRequested({ pending: () => true, cleanup: busy });
			await vi.advanceTimersByTimeAsync(0);
			const closing = closeHandler.current!({ preventDefault: vi.fn() });
			await vi.advanceTimersByTimeAsync(EXIT_CLEANUP_TIMEOUT_MS * 5);
			expect(destroyMock).not.toHaveBeenCalled();
			answer(true);
			await closing;
			expect(destroyMock).toHaveBeenCalledTimes(1);
		});

		it('never asks when nothing is running', async () => {
			onExitRequested({ pending: () => true, cleanup: async () => {} });
			await flush();
			await closeHandler.current!({ preventDefault: vi.fn() });
			expect(askMock).not.toHaveBeenCalled();
			expect(destroyMock).toHaveBeenCalledTimes(1);
		});
	});

	it('is inert in browser dev', async () => {
		delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
		onExitRequested({ pending: () => true, cleanup: vi.fn() });
		await flush();
		expect(closeHandler.current).toBeNull();
	});
});

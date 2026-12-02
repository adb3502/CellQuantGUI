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

import { EDITOR_FLUSH_TIMEOUT_MS, EXIT_CLEANUP_TIMEOUT_MS, onExitRequested } from './desktop';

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

	describe('with the editor holding unsaved edits', () => {
		it('close with unsaved edits but no session still flushes', async () => {
			const order: string[] = [];
			let unsaved = true;
			const session: string | null = null;
			const flushEdits = vi.fn(async () => {
				order.push('flush');
				unsaved = false;
			});
			const cleanup = vi.fn(async () => void order.push('cleanup'));
			destroyMock.mockImplementation(async () => void order.push('destroy'));
			// As +layout.svelte: a session to release, or edits to save.
			onExitRequested({ pending: () => session !== null || unsaved, flush: flushEdits, cleanup });
			await flush();
			const preventDefault = vi.fn();
			await closeHandler.current!({ preventDefault });
			expect(preventDefault).toHaveBeenCalled();
			expect(order).toEqual(['flush', 'cleanup', 'destroy']);
		});

		it('flush that hangs is abandoned after 3 s and the window closes', async () => {
			vi.useFakeTimers();
			expect(EDITOR_FLUSH_TIMEOUT_MS).toBe(3000);
			const cleanup = vi.fn(async () => {});
			onExitRequested({ pending: () => true, flush: () => new Promise(() => {}), cleanup });
			await vi.advanceTimersByTimeAsync(0);
			const closing = closeHandler.current!({ preventDefault: vi.fn() });
			await vi.advanceTimersByTimeAsync(EDITOR_FLUSH_TIMEOUT_MS - 1);
			expect(cleanup).not.toHaveBeenCalled();
			expect(destroyMock).not.toHaveBeenCalled();
			await vi.advanceTimersByTimeAsync(2);
			await closing;
			expect(cleanup).toHaveBeenCalledTimes(1);
			expect(destroyMock).toHaveBeenCalledTimes(1);
		});

		it('a hanging flush and a hanging cleanup hold the window 4 s at most', async () => {
			vi.useFakeTimers();
			const hang = () => new Promise(() => {});
			onExitRequested({ pending: () => true, flush: hang, cleanup: hang });
			await vi.advanceTimersByTimeAsync(0);
			const closing = closeHandler.current!({ preventDefault: vi.fn() });
			await vi.advanceTimersByTimeAsync(EDITOR_FLUSH_TIMEOUT_MS + EXIT_CLEANUP_TIMEOUT_MS - 1);
			expect(destroyMock).not.toHaveBeenCalled();
			await vi.advanceTimersByTimeAsync(2);
			await closing;
			expect(destroyMock).toHaveBeenCalledTimes(1);
		});

		it('a flush that fails still releases and closes', async () => {
			const cleanup = vi.fn(async () => {});
			const failing = async () => {
				throw new Error('engine down');
			};
			onExitRequested({ pending: () => true, flush: failing, cleanup });
			await flush();
			await closeHandler.current!({ preventDefault: vi.fn() });
			expect(cleanup).toHaveBeenCalledTimes(1);
			expect(destroyMock).toHaveBeenCalledTimes(1);
		});

		// The flush runs while the experiment is still open (saving needs it);
		// releasing the experiment is what reports a running job. The person's
		// answer still decides, with no time limit, before the window closes.
		it('running job confirmation still comes after the flush and before the window closes', async () => {
			const order: string[] = [];
			askMock.mockImplementation(async () => {
				order.push('ask');
				return false;
			});
			const flushEdits = vi.fn(async () => void order.push('flush'));
			const busy = async () => {
				order.push('cleanup');
				throw Object.assign(new Error('tasks'), { status: 409 });
			};
			onExitRequested({ pending: () => true, flush: flushEdits, cleanup: busy });
			await flush();
			await closeHandler.current!({ preventDefault: vi.fn() });
			expect(order).toEqual(['flush', 'cleanup', 'ask']);
			expect(destroyMock).not.toHaveBeenCalled(); // "Keep working"

			askMock.mockImplementation(async () => true);
			await closeHandler.current!({ preventDefault: vi.fn() });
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

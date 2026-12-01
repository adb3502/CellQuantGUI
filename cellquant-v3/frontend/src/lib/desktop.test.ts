import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { openMock, invokeMock, dragHandler, unlistenMock } = vi.hoisted(() => ({
	openMock: vi.fn(),
	invokeMock: vi.fn(),
	dragHandler: { current: null as null | ((e: { payload: unknown }) => void) },
	unlistenMock: vi.fn()
}));

vi.mock('@tauri-apps/plugin-dialog', () => ({ open: openMock }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: invokeMock }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));
vi.mock('@tauri-apps/api/webview', () => ({
	getCurrentWebview: () => ({
		onDragDropEvent: async (h: (e: { payload: unknown }) => void) => {
			dragHandler.current = h;
			return unlistenMock;
		}
	})
}));

import { onFolderDropped, parentFolder, PATH_LOOKUP_TIMEOUT_MS, pickFile, pickFolder } from './desktop';

const asDesktop = () => {
	(window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ = {};
};
const flush = () => new Promise((r) => setTimeout(r, 0));
const emit = (payload: unknown) => dragHandler.current?.({ payload });

describe('desktop dialogs', () => {
	beforeEach(() => {
		openMock.mockReset();
		invokeMock.mockReset();
		unlistenMock.mockReset();
		dragHandler.current = null;
		asDesktop();
	});
	afterEach(() => {
		delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
	});

	it('pickFolder returns the chosen path', async () => {
		const chosen = 'C:\\Users\\Saini Lab\\β-gal plate 1';
		openMock.mockResolvedValue(chosen);
		expect(await pickFolder({ title: 'Pick' })).toBe(chosen);
		expect(openMock).toHaveBeenCalledWith(
			expect.objectContaining({ directory: true, multiple: false, title: 'Pick' })
		);
	});

	it('pickFolder returns null on cancel', async () => {
		openMock.mockResolvedValue(null);
		expect(await pickFolder()).toBeNull();
	});

	it('pickFile passes filters and returns the path', async () => {
		openMock.mockResolvedValue('D:\\neg ctrl\\bg.tif');
		const filters = [{ name: 'Images', extensions: ['tif', 'tiff'] }];
		expect(await pickFile({ filters })).toBe('D:\\neg ctrl\\bg.tif');
		expect(openMock).toHaveBeenCalledWith(
			expect.objectContaining({ directory: false, multiple: false, filters })
		);
	});

	it('in browser dev the pickers do nothing and never prompt', async () => {
		delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
		const prompt = vi.spyOn(window, 'prompt').mockReturnValue('x');
		expect(await pickFolder()).toBeNull();
		expect(await pickFile({})).toBeNull();
		expect(openMock).not.toHaveBeenCalled();
		expect(prompt).not.toHaveBeenCalled();
	});

	it('parentFolder handles both separators and drive roots', () => {
		expect(parentFolder('D:\\data\\run 1\\img.tif')).toBe('D:\\data\\run 1');
		expect(parentFolder('/data/run 1/img.tif')).toBe('/data/run 1');
		expect(parentFolder('C:\\img.tif')).toBe('C:\\');
	});

	it('dropped file resolves to its parent folder', async () => {
		invokeMock.mockResolvedValue('file');
		const handler = vi.fn();
		onFolderDropped(handler);
		await flush();
		emit({ type: 'drop', paths: ['D:\\data\\run 1\\img.tif'], position: { x: 0, y: 0 } });
		await flush();
		expect(invokeMock).toHaveBeenCalledWith('path_kind', { path: 'D:\\data\\run 1\\img.tif' });
		expect(handler).toHaveBeenCalledExactlyOnceWith('D:\\data\\run 1');
	});

	it('a dropped folder is passed through unchanged', async () => {
		invokeMock.mockResolvedValue('dir');
		const handler = vi.fn();
		onFolderDropped(handler);
		await flush();
		emit({ type: 'drop', paths: ['D:\\test dataset', 'D:\\other'], position: { x: 0, y: 0 } });
		await flush();
		expect(handler).toHaveBeenCalledExactlyOnceWith('D:\\test dataset');
	});

	it('a dropped path that does not exist is ignored', async () => {
		invokeMock.mockResolvedValue('missing');
		const handler = vi.fn();
		onFolderDropped(handler);
		await flush();
		emit({ type: 'drop', paths: ['D:\\gone'], position: { x: 0, y: 0 } });
		await flush();
		expect(handler).not.toHaveBeenCalled();
	});

	it('drop handler ignores hover events but reports them', async () => {
		const handler = vi.fn();
		const onHover = vi.fn();
		onFolderDropped(handler, { onHover });
		await flush();
		emit({ type: 'enter', paths: ['D:\\x'], position: { x: 0, y: 0 } });
		emit({ type: 'over', position: { x: 1, y: 1 } });
		emit({ type: 'leave' });
		await flush();
		expect(handler).not.toHaveBeenCalled();
		expect(invokeMock).not.toHaveBeenCalled();
		expect(onHover.mock.calls.map((c) => c[0])).toEqual([true, false]);
	});

	it('hover ends when the drop happens', async () => {
		invokeMock.mockResolvedValue('dir');
		const onHover = vi.fn();
		onFolderDropped(vi.fn(), { onHover });
		await flush();
		emit({ type: 'enter', paths: ['D:\\x'], position: { x: 0, y: 0 } });
		emit({ type: 'drop', paths: ['D:\\x'], position: { x: 0, y: 0 } });
		await flush();
		expect(onHover.mock.calls.map((c) => c[0])).toEqual([true, false]);
	});

	it('a path lookup that hangs is abandoned after the timeout and reported as unreachable', async () => {
		vi.useFakeTimers();
		try {
			invokeMock.mockReturnValue(new Promise(() => {}));
			const handler = vi.fn();
			const onUnreachable = vi.fn();
			onFolderDropped(handler, { onUnreachable });
			await vi.advanceTimersByTimeAsync(0);
			emit({ type: 'drop', paths: ['\\\\deadserver\\share\\run 1'], position: { x: 0, y: 0 } });
			await vi.advanceTimersByTimeAsync(PATH_LOOKUP_TIMEOUT_MS - 1);
			expect(onUnreachable).not.toHaveBeenCalled();
			await vi.advanceTimersByTimeAsync(2);
			expect(onUnreachable).toHaveBeenCalledTimes(1);
			expect(handler).not.toHaveBeenCalled();
		} finally {
			vi.useRealTimers();
		}
	});

	it('the returned function stops listening, even if called before the listener is ready', async () => {
		const stop = onFolderDropped(vi.fn());
		stop();
		await flush();
		expect(unlistenMock).toHaveBeenCalledTimes(1);
	});

	it('in browser dev, onFolderDropped is inert', () => {
		delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
		const stop = onFolderDropped(vi.fn());
		expect(dragHandler.current).toBeNull();
		expect(() => stop()).not.toThrow();
	});
});

import { flushSync, mount, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { OpenInfo } from '$lib/editor/protocol';

const core = vi.hoisted(() => ({
	openImage: vi.fn(),
	fetchTiles: vi.fn(),
	getCells: vi.fn(),
	pickExact: vi.fn(),
	idsInRect: vi.fn(),
	closeImage: vi.fn(),
	memStats: vi.fn(),
	onCellsReady: vi.fn()
}));
vi.mock('$lib/editor/core', () => core);

// jsdom has no WebGL: a renderer that draws nothing.
vi.mock('$lib/editor/renderer', async (original) => {
	const actual = await original<typeof import('$lib/editor/renderer')>();
	class FakeRenderer {
		supported = true;
		contextLost = false;
		lastDrawComplete = false;
		setTileSource() {}
		onContextRestored() {}
		setImage() {}
		setDisplay() {}
		setHover() {}
		setIndexState() {}
		upload() {}
		draw() {}
		capture() {
			return { width: 0, height: 0, rgba: new Uint8Array(0) };
		}
		rendererName() {
			return 'fake';
		}
		destroy() {}
	}
	return { ...actual, EditorRenderer: FakeRenderer };
});

import EditorCanvas from './EditorCanvas.svelte';
import { editor } from '$lib/editor/state';
import { get } from 'svelte/store';

const info = (handle: number): OpenInfo => ({
	handle,
	width: 400,
	height: 300,
	tile: 512,
	levels: 1,
	channels: [{ name: 'w1', dtype: 'u16', display_min: 0, display_max: 10, plane_min: 0, plane_max: 20 }],
	editable: true,
	view_only_reason: null,
	available_kinds: ['cell'],
	kind: 'cell',
	preview: false,
	cells_ready: false,
	recovered_edits: 0,
	journal_notice: null
});

const settle = async () => {
	for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0));
	flushSync();
};

function deferred<T>() {
	let resolve!: (v: T) => void;
	const promise = new Promise<T>((r) => (resolve = r));
	return { promise, resolve };
}

let target: HTMLElement;
const props = { sessionId: 's1', condition: 'cond A', baseName: 'img1' };

beforeEach(() => {
	for (const f of Object.values(core)) f.mockReset();
	core.fetchTiles.mockResolvedValue({ tiles: [], newIndices: [] });
	core.getCells.mockResolvedValue({ ready: false, max_id: 0, cells: [], error: null });
	core.closeImage.mockResolvedValue(undefined);
	core.onCellsReady.mockResolvedValue(() => {});
	vi.stubGlobal(
		'ResizeObserver',
		class {
			observe() {}
			disconnect() {}
		}
	);
	vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => setTimeout(() => cb(0), 0));
	// The canvas host is 400x300 CSS pixels at a device pixel ratio of 1.
	vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(400);
	vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(300);
	target = document.createElement('div');
	document.body.append(target);
});

afterEach(() => {
	vi.unstubAllGlobals();
	vi.restoreAllMocks();
	target.remove();
});

describe('EditorCanvas', () => {
	it('closes the store of an open that lands after the canvas is gone', async () => {
		const pending = deferred<OpenInfo>();
		core.openImage.mockReturnValue(pending.promise);
		const app = mount(EditorCanvas, { target, props });
		await settle();
		expect(core.openImage).toHaveBeenCalledTimes(1);
		unmount(app);
		pending.resolve(info(9));
		await settle();
		expect(core.closeImage).toHaveBeenCalledWith(9);
	});

	it('maps the pointer by the canvas backing size and reports a failed click once', async () => {
		core.openImage.mockResolvedValue(info(3));
		core.pickExact.mockRejectedValue({ kind: 'Conflict', message: 'the mask file changed on disk' });
		const app = mount(EditorCanvas, { target, props });
		await settle();
		const canvas = target.querySelector('canvas')!;
		expect([canvas.width, canvas.height]).toEqual([400, 300]); // fit: zoom 1, centre (200, 150)
		// Now shown at half its CSS size, on a 150 % monitor: one CSS pixel is two canvas pixels.
		vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 10, top: 20, width: 200, height: 150 } as DOMRect);
		Object.defineProperty(window, 'devicePixelRatio', { value: 1.5, configurable: true });
		try {
			for (let i = 0; i < 2; i++) {
				canvas.dispatchEvent(new MouseEvent('pointerdown', { button: 0, clientX: 60, clientY: 45, bubbles: true }));
				canvas.dispatchEvent(new MouseEvent('pointerup', { button: 0, clientX: 60, clientY: 45, bubbles: true }));
				await settle();
			}
		} finally {
			Object.defineProperty(window, 'devicePixelRatio', { value: 1, configurable: true });
		}
		// (60 - 10) · 2 = 100, (45 - 20) · 2 = 50 in canvas pixels = image pixels at zoom 1.
		expect(core.pickExact).toHaveBeenCalledWith(3, 100, 50);
		const errors = target.querySelectorAll('.canvas-error');
		expect(errors).toHaveLength(1);
		expect(errors[0].textContent).toContain('The mask file changed on disk');
		expect(get(editor).selection.size).toBe(0);
		unmount(app);
		expect(core.closeImage).toHaveBeenCalledWith(3);
	});
});

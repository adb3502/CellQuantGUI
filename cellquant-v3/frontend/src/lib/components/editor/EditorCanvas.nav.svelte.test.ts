/**
 * The canvas moving from image to image (Task 9): the image left behind is
 * saved and closed, the new one opens as a full store, inherits the display
 * settings, starts from what its preview fetched, and the navigation keys are
 * left to the page.
 */
import { flushSync, mount, unmount } from 'svelte';
import { get } from 'svelte/store';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { OpenInfo, Tile } from '$lib/editor/protocol';

const core = vi.hoisted(() => ({
	openImage: vi.fn(),
	fetchTiles: vi.fn(),
	getCells: vi.fn(),
	pickExact: vi.fn(),
	idsInRect: vi.fn(),
	closeImage: vi.fn(),
	memStats: vi.fn(),
	onCellsReady: vi.fn(),
	onPyramidProgress: vi.fn(),
	onJournalEvent: vi.fn(),
	edit: vi.fn(),
	undo: vi.fn(),
	redo: vi.fn(),
	endStroke: vi.fn(),
	save: vi.fn(),
	onSaveEvent: vi.fn(async () => () => {})
}));
vi.mock('$lib/editor/core', () => core);

const uploaded = vi.hoisted(() => [] as string[]);
vi.mock('$lib/editor/renderer', async (original) => {
	const actual = await original<typeof import('$lib/editor/renderer')>();
	class FakeRenderer {
		supported = true;
		contextLost = false;
		lastDrawComplete = true;
		setTileSource() {}
		onContextRestored() {}
		setImage() {}
		setDisplay() {}
		setHover() {}
		setIndexState() {}
		upload(t: Tile) {
			uploaded.push(`${t.layer}:${t.level}`);
		}
		patch() {}
		has() {
			return false;
		}
		dropLabels() {}
		forget() {}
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
import { editor, idToIndex, tileCache } from '$lib/editor/state';
import { tileKey } from '$lib/editor/tilecache';
import { openKey, Preloader } from '$lib/editor/nav';
import { levelFor } from '$lib/editor/viewport';
import { select } from '$lib/editor/state';

const info = (handle: number, over: Partial<OpenInfo> = {}): OpenInfo => ({
	handle,
	width: 400,
	height: 300,
	tile: 512,
	levels: 1,
	channels: [
		{ name: 'w1', dtype: 'u16', display_min: 0, display_max: 10, plane_min: 0, plane_max: 20, ready_from: 0 },
		{ name: 'w2', dtype: 'u16', display_min: 0, display_max: 10, plane_min: 0, plane_max: 20, ready_from: 0 }
	],
	editable: true,
	view_only_reason: null,
	available_kinds: ['cell'],
	kind: 'cell',
	preview: false,
	cells_ready: false,
	recovered_edits: 0,
	journal_notice: null,
	...over
});

const settle = async () => {
	for (let i = 0; i < 8; i++) await new Promise((r) => setTimeout(r, 0));
	flushSync();
};

let target: HTMLElement;

beforeEach(() => {
	for (const f of Object.values(core)) f.mockReset();
	uploaded.length = 0;
	core.fetchTiles.mockResolvedValue({ tiles: [], newIndices: [] });
	core.getCells.mockResolvedValue({ ready: false, max_id: 0, cells: [], error: null });
	core.closeImage.mockResolvedValue(undefined);
	core.save.mockResolvedValue(null);
	core.onCellsReady.mockResolvedValue(() => {});
	core.onPyramidProgress.mockResolvedValue(() => {});
	core.onJournalEvent.mockResolvedValue(() => {});
	vi.stubGlobal(
		'ResizeObserver',
		class {
			observe() {}
			disconnect() {}
		}
	);
	vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => setTimeout(() => cb(0), 0));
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

describe('EditorCanvas navigation', () => {
	it('leaving an image saves it (not awaited) and closes it; the next opens as a full store with the same display', async () => {
		const props = $state({ sessionId: 's 1', condition: 'c', baseName: 'img1', onready: vi.fn() });
		core.openImage.mockResolvedValueOnce(info(1)).mockResolvedValueOnce(info(2));
		const app = mount(EditorCanvas, { target, props });
		await settle();
		expect(props.onready).toHaveBeenCalledTimes(1);
		editor.update((s) => ({
			...s,
			display: { ...s.display!, maskMode: 'fill', channels: s.display!.channels.map((c, i) => ({ ...c, visible: i === 1 })) }
		}));

		props.baseName = 'img2';
		await settle();
		expect(core.save).toHaveBeenCalledWith(1);
		expect(core.closeImage).toHaveBeenCalledWith(1);
		expect(core.save.mock.invocationCallOrder[0]).toBeLessThan(core.closeImage.mock.invocationCallOrder[0]);
		expect(core.openImage.mock.calls[1][0]).toMatchObject({ base_name: 'img2', preview: false });
		const d = get(editor).display!;
		expect(d.maskMode).toBe('fill');
		expect(d.channels.map((c) => c.visible)).toEqual([false, true]);
		expect(props.onready).toHaveBeenCalledTimes(2);
		unmount(app);
	});

	it('a view-only image left behind is not saved', async () => {
		const props = $state({ sessionId: 's', condition: 'c', baseName: 'img1' });
		core.openImage
			.mockResolvedValueOnce(info(1, { editable: false, view_only_reason: 'read-only' }))
			.mockResolvedValueOnce(info(2));
		const app = mount(EditorCanvas, { target, props });
		await settle();
		props.baseName = 'img2';
		await settle();
		expect(core.save).not.toHaveBeenCalled();
		expect(core.closeImage).toHaveBeenCalledWith(1);
		unmount(app);
	});

	it('an image whose preview was preloaded starts from its tiles and index pairs', async () => {
		const label: Tile = { layer: 0, level: 0, tx: 0, ty: 0, w: 1, h: 1, apron: 1, data: new Uint32Array(9).fill(1) };
		const chan: Tile = { layer: 1, level: 0, tx: 0, ty: 0, w: 1, h: 1, apron: 0, data: new Uint16Array(1) };
		core.openImage.mockResolvedValueOnce(info(7, { preview: true, editable: false }));
		core.fetchTiles.mockResolvedValueOnce({ tiles: [label, chan], newIndices: [[1, 42]] });
		const p = new Preloader();
		p.update([{ condition: 'c', base: 'img2' }], {
			sessionId: 's',
			kind: 'cell',
			view: { width: 400, height: 300 },
			display: null,
			info: null,
			currentHandle: () => null
		});
		await settle();
		const key = openKey({ session_id: 's', condition: 'c', base_name: 'img2', kind: 'cell' });
		await p.adopt(key);

		core.openImage.mockResolvedValueOnce(info(7)); // Rust upgrades the same store in place
		const app = mount(EditorCanvas, { target, props: { sessionId: 's', condition: 'c', baseName: 'img2' } });
		await settle();
		expect(core.openImage.mock.calls.at(-1)![0]).toMatchObject({ base_name: 'img2', preview: false });
		expect(tileCache.has(tileKey(0, 0, 0, 0))).toBe(true);
		expect(tileCache.has(tileKey(1, 0, 0, 0))).toBe(true);
		expect(idToIndex.get(42)).toBe(1);
		expect(uploaded).toEqual(expect.arrayContaining(['0:0', '1:0']));
		unmount(app);
	});

	it('Tab and the navigation keys are left to the page', async () => {
		core.openImage.mockResolvedValue(info(3));
		const app = mount(EditorCanvas, { target, props: { sessionId: 's', condition: 'c', baseName: 'img1' } });
		await settle();
		const canvas = target.querySelector('canvas')!;
		for (const init of [{ key: 'Tab' }, { key: ']' }, { key: 'ArrowDown' }, { key: '[', ctrlKey: true }]) {
			const e = new KeyboardEvent('keydown', { ...init, bubbles: true, cancelable: true });
			canvas.dispatchEvent(e);
			expect(e.defaultPrevented, JSON.stringify(init)).toBe(false);
		}
		unmount(app);
	});

	it('centreOn moves the view to the cell without any IPC', async () => {
		core.openImage.mockResolvedValue({ ...info(3), width: 4000, height: 3000 });
		let canvas!: { centreOn: (b: [number, number, number, number]) => void };
		const app = mount(EditorCanvas, { target, props: { sessionId: 's', condition: 'c', baseName: 'img1' } });
		canvas = app as unknown as typeof canvas;
		await settle();
		const before = core.pickExact.mock.calls.length + core.getCells.mock.calls.length + core.idsInRect.mock.calls.length;
		canvas.centreOn([1000, 1000, 1040, 1030]);
		const v = get(editor).viewport!;
		expect([v.cx, v.cy]).toEqual([1020, 1015]);
		// No pick, cell read or rect query: only the frame's tile fetches follow, as for a pan.
		expect(core.pickExact.mock.calls.length + core.getCells.mock.calls.length + core.idsInRect.mock.calls.length).toBe(before);
		unmount(app);
	});

	const press = (init: KeyboardEventInit) => {
		const e = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init });
		window.dispatchEvent(e);
		return e;
	};
	// A move carries the left button held (`buttons: 1`), as a drag does: a move with no button
	// pressed ends the stroke (the lost-press rule from the editor fix round).
	const pointer = (canvas: HTMLCanvasElement, type: string, x: number, y: number) =>
		canvas.dispatchEvent(
			new MouseEvent(type, { button: 0, buttons: type === 'pointermove' ? 1 : 0, clientX: x, clientY: y, bubbles: true })
		);
	const noResult = () => ({
		meta: { edit_id: 0, label: '', changed: [], removed: [], new_indices: [], max_id: 0, dirty: false, coarse_invalid: [], message: null },
		patches: []
	});

	it('Esc: first cancels the polygon, then ends cell stepping (the page), then clears the selection', async () => {
		core.openImage.mockResolvedValue(info(21));
		core.edit.mockResolvedValue(noResult());
		let stepping = true;
		const onescape = vi.fn(() => {
			const was = stepping;
			stepping = false;
			return was;
		});
		const app = mount(EditorCanvas, { target, props: { sessionId: 's', condition: 'c', baseName: 'img1', onescape } });
		await settle();
		const canvas = target.querySelector('canvas')! as HTMLCanvasElement & { busy?: () => boolean };
		vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300 } as DOMRect);
		const api = app as unknown as { busy: () => boolean };
		select(5, false);
		press({ key: 'd', code: 'KeyD' });
		pointer(canvas, 'pointerdown', 10, 10);
		pointer(canvas, 'pointerup', 10, 10);
		await settle();
		expect(api.busy()).toBe(true); // an unfinished polygon
		press({ key: 'Escape', code: 'Escape' });
		await settle();
		expect(api.busy()).toBe(false);
		expect(onescape).not.toHaveBeenCalled();
		expect(get(editor).selection.has(5)).toBe(true);
		expect(press({ key: 'Escape', code: 'Escape' }).defaultPrevented).toBe(true);
		expect(onescape).toHaveBeenCalledTimes(1);
		expect(get(editor).selection.has(5)).toBe(true); // stepping ended; the selection stays
		press({ key: 'Escape', code: 'Escape' });
		expect(get(editor).selection.size).toBe(0);
		unmount(app);
	});

	it('busy while a brush stroke is held, not after it is released', async () => {
		core.openImage.mockResolvedValue(info(22));
		core.edit.mockResolvedValue(noResult());
		core.endStroke.mockResolvedValue(undefined);
		const app = mount(EditorCanvas, { target, props: { sessionId: 's', condition: 'c', baseName: 'img1' } });
		await settle();
		const canvas = target.querySelector('canvas')!;
		vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300 } as DOMRect);
		const api = app as unknown as { busy: () => boolean; settle: () => Promise<void> };
		press({ key: 'b', code: 'KeyB' });
		pointer(canvas, 'pointerdown', 100, 50);
		pointer(canvas, 'pointermove', 120, 50);
		expect(api.busy()).toBe(true);
		pointer(canvas, 'pointerup', 120, 50);
		expect(api.busy()).toBe(false);
		await api.settle();
		expect(core.endStroke).toHaveBeenCalled(); // settle waited for the stroke to end in Rust
		unmount(app);
	});

	it('opens landing out of order: only the latest is shown, the overtaken one is closed', async () => {
		const props = $state({ sessionId: 's', condition: 'c', baseName: 'a' });
		const opens: { resolve: (i: OpenInfo) => void }[] = [];
		core.openImage.mockImplementation(() => new Promise<OpenInfo>((resolve) => opens.push({ resolve })));
		const app = mount(EditorCanvas, { target, props });
		await settle();
		props.baseName = 'b';
		await settle();
		props.baseName = 'c2';
		await settle();
		expect(opens).toHaveLength(3);
		opens[2].resolve(info(33)); // c2 first
		await settle();
		opens[0].resolve(info(31)); // then a, then b, long overtaken
		opens[1].resolve(info(32));
		await settle();
		expect(get(editor).handle).toBe(33);
		const closed = core.closeImage.mock.calls.map(([h]) => h);
		expect(closed).toEqual(expect.arrayContaining([31, 32]));
		expect(closed).not.toContain(33);
		unmount(app);
	});

	for (const dpr of [1.25, 1.5]) {
		it(`at ${dpr * 100} % display scaling a preview fetches the level the canvas draws at fit`, async () => {
			Object.defineProperty(window, 'devicePixelRatio', { value: dpr, configurable: true });
			try {
				const big = { width: 3000, height: 2000, levels: 4 };
				core.openImage.mockResolvedValue(info(41, big));
				const app = mount(EditorCanvas, { target, props: { sessionId: 's', condition: 'c', baseName: 'img1' } });
				await settle();
				const view = get(editor).viewport!;
				expect(view.width).toBe(Math.round(400 * dpr)); // device pixels
				const drawn = levelFor(view.zoom, big.levels);
				core.openImage.mockResolvedValueOnce(info(42, { ...big, preview: true }));
				core.fetchTiles.mockClear();
				const p = new Preloader();
				p.update([{ condition: 'c', base: 'img2' }], {
					sessionId: 's',
					kind: 'cell',
					view: { width: view.width, height: view.height },
					display: get(editor).display,
					info: get(editor).info,
					currentHandle: () => 41
				});
				await settle();
				const [, reqs] = core.fetchTiles.mock.calls.find(([h]) => h === 42)!;
				const levels = new Set((reqs as { level: number }[]).map((r) => r.level));
				expect(levels).toEqual(new Set([drawn, big.levels - 1]));
				unmount(app);
			} finally {
				Object.defineProperty(window, 'devicePixelRatio', { value: 1, configurable: true });
			}
		});
	}
});

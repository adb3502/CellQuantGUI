import { flushSync, mount, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { OpenInfo } from '$lib/editor/protocol';

const { patchSpy, patchLevelSpy, dropLabelsSpy } = vi.hoisted(() => ({
	patchSpy: vi.fn(),
	patchLevelSpy: vi.fn(),
	dropLabelsSpy: vi.fn()
}));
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
	runOp: vi.fn(),
	importRois: vi.fn(),
	previewImport: vi.fn(),
	openInFiji: vi.fn(),
	endStroke: vi.fn(),
	save: vi.fn(),
	onSaveEvent: vi.fn(async () => () => {})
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
		patch(p: unknown) {
			patchSpy(p);
		}
		patchLevel(level: number, p: unknown) {
			patchLevelSpy(level, p);
		}
		has() {
			return false;
		}
		dropLabels() {
			dropLabelsSpy();
		}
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
import { editor, saveStates, select, tileCache } from '$lib/editor/state';
import { journalNotices } from '$lib/editor/recovery';
import { tileKey } from '$lib/editor/tilecache';
import { toasts } from '$stores/toast';
import { get } from 'svelte/store';
import type { EditResult, Tile, TileBatch } from '$lib/editor/protocol';

const info = (handle: number): OpenInfo => ({
	handle,
	width: 400,
	height: 300,
	tile: 512,
	levels: 1,
	channels: [{ name: 'w1', dtype: 'u16', display_min: 0, display_max: 10, plane_min: 0, plane_max: 20, ready_from: 0 }],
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
	patchSpy.mockReset();
	dropLabelsSpy.mockReset();
	core.fetchTiles.mockResolvedValue({ tiles: [], newIndices: [] });
	core.getCells.mockResolvedValue({ ready: false, max_id: 0, cells: [], error: null });
	core.closeImage.mockResolvedValue(undefined);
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
	it('recovered edits are announced with a toast; the notice is the editor page’s, not the canvas’s', async () => {
		toasts.set([]);
		journalNotices.set(new Map());
		const notice = 'Unsaved edits made by alice on 2026-12-01 10:00 could not be applied because the mask has changed since. They were kept in D:/p q/.edits/x.cqj.orphaned-20261202-101500.';
		core.openImage.mockResolvedValue({ ...info(4), recovered_edits: 3, journal_notice: notice });
		const app = mount(EditorCanvas, { target, props });
		await settle();
		expect(get(toasts).map((t) => t.message)).toContain('Recovered 3 unsaved edit(s) on cond A/img1');
		expect(target.querySelector('[data-testid="journal-notice"]')).toBeNull();
		expect(core.onJournalEvent).not.toHaveBeenCalled();
		// What JournalNotice shows was recorded for this handle.
		expect(get(journalNotices).get(4)).toMatchObject({ recovered: 3, canUndo: true, notice });
		unmount(app);
	});

	it('nothing is announced when nothing was recovered, nor for a preview', async () => {
		toasts.set([]);
		core.openImage.mockResolvedValue(info(5));
		let app = mount(EditorCanvas, { target, props });
		await settle();
		expect(get(toasts)).toEqual([]);
		expect(target.querySelector('[data-testid="journal-notice"]')).toBeNull();
		unmount(app);
		core.openImage.mockResolvedValue({ ...info(6), preview: true, editable: false, recovered_edits: 2, journal_notice: 'x' });
		app = mount(EditorCanvas, { target, props });
		await settle();
		expect(get(toasts)).toEqual([]);
		expect(target.querySelector('[data-testid="journal-notice"]')).toBeNull();
		unmount(app);
	});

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
		await settle(); // closed once its queued edits are through
		expect(core.closeImage).toHaveBeenCalledWith(3);
	});

	const press = (init: KeyboardEventInit) => window.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, ...init }));

	it('Ctrl+S saves the open image now; a view-only mask has nothing to save', async () => {
		core.openImage.mockResolvedValue(info(6));
		core.save.mockResolvedValue({ state: 'saved', saved_at: 'now', fingerprint: null });
		const app = mount(EditorCanvas, { target, props });
		await settle();
		press({ key: 's', code: 'KeyS', ctrlKey: true });
		await settle();
		expect(core.save).toHaveBeenCalledWith(6);
		unmount(app);

		core.save.mockReset();
		core.openImage.mockResolvedValue({ ...info(7), editable: false, view_only_reason: 'the output folder cannot be written' });
		const viewOnly = mount(EditorCanvas, { target, props });
		await settle();
		press({ key: 's', code: 'KeyS', ctrlKey: true });
		await settle();
		expect(core.save).not.toHaveBeenCalled();
		unmount(viewOnly);
	});

	it('K and Shift+K ask the page for the next and previous mask kind, also on a view-only mask', async () => {
		core.openImage.mockResolvedValue({ ...info(6), editable: false, view_only_reason: 'tracked time-lapse masks cannot be edited' });
		const steps: number[] = [];
		const app = mount(EditorCanvas, { target, props: { ...props, onKindStep: (d: 1 | -1) => steps.push(d) } });
		await settle();
		press({ key: 'k', code: 'KeyK' });
		press({ key: 'K', code: 'KeyK', shiftKey: true });
		await settle();
		expect(steps).toEqual([1, -1]);
		unmount(app);
	});

	it('after a discard the labels and the cell list are fetched again', async () => {
		core.openImage.mockResolvedValue(info(8));
		const app = mount(EditorCanvas, { target, props });
		await settle();
		const cellsCalls = core.getCells.mock.calls.length;
		(app as unknown as { reloadLabels: () => void }).reloadLabels();
		await settle();
		expect(dropLabelsSpy).toHaveBeenCalled();
		expect(core.getCells.mock.calls.length).toBe(cellsCalls + 1);
		unmount(app);
	});

	// A move carries the left button held (`buttons: 1`) unless told otherwise, as a drag does.
	const pointer = (canvas: HTMLCanvasElement, type: string, x: number, y: number, init: MouseEventInit = {}) =>
		canvas.dispatchEvent(
			new MouseEvent(type, { button: 0, buttons: type === 'pointermove' ? 1 : 0, clientX: x, clientY: y, bubbles: true, ...init })
		);
	const noResult = (): EditResult => ({
		meta: { edit_id: 0, label: '', changed: [], removed: [], new_indices: [], max_id: 0, dirty: false, coarse_invalid: [], message: null },
		patches: []
	});

	it('B picks the brush: a drag is one stroke, previewed before Rust answers and ended on release', async () => {
		core.openImage.mockResolvedValue(info(11));
		const first = deferred<EditResult>();
		core.edit.mockReturnValueOnce(first.promise).mockResolvedValue(noResult());
		core.endStroke.mockResolvedValue(undefined);
		const app = mount(EditorCanvas, { target, props });
		await settle();
		const canvas = target.querySelector('canvas')!;
		vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300 } as DOMRect);
		press({ key: 'b', code: 'KeyB' });
		expect(get(editor).tool).toBe('brush');
		pointer(canvas, 'pointerdown', 100, 50, { altKey: true });
		pointer(canvas, 'pointermove', 110, 52);
		pointer(canvas, 'pointermove', 120, 54);
		await settle();
		// Drawn locally while the first segment is still in Rust; only one request in flight.
		const overlay = target.querySelector('[data-testid="tool-overlay"]');
		expect(overlay?.getAttribute('data-kind')).toBe('brush');
		expect(overlay?.querySelector('.trail')).not.toBeNull();
		expect(core.edit).toHaveBeenCalledTimes(1);
		const op = core.edit.mock.calls[0][1];
		// Image pixel centres are at whole numbers: screen x 100 at zoom 1 is pixel 99.5's centre.
		expect(op).toMatchObject({ op: 'brush', points: [[99.5, 49.5]], radius: 8, label: null, erase: false, overwrite: true });
		pointer(canvas, 'pointerup', 120, 54);
		first.resolve(noResult());
		await settle();
		const ops = core.edit.mock.calls.map((c) => c[1]);
		expect(ops).toHaveLength(2);
		expect(ops[1].points).toEqual([[99.5, 49.5], [109.5, 51.5], [119.5, 53.5]]);
		expect(new Set(ops.map((o) => o.stroke_id)).size).toBe(1);
		expect(core.endStroke).toHaveBeenCalledWith(11, op.stroke_id);
		// ] grows the brush while it is in hand; B again puts it down.
		press({ key: ']', code: 'BracketRight' });
		expect(get(editor).brushRadius).toBe(9);
		press({ key: 'b', code: 'KeyB' });
		expect(get(editor).tool).toBe('select');
		unmount(app);
	});

	it('leaving the editor mid-stroke: the stroke’s tail and queued edits reach Rust before the image is closed', async () => {
		// Final review M-ED3: the close went first, so a clean store could be removed under them.
		core.openImage.mockResolvedValue(info(12));
		const first = deferred<EditResult>();
		core.edit.mockReturnValueOnce(first.promise).mockResolvedValue(noResult());
		core.endStroke.mockResolvedValue(undefined);
		const app = mount(EditorCanvas, { target, props });
		await settle();
		const canvas = target.querySelector('canvas')!;
		vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300 } as DOMRect);
		press({ key: 'b', code: 'KeyB' });
		pointer(canvas, 'pointerdown', 100, 50);
		pointer(canvas, 'pointermove', 110, 52);
		pointer(canvas, 'pointermove', 120, 54);
		await settle();
		expect(core.edit).toHaveBeenCalledTimes(1);
		unmount(app); // another workspace, mid-stroke, the first segment still in Rust
		await settle();
		expect(core.closeImage).not.toHaveBeenCalled();
		first.resolve(noResult());
		await settle();
		const ops = core.edit.mock.calls.map((c) => c[1]);
		expect(core.edit.mock.calls.every((c) => c[0] === 12)).toBe(true);
		expect(ops).toHaveLength(2);
		expect(ops[1].points).toEqual([[99.5, 49.5], [109.5, 51.5], [119.5, 53.5]]);
		expect(core.endStroke).toHaveBeenCalledWith(12, ops[0].stroke_id);
		expect(core.closeImage).toHaveBeenCalledWith(12);
		const closedAt = core.closeImage.mock.invocationCallOrder[0];
		expect(Math.max(...core.edit.mock.invocationCallOrder, ...core.endStroke.mock.invocationCallOrder)).toBeLessThan(closedAt);
	});

	it('an edit that fails after the editor was left is still said', async () => {
		toasts.set([]);
		core.openImage.mockResolvedValue(info(13));
		let refuse!: (e: unknown) => void;
		core.edit.mockReturnValueOnce(new Promise<EditResult>((_, reject) => (refuse = reject)));
		core.endStroke.mockResolvedValue(undefined);
		const app = mount(EditorCanvas, { target, props });
		await settle();
		const canvas = target.querySelector('canvas')!;
		vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300 } as DOMRect);
		if (get(editor).tool !== 'brush') press({ key: 'b', code: 'KeyB' }); // B toggles; an earlier test may leave it in hand
		pointer(canvas, 'pointerdown', 100, 50);
		await settle();
		expect(core.edit).toHaveBeenCalledTimes(1);
		unmount(app);
		refuse({ kind: 'Io', message: 'disk full' });
		await settle();
		expect(get(toasts).some((t) => t.message.includes('disk full'))).toBe(true);
		expect(core.closeImage).toHaveBeenCalledWith(13);
	});

	describe('a brush stroke whose press is lost ends there, its end sent once, and nothing paints on hover', () => {
		const exits: [string, (canvas: HTMLCanvasElement) => void][] = [
			['lostpointercapture', (c) => c.dispatchEvent(new MouseEvent('lostpointercapture', { bubbles: true }))],
			['pointercancel', (c) => c.dispatchEvent(new MouseEvent('pointercancel', { bubbles: true }))],
			['a move with no button pressed', (c) => pointer(c, 'pointermove', 130, 60, { buttons: 0 })],
			['window blur', () => window.dispatchEvent(new Event('blur'))],
			[
				'the window hidden',
				() => {
					vi.spyOn(document, 'hidden', 'get').mockReturnValue(true);
					document.dispatchEvent(new Event('visibilitychange'));
				}
			]
		];
		for (const [how, exit] of exits) {
			it(how, async () => {
				core.openImage.mockResolvedValue(info(21));
				core.edit.mockResolvedValue(noResult());
				core.endStroke.mockResolvedValue(undefined);
				const app = mount(EditorCanvas, { target, props });
				await settle();
				const canvas = target.querySelector('canvas')!;
				vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300 } as DOMRect);
				editor.update((s) => ({ ...s, tool: 'brush' }));
				flushSync();
				pointer(canvas, 'pointerdown', 100, 50);
				pointer(canvas, 'pointermove', 110, 52);
				await settle();
				exit(canvas);
				await settle();
				const sent = core.edit.mock.calls.length;
				// The pointer hovers on, the button up (Alt+Tab mid-drag): nothing more is painted.
				for (let x = 140; x < 200; x += 10) pointer(canvas, 'pointermove', x, 60, { buttons: 0, altKey: true });
				pointer(canvas, 'pointerup', 200, 60);
				await settle();
				expect(core.edit.mock.calls.length).toBe(sent);
				expect(core.endStroke).toHaveBeenCalledTimes(1);
				const ids = new Set(core.edit.mock.calls.map((c) => c[1].stroke_id));
				expect([...ids]).toEqual([core.endStroke.mock.calls[0][1]]);
				unmount(app);
			});
		}

		it('moves of another pointer are not the stroke', async () => {
			core.openImage.mockResolvedValue(info(22));
			core.edit.mockResolvedValue(noResult());
			core.endStroke.mockResolvedValue(undefined);
			const app = mount(EditorCanvas, { target, props });
			await settle();
			const canvas = target.querySelector('canvas')!;
			vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300 } as DOMRect);
			editor.update((s) => ({ ...s, tool: 'brush' }));
			flushSync();
			const withId = (type: string, x: number, id: number) => {
				const e = new MouseEvent(type, { button: 0, buttons: 1, clientX: x, clientY: 50, bubbles: true });
				Object.defineProperty(e, 'pointerId', { value: id });
				canvas.dispatchEvent(e);
			};
			withId('pointerdown', 100, 1);
			withId('pointermove', 300, 2);
			withId('pointerup', 110, 1);
			await settle();
			const points = core.edit.mock.calls.flatMap((c) => c[1].points as number[][]);
			expect(points.every(([x]) => x < 200)).toBe(true);
			expect(core.endStroke).toHaveBeenCalledTimes(1);
			unmount(app);
		});

		it('a stroke whose end fails says so', async () => {
			toasts.set([]);
			core.openImage.mockResolvedValue(info(23));
			core.edit.mockResolvedValue(noResult());
			core.endStroke.mockRejectedValue({ kind: 'Io', message: 'The stroke is applied but not yet protected against a crash: disk' });
			const app = mount(EditorCanvas, { target, props });
			await settle();
			const canvas = target.querySelector('canvas')!;
			vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300 } as DOMRect);
			editor.update((s) => ({ ...s, tool: 'brush' }));
			flushSync();
			pointer(canvas, 'pointerdown', 100, 50);
			pointer(canvas, 'pointerup', 100, 50);
			await settle();
			expect(get(toasts).some((t) => t.message.includes('not yet protected against a crash'))).toBe(true);
			unmount(app);
		});
	});

	it('a store in a save conflict refuses the tools and edit keys, saying why once', async () => {
		toasts.set([]);
		core.openImage.mockResolvedValue(info(24));
		const app = mount(EditorCanvas, { target, props });
		await settle();
		saveStates.set(new Map([[24, { handle: 24, state: 'conflict', message: 'changed', saved_at: null }]]));
		const canvas = target.querySelector('canvas')!;
		vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300 } as DOMRect);
		editor.update((s) => ({ ...s, tool: 'brush' }));
		flushSync();
		pointer(canvas, 'pointerdown', 100, 50);
		pointer(canvas, 'pointerup', 100, 50);
		select(0, false);
		press({ key: 'z', code: 'KeyZ', ctrlKey: true });
		await settle();
		expect(core.edit).not.toHaveBeenCalled();
		expect(core.undo).not.toHaveBeenCalled();
		const said = get(toasts).map((t) => t.message);
		expect(said).toEqual(['The mask was changed outside the editor: choose Keep my edits or Discard before editing it further']);
		saveStates.set(new Map());
		editor.update((s) => ({ ...s, tool: 'select' }));
		unmount(app);
	});

	it('ImageJ actions go through the edit gate: in a save conflict or while an operation runs, no import, RoiSet or Fiji', async () => {
		toasts.set([]);
		core.openImage.mockResolvedValue(info(25));
		const app = mount(EditorCanvas, { target, props });
		await settle();
		const api = app as unknown as {
			previewImport: (p: string, m: 'replace' | 'add') => Promise<unknown>;
			importRois: (token: number) => void;
			writeRoisetNow: () => Promise<void>;
			openInFiji: () => Promise<void>;
		};
		saveStates.set(new Map([[25, { handle: 25, state: 'conflict', message: 'changed', saved_at: null }]]));
		expect(await api.previewImport('C:\\from fiji\\RoiSet.zip', 'add')).toBeNull();
		api.importRois(7);
		await api.writeRoisetNow();
		await api.openInFiji();
		await settle();
		expect(core.importRois).not.toHaveBeenCalled();
		expect(core.previewImport).not.toHaveBeenCalled();
		expect(core.save).not.toHaveBeenCalled();
		expect(core.openInFiji).not.toHaveBeenCalled();
		expect(get(toasts).map((t) => t.message)).toEqual([
			'The mask was changed outside the editor: choose Keep my edits or Discard before editing it further'
		]);
		saveStates.set(new Map());
		toasts.set([]);
		editor.update((s) => ({ ...s, opRunning: 'dilate' }));
		expect(await api.previewImport('C:\\from fiji\\RoiSet.zip', 'add')).toBeNull();
		api.importRois(7);
		await api.writeRoisetNow();
		await api.openInFiji();
		await settle();
		expect(core.importRois).not.toHaveBeenCalled();
		expect(core.previewImport).not.toHaveBeenCalled();
		expect(core.save).not.toHaveBeenCalled();
		expect(core.openInFiji).not.toHaveBeenCalled();
		expect(get(toasts).map((t) => t.message)).toContain('A mask operation is still running on this image');
		editor.update((s) => ({ ...s, opRunning: null }));
		unmount(app);
	});

	it('D draws a cell from clicked points and Enter closes it; Esc cancels', async () => {
		core.openImage.mockResolvedValue(info(12));
		core.edit.mockResolvedValue(noResult());
		const app = mount(EditorCanvas, { target, props });
		await settle();
		const canvas = target.querySelector('canvas')!;
		vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300 } as DOMRect);
		press({ key: 'd', code: 'KeyD' });
		for (const [x, y] of [[10, 10], [60, 10], [60, 60]]) {
			pointer(canvas, 'pointerdown', x, y);
			pointer(canvas, 'pointerup', x, y);
			await new Promise((r) => setTimeout(r, 600)); // not a double-click
		}
		await settle();
		expect(target.querySelector('[data-testid="tool-overlay"]')?.getAttribute('data-kind')).toBe('polygon');
		press({ key: 'Enter', code: 'Enter' });
		await settle();
		expect(core.edit).toHaveBeenCalledWith(12, { op: 'add_polygon', points: [[9.5, 9.5], [59.5, 9.5], [59.5, 59.5]] });
		expect(target.querySelector('[data-testid="tool-overlay"]')).toBeNull();
		pointer(canvas, 'pointerdown', 100, 100);
		pointer(canvas, 'pointerup', 100, 100);
		press({ key: 'Escape', code: 'Escape' });
		press({ key: 'Enter', code: 'Enter' });
		await settle();
		expect(core.edit).toHaveBeenCalledTimes(1);
		unmount(app);
	}, 10_000);

	it('a view-only mask refuses the drawing tools with one toast and no IPC', async () => {
		toasts.set([]);
		core.openImage.mockResolvedValue({ ...info(13), editable: false, view_only_reason: 'the output folder cannot be written' });
		const app = mount(EditorCanvas, { target, props });
		await settle();
		const canvas = target.querySelector('canvas')!;
		vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300 } as DOMRect);
		for (const k of ['b', 'w', 'd']) {
			press({ key: k, code: `Key${k.toUpperCase()}` });
			pointer(canvas, 'pointerdown', 100, 50);
			pointer(canvas, 'pointerup', 100, 50);
		}
		await settle();
		expect(get(toasts).map((t) => t.message)).toEqual(['This mask is view-only — the output folder cannot be written']);
		expect(core.edit).not.toHaveBeenCalled();
		expect(core.endStroke).not.toHaveBeenCalled();
		unmount(app);
	});

	it('a view-only mask refuses edit shortcuts with one toast and no IPC', async () => {
		toasts.set([]);
		core.openImage.mockResolvedValue({ ...info(4), editable: false, view_only_reason: 'the output folder cannot be written' });
		const app = mount(EditorCanvas, { target, props });
		await settle();
		select(0, false);
		press({ key: 'Delete', code: 'Delete' });
		press({ key: 'z', code: 'KeyZ', ctrlKey: true });
		await settle();
		expect(get(toasts).map((t) => t.message)).toEqual(['This mask is view-only — the output folder cannot be written']);
		expect(core.edit).not.toHaveBeenCalled();
		expect(core.undo).not.toHaveBeenCalled();
		unmount(app);
	});

	it('Del deletes the selection in Rust; a label tile read before the edit is dropped and fetched again', async () => {
		core.openImage.mockResolvedValue(info(5));
		core.getCells.mockResolvedValue({
			ready: true,
			max_id: 8,
			cells: [{ id: 8, index: 1, area: 4, bbox: [0, 0, 2, 2] }],
			error: null
		});
		const first = deferred<TileBatch>();
		core.fetchTiles.mockReturnValueOnce(first.promise);
		const result: EditResult = {
			meta: {
				edit_id: 1,
				label: 'Delete cell 8',
				changed: [],
				removed: [8],
				new_indices: [],
				max_id: 0,
				dirty: true,
				coarse_invalid: [],
				message: null
			},
			patches: [{ tx: 0, ty: 0, x: 1, y: 1, w: 2, h: 2, data: new Uint32Array(4) }]
		};
		core.edit.mockResolvedValue(result);
		const app = mount(EditorCanvas, { target, props });
		await settle();
		expect(core.fetchTiles).toHaveBeenCalled();
		select(8, false);
		press({ key: 'Delete', code: 'Delete' });
		await settle();
		expect(core.edit).toHaveBeenCalledWith(5, { op: 'delete', ids: [8] });
		expect(get(editor).selection.size).toBe(0);
		expect(get(editor).cells?.cells).toEqual([]);

		// The batch asked for before the edit lands now, with the old labels.
		const stale: Tile = { layer: 0, level: 0, tx: 0, ty: 0, w: 400, h: 300, apron: 1, data: new Uint32Array(402 * 302).fill(1) };
		const channel: Tile = { layer: 1, level: 0, tx: 0, ty: 0, w: 400, h: 300, apron: 0, data: new Uint16Array(400 * 300) };
		const calls = core.fetchTiles.mock.calls.length;
		first.resolve({ tiles: [stale, channel], newIndices: [] });
		await settle();
		expect(tileCache.has(tileKey(0, 0, 0, 0))).toBe(false);
		expect(tileCache.has(tileKey(1, 0, 0, 0))).toBe(true);
		const again = core.fetchTiles.mock.calls.slice(calls).flatMap(([, reqs]) => reqs as { layer: number }[]);
		expect(again.some((r) => r.layer === 0)).toBe(true);
		unmount(app);
	});

	function deleteResult(over: Partial<EditResult['meta']> = {}): EditResult {
		return {
			meta: {
				edit_id: 1,
				label: 'Delete cell 8',
				changed: [],
				removed: [8],
				new_indices: [],
				max_id: 0,
				dirty: true,
				coarse_invalid: [],
				message: null,
				...over
			},
			patches: [{ tx: 0, ty: 0, x: 1, y: 1, w: 1, h: 1, data: new Uint32Array(1) }]
		};
	}

	async function openWithCell(levels = 1) {
		core.openImage.mockResolvedValue({ ...info(6), levels });
		core.getCells.mockResolvedValue({ ready: true, max_id: 8, cells: [{ id: 8, index: 1, area: 1, bbox: [0, 0, 1, 1] }], error: null });
		const app = mount(EditorCanvas, { target, props });
		await settle();
		select(8, false);
		return app;
	}

	it('the coarse tiles an edit made stale are patched from its level-0 patches, with no fetch', async () => {
		const app = await openWithCell(2);
		const coarse: Tile = { layer: 0, level: 1, tx: 0, ty: 0, w: 200, h: 150, apron: 1, data: new Uint32Array(202 * 152).fill(1) };
		tileCache.put(tileKey(0, 1, 0, 0), coarse);
		patchLevelSpy.mockReset();
		const fetched = core.fetchTiles.mock.calls.length;
		core.edit.mockResolvedValue(deleteResult({ coarse_invalid: [[1, 0, 0]] }));
		press({ key: 'Delete', code: 'Delete' });
		await settle();
		expect(patchSpy).toHaveBeenCalledTimes(1);
		// Level-0 own pixel (0, 0) is level-1 pixel (0, 0): apron (1, 1) of coarse tile (0, 0).
		expect(patchLevelSpy).toHaveBeenCalledTimes(1);
		const [level, p] = patchLevelSpy.mock.calls[0];
		expect(level).toBe(1);
		expect(p).toMatchObject({ tx: 0, ty: 0, x: 1, y: 1, w: 1, h: 1 });
		const asked = core.fetchTiles.mock.calls.slice(fetched).flatMap(([, reqs]) => reqs as { layer: number; level: number }[]);
		expect(asked.some((r) => r.layer === 0 && r.level === 1)).toBe(false); // kept, not refetched
		expect(tileCache.peek(tileKey(0, 1, 0, 0))).toBe(coarse);
		unmount(app);
	});

	it('when applying a result fails, the labels are fetched again from Rust', async () => {
		toasts.set([]);
		const app = await openWithCell();
		tileCache.put(tileKey(0, 0, 0, 0), { layer: 0, level: 0, tx: 0, ty: 0, w: 400, h: 300, apron: 1, data: new Uint32Array(402 * 302) });
		patchSpy.mockImplementation(() => {
			throw new Error('texture upload failed');
		});
		core.edit.mockResolvedValue(deleteResult());
		const cellsCalls = core.getCells.mock.calls.length;
		const fetchCalls = core.fetchTiles.mock.calls.length;
		press({ key: 'Delete', code: 'Delete' });
		await settle();
		expect(dropLabelsSpy).toHaveBeenCalled();
		expect(core.getCells.mock.calls.length).toBe(cellsCalls + 1);
		const again = core.fetchTiles.mock.calls.slice(fetchCalls).flatMap(([, reqs]) => reqs as { layer: number }[]);
		expect(again.some((r) => r.layer === 0)).toBe(true);
		expect(get(toasts).some((t) => t.message.includes('texture upload failed'))).toBe(true);
		unmount(app);
	});
	describe('Mask-menu operations', () => {
		const op = { op: 'dilate', cell_ids: [], iterations: 2 } as const;
		const run = (app: unknown, req = op) => (app as { runMaskOp: (r: typeof op) => void }).runMaskOp(req);
		const opResult = (over: Partial<EditResult['meta']> = {}, patches: EditResult['patches'] = []): EditResult => ({
			meta: {
				edit_id: 4,
				label: 'Dilate 2 px (all cells)',
				changed: [{ id: 8, index: 1, area: 9, bbox: [0, 0, 3, 3] }],
				removed: [],
				new_indices: [],
				max_id: 8,
				dirty: true,
				coarse_invalid: [],
				message: null,
				...over
			},
			patches
		});

		it('runs in Rust on the whole image, switches the other edits off until it is done, then applies its result', async () => {
			toasts.set([]);
			const app = await openWithCell();
			const pending = deferred<EditResult>();
			core.runOp.mockReturnValue(pending.promise);
			run(app);
			await settle();
			expect(core.runOp).toHaveBeenCalledWith(6, op);
			expect(get(editor).opRunning).toBe('dilate');
			// Editing is refused meanwhile, with a plain message and no IPC.
			press({ key: 'Delete', code: 'Delete' });
			await settle();
			expect(core.edit).not.toHaveBeenCalled();
			expect(get(toasts).map((t) => t.message)).toContain('A mask operation is still running on this image');
			// A second operation is refused too.
			run(app);
			await settle();
			expect(core.runOp).toHaveBeenCalledTimes(1);
			// Panning and zooming are not.
			const canvas = target.querySelector('canvas')!;
			canvas.dispatchEvent(new WheelEvent('wheel', { deltaY: -100, bubbles: true, cancelable: true }));

			pending.resolve(opResult({}, [{ tx: 0, ty: 0, x: 1, y: 1, w: 1, h: 1, data: new Uint32Array(1) }]));
			await settle();
			expect(get(editor).opRunning).toBeNull();
			expect(patchSpy).toHaveBeenCalledTimes(1);
			expect(get(editor).cells?.cells.map((c) => c.area)).toEqual([9]);
			expect(get(toasts).map((t) => t.message)).toContain('Dilate 2 px (all cells)');
			unmount(app);
		});

		it('a result too large for patches refetches every label tile and the cell list', async () => {
			const app = await openWithCell();
			tileCache.put(tileKey(0, 0, 0, 0), { layer: 0, level: 0, tx: 0, ty: 0, w: 400, h: 300, apron: 1, data: new Uint32Array(402 * 302) });
			core.runOp.mockResolvedValue(opResult({ resync: true, coarse_invalid: [[1, 0, 0]] }));
			const cellsCalls = core.getCells.mock.calls.length;
			const fetched = core.fetchTiles.mock.calls.length;
			run(app);
			await settle();
			expect(patchSpy).not.toHaveBeenCalled();
			expect(dropLabelsSpy).toHaveBeenCalled();
			expect(tileCache.has(tileKey(0, 0, 0, 0))).toBe(false);
			expect(core.getCells.mock.calls.length).toBe(cellsCalls + 1);
			// No time spent fetching the coarse tiles one by one first: everything is refetched as frames need it.
			const asked = core.fetchTiles.mock.calls.slice(fetched).flatMap(([, reqs]) => reqs as { layer: number; level: number }[]);
			expect(asked.every((r) => r.layer !== 0 || r.level === 0)).toBe(true);
			expect(get(editor).opRunning).toBeNull();
			unmount(app);
		});

		it('an operation that changes nothing says so, and an engine error is reported and releases the image', async () => {
			toasts.set([]);
			const app = await openWithCell();
			core.runOp.mockResolvedValueOnce(opResult({ edit_id: 0, label: '', changed: [], message: 'Fill holes changed nothing' }));
			run(app);
			await settle();
			expect(get(toasts).map((t) => t.message)).toEqual(['Fill holes changed nothing']);
			expect(patchSpy).not.toHaveBeenCalled();
			expect(get(editor).opRunning).toBeNull();

			core.runOp.mockRejectedValueOnce({ kind: 'EngineUnavailable', message: 'the engine did not answer' });
			run(app);
			await settle();
			expect(get(toasts).map((t) => t.message)).toContain('Could not run the operation: the analysis engine is not running.');
			expect(get(editor).opRunning).toBeNull();
			// The image takes edits again.
			core.edit.mockResolvedValue(deleteResult());
			press({ key: 'Delete', code: 'Delete' });
			await settle();
			expect(core.edit).toHaveBeenCalledTimes(1);
			unmount(app);
		});

		it('a view-only mask refuses it without IPC', async () => {
			toasts.set([]);
			core.openImage.mockResolvedValue({ ...info(7), editable: false, view_only_reason: 'the output folder cannot be written' });
			const app = mount(EditorCanvas, { target, props });
			await settle();
			run(app);
			await settle();
			expect(core.runOp).not.toHaveBeenCalled();
			expect(get(editor).opRunning).toBeNull();
			unmount(app);
		});
	});

	it('opens a large image on its coarse levels, asks for finer channel tiles as they land, and says how far it is', async () => {
		let progress: ((e: import('$lib/editor/protocol').PyramidEvent) => void) | null = null;
		core.onPyramidProgress.mockImplementation(async (cb: typeof progress) => {
			progress = cb;
			return () => {};
		});
		const big: OpenInfo = {
			...info(21),
			width: 1300,
			height: 700,
			levels: 3,
			channels: [{ name: 'w1', dtype: 'u16', display_min: 0, display_max: 10, plane_min: 0, plane_max: 20, ready_from: 2 }]
		};
		core.openImage.mockResolvedValue(big);
		// Every tile asked for arrives (tiny), so the view moves on to the next ones.
		core.fetchTiles.mockImplementation(async (_h: number, reqs: { layer: number; level: number; tx: number; ty: number }[]) => ({
			tiles: reqs.map((r) => ({ ...r, w: 1, h: 1, apron: r.layer === 0 ? 1 : 0, data: r.layer === 0 ? new Uint32Array(9) : new Uint16Array(1) })),
			newIndices: []
		}));
		const app = mount(EditorCanvas, { target, props });
		await settle();
		await new Promise((r) => setTimeout(r, 200)); // past the fit's zoom settling: the view's own level
		await settle();
		const asked = () => core.fetchTiles.mock.calls.flatMap((c) => c[1] as { layer: number; level: number }[]);
		expect(asked().some((r) => r.layer === 0 && r.level < 2)).toBe(true);
		expect(asked().filter((r) => r.layer === 1).every((r) => r.level === 2)).toBe(true);
		expect(get(editor).preparing).toBe(0);

		progress!({ handle: 21, ready_from: [2], percent: 40, complete: false, error: null });
		await settle();
		expect(get(editor).preparing).toBe(40);
		core.fetchTiles.mockClear();
		progress!({ handle: 99, ready_from: [0], percent: 100, complete: true, error: null }); // another store's
		progress!({ handle: 21, ready_from: [0], percent: 100, complete: true, error: null });
		await settle();
		await new Promise((r) => setTimeout(r, 50));
		await settle();
		expect(get(editor).preparing).toBeNull();
		expect(asked().some((r) => r.layer === 1 && r.level < 2)).toBe(true);
		unmount(app);
	});

	it('a pyramid event that lands before the open answers is applied when it does', async () => {
		let progress: ((e: import('$lib/editor/protocol').PyramidEvent) => void) | null = null;
		core.onPyramidProgress.mockImplementation(async (cb: typeof progress) => {
			progress = cb;
			return () => {};
		});
		const pending = deferred<OpenInfo>();
		core.openImage.mockReturnValue(pending.promise);
		const app = mount(EditorCanvas, { target, props });
		await settle();
		progress!({ handle: 31, ready_from: [0], percent: 100, complete: true, error: null });
		pending.resolve({
			...info(31),
			channels: [{ name: 'w1', dtype: 'u16', display_min: 0, display_max: 10, plane_min: 0, plane_max: 20, ready_from: 1 }]
		});
		await settle();
		expect(get(editor).handle).toBe(31);
		expect(get(editor).preparing).toBeNull();
		unmount(app);
	});
});




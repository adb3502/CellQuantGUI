/**
 * The editor page's navigation wiring (desktop): every way out of an image
 * goes through the guard (refused mid-drawing, notices for failing saves),
 * cell stepping is a mode with no keyboard trap, and a held `]` opens only
 * the first and the last image.
 */
import { flushSync, mount, unmount } from 'svelte';
import { get } from 'svelte/store';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { OpenInfo } from '$lib/editor/protocol';

vi.mock('$api/base', async (original) => ({
	...(await original<typeof import('$api/base')>()),
	isDesktop: () => true
}));

const core = vi.hoisted(() => ({
	openImage: vi.fn(),
	fetchTiles: vi.fn(),
	getCells: vi.fn(),
	pickExact: vi.fn(),
	idsInRect: vi.fn(),
	closeImage: vi.fn(),
	closeAll: vi.fn(),
	memStats: vi.fn(),
	onCellsReady: vi.fn(),
	onPyramidProgress: vi.fn(),
	onJournalEvent: vi.fn(),
	edit: vi.fn(),
	undo: vi.fn(),
	redo: vi.fn(),
	endStroke: vi.fn(),
	save: vi.fn(),
	resolveConflict: vi.fn(),
	onSaveEvent: vi.fn(async () => () => {})
}));
vi.mock('$lib/editor/core', () => core);

const api = vi.hoisted(() => ({ getCellFlags: vi.fn() }));
vi.mock('$api/client', async (original) => ({
	...(await original<typeof import('$api/client')>()),
	getCellFlags: api.getCellFlags
}));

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
		upload() {}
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

import Page from './+page.svelte';
import { sessionId } from '$stores/session';
import { conditions, selectedCondition } from '$stores/experiment';
import { toasts } from '$stores/toast';
import { editor, recordSaveEvent, saveStates } from '$lib/editor/state';
import { BUSY_TEXT, OPERATING_TEXT, STEPPING_OFF, STEPPING_ON } from '$lib/editor/nav-guard';

const cond = (name: string, bases: string[]) => ({
	name,
	path: `C:/d/${name}`,
	n_image_sets: bases.length,
	image_sets: bases.map((b) => ({ base_name: b, channels: { w1: `${b}_w1.tif` } }))
});

let handles = 0;
const info = (preview: boolean): OpenInfo => ({
	handle: ++handles,
	width: 400,
	height: 300,
	tile: 512,
	levels: 1,
	channels: [{ name: 'w1', dtype: 'u16', display_min: 0, display_max: 10, plane_min: 0, plane_max: 20, ready_from: 0 }],
	editable: !preview,
	view_only_reason: null,
	available_kinds: ['cell'],
	kind: 'cell',
	preview,
	cells_ready: true,
	recovered_edits: 0,
	journal_notice: null
});

const CELLS = {
	ready: true,
	max_id: 3,
	cells: [1, 2, 3].map((id) => ({ id, index: id, area: 10 * id, bbox: [id * 10, 10, id * 10 + 5, 15] })),
	error: null
};

const settle = async (n = 10) => {
	for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0));
	flushSync();
};

let target: HTMLElement;
let app: ReturnType<typeof mount> | null = null;

beforeEach(() => {
	for (const f of Object.values(core)) f.mockReset();
	core.onSaveEvent.mockResolvedValue(() => {});
	core.openImage.mockImplementation(async (req: { preview: boolean }) => info(req.preview));
	core.fetchTiles.mockResolvedValue({ tiles: [], newIndices: [] });
	core.getCells.mockResolvedValue(CELLS);
	core.closeImage.mockResolvedValue(undefined);
	core.closeAll.mockResolvedValue({ saved: 0, failed: [] });
	core.save.mockResolvedValue(null);
	core.edit.mockResolvedValue({
		meta: { edit_id: 0, label: '', changed: [], removed: [], new_indices: [], max_id: 0, dirty: false, coarse_invalid: [], message: null },
		patches: []
	});
	core.onCellsReady.mockResolvedValue(() => {});
	core.onPyramidProgress.mockResolvedValue(() => {});
	core.onJournalEvent.mockResolvedValue(() => {});
	api.getCellFlags.mockResolvedValue({ quantified: true, stale: false, flags: {}, project_quantified: true });
	vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} });
	vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => setTimeout(() => cb(0), 0));
	vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(400);
	vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(300);
	toasts.set([]);
	saveStates.set(new Map());
	// The tool in hand outlives an image (and the page): each test starts with none.
	editor.update((s) => ({ ...s, tool: 'select' }));
	sessionId.set('s1');
	conditions.set([cond('ctrl', ['a1', 'a2', 'a3', 'a4']), cond('drug', ['b1'])]);
	selectedCondition.set('ctrl');
	target = document.createElement('div');
	document.body.append(target);
});

afterEach(() => {
	if (app) unmount(app);
	app = null;
	target.remove();
	vi.unstubAllGlobals();
	vi.restoreAllMocks();
	sessionId.set(null);
	selectedCondition.set(null);
});

const thumbs = () => [...target.querySelectorAll<HTMLButtonElement>('button.thumb-card')];
const fullOpens = () => core.openImage.mock.calls.filter(([r]) => !r.preview).map(([r]) => r.base_name);
const key = (init: KeyboardEventInit, on: EventTarget = window) => {
	const e = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init });
	on.dispatchEvent(e);
	return e;
};
const canvas = () => target.querySelector('.editor-canvas canvas') as HTMLCanvasElement;

/** Open a1, then start a polygon on it: the image is busy. */
async function openA1(busy = false) {
	app = mount(Page, { target });
	await settle();
	thumbs()[0].click();
	await settle();
	expect(get(editor).handle).not.toBeNull();
	if (busy) {
		vi.spyOn(canvas(), 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 400, height: 300 } as DOMRect);
		key({ key: 'd', code: 'KeyD' });
		canvas().dispatchEvent(new MouseEvent('pointerdown', { button: 0, clientX: 10, clientY: 10, bubbles: true }));
		canvas().dispatchEvent(new MouseEvent('pointerup', { button: 0, clientX: 10, clientY: 10, bubbles: true }));
		await settle();
	}
}

describe('editor page: leaving an image mid-drawing is refused on every path', () => {
	it('a refused step does not move where the next step starts', async () => {
		await openA1(true);
		key({ key: ']' });
		await settle();
		expect(fullOpens()).toEqual(['a1']);
		key({ key: 'Escape' }); // the polygon is cancelled: not busy any more
		key({ key: 'd', code: 'KeyD' }); // and the tool put down, so ] is image navigation
		key({ key: ']' });
		await settle();
		expect(fullOpens()).toEqual(['a1', 'a2']);
	});

	it('a thumbnail click', async () => {
		await openA1(true);
		thumbs()[1].click();
		await settle();
		expect(fullOpens()).toEqual(['a1']);
		expect(get(toasts).map((t) => t.message)).toContain(BUSY_TEXT);
		expect(target.querySelector('button.thumb-card.selected .thumb-label')?.textContent?.trim()).toBe('a1');
	});

	it('the ] key and Ctrl+] (condition)', async () => {
		await openA1(true);
		key({ key: ']' });
		key({ key: ']', ctrlKey: true });
		await settle();
		expect(fullOpens()).toEqual(['a1']);
		expect(get(selectedCondition)).toBe('ctrl');
		expect(get(toasts).map((t) => t.message)).toContain(BUSY_TEXT);
	});

	it('the condition list: the choice is put back', async () => {
		await openA1(true);
		const sel = target.querySelector('select.sidebar-select') as HTMLSelectElement;
		sel.value = 'drug';
		sel.dispatchEvent(new Event('change', { bubbles: true }));
		await settle();
		expect(get(selectedCondition)).toBe('ctrl');
		expect(sel.value).toBe('ctrl');
		expect(get(toasts).map((t) => t.message)).toContain(BUSY_TEXT);
	});

	it('the cell list: no new selection, no centring', async () => {
		await openA1(true);
		const before = get(editor).viewport;
		(target.querySelector('.cell-list [data-id="2"]') as HTMLElement).click();
		await settle();
		expect(get(editor).selection.has(2)).toBe(false);
		expect(get(editor).viewport).toEqual(before);
		expect(get(toasts).map((t) => t.message)).toContain(BUSY_TEXT);
	});
});

describe('editor page: integration of Task 8 (Mask menu) and Task 7 (brush keys) with navigation', () => {
	it('a running Mask-menu operation keeps the image: ], a thumbnail and the condition list are refused, saying why', async () => {
		await openA1();
		editor.update((s) => ({ ...s, opRunning: 'dilate' }));
		key({ key: ']' });
		await settle();
		thumbs()[1].click();
		await settle();
		const sel = target.querySelector('select.sidebar-select') as HTMLSelectElement;
		sel.value = 'drug';
		sel.dispatchEvent(new Event('change', { bubbles: true }));
		await settle();
		expect(fullOpens()).toEqual(['a1']);
		expect(get(selectedCondition)).toBe('ctrl');
		expect(get(toasts).map((t) => t.message)).toContain(OPERATING_TEXT);
		// Once it ends, the same key leaves.
		editor.update((s) => ({ ...s, opRunning: null }));
		key({ key: ']' });
		await settle();
		expect(fullOpens()).toEqual(['a1', 'a2']);
	});

	it('[ / ] size the brush while brushing (the hint bar says so) and step images otherwise', async () => {
		await openA1();
		const hints = () => (flushSync(), target.querySelector('[data-testid="canvas-hints"]') as HTMLElement);
		expect(hints().dataset.brushing).toBe('off');
		expect(hints().textContent).toContain('] / [: next / previous image');
		key({ key: 'b', code: 'KeyB' });
		await settle();
		expect(hints().dataset.brushing).toBe('on');
		expect(hints().textContent).toContain('[ / ]: brush size');
		expect(hints().textContent).toContain('PgDn / PgUp: next / previous image');
		const r0 = get(editor).brushRadius;
		key({ key: ']' });
		await settle();
		expect(get(editor).brushRadius).toBeGreaterThan(r0);
		expect(fullOpens()).toEqual(['a1']);
		key({ key: 'PageDown' });
		await settle();
		expect(fullOpens()).toEqual(['a1', 'a2']);
		key({ key: 'b', code: 'KeyB' }); // the brush put down: ] steps images again
		await settle();
		expect(hints().dataset.brushing).toBe('off');
		key({ key: ']' });
		await settle();
		expect(fullOpens()).toEqual(['a1', 'a2', 'a3']);
	});
});

describe('editor page: leaving is allowed otherwise, and says what was left unsaved', () => {
	it('a clean image: thumbnail and condition list both leave', async () => {
		await openA1();
		thumbs()[1].click();
		await settle();
		expect(fullOpens()).toEqual(['a1', 'a2']);
		const sel = target.querySelector('select.sidebar-select') as HTMLSelectElement;
		sel.value = 'drug';
		sel.dispatchEvent(new Event('change', { bubbles: true }));
		await settle();
		expect(get(selectedCondition)).toBe('drug');
		expect(target.querySelector('[data-testid="nav-notice"]')).toBeNull();
	});

	it('an image whose save is failing: left, and the status says the recovery journal keeps the edits', async () => {
		await openA1();
		const h = get(editor).handle!;
		recordSaveEvent({ handle: h, state: 'error', message: 'the mask is in use', saved_at: null });
		key({ key: ']' });
		await settle();
		expect(fullOpens()).toEqual(['a1', 'a2']);
		const notice = target.querySelector('[data-testid="nav-notice"]')?.textContent ?? '';
		expect(notice).toContain('ctrl/a1 is not saved yet (the mask is in use)');
		expect(notice).toContain('kept in the recovery journal');
		recordSaveEvent({ handle: h, state: 'saved', message: null, saved_at: 'now' });
		flushSync();
		expect(target.querySelector('[data-testid="nav-notice"]')).toBeNull();
	});

	it('a conflict: left, and the status says to open it again', async () => {
		await openA1();
		recordSaveEvent({ handle: get(editor).handle!, state: 'conflict', message: null, saved_at: null });
		key({ key: ']', ctrlKey: true });
		await settle();
		expect(get(selectedCondition)).toBe('drug');
		expect(target.querySelector('[data-testid="nav-notice"]')?.textContent).toContain('open it again to choose');
	});
});

describe('editor page: cell stepping has no keyboard trap', () => {
	it('Tab passes until a cell is selected; then it steps; Esc ends it and Tab passes again', async () => {
		await openA1();
		canvas().focus();
		const status = () => (flushSync(), target.querySelector('[data-testid="stepping-status"]')?.textContent);
		const hints = () => (flushSync(), target.querySelector('[data-testid="canvas-hints"]') as HTMLElement);
		expect(key({ key: 'Tab' }, canvas()).defaultPrevented).toBe(false);
		expect(hints().dataset.stepping).toBe('off');

		(target.querySelector('.cell-list [data-id="1"]') as HTMLElement).click();
		await settle();
		expect(key({ key: 'Tab' }, canvas()).defaultPrevented).toBe(true);
		expect([...get(editor).selection]).toEqual([2]);
		expect(status()).toBe(STEPPING_ON);
		expect(hints().dataset.stepping).toBe('on');
		expect(key({ key: 'Tab', shiftKey: true }, canvas()).defaultPrevented).toBe(true);
		expect([...get(editor).selection]).toEqual([1]);
		await settle(); // the centring lands on the next frame
		expect(get(editor).viewport).toMatchObject({ cx: 12.5, cy: 12.5 });

		// F6 is never taken.
		expect(key({ key: 'F6' }, canvas()).defaultPrevented).toBe(false);
		// Esc ends stepping (the selection stays); Tab then moves focus.
		expect(key({ key: 'Escape' }, canvas()).defaultPrevented).toBe(true);
		expect(status()).toBe(STEPPING_OFF);
		expect(get(editor).selection.size).toBe(1);
		expect(key({ key: 'Tab' }, canvas()).defaultPrevented).toBe(true); // selected: Tab starts stepping again
		key({ key: 'Escape' }, canvas());
		key({ key: 'Escape' }, canvas()); // second Esc clears the selection
		expect(get(editor).selection.size).toBe(0);
		expect(key({ key: 'Tab' }, canvas()).defaultPrevented).toBe(false);
	});

	it('Tab in the cell list leaves it; the toolbar keeps its Tab', async () => {
		await openA1();
		(target.querySelector('.cell-list [data-id="1"]') as HTMLElement).click();
		await settle();
		const list = target.querySelector('.cell-list [role="listbox"]') as HTMLElement;
		expect(key({ key: 'Tab' }, list).defaultPrevented).toBe(false);
		expect(key({ key: 'ArrowDown' }, list).defaultPrevented).toBe(true);
		expect([...get(editor).selection]).toEqual([2]);
		const button = target.querySelector('.editor-toolbar button') as HTMLElement;
		expect(key({ key: 'Tab' }, button).defaultPrevented).toBe(false);
	});

	it('no trap with zero cells, even while stepping', async () => {
		core.getCells.mockResolvedValue({ ready: true, max_id: 0, cells: [], error: null });
		await openA1();
		canvas().focus();
		expect(key({ key: 'Tab' }, canvas()).defaultPrevented).toBe(false);
	});
});

describe('editor page: holding ] opens the first and the last image only', () => {
	it('repeats move the pending target; the release opens it', async () => {
		await openA1();
		key({ key: ']' });
		key({ key: ']', repeat: true });
		key({ key: ']', repeat: true });
		await settle();
		expect(target.querySelector('button.thumb-card.selected .thumb-label')?.textContent?.trim()).toBe('a4');
		window.dispatchEvent(new KeyboardEvent('keyup', { key: ']' }));
		await settle();
		expect(fullOpens()).toEqual(['a1', 'a2', 'a4']);
		expect(target.querySelector('button.thumb-card.selected .thumb-label')?.textContent?.trim()).toBe('a4');
	});
});

describe('editor page: the assistant\'s controls', () => {
	it('registers every editor control of the knowledge base, each with its anchor on screen', async () => {
		const { kbControlIds } = await import('$lib/ai/roundtrip-test');
		const { getControl } = await import('$lib/shell/controls');
		await openA1();
		const ids = kbControlIds('editor');
		expect(ids).toEqual(
			expect.arrayContaining(['editor.brush_radius', 'editor.imagej_menu', 'editor.kind_switcher', 'editor.mask_menu', 'editor.tool.wand'])
		);
		for (const id of ids) {
			expect(getControl(id), id).toBeTruthy();
			expect(target.querySelector(`[data-cq-control="${id}"]`), `${id} has an anchor`).not.toBeNull();
		}
		// A menu or a tool is pointed at through its button.
		expect(getControl('editor.mask_menu')!.element!()?.tagName).toBe('BUTTON');
		expect(getControl('editor.tool.brush')!.element!()?.getAttribute('data-tool')).toBe('brush');
	});

	it('the brush radius round-trips through the editor store, within the editor\'s limits', async () => {
		const { roundTrip } = await import('$lib/ai/roundtrip-test');
		const { getControl } = await import('$lib/shell/controls');
		await openA1();
		const rt = await roundTrip('editor.brush_radius', 20);
		expect(rt.result).toEqual({ state: 'applied' });
		expect(rt.after).toBe(20);
		expect(get(editor).brushRadius).toBe(20);
		const h = getControl('editor.brush_radius')!;
		for (const bad of [0, 201, 2.5, '9', null]) {
			expect(() => h.set!(bad), String(bad)).toThrow();
		}
		expect(get(editor).brushRadius).toBe(20);
		flushSync();
		expect(target.querySelector('[data-cq-control="editor.brush_radius"] .num')?.textContent).toBe('20');
	});
});

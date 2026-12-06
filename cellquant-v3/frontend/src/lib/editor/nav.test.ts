import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ConditionInfo } from '$api/types';
import type { CellStat, OpenInfo, Tile } from './protocol';

const core = vi.hoisted(() => ({
	openImage: vi.fn(),
	fetchTiles: vi.fn(),
	closeImage: vi.fn()
}));
vi.mock('./core', () => core);

import { defaultDisplay } from './display';
import { actionFor } from './keys';
import {
	carryDisplay,
	cellNavAllowed,
	cellOrder,
	countPresent,
	inOrder,
	centreOnCell,
	deepLinkStep,
	deepLinkTarget,
	flagMap,
	flagsNote,
	imageList,
	neighbours,
	nextCell,
	openKey,
	Preloader,
	sortCells,
	stepCondition,
	stepImage,
	takePreloaded
} from './nav';

const cell = (id: number, area = 10, bbox: [number, number, number, number] = [0, 0, 1, 1]): CellStat => ({
	id,
	index: id,
	area,
	bbox
});

const cond = (name: string, bases: string[]): ConditionInfo => ({
	name,
	path: `C:/data/${name}`,
	n_image_sets: bases.length,
	image_sets: bases.map((b) => ({ base_name: b, channels: { w1: `${b}_w1.tif` } }))
});

const CONDS = [cond('ctrl', ['a1', 'a2', 'a3']), cond('empty', []), cond('drug', ['b1', 'b2'])];

const info = (handle: number, over: Partial<OpenInfo> = {}): OpenInfo => ({
	handle,
	width: 1000,
	height: 800,
	tile: 512,
	levels: 2,
	channels: [
		{ name: 'w1', dtype: 'u16', display_min: 10, display_max: 100, plane_min: 0, plane_max: 200, ready_from: 0 },
		{ name: 'w2', dtype: 'u16', display_min: 20, display_max: 200, plane_min: 0, plane_max: 300, ready_from: 0 }
	],
	editable: false,
	view_only_reason: null,
	available_kinds: ['cell'],
	kind: 'cell',
	preview: true,
	cells_ready: false,
	recovered_edits: 0,
	journal_notice: null,
	...over
});

const tile = (layer: number, level = 1): Tile =>
	({ layer, level, tx: 0, ty: 0, w: 1, h: 1, kind: layer === 0 ? 'label' : 'u16', data: new Uint32Array(9) }) as unknown as Tile;

describe('cells', () => {
	it('sort by flag puts flagged first then by id', () => {
		const cells = [cell(5), cell(1), cell(3), cell(4), cell(2)];
		const flags = new Map([
			[4, ['qc_rejected']],
			[2, ['outlier:area']]
		]);
		expect(sortCells(cells, 'flag', flags).map((c) => c.id)).toEqual([2, 4, 1, 3, 5]);
		expect(sortCells(cells, 'id', flags).map((c) => c.id)).toEqual([1, 2, 3, 4, 5]);
		const byArea = [cell(1, 30), cell(2, 10), cell(3, 20), cell(4, 10)];
		expect(sortCells(byArea, 'area', flags).map((c) => c.id)).toEqual([2, 4, 3, 1]);
		// The input is left as it was.
		expect(cells.map((c) => c.id)).toEqual([5, 1, 3, 4, 2]);
	});

	it('only flagged keeps the flagged cells, in the chosen order', () => {
		const flags = new Set([3, 1]);
		expect(cellOrder([cell(1, 9), cell(2), cell(3, 2)], 'area', flags, true).map((c) => c.id)).toEqual([3, 1]);
		expect(cellOrder([cell(1), cell(2)], 'id', flags, false)).toHaveLength(2);
	});

	it('the id order of cells already in id order is the list itself: no copy, no sort', () => {
		const cells = [cell(1), cell(4), cell(9)];
		expect(cellOrder(cells, 'id', new Set(), false)).toBe(cells);
		expect(countPresent(cells, [4, 5, 9])).toBe(2);
		expect(countPresent([], [1])).toBe(0);
	});

	it('nextCell wraps both ways', () => {
		const order = [cell(7), cell(3), cell(9)];
		expect(nextCell(order, 7, 1)?.id).toBe(3);
		expect(nextCell(order, 9, 1)?.id).toBe(7);
		expect(nextCell(order, 7, -1)?.id).toBe(9);
		expect(nextCell(order, 3, -1)?.id).toBe(7);
		// Nothing selected (or a cell not in the list): the first, or the last going back.
		expect(nextCell(order, null, 1)?.id).toBe(7);
		expect(nextCell(order, null, -1)?.id).toBe(9);
		expect(nextCell(order, 42, 1)?.id).toBe(7);
		expect(nextCell([], null, 1)).toBeNull();
	});

	it('nextCell is fast over 100 000 cells', () => {
		const order = Array.from({ length: 100_000 }, (_, i) => cell(i + 1));
		const t0 = performance.now();
		let id: number | null = null;
		for (let k = 0; k < 200; k++) id = nextCell(order, id, 1)!.id;
		expect(id).toBe(200);
		expect(performance.now() - t0).toBeLessThan(500);
	});

	it('centring keeps the zoom when the cell already fits, and zooms to it when it does not', () => {
		const v = { cx: 0, cy: 0, zoom: 1, width: 800, height: 600 };
		const kept = centreOnCell(v, [100, 100, 140, 120]);
		expect(kept).toEqual({ ...v, cx: 120, cy: 110 });
		const tiny = centreOnCell({ ...v, zoom: 0.05 }, [100, 100, 104, 104]);
		expect(tiny.zoom).toBeGreaterThan(0.05);
		const huge = centreOnCell(v, [0, 0, 4000, 4000]);
		expect(huge.zoom).toBeLessThan(1);
	});

	it('flags arrive keyed by strings and become numbers', () => {
		const m = flagMap({ quantified: true, stale: false, project_quantified: true, flags: { '12': ['qc_rejected'] } });
		expect(m.get(12)).toEqual(['qc_rejected']);
	});
});

describe('the results note', () => {
	const base = { quantified: true, stale: false, projectQuantified: true, resultsSource: 'ctcf', resultsOlder: false };
	it('says what the results are, in each case', () => {
		expect(flagsNote(base)).toBeNull();
		expect(flagsNote({ ...base, stale: true })).toContain('edited after it was quantified');
		expect(flagsNote({ ...base, stale: true, resultsOlder: true })).toContain('results are older than this mask');
		expect(flagsNote({ ...base, quantified: false })).toBe(
			'No results for this image: it was not quantified, or no cell in it passed QC.'
		);
		expect(flagsNote({ ...base, quantified: false, projectQuantified: false, resultsSource: null })).toBe(
			'Not quantified yet: there are no outlier or QC flags.'
		);
		expect(flagsNote({ ...base, quantified: false, projectQuantified: false, resultsSource: 'other' })).toContain(
			'only other analyses, such as Nellie'
		);
	});
});

describe('images and conditions', () => {
	it('imageList lists a condition, and nothing for an unknown one', () => {
		expect(imageList(CONDS, 'ctrl')).toEqual(['a1', 'a2', 'a3']);
		expect(imageList(CONDS, 'nope')).toEqual([]);
	});

	it('stepImage returns null at the last image', () => {
		expect(stepImage(CONDS, 'ctrl', 'a1', 1)).toEqual({ condition: 'ctrl', base: 'a2' });
		expect(stepImage(CONDS, 'ctrl', 'a3', 1)).toBeNull();
		expect(stepImage(CONDS, 'ctrl', 'a1', -1)).toBeNull();
		expect(stepImage(CONDS, 'ctrl', 'a3', -1)).toEqual({ condition: 'ctrl', base: 'a2' });
		// No image open yet: the first one.
		expect(stepImage(CONDS, 'ctrl', null, 1)).toEqual({ condition: 'ctrl', base: 'a1' });
	});

	it('stepCondition skips conditions without images', () => {
		expect(stepCondition(CONDS, 'ctrl', 1)).toEqual({ condition: 'drug', base: 'b1' });
		expect(stepCondition(CONDS, 'drug', -1)).toEqual({ condition: 'ctrl', base: 'a1' });
		expect(stepCondition(CONDS, 'drug', 1)).toBeNull();
		expect(stepCondition(CONDS, null, 1)).toEqual({ condition: 'ctrl', base: 'a1' });
	});

	it('neighbours are the previous and next image of the condition', () => {
		expect(neighbours(CONDS, 'ctrl', 'a2')).toEqual([
			{ condition: 'ctrl', base: 'a3' },
			{ condition: 'ctrl', base: 'a1' }
		]);
		expect(neighbours(CONDS, 'ctrl', 'a3')).toEqual([{ condition: 'ctrl', base: 'a2' }]);
		expect(neighbours(CONDS, 'drug', 'b1')).toEqual([{ condition: 'drug', base: 'b2' }]);
	});
});

describe('keys', () => {
	const key = (init: KeyboardEventInit, target: EventTarget) => {
		const e = new KeyboardEvent('keydown', { ...init, bubbles: true });
		Object.defineProperty(e, 'target', { value: target });
		return e;
	};
	let area: HTMLElement;
	let input: HTMLInputElement;
	let toolbarButton: HTMLButtonElement;
	beforeEach(() => {
		area = document.createElement('div');
		area.setAttribute('data-editor-area', '');
		area.tabIndex = 0;
		input = document.createElement('input');
		area.append(input);
		toolbarButton = document.createElement('button');
		document.body.append(area, toolbarButton);
	});
	afterEach(() => {
		area.remove();
		toolbarButton.remove();
	});

	it('Tab is not captured while typing', () => {
		const ctx = { tool: 'select' as const, typing: false };
		const stepping = { ...ctx, mode: 'cell-stepping' as const };
		const tab = key({ key: 'Tab' }, input);
		expect(actionFor(tab, stepping)).toBeNull();
		expect(cellNavAllowed(tab)).toBe(false);
		// Outside the image (a toolbar button, the page, the area itself) Tab moves focus as usual.
		expect(cellNavAllowed(key({ key: 'Tab' }, toolbarButton))).toBe(false);
		expect(cellNavAllowed(key({ key: 'Tab' }, document.body))).toBe(false);
		expect(cellNavAllowed(key({ key: 'Tab' }, area))).toBe(false);
		// Only on the image (its canvas), and only in cell-stepping mode, is Tab a cell step.
		const canvas = document.createElement('canvas');
		area.append(canvas);
		expect(cellNavAllowed(key({ key: 'Tab' }, canvas))).toBe(true);
		expect(actionFor(key({ key: 'Tab' }, canvas), ctx)).toBeNull();
		expect(actionFor(key({ key: 'Tab' }, canvas), stepping)).toBe('next-cell');
		expect(actionFor(key({ key: 'Tab', shiftKey: true }, canvas), stepping)).toBe('prev-cell');
		expect(actionFor(key({ key: 'Escape' }, canvas), stepping)).toBe('leave-cell-stepping');
		expect(actionFor(key({ key: 'Escape' }, canvas), ctx)).toBe('clear-selection');
		// The arrows are the cell list's (a listbox), nowhere else.
		const list = { ...ctx, mode: 'cell-list' as const };
		expect(actionFor(key({ key: 'ArrowDown' }, area), ctx)).toBeNull();
		expect(actionFor(key({ key: 'ArrowDown' }, area), list)).toBe('next-cell');
		expect(actionFor(key({ key: 'ArrowUp' }, area), list)).toBe('prev-cell');
		expect(actionFor(key({ key: 'Tab' }, area), list)).toBeNull();
		expect(actionFor(key({ key: 'F6' }, canvas), stepping)).toBeNull();
	});

	it('] and [ step images unless brushing; Ctrl steps conditions; PgDn while brushing', () => {
		const t = document.body;
		const sel = { tool: 'select' as const, typing: false };
		const brush = { tool: 'brush' as const, typing: false };
		expect(actionFor(key({ key: ']' }, t), sel)).toBe('next-image');
		expect(actionFor(key({ key: '[' }, t), sel)).toBe('prev-image');
		expect(actionFor(key({ key: ']' }, t), brush)).toBe('brush-larger');
		expect(actionFor(key({ key: 'PageDown' }, t), brush)).toBe('next-image');
		expect(actionFor(key({ key: ']', ctrlKey: true }, t), sel)).toBe('next-condition');
		expect(actionFor(key({ key: '[', ctrlKey: true }, t), sel)).toBe('prev-condition');
		expect(actionFor(key({ key: 'PageDown', ctrlKey: true }, t), brush)).toBe('next-condition');
		expect(actionFor(key({ key: 'PageUp', ctrlKey: true }, t), brush)).toBe('prev-condition');
		expect(actionFor(key({ key: 'PageDown', ctrlKey: true }, t), sel)).toBeNull();
		// Task 7's bindings are untouched.
		expect(actionFor(key({ key: '[' }, t), brush)).toBe('brush-smaller');
		expect(actionFor(key({ key: 'b' }, t), sel)).toBe('tool-brush');
		expect(actionFor(key({ key: '-' }, t), sel)).toBe('shrink');
	});
});

describe('display', () => {
	it('mask settings, channel colours and visibility carry over by channel name; a manual range carries, an auto one does not', () => {
		const a = info(1);
		const prev = defaultDisplay(a);
		prev.maskMode = 'fill';
		prev.showMasks = false;
		prev.channels[0] = { ...prev.channels[0], visible: false, color: [1, 2, 3] };
		prev.channels[1] = { ...prev.channels[1], min: 5, max: 6 }; // set by hand
		const b = info(2, {
			channels: [
				{ name: 'w2', dtype: 'u16', display_min: 30, display_max: 300, plane_min: 0, plane_max: 400, ready_from: 0 },
				{ name: 'w1', dtype: 'u16', display_min: 11, display_max: 111, plane_min: 0, plane_max: 222, ready_from: 0 }
			]
		});
		const d = carryDisplay(prev, a, b);
		expect(d.maskMode).toBe('fill');
		expect(d.showMasks).toBe(false);
		expect(d.channels[1]).toEqual({ visible: false, color: [1, 2, 3], min: 11, max: 111 });
		expect(d.channels[0]).toMatchObject({ visible: true, min: 5, max: 6 });
		expect(carryDisplay(null, null, b)).toEqual(defaultDisplay(b));
	});
});

describe('preload', () => {
	const SID = 'session 1';
	const ctx = (handle: number | null) => ({
		sessionId: SID,
		kind: 'cell' as const,
		view: { width: 800, height: 600 },
		display: null,
		info: null,
		currentHandle: () => handle
	});
	const flush = async () => {
		for (let i = 0; i < 10; i++) await Promise.resolve();
	};

	beforeEach(() => {
		for (const f of Object.values(core)) f.mockReset();
		core.closeImage.mockResolvedValue(undefined);
		let h = 100;
		core.openImage.mockImplementation(async () => info(++h));
		core.fetchTiles.mockImplementation(async (_h: number, reqs: { layer: number }[]) => ({
			tiles: reqs.map((r) => tile(r.layer)),
			newIndices: [[1, 7]]
		}));
	});

	it('neighbours are opened as previews and the target as a full store', async () => {
		const p = new Preloader();
		p.update(neighbours(CONDS, 'ctrl', 'a2'), ctx(1));
		await flush();
		expect(core.openImage).toHaveBeenCalledTimes(2);
		for (const [req] of core.openImage.mock.calls) expect(req.preview).toBe(true);
		expect(core.openImage.mock.calls.map(([r]) => r.base_name).sort()).toEqual(['a1', 'a3']);
		// Fit-level tiles only: labels and the visible channels, one batch per preview.
		expect(core.fetchTiles).toHaveBeenCalledTimes(2);

		// The person moves to a3: its preview is handed over, never closed.
		const key = openKey({ session_id: SID, condition: 'ctrl', base_name: 'a3', kind: 'cell' });
		await p.adopt(key);
		const a3 = core.openImage.mock.results[core.openImage.mock.calls.findIndex(([r]) => r.base_name === 'a3')];
		const handle = (await a3.value).handle;
		// The canvas opens it as a full store; Rust upgrades the same handle.
		const seed = takePreloaded(key, info(handle, { preview: false }));
		expect(seed?.tiles.length).toBeGreaterThan(0);
		expect(seed?.pairs).toEqual([[1, 7]]);

		// Its own neighbours now: a2 opens; a1 (no longer a neighbour) closes; a3 is not closed.
		p.update(neighbours(CONDS, 'ctrl', 'a3'), ctx(handle));
		await flush();
		const closed = core.closeImage.mock.calls.map(([h]) => h);
		expect(closed).not.toContain(handle);
		expect(closed).toHaveLength(1);
		expect(core.openImage.mock.calls.at(-1)![0]).toMatchObject({ base_name: 'a2', preview: true });
		expect(p.size).toBeLessThanOrEqual(2);
	});

	it('a preview that was recovered or reopened as another store hands over only its image tiles', async () => {
		const p = new Preloader();
		p.update([{ condition: 'ctrl', base: 'a1' }], ctx(1));
		await flush();
		const key = openKey({ session_id: SID, condition: 'ctrl', base_name: 'a1', kind: 'cell' });
		await p.adopt(key);
		const seed = takePreloaded(key, info(999, { preview: false }));
		expect(seed?.tiles.every((t) => t.layer > 0)).toBe(true);
		expect(seed?.pairs).toEqual([]);
		expect(takePreloaded(key, info(999))).toBeNull(); // taken once
	});

	it('moving on cancels a preview still opening: it is closed when it lands, and fetches nothing', async () => {
		let release!: (i: OpenInfo) => void;
		core.openImage.mockImplementationOnce(() => new Promise((r) => (release = r)));
		const p = new Preloader();
		p.update([{ condition: 'ctrl', base: 'a1' }], ctx(1));
		await flush();
		p.update([], ctx(1));
		release(info(55));
		await flush();
		expect(core.closeImage).toHaveBeenCalledWith(55);
		expect(core.fetchTiles).not.toHaveBeenCalled();
	});

	it('never closes the image the canvas has open', async () => {
		const p = new Preloader();
		p.update([{ condition: 'ctrl', base: 'a1' }], ctx(1));
		await flush();
		const h = (await core.openImage.mock.results[0].value).handle;
		p.update([], ctx(h)); // a1 became the canvas's image some other way
		await flush();
		expect(core.closeImage).not.toHaveBeenCalled();
	});

	it('adopt waits for a close of the same image that is still in flight', async () => {
		let closed!: () => void;
		core.closeImage.mockImplementationOnce(() => new Promise<void>((r) => (closed = r)));
		const p = new Preloader();
		p.update([{ condition: 'ctrl', base: 'a1' }], ctx(1));
		await flush();
		p.update([], ctx(1));
		await flush();
		const key = openKey({ session_id: SID, condition: 'ctrl', base_name: 'a1', kind: 'cell' });
		let done = false;
		void p.adopt(key).then(() => (done = true));
		await flush();
		expect(done).toBe(false);
		closed();
		await flush();
		expect(done).toBe(true);
	});

	it('a preview handed over but never opened (the person moved on again) is closed by the next update', async () => {
		const p = new Preloader();
		p.update(neighbours(CONDS, 'ctrl', 'a2'), ctx(1));
		await flush();
		const a1 = openKey({ session_id: SID, condition: 'ctrl', base_name: 'a1', kind: 'cell' });
		const a3 = openKey({ session_id: SID, condition: 'ctrl', base_name: 'a3', kind: 'cell' });
		await p.adopt(a1); // `[` …
		await p.adopt(a3); // … then `]` twice before a1 opened
		const handles = await Promise.all(core.openImage.mock.results.map((r) => r.value));
		const h1 = handles.find((_, i) => core.openImage.mock.calls[i][0].base_name === 'a1')!.handle;
		const h3 = handles.find((_, i) => core.openImage.mock.calls[i][0].base_name === 'a3')!.handle;
		expect(takePreloaded(a3, info(h3, { preview: false }))).not.toBeNull(); // the canvas opened a3
		p.update([], ctx(h3));
		await flush();
		expect(core.closeImage.mock.calls.map(([h]) => h)).toEqual([h1]);
	});

	it('clear forgets every preview and closes them', async () => {
		const p = new Preloader();
		p.update(neighbours(CONDS, 'ctrl', 'a2'), ctx(1));
		await flush();
		p.clear();
		await flush();
		expect(core.closeImage).toHaveBeenCalledTimes(2);
		expect(p.size).toBe(0);
	});
});

describe('deepLinkTarget: an editor link becomes a guarded step (Task 11 links through navigation)', () => {
	const project = [cond('cond A', ['img1', 'img2'])];
	const url = (q: string) => new URL(`http://tauri.localhost/editor${q}`);

	it('no link parameters: nothing to do', () => {
		expect(deepLinkTarget(url(''), project)).toBeNull();
	});

	it('a link to an image of the project: a target with its kind (cell when absent)', () => {
		expect(deepLinkTarget(url('?condition=cond+A&base=img2&kind=video'), project)).toEqual({
			ok: true,
			target: { condition: 'cond A', base: 'img2', kind: 'video' }
		});
		expect(deepLinkTarget(url('?condition=cond+A&base=img1'), project)).toMatchObject({ target: { kind: 'cell' } });
	});

	it('anything else: the plain message, never a target', () => {
		expect(deepLinkTarget(url('?condition=cond+A&base=nope'), project)).toEqual({
			ok: false,
			message: 'Condition "cond A" has no image "nope".'
		});
		expect(deepLinkTarget(url('?condition=..&base=x'), project)).toMatchObject({ ok: false });
	});
});

describe('deepLinkStep: the page applies a link once per link and project, not while loading', () => {
	const project = [cond('cond A', ['img1', 'img2'])];
	const url = (q: string) => new URL(`http://tauri.localhost/editor${q}`);
	const link = url('?condition=cond+A&base=img2&kind=nuclear');

	it('no link: nothing', () => {
		expect(deepLinkStep(url(''), project, 's1', null)).toEqual({ do: 'nothing' });
	});

	it('a project still loading (a session, no conditions yet): nothing, and the link is not used up', () => {
		expect(deepLinkStep(link, [], 's1', null)).toEqual({ do: 'nothing' });
		expect(deepLinkStep(link, project, 's1', null)).toMatchObject({ do: 'open' });
	});

	it('opens the target once; the same link in the same project again: nothing', () => {
		const first = deepLinkStep(link, project, 's1', null);
		expect(first).toEqual({
			do: 'open',
			key: '?condition=cond+A&base=img2&kind=nuclear|s1',
			target: { condition: 'cond A', base: 'img2', kind: 'nuclear' }
		});
		const key = first.do === 'open' ? first.key : null;
		expect(deepLinkStep(link, project, 's1', key)).toEqual({ do: 'nothing' });
		// Another project (session) applies it again.
		expect(deepLinkStep(link, project, 's2', key)).toMatchObject({ do: 'open' });
	});

	it('a link to nothing in the project: the message, once', () => {
		const bad = deepLinkStep(url('?condition=cond+A&base=nope'), project, 's1', null);
		expect(bad).toMatchObject({ do: 'message', message: 'Condition "cond A" has no image "nope".' });
		const key = bad.do === 'message' ? bad.key : null;
		expect(deepLinkStep(url('?condition=cond+A&base=nope'), project, 's1', key)).toEqual({ do: 'nothing' });
	});
});

describe('inOrder', () => {
	it('settles in the order handed in, whichever answers first', async () => {
		const seq = inOrder();
		let release!: (v: number) => void;
		const slow = new Promise<number>((r) => (release = r));
		const seen: number[] = [];
		const a = seq(slow).then((v) => seen.push(v));
		const b = seq(Promise.resolve(2)).then((v) => seen.push(v));
		await Promise.resolve();
		expect(seen).toEqual([]);
		release(1);
		await Promise.all([a, b]);
		expect(seen).toEqual([1, 2]);
	});

	it('a failure does not hold up the next', async () => {
		const seq = inOrder();
		const a = seq(Promise.reject(new Error('x')));
		await expect(a).rejects.toThrow('x');
		await expect(seq(Promise.resolve(3))).resolves.toBe(3);
	});
});

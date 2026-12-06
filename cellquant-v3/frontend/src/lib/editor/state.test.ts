import { get } from 'svelte/store';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const { pickExactMock } = vi.hoisted(() => ({ pickExactMock: vi.fn() }));
vi.mock('./core', () => ({ pickExact: pickExactMock }));

import type { EditResult, LabelPatch, OpenInfo, Tile } from './protocol';
import { FLAG_DIMMED, FLAG_FLAGGED, FLAG_HIDDEN, FLAG_SELECTED } from './renderer';
import { hashColor } from './display';
import {
	addIndexPairs,
	applyEditResult,
	clearSelection,
	editBlockedReason,
	editor,
	hideOptimistically,
	idToIndex,
	isHidden,
	indexToId,
	pickAt,
	pickCoarse,
	refreshIndexState,
	select,
	selectMany,
	setCells,
	setIndexSink,
	setOpened,
	tileCache,
	unhide,
	updateCells,
	preparingLabel
} from './state';
import { tileKey } from './tilecache';

function info(over: Partial<OpenInfo> = {}): OpenInfo {
	return {
		handle: 7,
		width: 1300,
		height: 700,
		tile: 512,
		levels: 3,
		channels: [{ name: 'w1', dtype: 'u16', display_min: 0, display_max: 100, plane_min: 0, plane_max: 200, ready_from: 0 }],
		editable: true,
		view_only_reason: null,
		available_kinds: ['cell'],
		kind: 'cell',
		preview: false,
		cells_ready: false,
		recovered_edits: 0,
		journal_notice: null,
		...over
	};
}

/** A label tile filled with one dense index (apron included). */
function labelTile(level: number, tx: number, ty: number, w: number, h: number, index: number): Tile {
	return { layer: 0, level, tx, ty, w, h, apron: 1, data: new Uint32Array((w + 2) * (h + 2)).fill(index) };
}

describe('editor state', () => {
	beforeEach(() => {
		pickExactMock.mockReset();
		setIndexSink(null);
		setOpened(info());
	});

	it('opening resets selection, maps and the view-only reason', () => {
		addIndexPairs([[1, 70_000]]);
		select(70_000, false);
		setOpened(info({ editable: false, view_only_reason: 'the output folder cannot be written' }));
		const s = get(editor);
		expect(s.selection.size).toBe(0);
		expect(idToIndex.size).toBe(0);
		expect(s.viewOnly).toBe('the output folder cannot be written');
		expect(s.cellsReady).toBe(false);
		// A preview is not "view only": it becomes a full store when opened.
		setOpened(info({ editable: false, preview: true, view_only_reason: null }));
		expect(get(editor).viewOnly).toBeNull();
	});

	it('index pairs fill both maps', () => {
		addIndexPairs([
			[1, 70_000],
			[2, 4_000_000_000]
		]);
		expect(indexToId[1]).toBe(70_000);
		expect(indexToId[2]).toBe(4_000_000_000);
		expect(idToIndex.get(4_000_000_000)).toBe(2);
	});

	it('select, shift-add and clear', () => {
		const sink = { setIndexState: vi.fn() };
		setIndexSink(sink);
		addIndexPairs([
			[1, 11],
			[2, 22],
			[3, 33]
		]);
		select(11, false);
		expect([...get(editor).selection]).toEqual([11]);
		select(22, false);
		expect([...get(editor).selection]).toEqual([22]);
		select(33, true);
		expect([...get(editor).selection].sort()).toEqual([22, 33]);
		select(0, true); // shift-click on background keeps the selection
		expect(get(editor).selection.size).toBe(2);
		select(0, false); // a plain click on background clears it
		expect(get(editor).selection.size).toBe(0);
		selectMany([11, 22]);
		expect([...get(editor).selection].sort()).toEqual([11, 22]);
		selectMany([33], true);
		expect(get(editor).selection.size).toBe(3);
		clearSelection();
		expect(get(editor).selection.size).toBe(0);

		// The renderer heard about the selected flag of each changed cell.
		const last = sink.setIndexState.mock.calls.at(-1)!;
		const [indices, rgba] = last as [Uint32Array, Uint8Array];
		expect([...indices].sort()).toEqual([1, 2, 3]);
		for (let k = 0; k < indices.length; k++) expect(rgba[k * 4 + 3] & FLAG_SELECTED).toBe(0);
	});

	it('a delete hides its cells at once and unhide shows what the tiles say', () => {
		const sink = { setIndexState: vi.fn() };
		setIndexSink(sink);
		addIndexPairs([
			[1, 11],
			[2, 22]
		]);
		select(11, false);
		hideOptimistically([11, 99]); // 99 has no index: nothing to draw
		let [indices, rgba] = sink.setIndexState.mock.calls.at(-1)! as [Uint32Array, Uint8Array];
		expect([...indices]).toEqual([1]);
		expect(rgba[3] & FLAG_HIDDEN).toBe(FLAG_HIDDEN);
		expect(rgba[3] & FLAG_SELECTED).toBe(FLAG_SELECTED);
		expect(isHidden(11)).toBe(true);
		// Every later push (a selection change, a full refresh) keeps it hidden.
		const all = refreshIndexState();
		expect(all.rgba[[...all.indices].indexOf(1) * 4 + 3] & FLAG_HIDDEN).toBe(FLAG_HIDDEN);
		expect(all.rgba[[...all.indices].indexOf(2) * 4 + 3] & FLAG_HIDDEN).toBe(0);
		unhide([11, 22]); // 22 was never hidden: not pushed
		[indices, rgba] = sink.setIndexState.mock.calls.at(-1)! as [Uint32Array, Uint8Array];
		expect([...indices]).toEqual([1]);
		expect(rgba[3] & FLAG_HIDDEN).toBe(0);
		expect(isHidden(11)).toBe(false);
	});

	it('pickAt reads a cached level-0 label tile without asking Rust', async () => {
		addIndexPairs([[5, 4_000_000_000]]);
		tileCache.put(tileKey(0, 0, 1, 0), labelTile(0, 1, 0, 512, 512, 5));
		expect(await pickAt(600, 10)).toBe(4_000_000_000);
		expect(pickExactMock).not.toHaveBeenCalled();
	});

	it('picking counts as a use of the tile it reads', async () => {
		addIndexPairs([[5, 55]]);
		tileCache.put(tileKey(0, 0, 0, 0), labelTile(0, 0, 0, 512, 512, 5));
		tileCache.put(tileKey(0, 2, 0, 0), labelTile(2, 0, 0, 325, 175, 5));
		tileCache.put(tileKey(1, 0, 0, 0), { ...labelTile(0, 0, 0, 1, 1, 0), layer: 1 });
		expect(await pickAt(3, 3)).toBe(55);
		expect(tileCache.keys().at(-1)).toBe(tileKey(0, 0, 0, 0));
		editor.update((s) => ({ ...s, viewport: { cx: 650, cy: 350, zoom: 0.2, width: 800, height: 600 } })); // level 2
		expect(pickCoarse(3, 3)).toBe(55);
		expect(tileCache.keys().at(-1)).toBe(tileKey(0, 2, 0, 0));
	});

	it('pickAt uses pickExact when only a coarse tile is cached', async () => {
		tileCache.put(tileKey(0, 1, 0, 0), labelTile(1, 0, 0, 512, 350, 0)); // the coarse tile says 0
		pickExactMock.mockResolvedValue(42);
		expect(pickCoarse(100, 100)).toBe(0);
		expect(await pickAt(100, 100)).toBe(42);
		expect(pickExactMock).toHaveBeenCalledWith(7, 100, 100);
	});

	it('pickAt outside the image is background', async () => {
		expect(await pickAt(-1, 5)).toBe(0);
		expect(await pickAt(1300, 5)).toBe(0);
		expect(pickExactMock).not.toHaveBeenCalled();
	});

	it('pickCoarse uses the displayed level, else the nearest coarser cached tile', () => {
		addIndexPairs([
			[1, 11],
			[2, 22]
		]);
		editor.update((s) => ({ ...s, viewport: { cx: 650, cy: 350, zoom: 0.3, width: 800, height: 600 } })); // level 1
		tileCache.put(tileKey(0, 2, 0, 0), labelTile(2, 0, 0, 325, 175, 2));
		expect(pickCoarse(700, 400)).toBe(22); // only level 2 is cached
		tileCache.put(tileKey(0, 1, 1, 0), labelTile(1, 1, 0, 138, 350, 1));
		expect(pickCoarse(1100, 400)).toBe(11); // level 1, tile (1,0): x 1024..
		expect(pickCoarse(700, 400)).toBe(22); // level 1 tile (0,0) missing: level 2 again
	});

	it('onlyFlagged dims every unflagged index and nothing else', () => {
		addIndexPairs([
			[1, 11],
			[2, 22],
			[3, 33]
		]);
		select(33, false);
		editor.update((s) => ({ ...s, flags: new Set([22]), onlyFlagged: false }));
		const plain = refreshIndexState();
		const flagsOf = (r: { indices: Uint32Array; rgba: Uint8Array }) =>
			new Map([...r.indices].map((idx, k) => [idx, r.rgba[k * 4 + 3]]));
		expect(flagsOf(plain)).toEqual(
			new Map([
				[1, 0],
				[2, FLAG_FLAGGED],
				[3, FLAG_SELECTED]
			])
		);

		editor.update((s) => ({ ...s, onlyFlagged: true }));
		const dimmed = refreshIndexState();
		expect(flagsOf(dimmed)).toEqual(
			new Map([
				[1, FLAG_DIMMED],
				[2, FLAG_FLAGGED],
				[3, FLAG_SELECTED | FLAG_DIMMED]
			])
		);
		// Colours are the ids' hash colours either way.
		for (let k = 0; k < dimmed.indices.length; k++) {
			const id = indexToId[dimmed.indices[k]];
			expect([...dimmed.rgba.subarray(k * 4, k * 4 + 3)]).toEqual(hashColor(id));
			expect([...plain.rgba.subarray(k * 4, k * 4 + 3)]).toEqual(hashColor(id));
		}
	});
});

describe('applyEditResult', () => {
	beforeEach(() => {
		setIndexSink(null);
		setOpened(info());
		setCells({
			ready: true,
			max_id: 9,
			cells: [
				{ id: 2, index: 1, area: 4, bbox: [0, 0, 2, 2] },
				{ id: 3, index: 2, area: 6, bbox: [2, 0, 5, 2] },
				{ id: 9, index: 3, area: 1, bbox: [600, 0, 601, 1] }
			],
			error: null
		});
	});

	/** Merging 3 and 9 into 2, and a new id 70 000 announced by the result. */
	function mergeResult(): EditResult {
		return {
			meta: {
				edit_id: 4,
				label: 'Merge 3 cells into cell 2',
				changed: [{ id: 2, index: 1, area: 11, bbox: [0, 0, 601, 2] }],
				removed: [3, 9],
				new_indices: [[4, 70_000]],
				max_id: 70_000,
				dirty: true,
				coarse_invalid: [[1, 0, 0]],
				message: null
			},
			patches: [
				// Tile (0, 0): own pixels (2..5, 0..2) are apron (3..6, 1..3).
				{ tx: 0, ty: 0, x: 3, y: 1, w: 3, h: 2, data: Uint32Array.from([1, 1, 1, 1, 1, 4]) },
				{ tx: 1, ty: 0, x: 0, y: 1, w: 1, h: 1, data: Uint32Array.from([1]) }
			]
		};
	}

	it('applying an edit result registers new indices, updates cells and selection', () => {
		const sink = { setIndexState: vi.fn() };
		setIndexSink(sink);
		select(3, false);
		select(9, true);
		const coarse = labelTile(1, 0, 0, 512, 350, 2);
		tileCache.put(tileKey(0, 1, 0, 0), coarse);
		tileCache.put(tileKey(0, 0, 0, 0), labelTile(0, 0, 0, 512, 512, 2));
		const patched: LabelPatch[] = [];

		applyEditResult(mergeResult(), { patch: (p) => patched.push(p) }, [2]);

		expect(indexToId[4]).toBe(70_000);
		expect(idToIndex.get(70_000)).toBe(4);
		expect(patched.map((p) => [p.tx, p.ty])).toEqual([
			[0, 0],
			[1, 0]
		]);
		// The coarse tile is kept and patched from the level-0 patch (no refetch): level-1 pixels
		// (1, 0) and (2, 0) sample level-0 (2, 0) and (4, 0), both now index 1; (3, 0) samples (6, 0).
		expect(tileCache.has(tileKey(0, 1, 0, 0))).toBe(true);
		expect([...coarse.data.subarray(1 * 514 + 2, 1 * 514 + 5)]).toEqual([1, 1, 2]);
		expect(tileCache.has(tileKey(0, 0, 0, 0))).toBe(true);
		const s = get(editor);
		expect(s.cells?.max_id).toBe(70_000);
		expect(s.cells?.cells).toEqual([{ id: 2, index: 1, area: 11, bbox: [0, 0, 601, 2] }]);
		expect(s.cells?.ready).toBe(true);
		expect([...s.selection]).toEqual([2]); // after a merge: the merged cell
		// The renderer heard of the new index and of each selection change.
		const told = new Set(sink.setIndexState.mock.calls.flatMap(([indices]) => [...(indices as Uint32Array)]));
		expect([...told].sort()).toEqual([1, 2, 3, 4]);
	});

	it('without a renderer the CPU tile is patched; removed cells leave the selection', async () => {
		const tile = labelTile(0, 0, 0, 512, 512, 2);
		tileCache.put(tileKey(0, 0, 0, 0), tile);
		select(3, false);
		select(2, true);
		applyEditResult(mergeResult(), null);
		// Own pixel (4, 1) is apron (5, 2): the new index 4, id 70 000, picked with no IPC.
		expect(tile.data[2 * 514 + 5]).toBe(4);
		expect(await pickAt(4, 1)).toBe(70_000);
		expect(tile.data[1 * 514 + 3]).toBe(1);
		expect(tile.data[1 * 514 + 2]).toBe(2); // outside the patch: untouched
		expect([...get(editor).selection]).toEqual([2]); // 3 was removed
		expect(pickExactMock).not.toHaveBeenCalled();
	});

	it('a result that changed nothing changes nothing', () => {
		select(3, false);
		const before = get(editor).cells;
		applyEditResult(
			{
				meta: { ...mergeResult().meta, edit_id: 0, label: '', changed: [], removed: [], new_indices: [], max_id: 9, coarse_invalid: [], message: 'Nothing to undo' },
				patches: []
			},
			null
		);
		expect(get(editor).cells).toBe(before);
		expect([...get(editor).selection]).toEqual([3]);
	});
});

describe('updateCells', () => {
	const cell = (id: number, area = id) => ({ id, index: id, area, bbox: [0, 0, 1, 1] as [number, number, number, number] });

	it('gives what a rebuild and sort by id gives, for random edits', () => {
		let seed = 3;
		const rand = (n: number) => (seed = (seed * 1103515245 + 12345) % 2 ** 31) % n;
		for (let trial = 0; trial < 200; trial++) {
			const ids = [...new Set(Array.from({ length: rand(40) }, () => 1 + rand(80)))].sort((a, b) => a - b);
			const cells = ids.map((id) => cell(id));
			const removed = new Set(Array.from({ length: rand(4) }, () => 1 + rand(80)));
			const changed = Array.from({ length: rand(5) }, () => cell(1 + rand(90), 1000 + rand(50))).filter((c) => !removed.has(c.id));
			const byId = new Map(cells.map((c) => [c.id, c]));
			for (const id of removed) byId.delete(id);
			for (const c of changed) byId.set(c.id, c);
			const want = [...byId.values()].sort((a, b) => a.id - b.id);
			expect(updateCells(cells, removed, changed), `trial ${trial}`).toEqual(want);
		}
	});

	it('keeps the untouched cells as they were (the same objects)', () => {
		const cells = [cell(1), cell(2), cell(3)];
		const out = updateCells(cells, new Set([2]), [cell(5, 9)]);
		expect(out.map((c) => c.id)).toEqual([1, 3, 5]);
		expect(out[0]).toBe(cells[0]);
	});

	it('a whole-image edit (hundreds of touched cells) gives the same list as a rebuild', () => {
		const cells = Array.from({ length: 2000 }, (_, i) => cell(2 * i + 1));
		const removed = new Set(Array.from({ length: 300 }, (_, i) => 6 * i + 1));
		const changed = Array.from({ length: 300 }, (_, i) => cell(4 * i + 2, 7));
		const byId = new Map(cells.map((c) => [c.id, c]));
		for (const id of removed) byId.delete(id);
		for (const c of changed) byId.set(c.id, c);
		expect(updateCells(cells, removed, changed)).toEqual([...byId.values()].sort((a, b) => a.id - b.id));
	});

	it('updates a 100k-cell list in well under a frame', () => {
		const cells = Array.from({ length: 100_000 }, (_, i) => cell(i + 1));
		updateCells(cells, new Set([500]), [cell(100_001)]); // warm
		const t0 = performance.now();
		for (let k = 0; k < 20; k++) updateCells(cells, new Set([1000 + k]), [cell(2000 + k, 5), cell(200_000 + k)]);
		expect((performance.now() - t0) / 20).toBeLessThan(4);
	});
});

describe('editBlockedReason', () => {
	it('is "Indexing cells…" during the scan, the error after a failed one, and null when ready', () => {
		setOpened(info());
		expect(editBlockedReason(get(editor))).toBe('Indexing cells…');
		setCells({ ready: false, max_id: 0, cells: [], error: { kind: 'Conflict', message: 'the mask file changed on disk' } });
		expect(editBlockedReason(get(editor))).toBe('Could not index the cells: the mask file changed on disk');
		setCells({ ready: true, max_id: 5, cells: [{ id: 5, index: 1, area: 3, bbox: [0, 0, 2, 2] }], error: null });
		expect(editBlockedReason(get(editor))).toBeNull();
		expect(indexToId[1]).toBe(5);
	});
});

describe('preparingLabel', () => {
	it('is a plain percentage that never claims 100 before the image is complete', () => {
		expect(preparingLabel(0)).toBe('Preparing image… 0%');
		expect(preparingLabel(42.7)).toBe('Preparing image… 42%');
		expect(preparingLabel(100)).toBe('Preparing image… 99%');
	});
});

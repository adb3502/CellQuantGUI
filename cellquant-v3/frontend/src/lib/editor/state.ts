/**
 * The editor's state: one writable store for the UI, and beside it the maps
 * between Rust's dense display indices and label ids, and the CPU tile cache
 * that picking reads.
 */
import { derived, get, writable, type Readable } from 'svelte/store';
import { onSaveEvent, pickExact } from './core';
import { defaultDisplay, hashColor, type DisplaySettings } from './display';
import {
	coarsePatches,
	patchTile,
	type CellStat,
	type CellsInfo,
	type EditResult,
	type LabelPatch,
	type OpenInfo,
	type SaveEvent,
	type SaveState,
	type Tile
} from './protocol';
import { FLAG_DIMMED, FLAG_FLAGGED, FLAG_HIDDEN, FLAG_SELECTED } from './renderer';
import { noteEdited, noteOpened, noteSaved } from './recovery';
import { CPU_CACHE_BYTES, TileCache, tileKey } from './tilecache';
import { BRUSH_DEFAULT, type Tool } from './tools';
import { levelFor, type Viewport } from './viewport';

export type { Tool } from './tools';

export interface EditorState {
	handle: number | null;
	info: OpenInfo | null;
	tool: Tool;
	/** The brush and eraser radius, in image pixels. */
	brushRadius: number;
	/** Selected label ids. */
	selection: Set<number>;
	/** The label id under the pointer, 0 for none. */
	hovered: number;
	display: DisplaySettings | null;
	viewport: Viewport | null;
	cells: CellsInfo | null;
	/** The cell index is complete; edits wait for it. */
	cellsReady: boolean;
	/** Flagged label ids. */
	flags: Set<number>;
	onlyFlagged: boolean;
	/** Why this mask cannot be edited, when it cannot (not for previews). */
	viewOnly: string | null;
	/** The Mask-menu operation running on this image, if one is; its edit actions are off meanwhile. */
	opRunning: string | null;
	/**
	 * How far the image's pyramid is built (percent), while its fine levels are still being written;
	 * null once complete. Editing does not wait for it: edits work on the labels, not the image.
	 */
	preparing: number | null;
	/** The engine stopped building the image's pyramid: what it has is shown. */
	preparingError: string | null;
}

function empty(): EditorState {
	return {
		handle: null,
		info: null,
		tool: 'select',
		brushRadius: BRUSH_DEFAULT,
		selection: new Set(),
		hovered: 0,
		display: null,
		viewport: null,
		cells: null,
		cellsReady: false,
		flags: new Set(),
		onlyFlagged: false,
		viewOnly: null,
		opRunning: null,
		preparing: null,
		preparingError: null
	};
}

/** The toolbar's line while an image's fine levels are still being built. */
export function preparingLabel(percent: number): string {
	return `Preparing image… ${Math.max(0, Math.min(99, Math.floor(percent)))}%`;
}

export const editor = writable<EditorState>(empty());

/** Label id of each dense index (0 = background). */
export let indexToId = new Uint32Array(1024);
/** Dense index of each label id seen so far. */
export const idToIndex = new Map<number, number>();
let maxIndex = 0;

/** Every tile received for the open image. */
export const tileCache = new TileCache(CPU_CACHE_BYTES);

/** Where per-index colours and flags go (the renderer's state texture). */
export interface IndexStateSink {
	setIndexState(indices: Uint32Array, rgbaFlags: Uint8Array): void;
}
let sink: IndexStateSink | null = null;

export function setIndexSink(s: IndexStateSink | null): void {
	sink = s;
}

function resetMaps(): void {
	indexToId = new Uint32Array(1024);
	idToIndex.clear();
	maxIndex = 0;
	pendingHidden.clear();
	tileCache.clear();
}

/** A new image is open: everything about the previous one is dropped. */
export function setOpened(info: OpenInfo): void {
	noteOpened(info);
	resetMaps();
	const { tool, brushRadius } = get(editor);
	editor.set({
		...empty(),
		// The tool in hand stays in hand from image to image.
		tool,
		brushRadius,
		handle: info.handle,
		info,
		display: defaultDisplay(info),
		cellsReady: info.cells_ready,
		preparing: info.channels.some((c) => c.ready_from > 0) ? 0 : null,
		viewOnly: !info.editable && !info.preview ? (info.view_only_reason ?? 'this mask cannot be edited') : null
	});
}

/**
 * Why edit tools are disabled right now, or null when they may be used:
 * "Indexing cells…" until the cell index is ready, the scan's error if it
 * failed. (A view-only mask is refused by Rust and shown by its badge.)
 */
export function editBlockedReason(s: EditorState): string | null {
	if (!s.info || s.cellsReady) return null;
	if (s.cells?.error) return `Could not index the cells: ${s.cells.error.message}`;
	return 'Indexing cells…';
}

export function closeEditor(): void {
	resetMaps();
	// The tool in hand (and its size) stays in hand while the next image opens:
	// PgDn while brushing must not put the brush down (setOpened reads them back).
	const { tool, brushRadius } = get(editor);
	editor.set({ ...empty(), tool, brushRadius });
}

/** Record the `(index, id)` pairs a tile batch (or the cell list) announced. */
export function addIndexPairs(pairs: Iterable<readonly [number, number]>): void {
	const added: number[] = [];
	for (const [index, id] of pairs) {
		if (index >= indexToId.length) {
			let n = indexToId.length;
			while (n <= index) n *= 2;
			const grown = new Uint32Array(n);
			grown.set(indexToId);
			indexToId = grown;
		}
		if (indexToId[index] === id) continue;
		indexToId[index] = id;
		idToIndex.set(id, index);
		maxIndex = Math.max(maxIndex, index);
		added.push(index);
	}
	if (added.length) pushIndexState(added);
}

export function setCells(cells: CellsInfo): void {
	if (cells.ready) addIndexPairs(cells.cells.map((c) => [c.index, c.id] as const));
	editor.update((s) => ({ ...s, cells, cellsReady: cells.ready }));
}

function flagsFor(id: number, s: EditorState): number {
	let f = 0;
	if (s.selection.has(id)) f |= FLAG_SELECTED;
	if (s.flags.has(id)) f |= FLAG_FLAGGED;
	else if (s.onlyFlagged) f |= FLAG_DIMMED;
	if (pendingHidden.has(id)) f |= FLAG_HIDDEN;
	return f;
}

/** Cells whose delete has been asked for and not yet answered: drawn as background meanwhile. */
const pendingHidden = new Set<number>();

/**
 * Draw these cells as background now, before Rust answers (a delete shown in
 * the frame of the key press). {@link unhide} when the answer is applied or
 * the edit fails: the label tiles then say the truth either way.
 */
export function hideOptimistically(ids: Iterable<number>): void {
	const list = [...ids];
	for (const id of list) pendingHidden.add(id);
	pushIds(list);
}

export function unhide(ids: Iterable<number>): void {
	const list = [...ids].filter((id) => pendingHidden.delete(id));
	pushIds(list);
}

/** Whether a cell is drawn hidden (tests). */
export function isHidden(id: number): boolean {
	return pendingHidden.has(id);
}

function rgbaFor(indices: ArrayLike<number>, s: EditorState): Uint8Array {
	const rgba = new Uint8Array(indices.length * 4);
	for (let k = 0; k < indices.length; k++) {
		const id = indexToId[indices[k]];
		rgba.set(hashColor(id), k * 4);
		rgba[k * 4 + 3] = flagsFor(id, s);
	}
	return rgba;
}

function pushIndexState(indices: number[]): void {
	if (!sink || !indices.length) return;
	const list = Uint32Array.from(indices);
	sink.setIndexState(list, rgbaFor(list, get(editor)));
}

function pushIds(ids: Iterable<number>): void {
	const indices: number[] = [];
	for (const id of ids) {
		const index = idToIndex.get(id);
		if (index !== undefined) indices.push(index);
	}
	pushIndexState(indices);
}

/** Rebuild every index's colour and flags, and hand them to the renderer. */
export function refreshIndexState(): { indices: Uint32Array; rgba: Uint8Array } {
	const list: number[] = [];
	for (let i = 1; i <= maxIndex; i++) if (indexToId[i] !== 0) list.push(i);
	const indices = Uint32Array.from(list);
	const rgba = rgbaFor(indices, get(editor));
	sink?.setIndexState(indices, rgba);
	return { indices, rgba };
}

/**
 * The open image's flagged cells, and whether only they are shown (the cell
 * list's **Only flagged**): every other cell is dimmed. Pushed to the renderer.
 */
export function setFlagState(flagged: Iterable<number>, onlyFlagged: boolean): void {
	editor.update((s) => ({ ...s, flags: new Set(flagged), onlyFlagged }));
	refreshIndexState();
}

function setSelection(next: Set<number>): void {
	const before = get(editor).selection;
	editor.update((s) => ({ ...s, selection: next }));
	const changed = new Set<number>();
	for (const id of before) if (!next.has(id)) changed.add(id);
	for (const id of next) if (!before.has(id)) changed.add(id);
	pushIds(changed);
}

/** Click: select `id` alone, or add it (`additive`). Id 0 (background) clears, unless additive. */
export function select(id: number, additive: boolean): void {
	const current = get(editor).selection;
	if (id === 0) {
		if (!additive) setSelection(new Set());
		return;
	}
	setSelection(additive ? new Set([...current, id]) : new Set([id]));
}

/** Box select: these ids, replacing the selection unless `additive`. */
export function selectMany(ids: Iterable<number>, additive = false): void {
	const next = new Set(additive ? get(editor).selection : []);
	for (const id of ids) if (id !== 0) next.add(id);
	setSelection(next);
}

export function clearSelection(): void {
	setSelection(new Set());
}

/**
 * The cell list (ascending id) after an edit: `removed` ids out, `changed` ones replaced or added, still in
 * ascending id. One pass over the list plus a sort of the few new ids: an edit touches a handful of
 * cells, and the list can hold 100 000 (a whole rebuild and sort per edit cost tens of ms there).
 */
export function updateCells(cells: readonly CellStat[], removed: ReadonlySet<number>, changed: readonly CellStat[]): CellStat[] {
	// An edit touches a few cells: find each by binary search and splice (a native copy)
	// rather than walking 100k rows in JS. Many touched cells (a whole-image op) take one merge pass.
	if (removed.size + changed.length > SPLICE_LIMIT) return mergeCells(cells, removed, changed);
	const out = cells.slice();
	for (const id of removed) {
		const at = lowerBound(out, id);
		if (at < out.length && out[at].id === id) out.splice(at, 1);
	}
	for (const c of changed) {
		if (removed.has(c.id)) continue;
		const at = lowerBound(out, c.id);
		if (at < out.length && out[at].id === c.id) out[at] = c;
		else out.splice(at, 0, c);
	}
	return out;
}

/** Above this many touched cells, {@link updateCells} walks the list once instead of splicing. */
const SPLICE_LIMIT = 256;

/** The first position in `cells` (ascending id) whose id is at least `id`. */
export function lowerBound(cells: readonly CellStat[], id: number): number {
	let lo = 0;
	let hi = cells.length;
	while (lo < hi) {
		const mid = (lo + hi) >>> 1;
		if (cells[mid].id < id) lo = mid + 1;
		else hi = mid;
	}
	return lo;
}

function mergeCells(cells: readonly CellStat[], removed: ReadonlySet<number>, changed: readonly CellStat[]): CellStat[] {
	const update = new Map(changed.map((c) => [c.id, c]));
	const kept: CellStat[] = [];
	for (const c of cells) {
		if (removed.has(c.id)) continue;
		const now = update.get(c.id);
		if (now) update.delete(c.id);
		kept.push(now ?? c);
	}
	if (update.size === 0) return kept;
	// New ids: merged into place.
	const added = [...update.values()].filter((c) => !removed.has(c.id)).sort((a, b) => a.id - b.id);
	const out: CellStat[] = [];
	let i = 0;
	for (const c of added) {
		while (i < kept.length && kept[i].id < c.id) out.push(kept[i++]);
		out.push(c);
	}
	while (i < kept.length) out.push(kept[i++]);
	return out;
}

/** Patches label tiles where they are drawn: the renderer (its GPU texture and the CPU tile). */
export interface LabelPatcher {
	patch(p: LabelPatch): void;
	/** The same for a tile of a coarser level. */
	patchLevel?(level: number, p: LabelPatch): void;
}

/**
 * Apply what Rust returned for an edit, undo or redo: register its new
 * indices, patch the level-0 label tiles (through `patcher`, else the CPU
 * tile alone), patch the coarser tiles it made stale from those same patches
 * (`coarsePatches`, so nothing is refetched; without an open image they are
 * dropped), and update the cell list. The selection becomes `selection`
 * when given (the merged cell after a merge, none after a delete); otherwise
 * removed cells leave it. A result with `edit_id` 0 changed nothing.
 */
export function applyEditResult(r: EditResult, patcher: LabelPatcher | null, selection?: Iterable<number>): void {
	const m = r.meta;
	if (m.edit_id === 0) return;
	const opened = get(editor).handle;
	if (opened !== null) noteEdited(opened); // the next edit ends "Undo recovered edits"
	addIndexPairs(m.new_indices);
	addIndexPairs(m.changed.map((c) => [c.index, c.id] as const));
	for (const p of r.patches) {
		if (patcher) {
			patcher.patch(p);
		} else {
			const t = tileCache.peek(tileKey(0, 0, p.tx, p.ty));
			if (t) patchTile(t, p);
		}
	}
	const info = get(editor).info;
	for (const [level, tx, ty] of m.coarse_invalid) {
		const key = tileKey(0, level, tx, ty);
		if (!info) {
			tileCache.delete(key);
			continue;
		}
		for (const cp of coarsePatches(r.patches, level, tx, ty, info.width, info.height, info.tile)) {
			if (patcher?.patchLevel) {
				patcher.patchLevel(level, cp);
			} else {
				const t = tileCache.peek(key);
				if (t) patchTile(t, cp);
			}
		}
	}

	const removed = new Set(m.removed);
	editor.update((s) => {
		if (!s.cells?.ready) return s;
		const cells = updateCells(s.cells.cells, removed, m.changed);
		return { ...s, cells: { ...s.cells, cells, max_id: m.max_id } };
	});
	const current = get(editor).selection;
	setSelection(selection ? new Set(selection) : new Set([...current].filter((id) => !removed.has(id))));
}

/** The dense index at tile-local pixel `(lx, ly)` of a label tile (which has a 1-pixel apron). */
function labelAt(t: Tile, lx: number, ly: number): number {
	return t.data[(ly + 1) * (t.w + 2) + lx + 1];
}

function inImage(info: OpenInfo, x: number, y: number): boolean {
	return x >= 0 && y >= 0 && x < info.width && y < info.height;
}

/** The label id at image pixel `(x, y)`, exact: the cached level-0 tile, else Rust. */
export async function pickAt(x: number, y: number): Promise<number> {
	const s = get(editor);
	if (!s.info || s.handle === null || !inImage(s.info, x, y)) return 0;
	const xi = Math.floor(x);
	const yi = Math.floor(y);
	const T = s.info.tile;
	const tx = Math.floor(xi / T);
	const ty = Math.floor(yi / T);
	const t = tileCache.get(tileKey(0, 0, tx, ty)); // a use: refreshes its place in the LRU
	if (t) return indexToId[labelAt(t, xi - tx * T, yi - ty * T)];
	return pickExact(s.handle, xi, yi);
}

/** The label id at `(x, y)` from the displayed level (or the nearest coarser cached one): instant, approximate. */
export function pickCoarse(x: number, y: number): number {
	const s = get(editor);
	if (!s.info || !inImage(s.info, x, y)) return 0;
	const T = s.info.tile;
	const first = s.viewport ? levelFor(s.viewport.zoom, s.info.levels) : 0;
	for (let level = first; level < s.info.levels; level++) {
		const lx = Math.floor(x / 2 ** level);
		const ly = Math.floor(y / 2 ** level);
		const tx = Math.floor(lx / T);
		const ty = Math.floor(ly / T);
		const key = tileKey(0, level, tx, ty);
		if (!tileCache.has(key)) continue;
		const t = tileCache.get(key)!; // a use: refreshes its place in the LRU
		return indexToId[labelAt(t, lx - tx * T, ly - ty * T)];
	}
	return 0;
}

// ── saving ─────────────────────────────────────────────────

/** The last save event of every store of the window, by handle (closing stores too). */
export const saveStates = writable<ReadonlyMap<number, SaveEvent>>(new Map());

const UNSAVED: ReadonlySet<SaveState> = new Set(['dirty', 'saving', 'error', 'conflict']);

/** True while any store's last save event says its edits are not all on disk. */
export const unsavedEdits: Readable<boolean> = derived(saveStates, (m) =>
	[...m.values()].some((e) => UNSAVED.has(e.state))
);

export function recordSaveEvent(e: SaveEvent): void {
	saveStates.update((m) => new Map(m).set(e.handle, e));
	noteSaved(e);
}

/** Why the open image cannot be edited now: a save conflict waits for the person (Rust `IN_CONFLICT`). */
export const IN_CONFLICT = 'The mask was changed outside the editor: choose Keep my edits or Discard before editing it further';

export function conflictReason(handle: number | null, states: ReadonlyMap<number, SaveEvent>): string | null {
	return handle !== null && states.get(handle)?.state === 'conflict' ? IN_CONFLICT : null;
}

/** Follow every store's save events for the life of the window (desktop; a no-op in a browser). */
export function watchSaveEvents(): () => void {
	let stopped = false;
	let unlisten: (() => void) | null = null;
	onSaveEvent(recordSaveEvent)
		.then((fn) => {
			if (stopped) fn();
			else unlisten = fn;
		})
		.catch(() => {});
	return () => {
		stopped = true;
		unlisten?.();
		unlisten = null;
	};
}

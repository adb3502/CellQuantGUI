/**
 * The editor's state: one writable store for the UI, and beside it the maps
 * between Rust's dense display indices and label ids, and the CPU tile cache
 * that picking reads.
 */
import { get, writable } from 'svelte/store';
import { pickExact } from './core';
import { defaultDisplay, hashColor, type DisplaySettings } from './display';
import type { CellsInfo, OpenInfo, Tile } from './protocol';
import { FLAG_DIMMED, FLAG_FLAGGED, FLAG_SELECTED } from './renderer';
import { CPU_CACHE_BYTES, TileCache, tileKey } from './tilecache';
import { levelFor, type Viewport } from './viewport';

/** The active tool. Later tasks add the editing tools. */
export type Tool = 'select' | 'brush';

/** Saving state; Task 5 fills it in. */
export type SaveState = 'idle';

export interface EditorState {
	handle: number | null;
	info: OpenInfo | null;
	tool: Tool;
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
	save: SaveState;
	/** Why this mask cannot be edited, when it cannot (not for previews). */
	viewOnly: string | null;
}

function empty(): EditorState {
	return {
		handle: null,
		info: null,
		tool: 'select',
		selection: new Set(),
		hovered: 0,
		display: null,
		viewport: null,
		cells: null,
		cellsReady: false,
		flags: new Set(),
		onlyFlagged: false,
		save: 'idle',
		viewOnly: null
	};
}

export const editor = writable<EditorState>(empty());

/** Label id of each dense index (0 = background). */
export let indexToId = new Uint32Array(1024);
/** Dense index of each label id seen so far. */
export const idToIndex = new Map<number, number>();
let maxIndex = 0;

/** Every tile received for the open image. */
export const tileCache = new TileCache(CPU_CACHE_BYTES);

/** For f32 channels: the plane's value range, once known (the **Reset** contrast). */
export const planeRanges = new Map<number, [number, number]>();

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
	tileCache.clear();
	planeRanges.clear();
}

/** A new image is open: everything about the previous one is dropped. */
export function setOpened(info: OpenInfo): void {
	resetMaps();
	editor.set({
		...empty(),
		handle: info.handle,
		info,
		display: defaultDisplay(info),
		cellsReady: info.cells_ready,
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
	editor.set(empty());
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
	return f;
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
	const t = tileCache.peek(tileKey(0, 0, tx, ty));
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
		const t = tileCache.peek(tileKey(0, level, tx, ty));
		if (t) return indexToId[labelAt(t, lx - tx * T, ly - ty * T)];
	}
	return 0;
}

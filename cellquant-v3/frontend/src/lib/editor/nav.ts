/**
 * Moving around a project in the editor: the cell list's order (sort and
 * filter) and Tab through it, the next and previous image and condition, the
 * display settings an image hands to the next, and the preload of the open
 * image's two neighbours as read-only previews.
 *
 * Everything but {@link Preloader} is pure.
 */
import type { CellFlagsResponse } from '$api/client';
import type { ConditionInfo } from '$api/types';
import { closeImage, fetchTiles, openImage } from './core';
import { defaultDisplay, MAX_VISIBLE_CHANNELS, type DisplaySettings } from './display';
import { isTypingTarget } from './keys';
import { parseEditorQuery, resolveDeepLink, type EditorKind, type ProjectConditions } from './kinds';
import type { CellStat, MaskKind, OpenInfo, Tile, TileReq } from './protocol';
import { centreOnBox, fit, limitToReady, tilesForView, type Viewport } from './viewport';

// ── cells ──────────────────────────────────────────────────

/** A cell as `editor_cells` lists it: id, dense index, area and bbox (Rust's `CellStatIdx`). */
export type CellStatIdx = CellStat;

export type CellSort = 'id' | 'area' | 'flag';

/** Whether a cell is flagged: a `Set` of ids or a `Map` of id → flags both answer. */
export interface FlagLookup {
	has(id: number): boolean;
}

const byId = (a: CellStat, b: CellStat) => a.id - b.id;

/**
 * The cells in list order: by id; by area (smallest first, then id); or
 * flagged first, then by id. Cells already in id order are returned as they
 * are for the id sort; otherwise a new array.
 */
export function sortCells(cells: readonly CellStat[], sort: CellSort, flags: FlagLookup): readonly CellStat[] {
	// The editor keeps its cells in ascending id: the id order is the list itself, not a 100k-row copy and sort.
	if (sort === 'id' && ascendingIds(cells)) return cells;
	const out = cells.slice();
	if (sort === 'area') return out.sort((a, b) => a.area - b.area || a.id - b.id);
	if (sort === 'flag') {
		const rank = (c: CellStat) => (flags.has(c.id) ? 0 : 1);
		return out.sort((a, b) => rank(a) - rank(b) || a.id - b.id);
	}
	return out.sort(byId);
}

/** The list as shown: filtered to the flagged cells when `onlyFlagged`, then sorted. */
export function cellOrder(
	cells: readonly CellStat[],
	sort: CellSort,
	flags: FlagLookup,
	onlyFlagged: boolean
): readonly CellStat[] {
	return sortCells(onlyFlagged ? cells.filter((c) => flags.has(c.id)) : cells, sort, flags);
}

function ascendingIds(cells: readonly CellStat[]): boolean {
	for (let i = 1; i < cells.length; i++) if (cells[i - 1].id >= cells[i].id) return false;
	return true;
}

/** How many of `flagged` are among `cells` (ascending id): binary searches, not a pass over every cell. */
export function countPresent(cells: readonly CellStat[], flagged: Iterable<number>): number {
	let n = 0;
	for (const id of flagged) {
		let lo = 0;
		let hi = cells.length;
		while (lo < hi) {
			const mid = (lo + hi) >>> 1;
			if (cells[mid].id < id) lo = mid + 1;
			else hi = mid;
		}
		if (lo < cells.length && cells[lo].id === id) n++;
	}
	return n;
}

/**
 * The cell after (`dir` 1) or before (-1) `currentId` in `order`, wrapping at
 * both ends. With no current cell (or one not in the list) it is the first,
 * or the last going back. Null for an empty list.
 */
export function nextCell(order: readonly CellStat[], currentId: number | null, dir: 1 | -1): CellStat | null {
	const n = order.length;
	if (n === 0) return null;
	const at = currentId === null ? -1 : order.findIndex((c) => c.id === currentId);
	if (at < 0) return dir === 1 ? order[0] : order[n - 1];
	return order[(at + dir + n) % n];
}

/**
 * Centre the view on a cell. The zoom stays when the cell already fits well
 * at it (no new tile level to fetch); otherwise {@link centreOnBox} zooms to it.
 */
export function centreOnCell(v: Viewport, bbox: [number, number, number, number]): Viewport {
	const [x0, y0, x1, y1] = bbox;
	const w = Math.max(1, x1 - x0) * v.zoom;
	const h = Math.max(1, y1 - y0) * v.zoom;
	const fits = w <= 0.8 * v.width && h <= 0.8 * v.height;
	const visible = Math.max(w, h) >= 8;
	if (fits && visible) return { ...v, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 };
	return centreOnBox(v, bbox);
}

/** The engine's flags with numeric ids. */
export function flagMap(r: CellFlagsResponse): Map<number, string[]> {
	const m = new Map<number, string[]>();
	for (const [k, v] of Object.entries(r.flags)) m.set(Number(k), v);
	return m;
}

/** What the engine said about an image's results (`/flags`), for the cell list's note. */
export interface FlagsSummary {
	quantified: boolean;
	stale: boolean;
	projectQuantified: boolean;
	/** `"ctcf"`, `"other"` (results without CTCF columns, such as Nellie's alone) or null. */
	resultsSource: string | null;
	/** The mask is newer than the results (or they cannot be dated). */
	resultsOlder: boolean;
}

/** The line under the cell list's header about the results, or null when there is nothing to say. */
export function flagsNote(f: FlagsSummary): string | null {
	if (f.quantified && f.resultsOlder) {
		return 'The results are older than this mask: it was changed after it was quantified. QC rejections are not shown until it is quantified again.';
	}
	if (f.quantified && f.stale) {
		return 'Results are out of date: this image was edited after it was quantified. QC rejections are not shown until it is quantified again.';
	}
	if (f.quantified) return null;
	if (f.resultsSource === 'other') {
		return 'This project has no CTCF results (only other analyses, such as Nellie): there are no outlier or QC flags.';
	}
	// Nothing records "quantified, every cell rejected by QC": both look like no rows.
	if (f.projectQuantified) return 'No results for this image: it was not quantified, or no cell in it passed QC.';
	return 'Not quantified yet: there are no outlier or QC flags.';
}

/** The editor area: the image's stage. Cell stepping happens only on its canvas. */
export const EDITOR_AREA_ATTR = 'data-editor-area';

/** Whether a key may be a cell step: focus is on the image itself (its canvas in the editor area), not in a text field. */
export function cellNavAllowed(e: KeyboardEvent): boolean {
	const t = e.target;
	if (!(t instanceof HTMLCanvasElement) || isTypingTarget(t)) return false;
	return t.closest(`[${EDITOR_AREA_ATTR}]`) !== null;
}

// ── images and conditions ─────────────────────────────────

export interface NavTarget {
	condition: string;
	base: string;
}

export function imageList(conditions: readonly ConditionInfo[], cond: string | null): string[] {
	return conditions.find((c) => c.name === cond)?.image_sets.map((s) => s.base_name) ?? [];
}

/**
 * The next (1) or previous (-1) image of the condition; null past either
 * end (no wrapping, and never into another condition). With no image open,
 * the condition's first image.
 */
export function stepImage(
	conditions: readonly ConditionInfo[],
	cond: string | null,
	base: string | null,
	dir: 1 | -1
): NavTarget | null {
	const list = imageList(conditions, cond);
	if (!cond || list.length === 0) return null;
	const at = base === null ? -1 : list.indexOf(base);
	const next = at < 0 ? 0 : at + dir;
	return next >= 0 && next < list.length ? { condition: cond, base: list[next] } : null;
}

/**
 * The first image of the next (1) or previous (-1) condition that has
 * images; null when there is none that way. With no condition chosen, the
 * first condition with images.
 */
export function stepCondition(
	conditions: readonly ConditionInfo[],
	cond: string | null,
	dir: 1 | -1
): NavTarget | null {
	const at = conditions.findIndex((c) => c.name === cond);
	const start = at < 0 ? (dir === 1 ? 0 : conditions.length - 1) : at + dir;
	for (let i = start; i >= 0 && i < conditions.length; i += dir) {
		const c = conditions[i];
		if (c.image_sets.length) return { condition: c.name, base: c.image_sets[0].base_name };
	}
	return null;
}

/**
 * The image (and mask kind) an editor link asks for (`?condition=&base=&kind=`,
 * from Video "Edit ROIs" or Tracking "View masks"), checked against the open
 * project: a target for the leave guard, a plain message, or null when the URL
 * carries no link. The page applies the target like any other step (Task 11's
 * selection effect, owned here so every change of image goes one way).
 */
export function deepLinkTarget(
	url: URL,
	conditions: readonly ProjectConditions[]
): { ok: true; target: NavTarget & { kind: EditorKind } } | { ok: false; message: string } | null {
	const p = url.searchParams;
	if (!p.has('condition') && !p.has('base') && !p.has('kind')) return null;
	const r = resolveDeepLink(parseEditorQuery(url), conditions);
	if (!r.ok) return r;
	return { ok: true, target: { condition: r.condition, base: r.base, kind: r.kind } };
}

/** What the editor page does with its URL now ({@link deepLinkStep}). */
export type DeepLinkStep =
	| { do: 'nothing' }
	| { do: 'message'; key: string; message: string }
	| { do: 'open'; key: string; target: NavTarget & { kind: EditorKind } };

/**
 * The editor page's deep-link selection effect, decided here: a link is
 * applied once per link and project (`applied` is the key of the last one
 * applied; the result's `key` is the one to remember), and not while the
 * project's conditions are still loading. `open`: hand the target to the
 * leave guard (path `link`), like any other change of image.
 */
export function deepLinkStep(
	url: URL,
	conditions: readonly ProjectConditions[],
	sessionId: string | null,
	applied: string | null
): DeepLinkStep {
	const link = deepLinkTarget(url, conditions);
	if (link === null) return { do: 'nothing' };
	const key = `${url.search}|${sessionId ?? ''}`;
	if (key === applied) return { do: 'nothing' };
	if (sessionId && conditions.length === 0) return { do: 'nothing' }; // still loading
	return link.ok ? { do: 'open', key, target: link.target } : { do: 'message', key, message: link.message };
}

/** The images to preload around one: the next, then the previous, of the same condition. */
export function neighbours(conditions: readonly ConditionInfo[], cond: string, base: string): NavTarget[] {
	return [stepImage(conditions, cond, base, 1), stepImage(conditions, cond, base, -1)].filter(
		(t): t is NavTarget => t !== null
	);
}

// ── display settings from image to image ──────────────────

/**
 * The display for `info`, carried over from the image before: the mask
 * settings; each channel's visibility and colour, matched by channel name; and
 * a contrast range the person set by hand (one that differs from that image's
 * own auto range). An auto range stays the new image's own.
 */
export function carryDisplay(
	prev: DisplaySettings | null,
	prevInfo: OpenInfo | null,
	info: OpenInfo
): DisplaySettings {
	const d = defaultDisplay(info);
	if (!prev || !prevInfo) return d;
	const before = new Map(prevInfo.channels.map((c, i) => [c.name, i]));
	let shown = 0;
	const channels = d.channels.map((c, i) => {
		const j = before.get(info.channels[i].name);
		let out = c;
		if (j !== undefined && prev.channels[j]) {
			const p = prev.channels[j];
			const auto = prevInfo.channels[j];
			const manual = p.min !== auto.display_min || p.max !== auto.display_max;
			out = { ...c, visible: p.visible, color: [...p.color], ...(manual ? { min: p.min, max: p.max } : {}) };
		}
		if (out.visible && ++shown > MAX_VISIBLE_CHANNELS) out = { ...out, visible: false };
		return out;
	});
	return { ...d, channels, showMasks: prev.showMasks, maskMode: prev.maskMode, fillAlpha: prev.fillAlpha };
}

// ── preload ────────────────────────────────────────────────

export interface OpenKeyReq {
	session_id: string;
	condition: string;
	base_name: string;
	kind: MaskKind;
}

/** The identity of one mask's store, as the canvas keys its opens. */
export function openKey(req: OpenKeyReq): string {
	return JSON.stringify({
		session_id: req.session_id,
		condition: req.condition,
		base_name: req.base_name,
		kind: req.kind
	});
}

/** What a preview fetched, for the canvas to start from. */
export interface Preloaded {
	tiles: Tile[];
	/** `(dense index, id)` pairs the preview's tile batches announced (Rust announces each once per store). */
	pairs: [number, number][];
}

/**
 * Previews handed over by {@link Preloader.adopt}, by open key, until the
 * canvas opens that key ({@link takePreloaded}) or the next
 * {@link Preloader.update} closes the ones it never opened (the person moved
 * on again before it did).
 */
const handedOver = new Map<string, Entry>();

/**
 * What the canvas may use from an adopted preview of `key`, now opened as
 * `opened`. Image tiles depend only on the image's pyramid, so they are kept
 * whenever the channels are the same. Label tiles (and their index pairs) are
 * kept only when Rust upgraded the same store in place and recovered nothing:
 * a different store numbers its cells afresh, and a recovery changed them.
 */
export function takePreloaded(key: string, opened: OpenInfo): Preloaded | null {
	const s = handedOver.get(key);
	handedOver.delete(key);
	if (!s || !s.ready || s.handle === null || !s.info) return null;
	const sameChannels =
		s.info.channels.length === opened.channels.length &&
		s.info.channels.every((c, i) => c.name === opened.channels[i].name);
	const labelsOk = s.handle === opened.handle && opened.recovered_edits === 0 && opened.journal_notice === null;
	const tiles = s.tiles.filter((t) => (t.layer === 0 ? labelsOk : sameChannels));
	return { tiles, pairs: labelsOk ? s.pairs : [] };
}

export interface PreloadContext {
	sessionId: string;
	kind: MaskKind;
	/** The canvas size in device pixels: the previews fetch what a fit view of that size draws. */
	view: { width: number; height: number };
	/** The open image's display and info, which the neighbour inherits (which channels are drawn). */
	display: DisplaySettings | null;
	info: OpenInfo | null;
	/** The canvas's handle now: never closed from here. */
	currentHandle: () => number | null;
}

interface Entry {
	key: string;
	handle: number | null;
	info: OpenInfo | null;
	tiles: Tile[];
	pairs: [number, number][];
	/** Dropped (the person moved on) or handed over: stop, and close only if dropped. */
	state: 'loading' | 'ready' | 'dropped' | 'adopted';
	/** Its tiles were all fetched before it was handed over. */
	ready: boolean;
}

/** At most this many previews are open beside the canvas's image. */
export const MAX_PREVIEWS = 2;
/** At most this many tiles per preview: a fit view's few, and never more. */
const MAX_PREVIEW_TILES = 48;

/**
 * Keeps the open image's neighbours open as previews (`preview: true`: no
 * recovery, autosave or history; edits refused) with their fit-level tiles
 * fetched, so stepping to one shows it at once.
 *
 * Bounded: at most {@link MAX_PREVIEWS}, opened one after the other, each
 * fetching one batch of at most {@link MAX_PREVIEW_TILES} fit-level tiles.
 * The page calls {@link update} only once the open image's own tiles are
 * complete, so previews never compete with them. Moving on drops previews no
 * longer next door: one still opening is closed when it lands and fetches
 * nothing. Neighbours are images of the same condition, whose pyramids the
 * engine already warms when an image opens, so preloading builds nothing the
 * pyramid cache (and its per-account cap) would not hold anyway.
 *
 * One store per mask: Rust returns the same handle for every open of a key.
 * So an image the canvas takes over is {@link adopt}ed (handed over, never
 * closed), and nothing here closes the canvas's handle.
 */
export class Preloader {
	private entries = new Map<string, Entry>();
	/** Closes in flight, by key: an adopt of that key waits for them. */
	private closing = new Map<string, Promise<void>>();
	private chain: Promise<void> = Promise.resolve();

	get size(): number {
		return this.entries.size;
	}

	/** Preview exactly `targets` (the first {@link MAX_PREVIEWS}); drop every other preview. */
	update(targets: readonly NavTarget[], ctx: PreloadContext): void {
		// Handed over but never opened by the canvas (superseded): close them, unless still opening.
		for (const [key, e] of handedOver) {
			if (e.handle === null) continue;
			handedOver.delete(key);
			this.close(key, e.handle, ctx.currentHandle);
		}
		const wanted = new Map<string, OpenKeyReq>();
		for (const t of targets.slice(0, MAX_PREVIEWS)) {
			const req = { session_id: ctx.sessionId, condition: t.condition, base_name: t.base, kind: ctx.kind };
			wanted.set(openKey(req), req);
		}
		for (const [key, e] of this.entries) {
			if (!wanted.has(key)) this.drop(e, ctx.currentHandle);
		}
		for (const [key, req] of wanted) {
			if (this.entries.has(key)) continue;
			const e: Entry = { key, handle: null, info: null, tiles: [], pairs: [], state: 'loading', ready: false };
			this.entries.set(key, e);
			// One preview at a time. One dropped before its turn opens nothing.
			this.chain = this.chain.then(() => this.load(e, req, ctx));
		}
	}

	/**
	 * The canvas is about to open `key` as a full store: hand its preview over
	 * (it is not closed; what it fetched goes to {@link takePreloaded}), and
	 * wait for any close of that key still in flight, so the open cannot land
	 * on a store being closed.
	 */
	async adopt(key: string): Promise<void> {
		const e = this.entries.get(key);
		if (e) {
			this.entries.delete(key);
			e.ready = e.state === 'ready';
			e.state = 'adopted';
			handedOver.set(key, e);
		}
		await this.closing.get(key);
	}

	/** Forget every preview and close them (leaving the editor). */
	clear(currentHandle: () => number | null = () => null): void {
		for (const e of [...this.entries.values()]) this.drop(e, currentHandle);
		for (const [key, e] of handedOver) if (e.handle !== null) this.close(key, e.handle, currentHandle);
		handedOver.clear();
	}

	/** The session's stores were all closed elsewhere: forget the previews without closing anything. */
	forgetAll(): void {
		for (const e of this.entries.values()) e.state = 'adopted';
		this.entries.clear();
		handedOver.clear();
	}

	private drop(e: Entry, currentHandle: () => number | null): void {
		this.entries.delete(e.key);
		const wasLoading = e.state === 'loading';
		e.state = 'dropped';
		e.tiles = [];
		// One still opening is closed by load() when it lands.
		if (!wasLoading && e.handle !== null) this.close(e.key, e.handle, currentHandle);
	}

	private close(key: string, handle: number, currentHandle: () => number | null): void {
		if (handle === currentHandle()) return;
		const p = closeImage(handle)
			.catch(() => {})
			.finally(() => {
				if (this.closing.get(key) === p) this.closing.delete(key);
			});
		this.closing.set(key, p);
	}

	private async load(e: Entry, req: OpenKeyReq, ctx: PreloadContext): Promise<void> {
		// The state changes while this awaits (drop, adopt): always read it afresh.
		const now = (): Entry['state'] => e.state;
		if (now() !== 'loading') return;
		await this.closing.get(e.key);
		if (now() !== 'loading') return;
		let opened: OpenInfo;
		try {
			opened = await openImage({ ...req, preview: true });
		} catch {
			// A neighbour that cannot open is simply not preloaded.
			if (this.entries.get(e.key) === e) this.entries.delete(e.key);
			return;
		}
		e.handle = opened.handle;
		e.info = opened;
		if (now() === 'dropped') {
			this.close(e.key, opened.handle, ctx.currentHandle);
			return;
		}
		if (now() === 'adopted') return;
		try {
			const reqs = fitTiles(opened, ctx).slice(0, MAX_PREVIEW_TILES);
			const batch = await fetchTiles(opened.handle, reqs);
			if (now() === 'loading') {
				e.tiles = batch.tiles;
				e.pairs = batch.newIndices;
			}
		} catch {
			// Tiles that did not come are fetched by the canvas when the image opens.
		}
		if (now() === 'loading') e.state = 'ready';
		else if (now() === 'dropped') this.close(e.key, opened.handle, ctx.currentHandle);
	}
}

/** The tiles a fit view of the canvas's size draws for `info`: labels and the channels its display shows. */
function fitTiles(info: OpenInfo, ctx: PreloadContext): TileReq[] {
	const v = fit({ cx: 0, cy: 0, zoom: 1, width: ctx.view.width, height: ctx.view.height }, info.width, info.height);
	const display = carryDisplay(ctx.display, ctx.info, info);
	const layers = [0];
	display.channels.forEach((c, i) => c.visible && layers.push(1 + i));
	// A pyramid still being built: only the levels written so far.
	return limitToReady(tilesForView(v, info, layers, 0), info.channels.map((c) => c.ready_from));
}

/**
 * Settle promises in the order they were handed in: each result waits for
 * every earlier one. Clicks pick their cell asynchronously (from Rust when the
 * tile is not loaded yet), so a click and a shift-click made quickly must still
 * select in the order they were made.
 */
export function inOrder(): <T>(p: Promise<T>) => Promise<T> {
	let last: Promise<unknown> = Promise.resolve();
	return <T>(p: Promise<T>): Promise<T> => {
		const prev = last;
		const mine = prev.then(() => p);
		last = mine.catch(() => undefined);
		return mine;
	};
}

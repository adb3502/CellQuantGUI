<script lang="ts">
	/**
	 * The ROI editor's canvas: opens one mask with its image in the Rust core,
	 * fetches the tiles the view needs, draws them with WebGL2, and turns
	 * pointer and key input into view changes, hover and selection.
	 */
	import { onDestroy, onMount } from 'svelte';
	import { get } from 'svelte/store';
	import { showToast } from '$stores/toast';
	import {
		closeImage,
		edit,
		endStroke,
		fetchTiles,
		getCells,
		idsInRect,
		onCellsReady,
		onPyramidProgress,
		openImage,
		redo,
		runOp,
		save,
		undo
	} from '$lib/editor/core';
	import { nextMaskMode, toggleChannel, TOO_MANY_CHANNELS, type DisplaySettings } from '$lib/editor/display';
	import { actionFor, channelOf, EDIT_ACTIONS, isTypingTarget, NAV_ACTIONS, releases, TOOL_ACTIONS, type EditorAction } from '$lib/editor/keys';
	import { carryDisplay, centreOnCell, inOrder, takePreloaded } from '$lib/editor/nav';
	import { installEditorHooks, markAt, markFrame, markInput, markPhases, markPress, markTileBatch, markTilesComplete, perfEnabled } from '$lib/editor/perf';
	import {
		EditorError,
		toEditorError,
		type EditOp,
		type EditResult,
		type MaskKind,
		type MenuOp,
		type OpenInfo,
		type PyramidEvent,
		type TileReq
	} from '$lib/editor/protocol';
	import { EditorRenderer, NO_WEBGL2 } from '$lib/editor/renderer';
	import {
		addIndexPairs,
		applyEditResult,
		clearSelection,
		closeEditor,
		conflictReason,
		hideOptimistically,
		editor,
		idToIndex,
		pickAt,
		pickCoarse,
		refreshIndexState,
		saveStates,
		select,
		selectMany,
		setCells,
		setIndexSink,
		setOpened,
		tileCache,
		unhide
	} from '$lib/editor/state';
	import { tileKey } from '$lib/editor/tilecache';
	import { importRois as importRoisCall, openInFiji as openInFijiCall, previewImport as previewImportCall, type ImportPreview } from '$lib/editor/core';
	import { afterLeaving, describeRoiset, setCurrentImage, writeRoisetFor, type ImageRef } from '$lib/editor/imagej';
	import { createToolController, resizeBrush, type Tool, type ToolController, type ToolPointer, type ToolPreview } from '$lib/editor/tools';
	import {
		clientToDevice,
		fit,
		imageToScreen,
		limitToReady,
		oneToOne,
		panBy,
		screenToImage,
		tilesForView,
		takeBatches,
		tilesToFetch,
		zoomAt,
		type Viewport
	} from '$lib/editor/viewport';

	let {
		sessionId,
		condition,
		baseName,
		kind = 'cell',
		onready,
		onescape,
		onKindStep
	}: {
		sessionId: string;
		condition: string;
		baseName: string;
		kind?: MaskKind;
		/** The opened image's view first drew complete (once per image): time to preload its neighbours. */
		onready?: (info: OpenInfo) => void;
		/** Esc reached the selection: true when the page used it (it ended cell stepping), so the selection stays. */
		onescape?: () => boolean;
		/** K / Shift+K: open the next or previous available kind of this image (the page owns the kind). */
		onKindStep?: (dir: 1 | -1) => void;
	} = $props();

	/**
	 * Tile bytes per IPC call. The webview's main thread is held while an
	 * answer is handed over, about 5 ms per MB (measured: 2 MB 12 ms, 4 MB
	 * 22 ms), so 8-tile batches of 5 MB dropped frames at 16k, and 1.1 MB
	 * batches still pushed the pan p95 to 23-24 ms; half a megabyte (two
	 * label tiles) holds it about 3 ms.
	 */
	const BATCH_BYTES = 0.55 * 1024 * 1024;
	/**
	 * While the zoom keeps changing, only the coarsest level is fetched: each
	 * wheel step can show a new pyramid level, and streaming every level the
	 * zoom passes through (megabytes of tiles over IPC) dropped frames at fit
	 * on a 16k image. The tiles of the level the zoom settles on are fetched
	 * this long after its last change; the coarser tiles already held are
	 * drawn meanwhile.
	 */
	const ZOOM_SETTLE_MS = 120;
	/**
	 * Tile batches in flight at once. Every batch the view needed used to go
	 * out together (48 tiles, ~40 MB, after a zoom at fit), and their answers
	 * landed in a burst. The next batch goes when one lands; three small
	 * ones keep the IPC busy (each answer takes ~20-50 ms to arrive).
	 */
	const MAX_BATCHES_IN_FLIGHT = 3;
	let flights = { gen: -1, n: 0 };
	/** A press that moves less than this (CSS pixels) is a click. */
	const CLICK_SLOP = 4;
	const ZOOM_STEP = 1.25;

	let host: HTMLDivElement;
	let canvas: HTMLCanvasElement;
	let renderer: EditorRenderer | null = null;
	let noWebgl = $state(false);
	let message = $state<string | null>(null);
	let opening = $state(false);
	let band = $state<{ left: number; top: number; width: number; height: number } | null>(null);
	/** The active tool's preview in CSS pixels of the canvas, redrawn with every frame. */
	let overlay = $state<Overlay | null>(null);

	let view: Viewport = { cx: 0, cy: 0, zoom: 1, width: 0, height: 0 };
	let info: OpenInfo | null = null;
	let handle: number | null = null;
	let openKey = '';
	let generation = 0;
	let needsFit = false;
	let drawQueued = false;
	let zoomChangedAt = -Infinity;
	let settleTimer: ReturnType<typeof setTimeout> | null = null;
	let tilesMarked = false;
	let firstPixelsMarked = false;
	/**
	 * Per channel, the finest pyramid level that can be read: while a large image's fine levels are
	 * still being built, its tiles are asked for at this level (and drawn finer once they land).
	 */
	let readyFrom: number[] = [];
	/** The latest pyramid progress of each store, kept for an open that has not answered yet. */
	const pyramidEvents = new Map<number, PyramidEvent>();
	/** A tile load failed for this image: stop asking until it is opened again. */
	let loadFailed = false;
	const inflight = new Set<string>();
	let lastDisplay: DisplaySettings | null = null;
	/** The last opened image and its display, which the next image inherits. */
	let carried: { display: DisplaySettings | null; info: OpenInfo } | null = null;
	/**
	 * Bumped by every applied edit. A label tile fetched before an edit but
	 * arriving after it holds the old labels: it is dropped and fetched again.
	 */
	let labelEpoch = 0;
	/** Edits run one after another, so their results apply in order. */
	let editQueue: Promise<void> = Promise.resolve();
	/** Edits queued or in flight: tile fetches wait for them (see `requestTiles`). */
	let editsPending = 0;
	/** The view-only toast is shown for the first edit shortcut of an image only. */
	let viewOnlyToastShown = false;

	const dpr = () => window.devicePixelRatio || 1;

	/** Device pixels per CSS pixel of the canvas as it is now (its backing size over its on-screen size). */
	function canvasScale(): number {
		const r = canvas.getBoundingClientRect();
		return r.width > 0 ? canvas.width / r.width : 1;
	}

	/** Show one error per image: the first is the one that explains the rest. */
	function report(e: unknown, what: string) {
		if (message === null) message = describe(toEditorError(e), what);
	}

	// ── drawing and tiles ──────────────────────────────────

	function requestDraw() {
		if (drawQueued) return;
		drawQueued = true;
		requestAnimationFrame(frame);
	}

	function frame() {
		drawQueued = false;
		// While the context is lost nothing can be drawn; the restore redraws.
		if (!renderer || renderer.contextLost) return;
		const start = performance.now();
		renderer.draw(view);
		drawOverlay();
		markFrame(start, renderer.lastUploadBytes);
		if (info && renderer.lastDrawCovered && !firstPixelsMarked) {
			firstPixelsMarked = true;
			markAt('first-pixels');
		}
		// Tiles left for the next frames by the per-frame upload budget.
		if (renderer.uploadsDeferred) requestDraw();
		if (info && renderer.lastDrawComplete && !tilesMarked) {
			tilesMarked = true;
			markTilesComplete();
			onready?.(info);
		}
		requestTiles();
	}

	function setView(v: Viewport) {
		if (v.zoom !== view.zoom) zoomChangedAt = performance.now();
		view = v;
		editor.update((s) => ({ ...s, viewport: v }));
		requestDraw();
	}

	/** Layers the view draws: labels, and each visible channel. */
	function layers(): number[] {
		const d = get(editor).display;
		const out = [0];
		d?.channels.forEach((c, i) => c.visible && out.push(1 + i));
		return out;
	}

	/**
	 * Fetch what the view needs and does not have. Every frame also marks the
	 * tiles it needs as used, so the CPU cache evicts off-screen tiles first.
	 */
	function requestTiles() {
		if (!info || handle === null || view.width <= 0) return;
		const needed = limitToReady(tilesForView(view, info, layers()), readyFrom);
		const keys = needed.map((r) => tileKey(r.layer, r.level, r.tx, r.ty));
		tileCache.touch([...keys].reverse()); // the most needed (the coarsest) ends up the most recent
		if (loadFailed) return;
		// A stroke in progress, and any edit, goes first: they share the IPC with the tiles, and tile
		// batches answered ahead of an edit delayed it by tens of ms. Only the coarsest level then.
		const settling = performance.now() - zoomChangedAt < ZOOM_SETTLE_MS || gesture?.kind === 'tool' || editsPending > 0;
		if (settling && settleTimer === null) {
			settleTimer = setTimeout(() => {
				settleTimer = null;
				requestTiles();
				requestDraw();
			}, ZOOM_SETTLE_MS);
		}
		const reqs = tilesToFetch(needed, (_, i) => tileCache.has(keys[i]) || inflight.has(keys[i]), settling, info.levels - 1);
		const busy = flights.gen === generation ? flights.n : 0;
		for (const batch of takeBatches(reqs, tileBytes, BATCH_BYTES, MAX_BATCHES_IN_FLIGHT - busy)) load(batch);
	}

	/** About how many bytes a tile of `r` is: a full 512 tile with its apron (labels u32, channels by dtype). */
	function tileBytes(r: TileReq): number {
		const T = (info?.tile ?? 512) + 2;
		const perPixel = r.layer === 0 ? 4 : info?.channels[r.layer - 1]?.dtype === 'u16' ? 2 : 4;
		return T * T * perPixel;
	}

	function load(reqs: TileReq[]) {
		const gen = generation;
		const epoch = labelEpoch;
		const h = handle!;
		const keys = reqs.map((r) => tileKey(r.layer, r.level, r.tx, r.ty));
		keys.forEach((k) => inflight.add(k));
		if (flights.gen !== gen) flights = { gen, n: 0 };
		flights.n++;
		const sent = performance.now();
		fetchTiles(h, reqs)
			.then((batch) => {
				if (gen !== generation) return;
				const landed = performance.now();
				// Indices first: the tiles below may use them.
				addIndexPairs(batch.newIndices);
				for (const t of batch.tiles) {
					if (t.layer === 0 && epoch !== labelEpoch) continue; // read before an edit: refetched
					const key = tileKey(t.layer, t.level, t.tx, t.ty);
					tileCache.put(key, t);
					// A replacement (a refetch after an edit) goes up now; a new tile is uploaded by the
					// frames that draw it, within their budget, not all in this callback.
					if (renderer?.has(key)) renderer.upload(t);
				}
				const mb = batch.tiles.reduce((n, t) => n + t.data.byteLength, 0) / 1048576;
				markTileBatch(sent, landed - sent, performance.now() - landed, mb);
				requestDraw();
			})
			.catch((e) => {
				if (gen !== generation) return;
				loadFailed = true;
				report(e, 'Could not load the image');
			})
			.finally(() => {
				if (flights.gen === gen) flights.n--;
				if (gen === generation) {
					keys.forEach((k) => inflight.delete(k));
					requestDraw(); // the next batch, if the view still needs tiles
				}
			});
	}

	function describe(e: EditorError, what: string): string {
		if (e.kind === 'Conflict') return 'The mask file changed on disk. Open the image again to see the new masks.';
		if (e.kind === 'EngineUnavailable') return `${what}: the analysis engine is not running.`;
		return `${what}: ${e.message}`;
	}

	// ── opening ────────────────────────────────────────────

	async function open(req: { session_id: string; condition: string; base_name: string; kind: MaskKind }) {
		const gen = ++generation;
		// The previous image's edits (a mask operation can run for minutes) must not hold this one's up.
		editQueue = Promise.resolve();
		const key = JSON.stringify(req);
		const previous = handle;
		const previousKey = openKey;
		// The display settings go on to the next image (Task 9); a failed open keeps the last good ones.
		if (info && get(editor).display) carried = { display: get(editor).display, info };
		// Leaving an image: save it now (not awaited; the close below also makes its save due).
		if (previous !== null && previousKey !== key && info && info.editable && !info.preview) save(previous).catch(() => {});
		const leaving = previous !== null && previousKey !== key ? leavingImage(previous, previousKey) : null;
		openKey = key;
		handle = null;
		info = null;
		inflight.clear();
		tilesMarked = false;
		firstPixelsMarked = false;
		readyFrom = [];
		pyramidEvents.clear();
		loadFailed = false;
		viewOnlyToastShown = false;
		message = null;
		opening = true;
		closeEditor();
		renderer?.setImage(null);
		requestDraw();
		if (previous !== null && previousKey !== key) closeImage(previous).catch(() => {});
		if (leaving) void afterLeaving(leaving.handle, leaving.ref, leaving.cells, leaving.editable);
		setCurrentImage(null);
		markInput('open');

		let opened: OpenInfo;
		try {
			markAt('open-sent');
			opened = await openImage({ ...req, preview: false });
			markAt('open-answered');
		} catch (e) {
			if (gen === generation) {
				report(e, 'Could not open the image');
				opening = false;
			}
			return;
		}
		if (gen !== generation) {
			// Superseded. Close it unless the newer request is for the same mask (same store).
			if (openKey !== key) closeImage(opened.handle).catch(() => {});
			return;
		}
		opening = false;
		info = opened;
		handle = opened.handle;
		readyFrom = opened.channels.map((c) => c.ready_from);
		setOpened(opened);
		const progress = pyramidEvents.get(opened.handle);
		if (progress) applyPyramid(progress);
		setCurrentImage(req, cellCount, opened.editable && !opened.preview);
		if (!opened.preview) {
			// The editor page's JournalNotice says the rest (and offers to undo them).
			if (opened.recovered_edits > 0) {
				showToast(`Recovered ${opened.recovered_edits} unsaved edit(s) on ${req.condition}/${req.base_name}`, 'info');
			}
		}
		renderer?.setImage(opened);
		const display = carryDisplay(carried?.display ?? null, carried?.info ?? null, opened);
		editor.update((s) => ({ ...s, display }));
		lastDisplay = display;
		renderer?.setDisplay(display);
		// What a preview of this image already fetched (Task 9's preload).
		const seed = takePreloaded(key, opened);
		if (seed) {
			addIndexPairs(seed.pairs);
			for (const t of seed.tiles) {
				tileCache.put(tileKey(t.layer, t.level, t.tx, t.ty), t);
				renderer?.upload(t);
			}
		}
		refreshIndexState();
		needsFit = true;
		fitIfSized();
		requestDraw();

		try {
			const cells = await getCells(opened.handle);
			if (gen === generation && (cells.ready || cells.error)) setCells(cells);
		} catch (e) {
			if (gen === generation) report(e, 'Could not index the cells');
		}
	}

	/** The open image's pyramid moved on: draw the levels that landed, and say how far it is. */
	function applyPyramid(ev: PyramidEvent) {
		if (ev.handle !== handle) return;
		pyramidEvents.delete(ev.handle);
		readyFrom = ev.ready_from;
		const preparing = ev.complete || ev.error ? null : ev.percent;
		editor.update((s) => (s.handle === ev.handle ? { ...s, preparing, preparingError: ev.error } : s));
		if (ev.complete) markAt('full-quality');
		requestDraw();
	}

	function fitIfSized() {
		if (!needsFit || !info || view.width <= 0 || view.height <= 0) return;
		needsFit = false;
		setView(fit(view, info.width, info.height));
	}

	// ── actions (keys and toolbar) ─────────────────────────

	function updateDisplay(change: (d: DisplaySettings) => DisplaySettings) {
		editor.update((s) => (s.display ? { ...s, display: change(s.display) } : s));
	}

	// ── edits ──────────────────────────────────────────────

	/**
	 * Delete, merge, undo or redo through the Rust core, one at a time, and
	 * apply what it returns. A view-only mask refuses with a toast (once per
	 * image); edits wait in Rust until the cell index is ready.
	 */
	function runEdit(action: EditorAction, fromKey: boolean) {
		const s = get(editor);
		if (!info || handle === null) return;
		if (refuseViewOnly(fromKey) || refuseWhileOperating(fromKey) || refuseInConflict()) return;
		const ids = [...s.selection];
		if (action === 'delete' && ids.length === 0) return;
		const t0 = performance.now();
		const h = handle;
		const run = (): Promise<{ r: EditResult; selection?: number[] }> => {
			switch (action) {
				case 'delete':
					return edit(h, { op: 'delete', ids }).then((r) => ({ r, selection: [] }));
				case 'merge':
					return edit(h, { op: 'merge', ids }).then((r) => ({ r, selection: ids.length ? [Math.min(...ids)] : [] }));
				case 'grow':
					return edit(h, { op: 'grow', ids }).then((r) => ({ r }));
				case 'shrink':
					return edit(h, { op: 'shrink', ids }).then((r) => ({ r }));
				case 'undo':
					return undo(h).then((r) => ({ r }));
				default:
					return redo(h).then((r) => ({ r }));
			}
		};
		if (action !== 'delete') {
			void queueEdit(run, action, t0);
			return;
		}
		// Shown gone in this frame; the label tiles Rust patches say the truth once it answers (or fails).
		hideOptimistically(ids);
		markInput('delete-shown', t0);
		requestDraw();
		void queueEdit(run, action, t0).finally(() => {
			unhide(ids);
			requestDraw();
		});
	}

	/** A view-only mask: refuse an edit, with a toast the first time (per image) the person asks by key or pointer. */
	function refuseViewOnly(tell: boolean): boolean {
		const why = get(editor).viewOnly;
		if (why === null) return false;
		if (tell && !viewOnlyToastShown) {
			viewOnlyToastShown = true;
			showToast(`This mask is view-only — ${why}`, 'info');
		}
		return true;
	}

	/** A Mask-menu operation is running: no other edit of this image is accepted until it ends. */
	function refuseWhileOperating(tell: boolean): boolean {
		const running = get(editor).opRunning;
		if (running === null) return false;
		if (tell) showToast('A mask operation is still running on this image', 'info');
		return true;
	}

	/** A save conflict waits for the person: refuse an edit, saying why (once per conflict). */
	let conflictToastShown = false;
	function refuseInConflict(): boolean {
		const why = conflictReason(handle, get(saveStates));
		if (why === null) {
			conflictToastShown = false;
			return false;
		}
		if (!conflictToastShown) {
			conflictToastShown = true;
			showToast(why, 'info');
		}
		return true;
	}

	/** A drawing tool's op: run it in turn, and mark the latency from its earliest input (`t0`). */
	function runToolOp(op: EditOp, t0: number): Promise<void> {
		// While the view unmounts, the tail of a stroke still goes to the image being left.
		const h = handle ?? leavingHandle;
		if (!info || h === null || refuseViewOnly(true) || refuseWhileOperating(true) || refuseInConflict()) return Promise.resolve();
		return queueEdit(() => edit(h, op).then((r) => ({ r })), op.op, t0, op.op === 'brush');
	}

	/**
	 * Run an edit after the ones before it and apply its result. Resolves when
	 * it is applied (or failed, which is reported). `quiet`: a result that
	 * changed nothing says nothing (a brush segment over pixels already painted).
	 */
	function queueEdit(
		run: () => Promise<{ r: EditResult; selection?: number[] }>,
		mark: string,
		t0: number,
		quiet = false,
		failure = 'Could not edit'
	): Promise<void> {
		const gen = generation;
		const h = (handle ?? leavingHandle)!;
		const t: Record<string, number> = { input: t0, queued: performance.now() };
		editsPending++;
		editQueue = editQueue
			.then(() => {
				t.sent = performance.now();
				t.tiles = flights.gen === generation ? flights.n : 0; // perf: tile answers it may wait behind
				return run();
			})
			.then(({ r, selection }) => {
				t.answered = performance.now();
				if (gen !== generation) return;
				if (r.meta.message && !(quiet && r.meta.edit_id === 0)) showToast(r.meta.message, 'info');
				if (r.meta.edit_id === 0) return;
				// A whole-image result carries no patches: every label tile is fetched again.
				const resync = r.meta.resync === true;
				labelEpoch++;
				try {
					// The level-0 patches, and the coarser tiles patched from them
					// (no refetch: that cost tens of ms per edit), in this frame.
					applyEditResult(r, renderer, selection);
					if (resync) resyncLabels(h, gen);
				} catch (e) {
					// Rust has the edit; the webview's copy cannot be trusted now.
					resyncLabels(h, gen);
					showToast(describe(toEditorError(e), 'Could not show the edit'), 'error');
				}
				t.applied = performance.now();
				markPhases(mark, t);
				markInput(mark, t0);
				requestDraw();
			})
			.catch((e) => {
				// A failed edit is said even once the view has moved on (another
				// image, or the editor left while it was queued): it is not in the mask.
				if (gen !== generation && leavingHandle !== h) return;
				const err = toEditorError(e);
				showToast(err.kind === 'ViewOnly' ? `This mask is view-only — ${err.message}` : describe(err, failure), 'error');
			})
			.finally(() => {
				editsPending--;
				requestDraw(); // the tiles the edit held back
			});
		return editQueue;
	}

	/**
	 * A Mask-menu operation on the whole image (the toolbar's Mask menu). The
	 * engine does the work, so this can take minutes on a large image: the
	 * image's other edits are off until it ends (`opRunning`), and panning,
	 * zooming and selecting go on. One undo entry; an operation that changes
	 * nothing says so and adds none.
	 */
	export function runMaskOp(req: MenuOp) {
		if (!info || handle === null) return;
		if (refuseViewOnly(true) || refuseWhileOperating(true) || refuseInConflict()) return;
		const h = handle;
		editor.update((s) => ({ ...s, opRunning: req.op }));
		const run = () =>
			runOp(h, req).then((r) => {
				if (r.meta.edit_id !== 0) showToast(r.meta.label, 'info');
				return { r };
			});
		void queueEdit(run, 'mask-op', performance.now(), false, 'Could not run the operation').finally(() => {
			// Not a newer image's flag.
			if (get(editor).handle === h) editor.update((s) => ({ ...s, opRunning: null }));
		});
	}

	// ── ImageJ / Fiji ──────────────────────────────────────

	/** The open image's cell count, once the cell index is ready. */
	function cellCount(): number | null {
		const cells = get(editor).cells;
		return cells?.ready ? cells.cells.length : null;
	}

	/** What the person is leaving: image `h` (opened as `key`), its cell count and whether it saves. */
	function leavingImage(h: number, key: string): { handle: number; ref: ImageRef; cells: number | null; editable: boolean } | null {
		if (!key) return null;
		const s = get(editor);
		return { handle: h, ref: JSON.parse(key) as ImageRef, cells: cellCount(), editable: s.viewOnly === null && !(info?.preview ?? true) };
	}

	/**
	 * Step 1 of an ImageJ import: what importing `path` as `replace` or `add`
	 * would do, for the person to confirm (nothing is applied). The image's
	 * other edits are off while the engine reads the file. `null` when refused
	 * (said in a toast).
	 */
	export async function previewImport(path: string, mode: 'replace' | 'add'): Promise<ImportPreview | null> {
		if (!info || handle === null) return null;
		// The edit gate, in Rust's order: view-only, an operation running, a save conflict.
		if (refuseViewOnly(true) || refuseWhileOperating(true) || refuseInConflict()) return null;
		const h = handle;
		editor.update((s) => ({ ...s, opRunning: 'import' }));
		try {
			return await previewImportCall(h, path, mode);
		} catch (e) {
			showToast(describe(toEditorError(e), 'Could not read the ROIs'), 'error');
			return null;
		} finally {
			if (get(editor).handle === h) editor.update((s) => ({ ...s, opRunning: null }));
		}
	}

	/**
	 * Step 2: apply the previewed import `token` as one undoable edit, through
	 * the engine like a Mask-menu operation: the image's other edits are off
	 * meanwhile. The result's message (what stayed, changed, is new, was left
	 * out) is shown as a toast.
	 */
	export function importRois(token: number) {
		if (!info || handle === null) return;
		if (refuseViewOnly(true) || refuseWhileOperating(true) || refuseInConflict()) return;
		const h = handle;
		editor.update((s) => ({ ...s, opRunning: 'import' }));
		const run = () => importRoisCall(h, token).then((r) => ({ r }));
		void queueEdit(run, 'import-rois', performance.now(), false, 'Could not import the ROIs').finally(() => {
			if (get(editor).handle === h) editor.update((s) => ({ ...s, opRunning: null }));
		});
	}

	/**
	 * Save, then write this image's RoiSet whatever its size (Write RoiSet).
	 * Through the edit gate: not while an operation runs (the RoiSet would miss
	 * its result) or a save conflict waits (it would not be the mask on screen).
	 */
	export async function writeRoisetNow(): Promise<void> {
		if (!info || handle === null || !openKey) return;
		if (refuseViewOnly(true) || refuseWhileOperating(true) || refuseInConflict()) return;
		const ref = JSON.parse(openKey) as ImageRef;
		try {
			await save(handle);
		} catch (e) {
			showToast(describe(toEditorError(e), 'The RoiSet was not written because the image could not be saved'), 'error');
			return;
		}
		const r = await writeRoisetFor(ref, false);
		if (r) showToast(`${describeRoiset(ref, r)} (${r.roiset_path})`, 'info');
		else showToast('The RoiSet was not written: see the note under the toolbar', 'error');
	}

	/** Open this image with its RoiSet in Fiji (the program the desktop app keeps). Rejects as an EditorError. */
	export function openInFiji(): Promise<void> {
		if (!info || handle === null) return Promise.reject(toEditorError({ kind: 'NotFound', message: 'No image is open' }));
		// Rust refuses in the same order (EditorHost::open_in_fiji goes through the edit gate).
		if (refuseViewOnly(true) || refuseWhileOperating(true) || refuseInConflict()) return Promise.resolve();
		return openInFijiCall(handle);
	}

	/**
	 * Fetch this image's labels from Rust again: every label tile (CPU and GPU)
	 * is dropped and refetched as frames need it, and the cell list is reread.
	 */
	function resyncLabels(h: number, gen: number) {
		labelEpoch++;
		for (const key of tileCache.keys()) if (key.startsWith('0:')) tileCache.delete(key);
		renderer?.dropLabels();
		getCells(h)
			.then((cells) => {
				if (gen === generation) setCells(cells);
			})
			.catch((e) => {
				if (gen === generation) report(e, 'Could not index the cells');
			});
		requestDraw();
	}

	/**
	 * The mask was reloaded from disk under this image (a discarded conflict):
	 * every label tile and the cell list are fetched again.
	 */
	export function reloadLabels() {
		if (handle === null) return;
		// A tile that failed to load (the mask had changed) can load now.
		loadFailed = false;
		message = null;
		resyncLabels(handle, generation);
	}

	/** Centre the view on a cell's bbox `[x0, y0, x1, y1)` (no IPC: the frame fetches what it then needs). */
	export function centreOn(bbox: [number, number, number, number]) {
		if (!info) return;
		markInput('centre-cell');
		setView(centreOnCell(view, bbox));
	}

	/**
	 * A pointer gesture or a drawing is in progress (a brush stroke, a polygon
	 * being drawn, a split line): moving to another cell or image now would cut it.
	 */
	export function busy(): boolean {
		if (gesture !== null) return true;
		return toolPreview?.kind === 'polygon' && toolPreview.points.length > 0;
	}

	/** A Mask-menu operation is running on this image (the leave guard refuses to move on meanwhile). */
	export function operating(): boolean {
		return handle !== null && get(editor).handle === handle && get(editor).opRunning !== null;
	}

	/** Resolves once the tool's last segment and every queued edit reached Rust and were applied. */
	export async function settle(): Promise<void> {
		await tool?.idle();
		await editQueue;
	}

	/** How long leaving the editor waits for queued edits before the image is closed anyway. */
	const LEAVE_SETTLE_MS = 15_000;
	/** The image being left while its last edits drain (the view is already gone). */
	let leavingHandle: number | null = null;

	/** `p`, or a resolved promise after `ms`, whichever comes first (a failure counts as done). */
	function settleWithin(p: Promise<void>, ms: number): Promise<void> {
		return Promise.race([p.catch(() => {}), new Promise<void>((r) => setTimeout(r, ms))]);
	}

	export function runAction(action: EditorAction, fromKey = false) {
		if (!info) return;
		if (action === 'save') {
			// Nothing to save on a view-only mask. The outcome shows in the save indicator.
			if (handle !== null && !get(editor).viewOnly) save(handle).catch(() => {});
			return;
		}
		if (EDIT_ACTIONS.has(action)) {
			if ((action === 'grow' || action === 'shrink') && get(editor).selection.size === 0) {
				showToast('Select cells first', 'info');
				return;
			}
			runEdit(action, fromKey);
			return;
		}
		const picked = TOOL_ACTIONS[action];
		if (picked) {
			// The key of the tool in hand puts it down.
			setTool(get(editor).tool === picked ? 'select' : picked);
			return;
		}
		if (action === 'brush-smaller' || action === 'brush-larger') {
			const r = resizeBrush(get(editor).brushRadius, action === 'brush-larger' ? 1 : -1);
			editor.update((s) => ({ ...s, brushRadius: r }));
			if (toolPreview?.kind === 'brush') toolPreview = { ...toolPreview, radius: r };
			requestDraw();
			return;
		}
		if (action === 'next-image' || action === 'prev-image') return; // image navigation is Task 9's
		if (action === 'next-kind' || action === 'prev-kind') {
			onKindStep?.(action === 'next-kind' ? 1 : -1);
			return;
		}
		const ch = channelOf(action);
		if (ch !== null) {
			const d = get(editor).display;
			if (!d) return;
			const { display, refused } = toggleChannel(d, ch);
			if (refused) {
				showToast(TOO_MANY_CHANNELS, 'info');
			} else if (display !== d) {
				markInput(action);
				editor.update((s) => ({ ...s, display }));
			}
			return;
		}
		markInput(action);
		switch (action) {
			case 'fit':
				setView(fit(view, info.width, info.height));
				break;
			case 'one-to-one':
				setView(oneToOne(view));
				break;
			case 'toggle-masks':
				updateDisplay((d) => ({ ...d, showMasks: !d.showMasks }));
				break;
			case 'cycle-mask-mode':
				updateDisplay((d) => ({ ...d, showMasks: true, maskMode: nextMaskMode(d.maskMode) }));
				break;
			case 'clear-selection':
				clearSelection();
				break;
		}
	}

	let spaceDown = false;

	function onKeydown(e: KeyboardEvent) {
		markPress({ ev: 'key', key: e.key });
		if (tool && !isTypingTarget(e.target) && tool.key(e)) {
			e.preventDefault();
			return;
		}
		const action = actionFor(e, { tool: get(editor).tool, typing: isTypingTarget(e.target) });
		if (!action) return;
		// Cells, images and conditions: the editor page's (Tab keeps its default outside the editor area).
		if (NAV_ACTIONS.has(action)) return;
		// Esc: a drawing in progress was cancelled above; next it ends cell stepping (the page's), then clears the selection.
		if (action === 'clear-selection' && onescape?.()) {
			e.preventDefault();
			return;
		}
		if (action === 'pan-hold') {
			// Space on a focused button presses it; anywhere else it is the pan key.
			if (e.target instanceof HTMLButtonElement) return;
			spaceDown = true;
			e.preventDefault();
			return;
		}
		e.preventDefault();
		runAction(action, true);
	}

	function onKeyup(e: KeyboardEvent) {
		if (releases(e, 'pan-hold')) spaceDown = false;
	}

	// ── pointer ────────────────────────────────────────────

	type Gesture =
		| { kind: 'pan'; id: number; x: number; y: number }
		| { kind: 'tool'; id: number }
		| { kind: 'press'; id: number; x: number; y: number; additive: boolean; coarse: number; exact: Promise<number>; dragged: boolean };
	let gesture: Gesture | null = null;

	function devicePoint(e: PointerEvent | WheelEvent): [number, number] {
		return clientToDevice(e.clientX, e.clientY, canvas.getBoundingClientRect(), canvas.width, canvas.height);
	}

	function onWheel(e: WheelEvent) {
		if (!info) return;
		e.preventDefault();
		const notches = e.deltaMode === 1 ? e.deltaY / 3 : e.deltaMode === 2 ? e.deltaY : e.deltaY / 100;
		const [sx, sy] = devicePoint(e);
		markInput('zoom');
		setView(zoomAt(view, sx, sy, ZOOM_STEP ** -notches));
	}

	function onPointerDown(e: PointerEvent) {
		if (!info) return;
		canvas.focus();
		const [sx, sy] = devicePoint(e);
		if (perfEnabled()) {
			const r = canvas.getBoundingClientRect();
			const [ix, iy] = screenToImage(view, sx, sy);
			markPress({ ev: 'down', shift: e.shiftKey, busy: gesture?.kind ?? '', x: Math.round(ix), y: Math.round(iy), top: r.top, left: r.left, cx: e.clientX, cy: e.clientY });
		}
		if (e.button === 1 || (e.button === 0 && spaceDown)) {
			e.preventDefault();
			canvas.setPointerCapture?.(e.pointerId);
			gesture = { kind: 'pan', id: e.pointerId, x: sx, y: sy };
			return;
		}
		if (e.button !== 0) return;
		if (tool && activeTool !== 'select') {
			if (refuseViewOnly(true) || refuseWhileOperating(true) || refuseInConflict()) return;
			e.preventDefault();
			canvas.setPointerCapture?.(e.pointerId);
			gesture = { kind: 'tool', id: e.pointerId };
			tool.down(toolPointer(e));
			return;
		}
		canvas.setPointerCapture?.(e.pointerId);
		const [x, y] = screenToImage(view, sx, sy);
		gesture = {
			kind: 'press',
			id: e.pointerId,
			x: sx,
			y: sy,
			additive: e.shiftKey,
			coarse: pickCoarse(x, y),
			// A failed pick ends the gesture; the reason is shown (once per image).
			exact: pickAt(x, y).catch((err) => {
				report(err, 'Could not select');
				return -1;
			}),
			dragged: false
		};
	}

	function onPointerMove(e: PointerEvent) {
		if (!info) return;
		const [sx, sy] = devicePoint(e);
		const g = gesture;
		if (g?.kind === 'pan') {
			markInput('pan');
			setView(panBy(view, sx - g.x, sy - g.y));
			g.x = sx;
			g.y = sy;
			return;
		}
		if (g?.kind === 'tool') {
			// Another pointer (a second finger, a hovering mouse) is not this gesture.
			if (g.id !== e.pointerId) return;
			// The press was lost (Alt+Tab mid-drag, a system dialog): never paint on hover.
			if ((e.buttons & 1) === 0) {
				endToolGesture();
				return;
			}
		}
		if (g?.kind === 'tool' || (!g && activeTool !== 'select')) {
			// Perf mode: the pointer event -> the frame whose overlay shows the stroke reaching it.
			if (g?.kind === 'tool' && (activeTool === 'brush' || activeTool === 'erase')) markInput('brush-preview', e.timeStamp);
			for (const c of e.getCoalescedEvents?.() ?? [e]) tool?.move(toolPointer(c));
			if (!g) hoverAt(...screenToImage(view, sx, sy));
			return;
		}
		if (g?.kind === 'press') {
			const k = canvasScale();
			if (!g.dragged && Math.hypot(sx - g.x, sy - g.y) > CLICK_SLOP * k) g.dragged = true;
			// A drag that starts on a cell is not a box select.
			if (g.dragged && g.coarse === 0) {
				band = {
					left: Math.min(g.x, sx) / k,
					top: Math.min(g.y, sy) / k,
					width: Math.abs(sx - g.x) / k,
					height: Math.abs(sy - g.y) / k
				};
			}
			return;
		}
		hoverAt(...screenToImage(view, sx, sy));
	}

	/**
	 * The pointer was taken away (`pointercancel`, or `lostpointercapture`
	 * without a `pointerup`): the gesture ends without acting (a cancelled
	 * press is not a click). A brush stroke is closed as it is.
	 */
	function onPointerCancel(e: PointerEvent) {
		markPress({ ev: e.type, id: e.pointerId, busy: gesture?.kind ?? '' });
		if (gesture?.id !== e.pointerId) return;
		if (gesture.kind === 'tool') tool?.cancel();
		gesture = null;
		band = null;
	}

	/** End a tool gesture whose press was lost (no button, window blurred or hidden). */
	function endToolGesture() {
		if (gesture?.kind !== 'tool') return;
		const id = gesture.id;
		gesture = null;
		tool?.cancel();
		if (canvas?.hasPointerCapture?.(id)) canvas.releasePointerCapture(id);
	}

	function onWindowBlur() {
		spaceDown = false;
		endToolGesture();
	}

	/** A click and a quick shift-click select in the order they were made, whichever pick answers first. */
	const pressesInOrder = inOrder();

	async function onPointerUp(e: PointerEvent) {
		const g = gesture;
		markPress({ ev: 'up', id: e.pointerId, busy: g?.kind ?? '', dragged: g?.kind === 'press' && g.dragged });
		if (!g || g.id !== e.pointerId) return;
		gesture = null;
		band = null;
		if (canvas.hasPointerCapture?.(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
		if (g.kind === 'tool') {
			tool?.up(toolPointer(e));
			requestDraw(); // the tiles the stroke held back
			return;
		}
		if (g.kind !== 'press' || handle === null) return;
		const gen = generation;
		const start = await pressesInOrder(g.exact);
		if (gen !== generation || start < 0) return;
		if (!g.dragged) {
			// From the release itself, not from when the exact pick came back.
			markInput('select', e.timeStamp);
			markPress({ ev: 'select', cell: start, additive: g.additive });
			select(start, g.additive);
			return;
		}
		if (start !== 0) return;
		const [sx, sy] = devicePoint(e);
		const [ax, ay] = screenToImage(view, g.x, g.y);
		const [bx, by] = screenToImage(view, sx, sy);
		const clampX = (v: number) => Math.max(0, Math.min(info!.width, v));
		const clampY = (v: number) => Math.max(0, Math.min(info!.height, v));
		try {
			const ids = await idsInRect(
				handle,
				Math.floor(clampX(Math.min(ax, bx))),
				Math.floor(clampY(Math.min(ay, by))),
				Math.ceil(clampX(Math.max(ax, bx))),
				Math.ceil(clampY(Math.max(ay, by)))
			);
			if (gen !== generation) return;
			markInput('box-select');
			selectMany(ids, g.additive);
		} catch (err) {
			if (gen === generation) report(err, 'Could not select');
		}
	}

	// Hover: the coarse answer at once, corrected by the exact one (one exact pick in flight; the latest point wins).
	let hoverPoint: [number, number] | null = null;
	let hoverBusy = false;

	function setHovered(id: number) {
		if (get(editor).hovered === id) return;
		markInput('hover');
		editor.update((s) => ({ ...s, hovered: id }));
		renderer?.setHover(id ? (idToIndex.get(id) ?? 0) : 0);
		requestDraw();
	}

	function hoverAt(x: number, y: number) {
		setHovered(pickCoarse(x, y));
		hoverPoint = [x, y];
		if (!hoverBusy) void exactHover();
	}

	async function exactHover() {
		hoverBusy = true;
		const gen = generation;
		try {
			while (hoverPoint && gen === generation) {
				const [x, y] = hoverPoint;
				hoverPoint = null;
				// Hover failures stay quiet: a click at the same place reports them.
				const id = await pickAt(x, y).catch(() => -1);
				if (id >= 0 && !hoverPoint && gen === generation) setHovered(id);
			}
		} finally {
			hoverBusy = false;
		}
	}

	function onPointerLeave() {
		hoverPoint = null;
		if (!gesture) setHovered(0);
		if (!gesture && toolPreview?.kind === 'brush') {
			toolPreview = { ...toolPreview, centre: null };
			requestDraw();
		}
	}

	// ── drawing tools ──────────────────────────────────────

	/** The tool in hand (`select` has none) and its controller. */
	let activeTool: Tool = 'select';
	let tool: ToolController | null = null;
	/** What the tool shows over the image (image coordinates, pixel centres at whole numbers). */
	let toolPreview: ToolPreview = null;

	type Overlay =
		| { kind: 'brush'; x: number; y: number; r: number; erase: boolean; trail: string; width: number }
		| { kind: 'polygon'; points: string; closing: string | null }
		| { kind: 'line'; points: string };

	function setTool(next: Tool) {
		editor.update((s) => (s.tool === next ? s : { ...s, tool: next }));
	}

	/** The store's tool changed: put the old controller down, pick the new one up. */
	function useTool(next: Tool) {
		if (next === activeTool && (tool || next === 'select')) return;
		tool?.cancel();
		activeTool = next;
		tool =
			next === 'select'
				? null
				: createToolController(next, {
						run: runToolOp,
						endStroke: (id) => {
							const h = handle ?? leavingHandle;
							return h === null ? Promise.resolve() : endStroke(h, id);
						},
						failed: (err) => showToast(toEditorError(err).message, 'error'),
						selection: () => [...get(editor).selection],
						radius: () => get(editor).brushRadius,
						setRadius: (r) => editor.update((s) => ({ ...s, brushRadius: r })),
						wandChannel: () => {
							const i = get(editor).display?.channels.findIndex((c) => c.visible) ?? -1;
							return Math.max(0, i);
						},
						preview: (p) => {
							toolPreview = p;
							requestDraw();
						}
					});
		toolPreview = null;
		requestDraw();
	}

	/** A pointer event as the tools take it: image coordinates with pixel centres at whole numbers. */
	function toolPointer(e: PointerEvent): ToolPointer {
		const [sx, sy] = devicePoint(e);
		const [x, y] = screenToImage(view, sx, sy);
		return { point: [x - 0.5, y - 0.5], screen: [sx, sy], altKey: e.altKey, time: e.timeStamp || performance.now() };
	}

	/** Lay the tool's preview out in CSS pixels for the view being drawn. */
	function drawOverlay() {
		const p = toolPreview;
		if (!p) {
			if (overlay) overlay = null;
			return;
		}
		const k = canvasScale();
		const to = ([x, y]: [number, number]) => {
			const [sx, sy] = imageToScreen(view, x + 0.5, y + 0.5);
			return [sx / k, sy / k] as const;
		};
		const path = (pts: [number, number][]) => pts.map((q) => to(q).join(',')).join(' ');
		if (p.kind === 'brush') {
			const [x, y] = p.centre ? to(p.centre) : [-1e4, -1e4];
			const r = (p.radius * view.zoom) / k;
			overlay = { kind: 'brush', x, y, r, erase: p.erase, trail: path(p.trail), width: 2 * r };
		} else if (p.kind === 'polygon') {
			const pts = p.cursor ? [...p.points, p.cursor] : p.points;
			const closing = pts.length > 2 ? path([pts[pts.length - 1], pts[0]]) : null;
			overlay = { kind: 'polygon', points: path(pts), closing };
		} else {
			overlay = { kind: 'line', points: path(p.points) };
		}
	}

	// ── lifecycle ──────────────────────────────────────────

	let unlistenCells: (() => void) | null = null;
	let unlistenPyramid: (() => void) | null = null;
	let uninstallHooks = () => {};
	let resizer: ResizeObserver | null = null;
	let stopDprWatch = () => {};

	onMount(() => {
		renderer = new EditorRenderer(canvas);
		if (!renderer.supported) {
			noWebgl = true;
			return;
		}
		// Reading a tile back for the GPU is a use of it.
		renderer.setTileSource((key) => tileCache.get(key));
		renderer.onContextRestored(() => requestDraw());
		setIndexSink(renderer);

		const resize = () => {
			const k = dpr();
			const w = Math.max(1, Math.round(host.clientWidth * k));
			const h = Math.max(1, Math.round(host.clientHeight * k));
			if (canvas.width !== w || canvas.height !== h) {
				canvas.width = w;
				canvas.height = h;
			}
			setView({ ...view, width: w, height: h });
			fitIfSized();
		};
		resizer = new ResizeObserver(resize);
		resizer.observe(host);
		resize();
		// A ResizeObserver does not fire when only the device pixel ratio changes (another monitor).
		let dprQuery: MediaQueryList | null = null;
		const onDprChange = () => {
			resize();
			watchDpr();
		};
		const watchDpr = () => {
			dprQuery?.removeEventListener('change', onDprChange);
			dprQuery = window.matchMedia?.(`(resolution: ${dpr()}dppx)`) ?? null;
			dprQuery?.addEventListener('change', onDprChange);
		};
		watchDpr();
		stopDprWatch = () => dprQuery?.removeEventListener('change', onDprChange);

		canvas.addEventListener('wheel', onWheel, { passive: false });

		let stopped = false;
		onCellsReady((ev) => {
			if (ev.handle !== handle) return;
			const h = ev.handle;
			const gen = generation;
			if (!ev.ready) {
				setCells({ ready: false, max_id: 0, cells: [], error: ev.error });
				return;
			}
			getCells(h)
				.then((cells) => {
					if (gen === generation) setCells(cells);
				})
				.catch((e) => {
					if (gen === generation) message = describe(toEditorError(e), 'Could not index the cells');
				});
		})
			.then((fn) => {
				if (stopped) fn();
				else unlistenCells = fn;
			})
			.catch(() => {});
		onPyramidProgress((ev) => {
			pyramidEvents.set(ev.handle, ev); // until its open has answered
			applyPyramid(ev);
		})
			.then((fn) => {
				if (stopped) fn();
				else unlistenPyramid = fn;
			})
			.catch(() => {});



		const unsubscribe = editor.subscribe((s) => {
			useTool(s.tool);
			if (s.display && s.display !== lastDisplay) {
				lastDisplay = s.display;
				renderer?.setDisplay(s.display);
			}
			requestDraw();
		});

		uninstallHooks = installEditorHooks({
			pick: (sx, sy) => pickAt(...screenToImage(view, sx, sy)),
			selection: () => [...get(editor).selection],
			capture: () => renderer!.capture(),
			viewport: () => (info ? view : null),
			setViewport: (v) => setView({ ...view, ...v }),
			info: () => info,
			rendererName: () => renderer!.rendererName()
		});

		return () => {
			stopped = true;
			unsubscribe();
		};
	});

	// After onMount: the renderer and the canvas size exist when the first open resolves.
	$effect(() => {
		void open({ session_id: sessionId, condition, base_name: baseName, kind });
	});

	onDestroy(() => {
		if (settleTimer !== null) clearTimeout(settleTimer);
		// The editor is left (another workspace): the open stroke is closed as it
		// is and, with every edit still queued, reaches Rust before the image is
		// closed. Closing first could remove the store under them (final review M-ED3).
		const h = handle;
		leavingHandle = h;
		tool?.cancel();
		const flushed = h !== null ? settleWithin(settle(), LEAVE_SETTLE_MS) : Promise.resolve();
		generation++;
		const lastKey = openKey;
		openKey = ''; // an open still in flight is superseded: its handle is closed when it lands
		stopDprWatch();
		const leaving = h !== null ? leavingImage(h, lastKey) : null;
		if (h !== null) {
			void flushed.then(() => {
				closeImage(h).catch(() => {});
				if (leavingHandle === h) leavingHandle = null;
				if (leaving) void afterLeaving(leaving.handle, leaving.ref, leaving.cells, leaving.editable);
			});
		}
		setCurrentImage(null);
		handle = null;
		unlistenCells?.();
		unlistenPyramid?.();
		uninstallHooks();
		resizer?.disconnect();
		canvas?.removeEventListener('wheel', onWheel);
		setIndexSink(null);
		tool = null;
		renderer?.destroy();
		renderer = null;
		closeEditor();
	});
</script>

<svelte:window onkeydown={onKeydown} onkeyup={onKeyup} onblur={onWindowBlur} />
<svelte:document onvisibilitychange={() => document.hidden && endToolGesture()} />

<div class="editor-canvas" bind:this={host}>
	<canvas
		bind:this={canvas}
		tabindex="0"
		aria-label="Image and masks"
		onpointerdown={onPointerDown}
		onpointermove={onPointerMove}
		onpointerup={onPointerUp}
		onpointercancel={onPointerCancel}
		onlostpointercapture={onPointerCancel}
		onpointerleave={onPointerLeave}
		onmousedown={(e) => e.button === 1 && e.preventDefault()}
		oncontextmenu={(e) => e.preventDefault()}
	></canvas>
	{#if overlay}
		<svg class="tool-overlay" aria-hidden="true" data-testid="tool-overlay" data-kind={overlay.kind}>
			{#if overlay.kind === 'brush'}
				{#if overlay.trail}
					<polyline
						class="trail"
						class:erase={overlay.erase}
						points={overlay.trail}
						stroke-width={Math.max(1, overlay.width)}
					/>
				{/if}
				<circle class="cursor" class:erase={overlay.erase} cx={overlay.x} cy={overlay.y} r={Math.max(1, overlay.r)} />
			{:else if overlay.kind === 'polygon'}
				<polyline class="shape" points={overlay.points} />
				{#if overlay.closing}<polyline class="closing" points={overlay.closing} />{/if}
			{:else}
				<polyline class="split" points={overlay.points} />
			{/if}
		</svg>
	{/if}
	{#if band}
		<div
			class="select-band"
			style="left: {band.left}px; top: {band.top}px; width: {band.width}px; height: {band.height}px"
		></div>
	{/if}

	{#if noWebgl}
		<div class="canvas-notice font-ui">{NO_WEBGL2}</div>
	{:else if message}
		<div class="canvas-notice canvas-error font-ui" role="alert">{message}</div>
	{:else if opening}
		<div class="canvas-notice font-ui">Opening…</div>
	{/if}
</div>

<style>
	.editor-canvas {
		position: relative;
		flex: 1;
		min-width: 0;
		min-height: 0;
		overflow: hidden;
		background: #121214;
	}

	canvas {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		display: block;
		outline: none;
		touch-action: none;
	}

	.tool-overlay {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		pointer-events: none;
		overflow: visible;
	}
	.tool-overlay polyline,
	.tool-overlay circle {
		fill: none;
	}
	.tool-overlay .trail {
		stroke: rgba(255, 210, 80, 0.45);
		stroke-linecap: round;
		stroke-linejoin: round;
	}
	.tool-overlay .trail.erase {
		stroke: rgba(0, 0, 0, 0.45);
	}
	.tool-overlay .cursor {
		stroke: #fff;
		stroke-width: 1;
	}
	.tool-overlay .cursor.erase {
		stroke-dasharray: 3 2;
	}
	.tool-overlay .shape {
		stroke: #ffd250;
		stroke-width: 1.5;
	}
	.tool-overlay .closing {
		stroke: #ffd250;
		stroke-width: 1;
		stroke-dasharray: 4 3;
	}
	.tool-overlay .split {
		stroke: #ff6b6b;
		stroke-width: 1.5;
		stroke-dasharray: 5 3;
	}

	.select-band {
		position: absolute;
		border: 1px dashed #fff;
		background: rgba(255, 255, 255, 0.08);
		pointer-events: none;
	}

	.canvas-notice {
		position: absolute;
		left: 50%;
		top: 12px;
		transform: translateX(-50%);
		padding: 6px 12px;
		border-radius: var(--radius-md);
		background: var(--bg-elevated);
		color: var(--text-muted);
		font-size: 12px;
		box-shadow: var(--shadow-dropdown);
	}

	.canvas-error {
		color: var(--error);
	}
</style>

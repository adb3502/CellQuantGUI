<script lang="ts">
	/**
	 * The ROI editor's canvas: opens one mask with its image in the Rust core,
	 * fetches the tiles the view needs, draws them with WebGL2, and turns
	 * pointer and key input into view changes, hover and selection.
	 */
	import { onDestroy, onMount } from 'svelte';
	import { get } from 'svelte/store';
	import { showToast } from '$stores/toast';
	import { closeImage, edit, fetchTiles, getCells, idsInRect, onCellsReady, onJournalEvent, openImage, redo, save, undo } from '$lib/editor/core';
	import { nextMaskMode, toggleChannel, TOO_MANY_CHANNELS, type DisplaySettings } from '$lib/editor/display';
	import { actionFor, channelOf, EDIT_ACTIONS, isTypingTarget, releases, type EditorAction } from '$lib/editor/keys';
	import { installEditorHooks, markFrame, markInput, markTilesComplete } from '$lib/editor/perf';
	import {
		EditorError,
		toEditorError,
		type EditResult,
		type MaskKind,
		type TileBatch,
		type OpenInfo,
		type TileReq
	} from '$lib/editor/protocol';
	import { EditorRenderer, NO_WEBGL2 } from '$lib/editor/renderer';
	import {
		addIndexPairs,
		applyEditResult,
		clearSelection,
		closeEditor,
		editor,
		idToIndex,
		pickAt,
		pickCoarse,
		refreshIndexState,
		select,
		selectMany,
		setCells,
		setIndexSink,
		setOpened,
		tileCache
	} from '$lib/editor/state';
	import { tileKey } from '$lib/editor/tilecache';
	import {
		clientToDevice,
		fit,
		oneToOne,
		panBy,
		screenToImage,
		tilesForView,
		zoomAt,
		type Viewport
	} from '$lib/editor/viewport';

	let {
		sessionId,
		condition,
		baseName,
		kind = 'cell'
	}: { sessionId: string; condition: string; baseName: string; kind?: MaskKind } = $props();

	/** Tiles per `editor_tiles` call: small batches let the view fill in progressively. */
	const BATCH = 8;
	/** A press that moves less than this (CSS pixels) is a click. */
	const CLICK_SLOP = 4;
	const ZOOM_STEP = 1.25;

	let host: HTMLDivElement;
	let canvas: HTMLCanvasElement;
	let renderer: EditorRenderer | null = null;
	let noWebgl = $state(false);
	let message = $state<string | null>(null);
	/** What the person must know about this image's edit journal; stays until another image opens. */
	let journalNotice = $state<string | null>(null);
	let opening = $state(false);
	let band = $state<{ left: number; top: number; width: number; height: number } | null>(null);

	let view: Viewport = { cx: 0, cy: 0, zoom: 1, width: 0, height: 0 };
	let info: OpenInfo | null = null;
	let handle: number | null = null;
	let openKey = '';
	let generation = 0;
	let needsFit = false;
	let drawQueued = false;
	let tilesMarked = false;
	/** A tile load failed for this image: stop asking until it is opened again. */
	let loadFailed = false;
	const inflight = new Set<string>();
	let lastDisplay: DisplaySettings | null = null;
	/**
	 * Bumped by every applied edit. A label tile fetched before an edit but
	 * arriving after it holds the old labels: it is dropped and fetched again.
	 */
	let labelEpoch = 0;
	/** Edits run one after another, so their results apply in order. */
	let editQueue: Promise<void> = Promise.resolve();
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
		renderer.draw(view);
		markFrame();
		if (info && renderer.lastDrawComplete && !tilesMarked) {
			tilesMarked = true;
			markTilesComplete();
		}
		requestTiles();
	}

	function setView(v: Viewport) {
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
		const needed = tilesForView(view, info, layers());
		const keys = needed.map((r) => tileKey(r.layer, r.level, r.tx, r.ty));
		tileCache.touch([...keys].reverse()); // the most needed (the coarsest) ends up the most recent
		if (loadFailed) return;
		const reqs: TileReq[] = needed.filter((_, i) => !tileCache.has(keys[i]) && !inflight.has(keys[i]));
		for (let i = 0; i < reqs.length; i += BATCH) load(reqs.slice(i, i + BATCH));
	}

	function load(reqs: TileReq[]) {
		const gen = generation;
		const epoch = labelEpoch;
		const h = handle!;
		const keys = reqs.map((r) => tileKey(r.layer, r.level, r.tx, r.ty));
		keys.forEach((k) => inflight.add(k));
		fetchTiles(h, reqs)
			.then((batch) => {
				if (gen !== generation) return;
				// Indices first: the tiles below may use them.
				addIndexPairs(batch.newIndices);
				for (const t of batch.tiles) {
					if (t.layer === 0 && epoch !== labelEpoch) continue; // read before an edit: refetched
					tileCache.put(tileKey(t.layer, t.level, t.tx, t.ty), t);
					renderer?.upload(t);
				}
				requestDraw();
			})
			.catch((e) => {
				if (gen !== generation) return;
				loadFailed = true;
				report(e, 'Could not load the image');
			})
			.finally(() => {
				if (gen === generation) keys.forEach((k) => inflight.delete(k));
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
		const key = JSON.stringify(req);
		const previous = handle;
		const previousKey = openKey;
		openKey = key;
		handle = null;
		info = null;
		inflight.clear();
		tilesMarked = false;
		loadFailed = false;
		viewOnlyToastShown = false;
		message = null;
		journalNotice = null;
		opening = true;
		closeEditor();
		renderer?.setImage(null);
		requestDraw();
		if (previous !== null && previousKey !== key) closeImage(previous).catch(() => {});
		markInput('open');

		let opened: OpenInfo;
		try {
			opened = await openImage({ ...req, preview: false });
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
		setOpened(opened);
		if (!opened.preview) {
			journalNotice = opened.journal_notice;
			if (opened.recovered_edits > 0) {
				showToast(`Recovered ${opened.recovered_edits} unsaved edit(s) on ${req.condition}/${req.base_name}`, 'info');
			}
		}
		renderer?.setImage(opened);
		lastDisplay = get(editor).display;
		if (lastDisplay) renderer?.setDisplay(lastDisplay);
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
		if (s.viewOnly) {
			if (fromKey && !viewOnlyToastShown) {
				viewOnlyToastShown = true;
				showToast(`This mask is view-only — ${s.viewOnly}`, 'info');
			}
			return;
		}
		const ids = [...s.selection];
		if (action === 'delete' && ids.length === 0) return;
		const t0 = performance.now();
		const h = handle;
		const gen = generation;
		const run = (): Promise<{ r: EditResult; selection?: number[] }> => {
			switch (action) {
				case 'delete':
					return edit(h, { op: 'delete', ids }).then((r) => ({ r, selection: [] }));
				case 'merge':
					return edit(h, { op: 'merge', ids }).then((r) => ({ r, selection: ids.length ? [Math.min(...ids)] : [] }));
				case 'undo':
					return undo(h).then((r) => ({ r }));
				default:
					return redo(h).then((r) => ({ r }));
			}
		};
		editQueue = editQueue
			.then(run)
			.then(async ({ r, selection }) => {
				if (gen !== generation) return;
				if (r.meta.edit_id === 0) {
					if (r.meta.message) showToast(r.meta.message, 'info');
					return;
				}
				// The coarser tiles the edit made stale that the view holds are
				// fetched first (Rust already has the edit), so they are swapped in
				// with the level-0 patches and no frame shows the old labels.
				const stale = r.meta.coarse_invalid.map(([level, tx, ty]) => ({ layer: 0, level, tx, ty }));
				const held = stale.filter((q) => {
					const key = tileKey(0, q.level, q.tx, q.ty);
					return tileCache.has(key) || renderer?.has(key);
				});
				const fresh: TileBatch | null = held.length ? await fetchTiles(h, held).catch(() => null) : null;
				if (gen !== generation) return;
				labelEpoch++;
				try {
					applyEditResult(r, renderer, selection);
					if (fresh) {
						addIndexPairs(fresh.newIndices);
						for (const t of fresh.tiles) {
							tileCache.put(tileKey(t.layer, t.level, t.tx, t.ty), t);
							renderer?.upload(t);
						}
					} else {
						for (const q of stale) renderer?.forget(tileKey(0, q.level, q.tx, q.ty));
					}
				} catch (e) {
					// Rust has the edit; the webview's copy cannot be trusted now.
					resyncLabels(h, gen);
					showToast(describe(toEditorError(e), 'Could not show the edit'), 'error');
				}
				markInput(action, t0);
				requestDraw();
			})
			.catch((e) => {
				if (gen !== generation) return;
				const err = toEditorError(e);
				showToast(err.kind === 'ViewOnly' ? `This mask is view-only — ${err.message}` : describe(err, 'Could not edit'), 'error');
			});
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

	export function runAction(action: EditorAction, fromKey = false) {
		if (!info) return;
		if (action === 'save') {
			// Nothing to save on a view-only mask. The outcome shows in the save indicator.
			if (handle !== null && !get(editor).viewOnly) save(handle).catch(() => {});
			return;
		}
		if (EDIT_ACTIONS.has(action)) {
			runEdit(action, fromKey);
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
		const action = actionFor(e, { tool: get(editor).tool, typing: isTypingTarget(e.target) });
		if (!action) return;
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
		if (e.button === 1 || (e.button === 0 && spaceDown)) {
			e.preventDefault();
			canvas.setPointerCapture?.(e.pointerId);
			gesture = { kind: 'pan', id: e.pointerId, x: sx, y: sy };
			return;
		}
		if (e.button !== 0) return;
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

	/** The pointer was taken away: the gesture ends without acting (a cancelled press is not a click). */
	function onPointerCancel(e: PointerEvent) {
		if (gesture?.id !== e.pointerId) return;
		gesture = null;
		band = null;
	}

	async function onPointerUp(e: PointerEvent) {
		const g = gesture;
		if (!g || g.id !== e.pointerId) return;
		gesture = null;
		band = null;
		if (canvas.hasPointerCapture?.(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
		if (g.kind !== 'press' || handle === null) return;
		const gen = generation;
		const start = await g.exact;
		if (gen !== generation || start < 0) return;
		if (!g.dragged) {
			markInput('select');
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
	}

	// ── lifecycle ──────────────────────────────────────────

	let unlistenCells: (() => void) | null = null;
	let unlistenJournal: (() => void) | null = null;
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

		onJournalEvent((ev) => {
			if (ev.handle !== handle || info?.preview) return;
			journalNotice = journalNotice ? `${journalNotice} ${ev.message}` : ev.message;
		})
			.then((fn) => {
				if (stopped) fn();
				else unlistenJournal = fn;
			})
			.catch(() => {});

		const unsubscribe = editor.subscribe((s) => {
			if (s.display && s.display !== lastDisplay) {
				lastDisplay = s.display;
				renderer?.setDisplay(s.display);
			}
			requestDraw();
		});

		uninstallHooks = installEditorHooks({
			pick: (sx, sy) => pickAt(...screenToImage(view, sx, sy)),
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
		generation++;
		openKey = ''; // an open still in flight is superseded: its handle is closed when it lands
		stopDprWatch();
		if (handle !== null) closeImage(handle).catch(() => {});
		handle = null;
		unlistenCells?.();
		unlistenJournal?.();
		uninstallHooks();
		resizer?.disconnect();
		canvas?.removeEventListener('wheel', onWheel);
		setIndexSink(null);
		renderer?.destroy();
		renderer = null;
		closeEditor();
	});
</script>

<svelte:window onkeydown={onKeydown} onkeyup={onKeyup} onblur={() => (spaceDown = false)} />

<div class="editor-canvas" bind:this={host}>
	<canvas
		bind:this={canvas}
		tabindex="0"
		aria-label="Image and masks"
		onpointerdown={onPointerDown}
		onpointermove={onPointerMove}
		onpointerup={onPointerUp}
		onpointercancel={onPointerCancel}
		onpointerleave={onPointerLeave}
		onmousedown={(e) => e.button === 1 && e.preventDefault()}
		oncontextmenu={(e) => e.preventDefault()}
	></canvas>
	{#if band}
		<div
			class="select-band"
			style="left: {band.left}px; top: {band.top}px; width: {band.width}px; height: {band.height}px"
		></div>
	{/if}
	{#if journalNotice}
		<div class="journal-notice font-ui" role="status" data-testid="journal-notice">{journalNotice}</div>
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

	.journal-notice {
		position: absolute;
		left: 12px;
		right: 12px;
		bottom: 12px;
		padding: 8px 12px;
		border-radius: var(--radius-md);
		border: 1px solid var(--warning, #d29922);
		background: var(--bg-elevated);
		color: var(--text);
		font-size: 12px;
		line-height: 1.4;
		overflow-wrap: anywhere;
		box-shadow: var(--shadow-dropdown);
		pointer-events: none;
	}
</style>

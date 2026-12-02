<script lang="ts">
	/**
	 * The ROI editor's canvas: opens one mask with its image in the Rust core,
	 * fetches the tiles the view needs, draws them with WebGL2, and turns
	 * pointer and key input into view changes, hover and selection.
	 */
	import { onDestroy, onMount } from 'svelte';
	import { get } from 'svelte/store';
	import { showToast } from '$stores/toast';
	import { closeImage, fetchTiles, getCells, idsInRect, onCellsReady, openImage } from '$lib/editor/core';
	import { nextMaskMode, toggleChannel, TOO_MANY_CHANNELS, type DisplaySettings } from '$lib/editor/display';
	import { actionFor, channelOf, isTypingTarget, type EditorAction } from '$lib/editor/keys';
	import { installEditorHooks, markFrame, markInput, markTilesComplete } from '$lib/editor/perf';
	import { EditorError, toEditorError, type MaskKind, type OpenInfo, type TileReq } from '$lib/editor/protocol';
	import { EditorRenderer, NO_WEBGL2 } from '$lib/editor/renderer';
	import {
		addIndexPairs,
		clearSelection,
		closeEditor,
		editor,
		idToIndex,
		pickAt,
		pickCoarse,
		planeRanges,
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
		fit,
		levelFor,
		oneToOne,
		panBy,
		screenToImage,
		visibleTiles,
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

	const dpr = () => window.devicePixelRatio || 1;

	// ── drawing and tiles ──────────────────────────────────

	function requestDraw() {
		if (drawQueued) return;
		drawQueued = true;
		requestAnimationFrame(frame);
	}

	function frame() {
		drawQueued = false;
		if (!renderer) return;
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

	function want(reqs: TileReq[], layer: number, level: number, tx: number, ty: number) {
		const key = tileKey(layer, level, tx, ty);
		if (!tileCache.has(key) && !inflight.has(key)) reqs.push({ layer, level, tx, ty });
	}

	function requestTiles() {
		if (!info || handle === null || view.width <= 0 || loadFailed) return;
		const level = levelFor(view.zoom, info.levels);
		const reqs: TileReq[] = [];
		const ls = layers();
		// The coarsest level first: one tile per layer, and every other level falls back to it.
		for (const layer of ls) want(reqs, layer, info.levels - 1, 0, 0);
		const [mx, my] = screenToImage(view, view.width / 2, view.height / 2);
		const span = info.tile * 2 ** level;
		const near = (t: { tx: number; ty: number }) => Math.hypot((t.tx + 0.5) * span - mx, (t.ty + 0.5) * span - my);
		const tiles = visibleTiles(view, info.width, info.height, info.tile, level).sort((a, b) => near(a) - near(b));
		for (const t of tiles) for (const layer of ls) want(reqs, layer, t.level, t.tx, t.ty);
		for (let i = 0; i < reqs.length; i += BATCH) load(reqs.slice(i, i + BATCH));
	}

	function load(reqs: TileReq[]) {
		const gen = generation;
		const h = handle!;
		const keys = reqs.map((r) => tileKey(r.layer, r.level, r.tx, r.ty));
		keys.forEach((k) => inflight.add(k));
		fetchTiles(h, reqs)
			.then((batch) => {
				if (gen !== generation) return;
				// Indices first: the tiles below may use them.
				addIndexPairs(batch.newIndices);
				for (const t of batch.tiles) {
					tileCache.put(tileKey(t.layer, t.level, t.tx, t.ty), t);
					renderer?.upload(t);
					if (t.data instanceof Float32Array && info && t.level === info.levels - 1) {
						planeRanges.set(t.layer - 1, rangeOf(t.data));
					}
				}
				requestDraw();
			})
			.catch((e) => {
				if (gen !== generation) return;
				loadFailed = true;
				message = describe(toEditorError(e), 'Could not load the image');
			})
			.finally(() => {
				if (gen === generation) keys.forEach((k) => inflight.delete(k));
			});
	}

	function rangeOf(data: Float32Array): [number, number] {
		let lo = Infinity;
		let hi = -Infinity;
		for (const v of data) {
			if (Number.isNaN(v)) continue;
			if (v < lo) lo = v;
			if (v > hi) hi = v;
		}
		return lo <= hi ? [lo, hi] : [0, 1];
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
		message = null;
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
				message = describe(toEditorError(e), 'Could not open the image');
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
			if (gen === generation) message = describe(toEditorError(e), 'Could not index the cells');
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

	export function runAction(action: EditorAction) {
		if (!info) return;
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
		if (isTypingTarget(e.target)) return;
		if (e.key === ' ' && !(e.target instanceof HTMLButtonElement)) {
			spaceDown = true;
			e.preventDefault();
			return;
		}
		const action = actionFor(e, { tool: get(editor).tool, typing: false });
		if (!action) return;
		e.preventDefault();
		runAction(action);
	}

	function onKeyup(e: KeyboardEvent) {
		if (e.key === ' ') spaceDown = false;
	}

	// ── pointer ────────────────────────────────────────────

	type Gesture =
		| { kind: 'pan'; id: number; x: number; y: number }
		| { kind: 'press'; id: number; x: number; y: number; additive: boolean; coarse: number; exact: Promise<number>; dragged: boolean };
	let gesture: Gesture | null = null;

	function devicePoint(e: PointerEvent | WheelEvent): [number, number] {
		const r = canvas.getBoundingClientRect();
		return [(e.clientX - r.left) * dpr(), (e.clientY - r.top) * dpr()];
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
			canvas.setPointerCapture(e.pointerId);
			gesture = { kind: 'pan', id: e.pointerId, x: sx, y: sy };
			return;
		}
		if (e.button !== 0) return;
		canvas.setPointerCapture(e.pointerId);
		const [x, y] = screenToImage(view, sx, sy);
		gesture = {
			kind: 'press',
			id: e.pointerId,
			x: sx,
			y: sy,
			additive: e.shiftKey,
			coarse: pickCoarse(x, y),
			exact: pickAt(x, y).catch(() => -1),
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
			if (!g.dragged && Math.hypot(sx - g.x, sy - g.y) > CLICK_SLOP * dpr()) g.dragged = true;
			// A drag that starts on a cell is not a box select.
			if (g.dragged && g.coarse === 0) {
				const k = dpr();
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

	async function onPointerUp(e: PointerEvent) {
		const g = gesture;
		if (!g || g.id !== e.pointerId) return;
		gesture = null;
		band = null;
		if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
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
			if (gen === generation) message = describe(toEditorError(err), 'Could not select');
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
	let uninstallHooks = () => {};
	let resizer: ResizeObserver | null = null;

	onMount(() => {
		renderer = new EditorRenderer(canvas);
		if (!renderer.supported) {
			noWebgl = true;
			return;
		}
		renderer.setTileSource((key) => tileCache.peek(key));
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
		if (handle !== null) closeImage(handle).catch(() => {});
		handle = null;
		unlistenCells?.();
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
		onpointercancel={onPointerUp}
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
</style>

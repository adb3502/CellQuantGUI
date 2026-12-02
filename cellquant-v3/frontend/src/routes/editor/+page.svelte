<script lang="ts">
	import {
		PenTool, Eye, EyeOff, ExternalLink, Undo2,
		Expand, Shrink, Sparkles, CircleDot, Eraser, Save
	} from 'lucide-svelte';
	import { sessionId } from '$stores/session';
	import { conditions, selectedCondition, projectAccess } from '$stores/experiment';
	import {
		getMaskStats, launchNapari,
		undoMaskEdit, dilateCells, erodeCells, smoothMasks,
		fillHoles, cleanSmall
	} from '$api/client';
	import { isDesktop } from '$api/base';
	import { closeAll } from '$lib/editor/core';
	import ImageJViewer from '$components/viewer/ImageJViewer.svelte';
	import ThumbnailGrid from '$components/viewer/ThumbnailGrid.svelte';
	import EditorCanvas from '$components/editor/EditorCanvas.svelte';
	import EditorToolbar from '$components/editor/EditorToolbar.svelte';
	import ChannelPanel from '$components/editor/ChannelPanel.svelte';
	// Task 9: cell list, flags, and keyboard navigation with preload.
	import { onDestroy, untrack } from 'svelte';
	import { get } from 'svelte/store';
	import { apiErrorMessage, getCellFlags } from '$api/client';
	import { showToast } from '$stores/toast';
	import CellList from '$components/editor/CellList.svelte';
	import { actionFor, CELL_NAV_ACTIONS, NAV_ACTIONS } from '$lib/editor/keys';
	import {
		cellNavAllowed, cellOrder, flagMap, neighbours, nextCell, openKey, Preloader,
		stepCondition, stepImage, type CellSort, type NavTarget
	} from '$lib/editor/nav';
	import type { CellStat, OpenInfo } from '$lib/editor/protocol';
	import { editor, saveStates, select, setFlagState } from '$lib/editor/state';

	let showMasks = $state(true);
	let selectedImage = $state<string | null>(null);
	let maskStats = $state<{ n_cells: number } | null>(null);
	let operationPending = $state(false);
	let ijViewer = $state<any>(null);

	// Desktop: the app's own editor (Rust core + WebGL canvas). ImageJ.JS is a third-party
	// origin and is never given an engine URL (those carry the launch token).
	const desktop = isDesktop();
	let canvasRef = $state<EditorCanvas | null>(null);

	// Another session (or none): save what the previous one's images hold,
	// then close every one of them. Edits that cannot be saved stay in their journals.
	let lastSession: string | null | undefined;
	$effect(() => {
		const current = $sessionId;
		if (desktop && lastSession !== undefined && current !== lastSession) void closeAll().catch(() => {});
		lastSession = current;
	});

	// Another condition has its own image sets: the old choice does not carry over
	// (unless the condition changed by stepping to one of its images: Task 9).
	$effect(() => {
		void $selectedCondition;
		if (pendingImage === null) navTarget = null; // chosen by hand: steps count from here
		selectedImage = pendingImage;
		pendingImage = null;
	});

	let currentCondition = $derived($conditions.find((c) => c.name === $selectedCondition));
	let currentImages = $derived(
		currentCondition?.image_sets.map((s) => s.base_name) ?? []
	);

	function getFirstChannel(baseName: string): string {
		const imgSet = currentCondition?.image_sets.find((s) => s.base_name === baseName);
		if (imgSet && Object.keys(imgSet.channels).length > 0) {
			return Object.keys(imgSet.channels)[0];
		}
		return 'w1';
	}

	let selectedChannel = $state('w1');

	async function handleImageSelect(baseName: string) {
		if (!$sessionId || !$selectedCondition) return;
		if (desktop) {
			void navigate({ condition: $selectedCondition, base: baseName });
			return;
		}
		selectedImage = baseName;
		selectedChannel = getFirstChannel(baseName);
		if (!desktop) loadMaskStats();
	}

	async function loadMaskStats() {
		if (!$sessionId || !$selectedCondition || !selectedImage) return;
		try {
			maskStats = await getMaskStats($sessionId, $selectedCondition, selectedImage);
		} catch {
			maskStats = null;
		}
	}

	function handleMaskChanged() {
		loadMaskStats();
	}

	async function handleUndo() {
		if (!$sessionId || !$selectedCondition || !selectedImage) return;
		try {
			await undoMaskEdit($sessionId, $selectedCondition, selectedImage);
			handleMaskChanged();
		} catch { /* Nothing to undo */ }
	}

	async function handleDilate() {
		if (!$sessionId || !$selectedCondition || !selectedImage) return;
		operationPending = true;
		try {
			// Dilate all cells (no selection in ImageJ mode)
			await dilateCells($sessionId, $selectedCondition, selectedImage, [], 1);
			handleMaskChanged();
		} finally { operationPending = false; }
	}

	async function handleErode() {
		if (!$sessionId || !$selectedCondition || !selectedImage) return;
		operationPending = true;
		try {
			await erodeCells($sessionId, $selectedCondition, selectedImage, [], 1);
			handleMaskChanged();
		} finally { operationPending = false; }
	}

	async function handleSmooth() {
		if (!$sessionId || !$selectedCondition || !selectedImage) return;
		operationPending = true;
		try {
			await smoothMasks($sessionId, $selectedCondition, selectedImage);
			handleMaskChanged();
		} finally { operationPending = false; }
	}

	async function handleFillHoles() {
		if (!$sessionId || !$selectedCondition || !selectedImage) return;
		operationPending = true;
		try {
			await fillHoles($sessionId, $selectedCondition, selectedImage);
			handleMaskChanged();
		} finally { operationPending = false; }
	}

	async function handleCleanSmall() {
		if (!$sessionId || !$selectedCondition || !selectedImage) return;
		operationPending = true;
		try {
			await cleanSmall($sessionId, $selectedCondition, selectedImage, 50);
			handleMaskChanged();
		} finally { operationPending = false; }
	}

	async function handleLaunchNapari() {
		if (!$sessionId || !$selectedCondition || !selectedImage) return;
		try { await launchNapari($sessionId, $selectedCondition, selectedImage); } catch {}
	}

	function handleKeydown(e: KeyboardEvent) {
		if (desktop) {
			// The desktop editor owns its keys (lib/editor/keys.ts); moving between cells, images and conditions is here.
			handleNavKey(e);
			return;
		}
		if (e.ctrlKey && e.key === 'z') {
			e.preventDefault();
			if ($projectAccess.readOnly) return;
			handleUndo();
		}
	}

	// ── Task 9: cell list, flags, and moving between cells, images and conditions ──

	/** The image to show once a condition change lands (stepping into another condition). */
	let pendingImage: string | null = null;
	/** Where the last step went: rapid steps count from it, not from the image still opening. */
	let navTarget: NavTarget | null = null;
	const preloader = new Preloader();
	onDestroy(() => preloader.clear(() => get(editor).handle));

	// The session's stores are closed when the session changes: forget the previews (closing them is not ours then).
	let previewSession: string | null | undefined;
	$effect(() => {
		const s = $sessionId;
		if (previewSession !== undefined && s !== previewSession) {
			preloader.forgetAll();
			navTarget = null;
		}
		previewSession = s;
	});

	const NO_CELLS: readonly CellStat[] = [];
	const NO_FLAGS: ReadonlyMap<number, string[]> = new Map();
	let cellSort = $state<CellSort>('id');
	let onlyFlagged = $state(false);
	let flagInfo = $state<{ handle: number; flags: Map<number, string[]>; quantified: boolean; stale: boolean; projectQuantified: boolean } | null>(null);
	let flagsError = $state<{ handle: number; text: string } | null>(null);

	// Deriveds keep their value when it is equal, so a pan (a new editor state) recomputes nothing below.
	let currentHandle = $derived($editor.handle);
	let currentKind = $derived($editor.info?.kind ?? null);
	let cells = $derived($editor.cells?.ready ? $editor.cells.cells : NO_CELLS);
	let selection = $derived($editor.selection);
	let flags = $derived(flagInfo && flagInfo.handle === currentHandle ? flagInfo.flags : NO_FLAGS);
	/** The list's order: the one Tab follows. Sorted once per change of cells, sort, flags or filter. */
	let order = $derived(cellOrder(cells, cellSort, flags, onlyFlagged));
	let flaggedCount = $derived(cells.reduce((n, c) => (flags.has(c.id) ? n + 1 : n), 0));
	let listStatus = $derived(
		$editor.cells?.error
			? `Could not index the cells: ${$editor.cells.error.message}`
			: !$editor.cellsReady
				? 'Indexing cells…'
				: null
	);
	let listNote = $derived.by(() => {
		if (currentKind !== null && currentKind !== 'cell') return 'Outlier and QC flags are for the cell mask.';
		if (flagsError && flagsError.handle === currentHandle) return flagsError.text;
		const f = flagInfo && flagInfo.handle === currentHandle ? flagInfo : null;
		if (!f) return null;
		if (f.quantified && f.stale) {
			return 'Results are out of date: this image was edited after it was quantified. QC rejections are not shown until it is quantified again.';
		}
		if (f.quantified) return null;
		// Nothing records "quantified, every cell rejected by QC": both look like no rows.
		if (f.projectQuantified) return 'No results for this image: it was not quantified, or no cell in it passed QC.';
		return 'Not quantified yet: there are no outlier or QC flags.';
	});

	// The flags (and Only flagged) go to the renderer: flagged cells are marked, the rest dimmed when only flagged ones are shown.
	$effect(() => {
		const h = currentHandle;
		const f = flags;
		const only = onlyFlagged;
		if (h !== null) setFlagState(f.keys(), only);
	});

	// Each opened image's flags, and again after each save (a saved edit makes the results stale).
	let currentSaved = $derived(currentHandle !== null && $saveStates.get(currentHandle)?.state === 'saved');
	let flagsLoadedFor: number | null = null;
	$effect(() => {
		const h = currentHandle;
		const kind = currentKind;
		const saved = currentSaved;
		if (h === null || kind !== 'cell') return;
		if (flagsLoadedFor === h && !saved) return; // only the step back from "saved" to "dirty"
		flagsLoadedFor = h;
		// A non-null handle is the canvas's current image: the one these names select.
		untrack(() => {
			if ($sessionId && $selectedCondition && selectedImage) void loadFlags(h, $sessionId, $selectedCondition, selectedImage);
		});
	});

	async function loadFlags(h: number, sid: string, cond: string, base: string) {
		try {
			const r = await getCellFlags(sid, cond, base);
			if (get(editor).handle !== h) return;
			flagsError = null;
			flagInfo = { handle: h, flags: flagMap(r), quantified: r.quantified, stale: r.stale, projectQuantified: r.project_quantified };
		} catch (e) {
			if (get(editor).handle !== h) return;
			flagsError = { handle: h, text: apiErrorMessage(e, 'Could not read the outlier and QC flags') };
		}
	}

	/** The cell after or before the selected one in the list's order: select it and centre on it. */
	function stepCell(dir: 1 | -1) {
		if (canvasRef?.busy()) return;
		const sel = get(editor).selection;
		const current = sel.size === 1 ? sel.values().next().value! : null;
		const next = nextCell(order, current, dir);
		if (!next) return;
		select(next.id, false);
		canvasRef?.centreOn(next.bbox);
	}

	function activateCell(id: number) {
		const c = cells.find((x) => x.id === id);
		if (c) canvasRef?.centreOn(c.bbox);
	}

	function handleNavKey(e: KeyboardEvent) {
		const action = actionFor(e, { tool: get(editor).tool, typing: false });
		if (!action || !NAV_ACTIONS.has(action)) return;
		if (CELL_NAV_ACTIONS.has(action)) {
			// Tab moves focus as usual outside the image and the cell list, and in text fields.
			if (!cellNavAllowed(e)) return;
			e.preventDefault();
			stepCell(action === 'next-cell' ? 1 : -1);
			return;
		}
		e.preventDefault();
		const from = navTarget ?? ($selectedCondition && selectedImage ? { condition: $selectedCondition, base: selectedImage } : null);
		const cond = from?.condition ?? $selectedCondition;
		const base = from?.base ?? null;
		switch (action) {
			case 'next-image':
			case 'prev-image':
				void navigate(stepImage($conditions, cond, base, action === 'next-image' ? 1 : -1));
				break;
			case 'next-condition':
			case 'prev-condition':
				void navigate(stepCondition($conditions, cond, action === 'next-condition' ? 1 : -1));
				break;
		}
	}

	/**
	 * Open another image: the tool's last strokes reach Rust first, its
	 * preview (if any) is handed to the canvas, which saves and closes the
	 * image it leaves (Task 5: never lost; a failing save stays in the journal).
	 */
	async function navigate(t: NavTarget | null) {
		if (!t || !$sessionId) return;
		if (canvasRef?.busy()) {
			showToast('Finish the stroke or shape first', 'info');
			return;
		}
		navTarget = t;
		const sid = $sessionId;
		await canvasRef?.settle();
		await preloader.adopt(openKey({ session_id: sid, condition: t.condition, base_name: t.base, kind: 'cell' }));
		if (sid !== $sessionId) return;
		noteLeaving();
		if (t.condition !== $selectedCondition) {
			pendingImage = t.base;
			selectedCondition.set(t.condition);
		} else {
			selectedImage = t.base;
		}
	}

	/** The open image's two neighbours, once its own view is drawn complete. */
	function preloadNeighbours(opened: OpenInfo) {
		if (!$sessionId || !$selectedCondition || !selectedImage || opened.kind !== 'cell') return;
		if (navTarget?.condition === $selectedCondition && navTarget.base === selectedImage) navTarget = null;
		const s = get(editor);
		preloader.update(neighbours($conditions, $selectedCondition, selectedImage), {
			sessionId: $sessionId,
			kind: 'cell',
			view: { width: s.viewport?.width ?? 0, height: s.viewport?.height ?? 0 },
			display: s.display,
			info: opened,
			currentHandle: () => get(editor).handle
		});
	}

	// Images left behind whose save is failing: allowed (the journal holds the edits), and said so.
	let leftBehind = $state<Map<number, string>>(new Map());

	function noteLeaving() {
		const h = get(editor).handle;
		if (h === null || !$selectedCondition || !selectedImage) return;
		const next = new Map<number, string>();
		for (const [k, label] of leftBehind) {
			const state = $saveStates.get(k)?.state;
			if (state && state !== 'clean' && state !== 'saved') next.set(k, label);
		}
		next.set(h, `${$selectedCondition}/${selectedImage}`);
		leftBehind = next;
	}

	let leaveNotices = $derived.by(() => {
		const out: string[] = [];
		for (const [h, label] of leftBehind) {
			if (h === currentHandle) continue;
			const ev = $saveStates.get(h);
			if (ev?.state === 'error') {
				out.push(`${label} is not saved yet${ev.message ? ` (${ev.message})` : ''}. Its edits are kept in its edit journal and are saved as soon as possible.`);
			} else if (ev?.state === 'conflict') {
				out.push(`${label}: its mask changed on disk while it had unsaved edits. The edits are kept; open it again to choose.`);
			}
		}
		return out;
	});
</script>

<svelte:window onkeydown={handleKeydown} />

<div class="page-editor">
	{#if !desktop}
	<!-- Toolbar (browser: ImageJ.JS) -->
	<div class="editor-toolbar">
		<!-- Undo -->
		<button class="tool-btn font-ui" onclick={handleUndo} title={$projectAccess.readOnly ? 'Read-only project' : "Undo (Ctrl+Z)"} disabled={!selectedImage || $projectAccess.readOnly}>
			<Undo2 size={16} />
		</button>

		<div class="tool-separator"></div>

		<!-- Batch operations -->
		<button class="tool-btn font-ui" onclick={handleDilate} title={$projectAccess.readOnly ? 'Read-only project' : "Dilate all cells"} disabled={!selectedImage || operationPending || $projectAccess.readOnly}>
			<Expand size={16} /> <span class="tool-label">Dilate</span>
		</button>
		<button class="tool-btn font-ui" onclick={handleErode} title={$projectAccess.readOnly ? 'Read-only project' : "Erode all cells"} disabled={!selectedImage || operationPending || $projectAccess.readOnly}>
			<Shrink size={16} /> <span class="tool-label">Erode</span>
		</button>
		<button class="tool-btn font-ui" onclick={handleSmooth} title={$projectAccess.readOnly ? 'Read-only project' : "Smooth boundaries"} disabled={!selectedImage || operationPending || $projectAccess.readOnly}>
			<Sparkles size={16} /> <span class="tool-label">Smooth</span>
		</button>
		<button class="tool-btn font-ui" onclick={handleFillHoles} title={$projectAccess.readOnly ? 'Read-only project' : "Fill holes in cells"} disabled={!selectedImage || operationPending || $projectAccess.readOnly}>
			<CircleDot size={16} /> <span class="tool-label">Fill</span>
		</button>
		<button class="tool-btn font-ui" onclick={handleCleanSmall} title={$projectAccess.readOnly ? 'Read-only project' : "Remove small objects"} disabled={!selectedImage || operationPending || $projectAccess.readOnly}>
			<Eraser size={16} /> <span class="tool-label">Clean</span>
		</button>

		<div class="tool-separator"></div>

		<button class="tool-btn font-ui" onclick={() => showMasks = !showMasks} title={showMasks ? 'Hide masks' : 'Show masks'}>
			{#if showMasks}<Eye size={16} />{:else}<EyeOff size={16} />{/if}
		</button>

		<button class="tool-btn font-ui" onclick={handleLaunchNapari} title="Open in Napari" disabled={!selectedImage}>
			<ExternalLink size={16} />
		</button>

		{#if maskStats}
			<div class="mask-info font-mono">{maskStats.n_cells} cells</div>
		{/if}
	</div>
	{/if}

	<!-- Main content: sidebar + viewer -->
	<div class="editor-content">
		<!-- Image sidebar -->
		<div class="image-sidebar">
			<div class="sidebar-section">
				<label class="sidebar-label font-ui">Condition</label>
				<select class="sidebar-select font-ui" bind:value={$selectedCondition}>
					<option value={null}>Select...</option>
					{#each $conditions as cond}
						<option value={cond.name}>{cond.name}</option>
					{/each}
				</select>
			</div>

			{#if $selectedCondition && $sessionId}
				<div class="sidebar-section thumbnail-section">
					<label class="sidebar-label font-ui">Images</label>
					<div class="thumbnail-scroll">
						<ThumbnailGrid
							sessionId={$sessionId}
							condition={$selectedCondition}
							images={currentImages}
							current={selectedImage}
							onSelect={handleImageSelect}
						/>
					</div>
				</div>
			{/if}
		</div>

		{#if desktop}
			<div class="editor-main">
				<EditorToolbar onAction={(a) => canvasRef?.runAction(a)} onDiscarded={() => canvasRef?.reloadLabels()} />
				{#if leaveNotices.length}
					<div class="nav-notice font-ui" role="status" data-testid="nav-notice">
						{#each leaveNotices as text}<p>{text}</p>{/each}
					</div>
				{/if}
				<div class="editor-stage" data-editor-area>
					{#if selectedImage && $sessionId && $selectedCondition}
						<EditorCanvas
							bind:this={canvasRef}
							sessionId={$sessionId}
							condition={$selectedCondition}
							baseName={selectedImage}
							onready={preloadNeighbours}
						/>
					{:else}
						<div class="placeholder font-ui">
							<PenTool size={48} strokeWidth={1} />
							<p>Select a condition and image to begin editing</p>
						</div>
					{/if}
				</div>
			</div>
			<div class="channel-sidebar">
				<ChannelPanel />
				{#if $editor.info}
					<div class="cell-list-host">
						<CellList
							rows={order}
							total={cells.length}
							{flaggedCount}
							{flags}
							selected={selection}
							bind:sort={cellSort}
							bind:onlyFlagged
							status={listStatus}
							note={listNote}
							onselect={(id, additive) => select(id, additive)}
							onactivate={activateCell}
						/>
					</div>
				{/if}
			</div>
		{:else}
		<!-- ImageJ.JS Viewer -->
		<div class="editor-viewer">
			{#if selectedImage && $sessionId && $selectedCondition}
				<ImageJViewer
					bind:this={ijViewer}
					sessionId={$sessionId}
					condition={$selectedCondition}
					baseName={selectedImage}
					channel={selectedChannel}
					{showMasks}
					onMaskChanged={handleMaskChanged}
				/>
			{:else}
				<div class="placeholder font-ui">
					<PenTool size={48} strokeWidth={1} />
					<p>Select a condition and image to begin editing</p>
					<p class="hint">ImageJ.JS provides full editing tools: ROI, brush, wand, etc.</p>
				</div>
			{/if}
		</div>
		{/if}
	</div>
</div>

<style>
	.editor-main {
		flex: 1;
		min-width: 0;
		display: flex;
		flex-direction: column;
		overflow: hidden;
	}

	.editor-stage {
		flex: 1;
		min-height: 0;
		display: flex;
		background: var(--bg-sunken);
	}

	.editor-stage > .placeholder {
		margin: auto;
	}

	.channel-sidebar {
		width: 220px;
		flex-shrink: 0;
		overflow-y: auto;
		background: var(--bg-elevated);
		border-left: 1px solid var(--border);
		display: flex;
		flex-direction: column;
	}

	.cell-list-host {
		flex: 1;
		min-height: 200px;
		border-top: 1px solid var(--border);
	}

	.nav-notice {
		padding: 6px 12px;
		border-bottom: 1px solid var(--warning, #d29922);
		background: var(--bg-elevated);
		color: var(--text);
		font-size: 12px;
		line-height: 1.4;
		overflow-wrap: anywhere;
	}

	.nav-notice p {
		margin: 0;
	}

	.page-editor {
		display: flex;
		flex-direction: column;
		height: calc(100vh - var(--header-height) - 28px);
		gap: 0;
		margin: -14px -16px -14px -12px;
	}

	.editor-toolbar {
		display: flex;
		align-items: center;
		gap: 4px;
		padding: 6px 12px;
		background: var(--bg-elevated);
		border-bottom: 1px solid var(--border);
		flex-shrink: 0;
		flex-wrap: wrap;
	}

	.tool-btn {
		display: flex;
		align-items: center;
		gap: 4px;
		padding: 5px 8px;
		background: transparent;
		border: 1px solid transparent;
		border-radius: var(--radius-sm);
		color: var(--text-muted);
		font-size: 11px;
		cursor: pointer;
		transition: all var(--transition-fast);
	}

	.tool-btn:hover { color: var(--text); background: var(--bg-hover); }
	.tool-btn:disabled { opacity: 0.4; cursor: not-allowed; }
	.tool-label { font-weight: 500; }

	.tool-separator {
		width: 1px;
		height: 24px;
		background: var(--border);
		margin: 0 4px;
	}

	.mask-info {
		font-size: 11px;
		color: var(--text-muted);
		margin-left: auto;
		padding: 4px 8px;
	}

	.editor-content {
		flex: 1;
		display: flex;
		overflow: hidden;
	}

	.image-sidebar {
		width: 220px;
		background: var(--bg-elevated);
		border-right: 1px solid var(--border);
		display: flex;
		flex-direction: column;
		overflow: hidden;
		flex-shrink: 0;
	}

	.sidebar-section { padding: 12px; }

	.sidebar-label {
		display: block;
		font-size: 11px;
		font-weight: 500;
		color: var(--text-muted);
		text-transform: uppercase;
		letter-spacing: 0.04em;
		margin-bottom: 6px;
	}

	.sidebar-select {
		width: 100%;
		padding: 8px 10px;
		background: var(--bg);
		border: 1px solid var(--border);
		border-radius: var(--radius-md);
		color: var(--text);
		font-size: 12px;
	}

	.sidebar-select:focus { border-color: var(--accent); outline: none; }

	.thumbnail-section {
		flex: 1;
		overflow: hidden;
		display: flex;
		flex-direction: column;
	}

	.thumbnail-scroll {
		flex: 1;
		overflow-y: auto;
	}

	.editor-viewer {
		flex: 1;
		overflow: hidden;
		position: relative;
		display: flex;
		align-items: center;
		justify-content: center;
		background: var(--bg-sunken);
	}

	.placeholder {
		text-align: center;
		color: var(--text-faint);
	}

	.placeholder p { margin-top: 12px; font-size: 13px; }
	.placeholder .hint { font-size: 11px; margin-top: 4px; }
</style>

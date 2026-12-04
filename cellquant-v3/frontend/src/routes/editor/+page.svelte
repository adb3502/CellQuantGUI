<script lang="ts">
	import {
		PenTool, Eye, EyeOff, ExternalLink, Undo2,
		Expand, Shrink, Sparkles, CircleDot, Eraser, Save
	} from 'lucide-svelte';
	import { untrack } from 'svelte';
	import { page } from '$app/stores';
	import { sessionId } from '$stores/session';
	import { conditions, selectedCondition, projectAccess } from '$stores/experiment';
	import {
		getMaskStats, launchNapari,
		undoMaskEdit, dilateCells, erodeCells, smoothMasks,
		fillHoles, cleanSmall
	} from '$api/client';
	import { isDesktop } from '$api/base';
	import { onMount } from 'svelte';
	import { closeAll } from '$lib/editor/core';
	import { watchJournalEvents } from '$lib/editor/recovery';
	import JournalNotice from '$components/editor/JournalNotice.svelte';
	import ImageJViewer from '$components/viewer/ImageJViewer.svelte';
	import ThumbnailGrid from '$components/viewer/ThumbnailGrid.svelte';
	import EditorCanvas from '$components/editor/EditorCanvas.svelte';
	import EditorToolbar from '$components/editor/EditorToolbar.svelte';
	import ChannelPanel from '$components/editor/ChannelPanel.svelte';
	// Task 9: cell list, flags, and keyboard navigation with preload.
	import { onDestroy } from 'svelte';
	import { get } from 'svelte/store';
	import { apiErrorMessage, getCellFlags } from '$api/client';
	import { showToast } from '$stores/toast';
	import CellList from '$components/editor/CellList.svelte';
	import StaleBanner from '$components/editor/StaleBanner.svelte';
	import { actionFor, CELL_NAV_ACTIONS, NAV_ACTIONS } from '$lib/editor/keys';
	import {
		cellOrder, deepLinkStep, flagMap, flagsNote, neighbours, nextCell, openKey, Preloader,
		stepCondition, stepImage, type CellSort, type FlagsSummary, type NavTarget
	} from '$lib/editor/nav';
	import {
		cellKey, FrameCoalescer, NavGuard, StepCoalescer, STEPPING_OFF, STEPPING_ON,
		type LeavePath, type LeaveTarget
	} from '$lib/editor/nav-guard';
	import type { CellStat, OpenInfo } from '$lib/editor/protocol';
	import { editor, saveStates, select, setFlagState } from '$lib/editor/state';
	// Task 11: mask kinds and deep links.
	import KindSwitcher from '$components/editor/KindSwitcher.svelte';
	import { KIND_LABELS, type EditorKind } from '$lib/editor/kinds';

	let showMasks = $state(true);
	let selectedImage = $state<string | null>(null);
	let maskStats = $state<{ n_cells: number } | null>(null);
	let operationPending = $state(false);
	let ijViewer = $state<any>(null);

	// Desktop: the app's own editor (Rust core + WebGL canvas). ImageJ.JS is a third-party
	// origin and is never given an engine URL (those carry the launch token).
	const desktop = isDesktop();
	let canvasRef = $state<EditorCanvas | null>(null);
	let switcherRef = $state<KindSwitcher | null>(null);

	/** Which mask of the image is open: Cells, Nuclei, Video ROIs or Tracked. */
	let kind = $state<EditorKind>('cell');
	/** Why the link this page was opened with names no image of this project. */
	let linkMessage = $state<string | null>(null);
	/** The image to show once a condition change lands (a step into another condition, or a deep link). */
	let pendingImage: string | null = null;
	let appliedLink: string | null = null;

	// Another session (or none): save what the previous one's images hold, then
	// give up that session's stores (not one the canvas reopens meanwhile under
	// the new session). Edits that cannot be saved stay in their journals.
	let lastSession: string | null | undefined;
	$effect(() => {
		const current = $sessionId;
		if (desktop && lastSession && current !== lastSession) void closeAll(lastSession).catch(() => {});
		lastSession = current;
	});

	// Journal warnings (edits not protected against a crash) for the notice.
	onMount(() => (desktop ? watchJournalEvents() : undefined));

	// Another condition has its own image sets: the old choice does not carry over
	// (unless the condition changed by stepping to one of its images, or a deep link chose it).
	$effect(() => {
		void $selectedCondition;
		if (pendingImage === null) navTarget = null; // chosen by hand: steps count from here
		selectedImage = pendingImage;
		pendingImage = null;
	});

	// `?condition=&base=&kind=` (Video "Edit ROIs", Tracking "View masks"): open exactly
	// that image and kind of the open project, or say plainly why not. nav.deepLinkStep
	// decides (names only, never a path; once per link and project; not while loading);
	// the image changes through the same leave guard as every other way.
	$effect(() => {
		const url = $page.url;
		if (!url) return; // no router (a component test)
		const step = deepLinkStep(url, $conditions, $sessionId, appliedLink);
		if (step.do === 'nothing') return;
		appliedLink = step.key;
		untrack(() => {
			if (step.do === 'message') {
				linkMessage = step.message;
				selectedImage = null;
				return;
			}
			linkMessage = null;
			void navigate(step.target, 'link');
		});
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
		linkMessage = null;
		if (desktop) {
			void navigate({ condition: $selectedCondition, base: baseName }, 'thumbnail');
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
	// The rules live in lib/editor/nav.ts and nav-guard.ts (tested); this wires them to the page.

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
	let flagInfo = $state<({ handle: number; flags: Map<number, string[]> } & FlagsSummary) | null>(null);
	let flagsError = $state<{ handle: number; text: string } | null>(null);

	// Deriveds keep their value when it is equal, so a pan (a new editor state) recomputes nothing below.
	let currentHandle = $derived($editor.handle);
	let currentKind = $derived($editor.info?.kind ?? null);
	/** `[` / `]` resize the brush while the brush or the eraser is in hand, and step images otherwise (keys.ts). */
	let brushing = $derived($editor.tool === 'brush' || $editor.tool === 'erase');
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
		if (currentKind !== null && currentKind !== 'cell') {
			return `No outlier or QC flags for ${KIND_LABELS[currentKind]}: flags are for the cell mask.`;
		}
		if (flagsError && flagsError.handle === currentHandle) return flagsError.text;
		return flagInfo && flagInfo.handle === currentHandle ? flagsNote(flagInfo) : null;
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

	/** The stale banner's Update finished: the open image's flags describe the new results. */
	function afterResultsUpdate() {
		const h = get(editor).handle;
		if (h !== null && $sessionId && $selectedCondition && selectedImage) {
			void loadFlags(h, $sessionId, $selectedCondition, selectedImage);
		}
	}

	async function loadFlags(h: number, sid: string, cond: string, base: string) {
		try {
			const r = await getCellFlags(sid, cond, base);
			if (get(editor).handle !== h) return;
			flagsError = null;
			flagInfo = {
				handle: h,
				flags: flagMap(r),
				quantified: r.quantified,
				stale: r.stale,
				projectQuantified: r.project_quantified,
				resultsSource: r.results_source ?? null,
				resultsOlder: r.results_older_than_mask ?? false
			};
		} catch (e) {
			if (get(editor).handle !== h) return;
			flagsError = { handle: h, text: apiErrorMessage(e, 'Could not read the outlier and QC flags') };
		}
	}

	// Leaving the image (keys, thumbnails, the condition list, the cell list): guarded in nav-guard.ts.
	const guard = new NavGuard({
		canvas: () => canvasRef,
		current: () => ({
			handle: get(editor).handle,
			label:
				$selectedCondition && selectedImage
					? `${$selectedCondition}/${selectedImage}${kind === 'cell' ? '' : ` (${KIND_LABELS[kind]})`}`
					: null
		}),
		adopt: (t) =>
			t.base === null || !$sessionId
				? Promise.resolve()
				: preloader.adopt(openKey({ session_id: $sessionId, condition: t.condition, base_name: t.base, kind: t.kind ?? kind })),
		apply: (t) => {
			if (t.kind) kind = t.kind; // each kind keeps its own store, journal and base copy (Rust keys them by kind)
			if (t.condition !== $selectedCondition) {
				pendingImage = t.base;
				selectedCondition.set(t.condition);
			} else {
				selectedImage = t.base;
			}
		},
		toast: (m) => showToast(m, 'info'),
		saveStates: () => get(saveStates)
	});
	/** Bumped when the guard records a leave, so the notices are read again. */
	let leaveTick = $state(0);
	let leaveNotices = $derived.by(() => {
		void $saveStates;
		void leaveTick;
		return guard.notices(currentHandle);
	});

	async function navigate(t: LeaveTarget | null, path: LeavePath) {
		const before = navTarget;
		if (t && t.base !== null) navTarget = { condition: t.condition, base: t.base };
		const r = await guard.navigate(t, path);
		if (r === 'applied') leaveTick++;
		if (r === 'refused') navTarget = before; // the next step starts where the person still is
		return r;
	}

	/** The kind switcher and K / Shift+K: the same image in another kind, through the guard. */
	async function switchKind(next: EditorKind): Promise<boolean> {
		if (!$selectedCondition || !selectedImage) {
			kind = next;
			return true;
		}
		return (await navigate({ condition: $selectedCondition, base: selectedImage, kind: next }, 'kind')) === 'applied';
	}

	/** The condition list: guarded like any other way out of the image. */
	async function onConditionPicked(e: Event) {
		const el = e.currentTarget as HTMLSelectElement;
		const value = el.value || null;
		if (!desktop || value === null) {
			selectedCondition.set(value);
			return;
		}
		const r = await navigate({ condition: value, base: null }, 'condition');
		if (r !== 'applied') el.value = $selectedCondition ?? '';
	}

	// ── cells ──

	/** Cell stepping: a mode of the image (Tab with a cell selected starts it, Esc ends it). */
	let cellStepping = $state(false);
	let steppingAnnouncement = $state('');
	const centring = new FrameCoalescer<[number, number, number, number]>((bbox) => canvasRef?.centreOn(bbox));

	function setStepping(on: boolean) {
		if (on === cellStepping) return;
		cellStepping = on;
		steppingAnnouncement = on ? STEPPING_ON : STEPPING_OFF;
	}

	/** Esc from the canvas (after a drawing in progress was cancelled): end cell stepping first. */
	function leaveStepping(): boolean {
		if (!cellStepping) return false;
		setStepping(false);
		return true;
	}

	/** The cell after or before the selected one in the list's order: select it at once, centre on the next frame. */
	function stepCell(dir: 1 | -1) {
		if (!guard.stepAllowed()) return;
		const sel = get(editor).selection;
		const current = sel.size === 1 ? sel.values().next().value! : null;
		const next = nextCell(order, current, dir);
		if (!next) return;
		select(next.id, false);
		centring.push(next.bbox);
	}

	/** A cell list row was clicked or reached with the arrows: centre on it (refused mid-stroke). */
	function activateCell(id: number) {
		if (!guard.stepAllowed()) return;
		const c = cells.find((x) => x.id === id);
		if (c) centring.push(c.bbox);
	}

	function selectFromList(id: number, additive: boolean) {
		if (canvasRef?.busy()) return; // activateCell says why
		select(id, additive);
	}

	// ── images and conditions: one open for a press, the last one for a held key ──

	let steppingTo = $state<string | null>(null);
	const stepper = new StepCoalescer<LeaveTarget>(
		(t) => void navigate(t, 'key'),
		(t) => (steppingTo = t && t.condition === $selectedCondition ? t.base : null)
	);

	function handleNavKey(e: KeyboardEvent) {
		const c = cellKey(e, {
			stepping: cellStepping,
			hasSelection: get(editor).selection.size > 0,
			cellCount: order.length,
			tool: get(editor).tool
		});
		if (c.kind === 'step') {
			e.preventDefault();
			setStepping(true);
			stepCell(c.dir);
			return;
		}
		if (!c.stepping && cellStepping) setStepping(false);
		const action = actionFor(e, { tool: get(editor).tool, typing: false });
		if (!action || !NAV_ACTIONS.has(action) || CELL_NAV_ACTIONS.has(action)) return;
		e.preventDefault();
		const pending = stepper.target;
		const from =
			pending ?? navTarget ?? ($selectedCondition && selectedImage ? { condition: $selectedCondition, base: selectedImage } : null);
		const cond = from?.condition ?? $selectedCondition;
		const base = from?.base ?? null;
		const dir = action === 'next-image' || action === 'next-condition' ? 1 : -1;
		const target =
			action === 'next-image' || action === 'prev-image'
				? stepImage($conditions, cond, base, dir)
				: stepCondition($conditions, cond, dir);
		stepper.press(target, e.repeat); // the guard refuses it mid-drawing
	}

	/** The open image's two neighbours, once its own view is drawn complete. */
	function preloadNeighbours(opened: OpenInfo) {
		if (!$sessionId || !$selectedCondition || !selectedImage) return;
		if (navTarget?.condition === $selectedCondition && navTarget.base === selectedImage) navTarget = null;
		const s = get(editor);
		// Neighbours in the open kind (their own stores; previews are read-only and touch no journal).
		preloader.update(neighbours($conditions, $selectedCondition, selectedImage), {
			sessionId: $sessionId,
			kind: opened.kind,
			view: { width: s.viewport?.width ?? 0, height: s.viewport?.height ?? 0 },
			display: s.display,
			info: opened,
			currentHandle: () => get(editor).handle
		});
	}
</script>

<svelte:window onkeydown={handleKeydown} onkeyup={() => desktop && stepper.release()} />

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
				<select class="sidebar-select font-ui" value={$selectedCondition} onchange={onConditionPicked}>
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
							current={steppingTo ?? selectedImage}
							onSelect={handleImageSelect}
						/>
					</div>
				</div>
			{/if}
		</div>

		{#if desktop}
			<div class="editor-main">
				{#if selectedImage && $sessionId && $selectedCondition}
					<KindSwitcher bind:this={switcherRef} {kind} onSwitch={switchKind} />
				{/if}
				{#if $sessionId}
					<!-- Results out of date after edits (Task 10): Update measures just those images again. -->
					<StaleBanner
						kind={kind === 'video' || kind === 'tracked' ? 'video' : 'ctcf'}
						sessionId={$sessionId}
						onupdated={afterResultsUpdate}
					/>
				{/if}
				<EditorToolbar
					onAction={(a) => canvasRef?.runAction(a)}
					onMaskOp={(req) => canvasRef?.runMaskOp(req)}
					onDiscarded={() => canvasRef?.reloadLabels()}
					onPreviewImport={(path, mode) => canvasRef?.previewImport(path, mode) ?? Promise.resolve(null)}
					onImportRois={(token) => canvasRef?.importRois(token)}
					onWriteRoiset={() => canvasRef?.writeRoisetNow()}
					onOpenInFiji={() => canvasRef?.openInFiji() ?? Promise.resolve()}
				/>
				<!-- Two notices, stacked (never over each other): the open image's recovery
				     notice, then images left behind whose edits wait in their journals. -->
				<JournalNotice handle={$editor.handle} onUndone={() => canvasRef?.reloadLabels()} />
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
							{kind}
							onready={preloadNeighbours}
							onescape={leaveStepping}
							onKindStep={(d) => switcherRef?.step(d)}
						/>
					{:else}
						<div class="placeholder font-ui">
							<PenTool size={48} strokeWidth={1} />
							{#if linkMessage}
								<p role="alert" data-testid="editor-link-message">{linkMessage}</p>
							{:else}
								<p>Select a condition and image to begin editing</p>
							{/if}
						</div>
					{/if}
				</div>
				{#if selectedImage}
					<div class="canvas-hints font-ui" data-testid="canvas-hints" data-stepping={cellStepping ? 'on' : 'off'} data-brushing={brushing ? 'on' : 'off'}>
						{#if cellStepping}
							Cell stepping — Tab / Shift+Tab: next / previous cell · Esc: stop (Tab then moves between controls)
						{:else if brushing}
							Brush or eraser: [ / ]: brush size · PgDn / PgUp: next / previous image · Ctrl+PgDn / Ctrl+PgUp: condition
						{:else}
							Tab on the image with a cell selected: step through cells · ] / [: next / previous image · Ctrl+] / Ctrl+[: condition
						{/if}
					</div>
				{/if}
				<div class="sr-only" role="status" aria-live="polite" data-testid="stepping-status">{steppingAnnouncement}</div>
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
							onselect={selectFromList}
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

	.canvas-hints {
		padding: 4px 12px;
		border-top: 1px solid var(--border);
		background: var(--bg-elevated);
		color: var(--text-muted);
		font-size: 11px;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}

	.canvas-hints[data-stepping='on'] {
		color: var(--text);
	}

	.sr-only {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip: rect(0 0 0 0);
		white-space: nowrap;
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

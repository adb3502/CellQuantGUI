<script lang="ts">
	/**
	 * The Edit workspace: the desktop ROI editor (Rust core + WebGL canvas) in the Studio dock.
	 * The canvas fills the centre column under the edit strip; Images, Tools and Channels sit
	 * on the left, the Inspector and the cell list on the right. In a browser the editor is
	 * not available: it is part of the desktop app.
	 */
	import { untrack } from 'svelte';
	import { goto } from '$app/navigation';
	import { page } from '$app/stores';
	import { sessionId } from '$stores/session';
	import { conditions, selectedCondition } from '$stores/experiment';
	import { isDesktop } from '$api/base';
	import { onMount } from 'svelte';
	import { closeAll } from '$lib/editor/core';
	import { watchJournalEvents } from '$lib/editor/recovery';
	import JournalNotice from '$components/editor/JournalNotice.svelte';
	import ThumbnailGrid from '$components/viewer/ThumbnailGrid.svelte';
	import EditFrame from '$lib/shell/EditFrame.svelte';
	import Workspace from '$lib/shell/Workspace.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import { PLATES } from '$lib/art/catalog';
	import { countOf } from '$lib/ui/number';
	import EditorTools from '$components/editor/EditorTools.svelte';
	import CellInspector from '$components/editor/CellInspector.svelte';
	import { conflictReason, editBlockedReason } from '$lib/editor/state';
	import '$lib/components/studio/studio.css';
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
	import { useControls } from '$lib/shell/controls';
	import { requiredNumber } from '$lib/shell/control-values';
	import { BRUSH_MAX, BRUSH_MIN } from '$lib/editor/tools';
	import type { CellStat, OpenInfo } from '$lib/editor/protocol';
	import { editor, saveStates, select, setFlagState } from '$lib/editor/state';
	// Task 11: mask kinds and deep links.
	import KindSwitcher from '$components/editor/KindSwitcher.svelte';
	import { KIND_LABELS, type EditorKind } from '$lib/editor/kinds';

	let selectedImage = $state<string | null>(null);

	// Desktop only: the app's own editor (Rust core + WebGL canvas).
	const desktop = isDesktop();
	let canvasRef = $state<EditorCanvas | null>(null);
	// The assistant can point at the canvas (KB control `editor.canvas`). The tools have no KB
	// entries, so they are not registered.
	// The assistant's handles: what the knowledge base explains on this screen. Tools, menus and
	// the kind switcher are pointed at (their buttons carry the anchors); the brush radius is a
	// setting, read and set through the editor's own store within the editor's limits.
	useControls({
		'editor.canvas': {},
		'editor.tool.select': {},
		'editor.tool.brush': {},
		'editor.tool.erase': {},
		'editor.tool.draw': {},
		'editor.tool.split': {},
		'editor.tool.wand': {},
		'editor.mask_menu': {},
		'editor.imagej_menu': {},
		'editor.kind_switcher': {},
		'editor.brush_radius': {
			get: () => get(editor).brushRadius,
			set: (x: unknown) => {
				const r = requiredNumber(x, { min: BRUSH_MIN, max: BRUSH_MAX, integer: true });
				editor.update((s) => ({ ...s, brushRadius: r }));
			}
		}
	});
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

	async function handleImageSelect(baseName: string) {
		if (!$sessionId || !$selectedCondition || !desktop) return;
		linkMessage = null;
		void navigate({ condition: $selectedCondition, base: baseName }, 'thumbnail');
	}

	function handleKeydown(e: KeyboardEvent) {
		// The desktop editor owns its keys (lib/editor/keys.ts); moving between cells, images and conditions is here.
		if (desktop) handleNavKey(e);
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

	// ── the Studio panels ──

	let imageLabel = $derived($selectedCondition && selectedImage ? `${$selectedCondition} / ${selectedImage}` : null);
	/** The Inspector's Editing row: the edit gate, said plainly. */
	let editState = $derived.by(() => {
		const s = $editor;
		if (s.info === null) return 'No image open';
		if (s.viewOnly) return `View only: ${s.viewOnly}`;
		const conflict = conflictReason(s.handle, $saveStates);
		if (conflict) return conflict;
		if (s.opRunning) return 'A mask operation is running';
		return editBlockedReason(s) ?? 'Editable';
	});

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

{#if !desktop}
	<Workspace id="edit">
		<div class="browser-only" data-cq-control="editor.canvas">
			<PanelState
				state="empty"
				art={{ id: PLATES.edit, motif: 'static' }}
				empty={{
					title: 'The ROI editor is part of the CellQuant desktop app',
					body: 'Open this project in the desktop app to edit its masks. Segmentation, quantification and results work here as usual.',
					action: { label: 'Go to Results', run: () => void goto('/results') }
				}}
			>
				{#snippet children()}{/snippet}
			</PanelState>
		</div>
	</Workspace>
{:else}
	<EditFrame
		imagesMeta={currentImages.length ? countOf(currentImages.length, 'image') : undefined}
		cellsMeta={$editor.info ? `${cells.length.toLocaleString()}` : undefined}
	>
		{#snippet images()}
			<div class="images">
				<label class="field">
					<span class="cq-ctx-label">Condition</span>
					<select class="sidebar-select" value={$selectedCondition} onchange={onConditionPicked}>
						<option value={null}>Select…</option>
						{#each $conditions as cond (cond.name)}
							<option value={cond.name}>{cond.name}</option>
						{/each}
					</select>
				</label>
				{#if $selectedCondition && $sessionId}
					<div class="thumbnail-scroll">
						<ThumbnailGrid
							sessionId={$sessionId}
							condition={$selectedCondition}
							images={currentImages}
							current={steppingTo ?? selectedImage}
							onSelect={handleImageSelect}
						/>
					</div>
				{/if}
			</div>
		{/snippet}
		{#snippet tools()}
			<EditorTools />
		{/snippet}
		{#snippet channels()}
			<ChannelPanel />
		{/snippet}
		{#snippet inspector()}
			<CellInspector
				image={$editor.info ? imageLabel : null}
				kindLabel={KIND_LABELS[kind]}
				{editState}
				{cells}
				{selection}
				{flags}
			/>
		{/snippet}
		{#snippet cellList()}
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
			{:else}
				<p class="cq-note">The cells of the open image are listed here.</p>
			{/if}
		{/snippet}
		{#snippet canvas()}
			<div class="editor-main">
				{#if $sessionId}
					<!-- Results out of date after edits: Update measures just those images again. -->
					<StaleBanner
						kind={kind === 'video' || kind === 'tracked' ? 'video' : 'ctcf'}
						sessionId={$sessionId}
						onupdated={afterResultsUpdate}
					/>
				{/if}
				<div class="strip">
					{#if selectedImage && $sessionId && $selectedCondition}
						<KindSwitcher bind:this={switcherRef} {kind} onSwitch={switchKind} />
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
				</div>
				<!-- Two notices, stacked (never over each other): the open image's recovery
				     notice, then images left behind whose edits wait in their journals. -->
				<JournalNotice handle={$editor.handle} onUndone={() => canvasRef?.reloadLabels()} />
				{#if leaveNotices.length}
					<div class="nav-notice" role="status" data-testid="nav-notice">
						{#each leaveNotices as text}<p>{text}</p>{/each}
					</div>
				{/if}
				<div class="editor-stage" data-editor-area data-cq-control="editor.canvas">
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
						<div class="placeholder">
							{#if linkMessage}
								<p role="alert" data-testid="editor-link-message">{linkMessage}</p>
							{:else if !$sessionId}
								<p>No experiment open. Open a folder in Setup first.</p>
							{:else}
								<p>Choose a condition and an image on the left to start editing.</p>
							{/if}
						</div>
					{/if}
				</div>
				{#if selectedImage}
					<div class="canvas-hints" data-testid="canvas-hints" data-stepping={cellStepping ? 'on' : 'off'} data-brushing={brushing ? 'on' : 'off'}>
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
		{/snippet}
	</EditFrame>
{/if}

<style>
	.browser-only {
		height: 100%;
		display: flex;
	}
	.editor-main {
		display: flex;
		flex-direction: column;
		flex: 1;
		min-height: 0;
		min-width: 0;
	}
	.strip {
		display: flex;
		align-items: stretch;
		background: var(--cq-p1);
		border-bottom: 1px solid var(--cq-gutter);
	}
	.strip > :global(.editor-toolbar) {
		flex: 1;
		border-bottom: 0;
	}
	.editor-stage {
		position: relative;
		flex: 1;
		min-height: 0;
		display: flex;
	}
	.editor-stage > .placeholder {
		flex: 1;
		display: flex;
		align-items: center;
		justify-content: center;
		color: var(--cq-muted);
	}
	.placeholder p {
		margin: 0;
	}
	.nav-notice {
		padding: var(--cq-s3) var(--cq-s5);
		background: var(--cq-warn-banner);
		border-bottom: 1px solid var(--cq-gutter);
		color: var(--cq-ink);
	}
	.nav-notice p {
		margin: 0;
	}
	.canvas-hints {
		flex: none;
		padding: 0 var(--cq-s5);
		height: 22px;
		line-height: 22px;
		background: var(--cq-p1);
		border-top: 1px solid var(--cq-gutter);
		color: var(--cq-muted);
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.canvas-hints[data-stepping='on'] {
		color: var(--cq-ink);
	}
	.sr-only {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip: rect(0 0 0 0);
		white-space: nowrap;
	}
	.images {
		display: flex;
		flex-direction: column;
		height: 100%;
		min-height: 0;
	}
	.field {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
		padding: var(--cq-s3) var(--cq-s4);
		border-bottom: 1px solid var(--cq-line-2);
	}
	.sidebar-select {
		flex: 1;
		min-width: 0;
		height: var(--cq-h-control);
		padding: 0 var(--cq-s3);
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r);
		background: var(--cq-p0);
		color: var(--cq-ink);
		font: inherit;
	}
	.sidebar-select:hover {
		border-color: var(--cq-p3);
	}
	.thumbnail-scroll {
		flex: 1;
		min-height: 0;
		overflow-y: auto;
		padding: var(--cq-s3);
	}
	.cell-list-host {
		height: 100%;
		min-height: 0;
		display: flex;
		flex-direction: column;
	}
</style>

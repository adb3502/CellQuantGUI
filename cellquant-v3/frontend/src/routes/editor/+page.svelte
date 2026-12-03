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
	import { closeAll } from '$lib/editor/core';
	import ImageJViewer from '$components/viewer/ImageJViewer.svelte';
	import ThumbnailGrid from '$components/viewer/ThumbnailGrid.svelte';
	import EditorCanvas from '$components/editor/EditorCanvas.svelte';
	import EditorToolbar from '$components/editor/EditorToolbar.svelte';
	import ChannelPanel from '$components/editor/ChannelPanel.svelte';
	import KindSwitcher from '$components/editor/KindSwitcher.svelte';
	import { parseEditorQuery, resolveDeepLink, type EditorKind } from '$lib/editor/kinds';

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
	/** The image a deep link asked for, kept until its condition is selected. */
	let pendingImage: string | null = null;
	let appliedLink: string | null = null;

	// Another session (or none): save what the previous one's images hold,
	// then close every one of them. Edits that cannot be saved stay in their journals.
	let lastSession: string | null | undefined;
	$effect(() => {
		const current = $sessionId;
		if (desktop && lastSession !== undefined && current !== lastSession) void closeAll().catch(() => {});
		lastSession = current;
	});

	// Another condition has its own image sets: the old choice does not carry over
	// (unless a deep link chose the condition for its image).
	$effect(() => {
		void $selectedCondition;
		selectedImage = pendingImage;
		pendingImage = null;
	});

	// `?condition=&base=&kind=` (Video "Edit ROIs", Tracking "View masks"): open exactly
	// that image and kind of the open project, or say plainly why not. Names only, checked
	// against the project; never a path. Applied once per link and project.
	$effect(() => {
		const url = $page.url;
		const conds = $conditions;
		const sid = $sessionId;
		const p = url.searchParams;
		if (!p.has('condition') && !p.has('base') && !p.has('kind')) return;
		const key = `${url.search}|${sid ?? ''}`;
		if (key === appliedLink || (sid && conds.length === 0)) return; // the project is still loading
		appliedLink = key;
		untrack(() => {
			const r = resolveDeepLink(parseEditorQuery(url), conds);
			if (!r.ok) {
				linkMessage = r.message;
				selectedImage = null;
				return;
			}
			linkMessage = null;
			kind = r.kind;
			if ($selectedCondition === r.condition) {
				selectedImage = r.base;
			} else {
				pendingImage = r.base;
				$selectedCondition = r.condition;
			}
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
		if (desktop) return; // the desktop editor owns its keys (lib/editor/keys.ts)
		if (e.ctrlKey && e.key === 'z') {
			e.preventDefault();
			if ($projectAccess.readOnly) return;
			handleUndo();
		}
	}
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
							onSelect={handleImageSelect}
						/>
					</div>
				</div>
			{/if}
		</div>

		{#if desktop}
			<div class="editor-main">
				{#if selectedImage && $sessionId && $selectedCondition}
					<KindSwitcher bind:this={switcherRef} {kind} onSwitch={(k) => (kind = k)} />
				{/if}
				<EditorToolbar
					onAction={(a) => canvasRef?.runAction(a)}
					onMaskOp={(req) => canvasRef?.runMaskOp(req)}
					onDiscarded={() => canvasRef?.reloadLabels()}
				/>
				<div class="editor-stage">
					{#if selectedImage && $sessionId && $selectedCondition}
						<EditorCanvas
							bind:this={canvasRef}
							sessionId={$sessionId}
							condition={$selectedCondition}
							baseName={selectedImage}
							{kind}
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
			</div>
			<div class="channel-sidebar">
				<ChannelPanel />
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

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
		fillHoles, cleanSmall, getImageMetadata
	} from '$api/client';
	import { isDesktop } from '$api/base';
	import ImageJViewer from '$components/viewer/ImageJViewer.svelte';
	import ImageViewer from '$components/viewer/ImageViewer.svelte';
	import MaskOverlay from '$components/viewer/MaskOverlay.svelte';
	import ThumbnailGrid from '$components/viewer/ThumbnailGrid.svelte';

	let showMasks = $state(true);
	let selectedImage = $state<string | null>(null);
	let maskStats = $state<{ n_cells: number } | null>(null);
	let operationPending = $state(false);
	let ijViewer = $state<any>(null);

	// Desktop: the app's own viewer. ImageJ.JS is a third-party origin and is never
	// given an engine URL (those carry the launch token).
	const desktop = isDesktop();
	let olMap = $state<any>(null);
	let imageSize = $state<{ width: number; height: number } | null>(null);
	let maskRefresh = $state(0);

	$effect(() => {
		const sid = $sessionId, cond = $selectedCondition, img = selectedImage, ch = selectedChannel;
		olMap = null;
		imageSize = null;
		if (!desktop || !sid || !cond || !img) return;
		let stale = false;
		getImageMetadata(sid, cond, img, ch)
			.then((m) => { if (!stale) imageSize = { width: m.width, height: m.height }; })
			.catch(() => {});
		return () => { stale = true; };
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
		selectedImage = baseName;
		selectedChannel = getFirstChannel(baseName);
		loadMaskStats();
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
		maskRefresh++;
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
		if (e.ctrlKey && e.key === 'z') {
			e.preventDefault();
			if ($projectAccess.readOnly) return;
			handleUndo();
		}
	}
</script>

<svelte:window onkeydown={handleKeydown} />

<div class="page-editor">
	<!-- Toolbar -->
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

		<!-- ImageJ.JS Viewer -->
		<div class="editor-viewer">
			{#if selectedImage && $sessionId && $selectedCondition && desktop}
				<p class="desktop-notice font-ui">The built-in ROI editor is being rebuilt; whole-image tools are available here for now.</p>
				{#if imageSize}
					{#key `${$selectedCondition}/${selectedImage}/${selectedChannel}`}
						<ImageViewer
							sessionId={$sessionId}
							condition={$selectedCondition}
							baseName={selectedImage}
							channel={selectedChannel}
							width={imageSize.width}
							height={imageSize.height}
							onMapReady={(m) => (olMap = m)}
						/>
					{/key}
					<MaskOverlay
						map={olMap}
						sessionId={$sessionId}
						condition={$selectedCondition}
						baseName={selectedImage}
						width={imageSize.width}
						height={imageSize.height}
						visible={showMasks}
						refreshKey={maskRefresh}
					/>
				{/if}
			{:else if selectedImage && $sessionId && $selectedCondition}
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
					{#if !desktop}<p class="hint">ImageJ.JS provides full editing tools: ROI, brush, wand, etc.</p>{/if}
				</div>
			{/if}
		</div>
	</div>
</div>

<style>
	.desktop-notice {
		margin: 0 0 6px;
		font-size: 12px;
		color: var(--text-muted);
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

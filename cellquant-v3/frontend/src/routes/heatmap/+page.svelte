<script lang="ts">
	import { onMount, untrack } from 'svelte';
	import { goto } from '$app/navigation';
	import { sessionId } from '$stores/session';
	import { apiUrl, launchHeaders } from '$api/base';
	import { engineFetch, getMaskStatus } from '$api/client';
	import { conditions as conditionsStore } from '$stores/experiment';
	import { Download, RefreshCw, ChevronLeft, ChevronRight, X } from 'lucide-svelte';
	import Workspace from '$lib/shell/Workspace.svelte';
	import WorkspaceDock from '$lib/shell/WorkspaceDock.svelte';
	import { useContextBar } from '$lib/shell/context-bar';
	import { registerCommands } from '$lib/shell/commands';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import KVRow from '$lib/ui/KVRow.svelte';
	import Select from '$lib/ui/Select.svelte';
	import Button from '$lib/ui/Button.svelte';
	import IconButton from '$lib/ui/IconButton.svelte';
	import Tag from '$lib/ui/Tag.svelte';
	import CtxItem from '$lib/components/workspace/CtxItem.svelte';
	import ScaleBar from '$lib/components/charts/figure/ScaleBar.svelte';
	import { saveExport, FILTERS } from '$lib/shell/export';
	import { outputPath } from '$stores/experiment';
	import { get } from 'svelte/store';

	// ── Selectors ─────────────────────────────────────────────────
	let conditionNames = $derived($conditionsStore.map(c => c.name));
	let selectedCondition = $state('');
	let selectedImageSet = $state('');
	let selectedChannel = $state('');

	let imageSets = $derived(
		($conditionsStore.find(c => c.name === selectedCondition)?.image_sets ?? [])
			.map(s => s.base_name)
	);

	let channels = $derived(() => {
		const cond = $conditionsStore.find(c => c.name === selectedCondition);
		const imgSet = cond?.image_sets.find(s => s.base_name === selectedImageSet);
		return Object.keys(imgSet?.channels ?? {});
	});

	let imageSetIndex = $derived(imageSets.indexOf(selectedImageSet));

	function prevImageSet() {
		if (imageSetIndex > 0) selectedImageSet = imageSets[imageSetIndex - 1];
	}
	function nextImageSet() {
		if (imageSetIndex < imageSets.length - 1) selectedImageSet = imageSets[imageSetIndex + 1];
	}

	// Auto-select first values when options change
	$effect(() => {
		const names = conditionNames;
		if (names.length > 0 && !names.includes(selectedCondition))
			selectedCondition = names[0];
	});
	$effect(() => {
		const sets = imageSets;
		if (sets.length > 0 && !sets.includes(selectedImageSet))
			selectedImageSet = sets[0];
	});
	$effect(() => {
		const chs = channels();
		if (chs.length > 0 && !chs.includes(selectedChannel))
			selectedChannel = chs[0];
	});

	// ── Whether the project has results at all ────────────────────
	// Without a quantification there is nothing to draw: ask once, and request no heatmap, id map or
	// cell data the engine would only answer with 404 (null: not known yet).
	let hasResults = $state<boolean | null>(null);
	$effect(() => {
		const sid = $sessionId;
		hasResults = null;
		if (!sid) return;
		getMaskStatus(sid)
			.then((s) => { if (sid === $sessionId) hasResults = s.has_results; })
			.catch(() => { if (sid === $sessionId) hasResults = true; }); // unknown: let the requests say
	});

	// ── Version counter for cache-busting ─────────────────────────
	let version = $state(0);

	function heatmapUrl(metric: string) {
		if (!$sessionId || hasResults !== true || !selectedCondition || !selectedImageSet || !selectedChannel) return '';
		// Only a channel the results measured for this image set: the image's first channel is often the
		// segmentation channel, which has no values and would only be answered with 404.
		if (quantifiedFor !== `${selectedCondition}/${selectedImageSet}` || !quantifiedChannels.includes(selectedChannel)) return '';
		if (metric === 'background') {
			// Use background-regions endpoint: shows sampled bg pixels, not cells colored by bg
			const p = new URLSearchParams({
				condition: selectedCondition, image_set: selectedImageSet,
				channel: selectedChannel, v: String(version),
			});
			return apiUrl(`/quantification/background-regions/${$sessionId}?${p}`);
		}
		const p = new URLSearchParams({
			condition: selectedCondition, image_set: selectedImageSet,
			channel: selectedChannel, metric, v: String(version),
		});
		return apiUrl(`/quantification/heatmap-image/${$sessionId}?${p}`);
	}

	function idMapUrl() {
		if (!$sessionId || !selectedCondition || !selectedImageSet) return '';
		const p = new URLSearchParams({
			condition: selectedCondition, image_set: selectedImageSet, v: String(version),
		});
		return apiUrl(`/quantification/mask-id-map/${$sessionId}?${p}`);
	}

	// ── Cell data (fetched once per image-set) ────────────────────
	type CellRecord = Record<string, number | boolean | string | null>;
	let cellData = $state<Record<string, CellRecord>>({});
	let cellDataError = $state('');
	// Channels that actually have quantification results for this image set
	let quantifiedChannels = $state<string[]>([]);
	// The condition/image set `quantifiedChannels` belongs to (kept while the next one loads, so no flash).
	let quantifiedFor = $state('');

	async function loadCellData() {
		if (!$sessionId || !selectedCondition || !selectedImageSet) return;
		cellData = {};
		cellDataError = '';
		const key = `${selectedCondition}/${selectedImageSet}`;
		try {
			const p = new URLSearchParams({ condition: selectedCondition, image_set: selectedImageSet });
			const res = await engineFetch(`/quantification/cell-data/${$sessionId}?${p}`);
			if (res.ok) {
				const json = await res.json();
				cellData = json.cells ?? {};
				// Extract channel names from column keys like "{channel}_MeanIntensity"
				const first: Record<string, unknown> = Object.values(cellData)[0] as any ?? {};
				const chSet = new Set<string>();
				for (const col of Object.keys(first)) {
					const m = col.match(/^(.+)_(?:CTCF|MeanIntensity|Background)$/);
					if (m) chSet.add(m[1]);
				}
				quantifiedChannels = [...chSet].sort();
				quantifiedFor = key;
				// Auto-select first quantified channel if current selection isn't quantified
				if (quantifiedChannels.length > 0 && !quantifiedChannels.includes(selectedChannel)) {
					selectedChannel = quantifiedChannels[0];
				}
			} else {
				cellDataError = (await res.json().catch(() => ({}))).detail ?? 'No results';
				quantifiedChannels = []; quantifiedFor = key;
			}
		} catch (e: any) {
			cellDataError = e.message;
			quantifiedChannels = []; quantifiedFor = key;
		}
	}

	// ── ID map (offscreen canvas for hit-testing) ─────────────────
	let idMapCanvas: HTMLCanvasElement | null = null;
	let idMapCtx: CanvasRenderingContext2D | null = null;
	let idMapWidth = 0;
	let idMapHeight = 0;

	async function loadIdMap() {
		const url = idMapUrl();
		if (!url) return;
		idMapCanvas = null;
		idMapCtx = null;
		try {
			const img = new Image();
			// The engine is a different origin from the app; without this the canvas
			// below is tainted and getImageData throws.
			img.crossOrigin = 'anonymous';
			img.src = url;
			await new Promise<void>((resolve, reject) => {
				img.onload = () => resolve();
				img.onerror = () => reject(new Error('ID map load failed'));
			});
			const cvs = document.createElement('canvas');
			cvs.width = img.naturalWidth;
			cvs.height = img.naturalHeight;
			idMapWidth = img.naturalWidth;
			idMapHeight = img.naturalHeight;
			const ctx = cvs.getContext('2d', { willReadFrequently: true });
			if (!ctx) return;
			ctx.drawImage(img, 0, 0);
			idMapCanvas = cvs;
			idMapCtx = ctx;
		} catch {}
	}

	function getCellIdAt(canvasX: number, canvasY: number): number {
		if (!idMapCtx || canvasX < 0 || canvasY < 0 || canvasX >= idMapWidth || canvasY >= idMapHeight) return 0;
		const px = idMapCtx.getImageData(canvasX, canvasY, 1, 1).data;
		return (px[0] << 8) | px[1];
	}

	// ── Hover / selection state ───────────────────────────────────
	let hoveredCellId = $state(0);
	let selectedCellId = $state(0);
	let tooltipX = $state(0);
	let tooltipY = $state(0);
	let showTooltip = $state(false);

	function handleMouseMove(e: MouseEvent) {
		if (!idMapCtx) return;
		const img = (e.currentTarget as HTMLElement).querySelector('img.heatmap-img') as HTMLImageElement | null;
		if (!img) return;
		const rect = img.getBoundingClientRect();
		const scaleX = idMapWidth / rect.width;
		const scaleY = idMapHeight / rect.height;
		const cx = Math.floor((e.clientX - rect.left) * scaleX);
		const cy = Math.floor((e.clientY - rect.top) * scaleY);
		hoveredCellId = getCellIdAt(cx, cy);
		tooltipX = e.clientX;
		tooltipY = e.clientY;
		showTooltip = hoveredCellId > 0;
	}

	function handleMouseLeave() {
		hoveredCellId = 0;
		showTooltip = false;
	}

	function handleClick(e: MouseEvent) {
		if (hoveredCellId > 0) {
			selectedCellId = hoveredCellId === selectedCellId ? 0 : hoveredCellId;
		} else {
			selectedCellId = 0;
		}
	}

	// ── Selected cell data ─────────────────────────────────────────
	let selectedCell = $derived(selectedCellId > 0 ? (cellData[String(selectedCellId)] ?? null) : null);

	// ── Range tracking ────────────────────────────────────────────
	type Range = { min: number; max: number } | null;
	let meanRange = $state<Range>(null);
	let bgRange = $state<Range>(null);
	let ctcfRange = $state<Range>(null);
	let loadingMean = $state(false);
	let loadingBg = $state(false);
	let loadingCtcf = $state(false);

	async function fetchWithRange(metric: string, url: string) {
		if (!url) return;
		if (metric === 'mean') loadingMean = true;
		if (metric === 'background') loadingBg = true;
		if (metric === 'ctcf') loadingCtcf = true;
		try {
			const res = await fetch(url, { headers: launchHeaders() });
			if (res.ok) {
				const vmin = res.headers.get('X-Vmin');
				const vmax = res.headers.get('X-Vmax');
				const range: Range = vmin && vmax && Number.isFinite(Number(vmin)) && Number.isFinite(Number(vmax)) ? { min: Number(vmin), max: Number(vmax) } : null;
				if (metric === 'mean') meanRange = range;
				if (metric === 'background') bgRange = range;
				if (metric === 'ctcf') ctcfRange = range;
			}
		} finally {
			if (metric === 'mean') loadingMean = false;
			if (metric === 'background') loadingBg = false;
			if (metric === 'ctcf') loadingCtcf = false;
		}
	}

	async function reload() {
		version++;
		meanRange = null; bgRange = null; ctcfRange = null;
		hoveredCellId = 0; selectedCellId = 0;
		loadIdMap();
		// The cell data says which channels were measured; the heatmaps are asked for only after it.
		const channel = selectedChannel;
		await loadCellData();
		if (selectedChannel !== channel) return; // switched to a measured channel: that change reloads
		// Snapshot URLs now so async fetches don't read reactive state
		const urlMean = heatmapUrl('mean');
		const urlBg   = heatmapUrl('background');
		const urlCtcf = heatmapUrl('ctcf');
		fetchWithRange('mean', urlMean);
		fetchWithRange('background', urlBg);
		fetchWithRange('ctcf', urlCtcf);
	}

	$effect(() => {
		const _c = selectedCondition, _i = selectedImageSet, _ch = selectedChannel, _sid = $sessionId, _r = hasResults;
		if (_c && _i && _ch && _sid && _r === true) untrack(() => reload());
	});

	/** The engine's rendered heatmap, saved through the native Save as dialog like every export. */
	function downloadImage(metric: string) {
		const url = heatmapUrl(metric);
		if (!url) return;
		void saveExport({
			suggestedName: `${selectedCondition}_${selectedImageSet}_${selectedChannel}_${metric}.png`.replace(/\s+/g, '_'),
			filters: FILTERS.png,
			defaultDir: get(outputPath),
			bytes: async () => {
				const res = await fetch(url, { headers: launchHeaders() });
				if (!res.ok) throw new Error(`the engine answered ${res.status}`);
				return res.arrayBuffer();
			}
		});
	}

	// ── Format helpers ────────────────────────────────────────────
	function fmt(v: number | boolean | string | null | undefined): string {
		if (v == null) return '—';
		if (typeof v === 'boolean') return v ? 'Yes' : 'No';
		if (typeof v === 'number') return Number.isInteger(v) ? v.toLocaleString() : v.toFixed(2);
		return String(v);
	}

	// Key metrics to show prominently
	const KEY_METRICS = ['Area', 'MeanIntensity', 'CTCF', 'Background', 'MCF'];
	function metricLabel(key: string): string {
		return key.replace(/^[^_]+_/, '').replace(/([A-Z])/g, ' $1').trim();
	}

	// ── Studio Panels ─────────────────────────────────────────────
	onMount(() =>
		registerCommands([
			{ id: 'image.next', title: 'Next image set', group: 'Image', run: nextImageSet, enabled: () => imageSetIndex < imageSets.length - 1 },
			{ id: 'image.prev', title: 'Previous image set', group: 'Image', run: prevImageSet, enabled: () => imageSetIndex > 0 }
		])
	);

	const channelOptions = $derived((quantifiedChannels.length > 0 ? quantifiedChannels : channels()).map((c) => ({ value: c, label: c })));

	// The engine's LUTs (data, not chrome): viridis for intensity, RdYlBu for background.
	const VIRIDIS_CSS = 'linear-gradient(to right, #440154, #482878, #3e4989, #31688e, #26828e, #1f9e89, #35b779, #6dcd59, #b4de2c, #fde725)';
	const RDYLBU_CSS = 'linear-gradient(to right, #4575b4, #74add1, #abd9e9, #e0f3f8, #ffffbf, #fee090, #fdae61, #f46d43, #d73027)';
	const PANELS = [
		{ metric: 'mean', label: 'Mean intensity', gradient: VIRIDIS_CSS, measure: 'mean intensity' },
		{ metric: 'ctcf', label: 'CTCF', gradient: VIRIDIS_CSS, measure: 'CTCF' },
		{ metric: 'background', label: 'Background regions', gradient: RDYLBU_CSS, measure: 'background' }
	] as const;
	const rangeOf = (m: string) => (m === 'mean' ? meanRange : m === 'ctcf' ? ctcfRange : bgRange);
	const loadingOf = (m: string) => (m === 'mean' ? loadingMean : m === 'ctcf' ? loadingCtcf : loadingBg);

	useContextBar(contextBar);
</script>

{#snippet contextBar()}
	<CtxItem label="Condition">
		<Select label="Condition" value={selectedCondition} options={conditionNames.map((c) => ({ value: c, label: c }))} onchange={(v) => (selectedCondition = v)} data-testid="heatmap-condition" />
	</CtxItem>
	<CtxItem label="Image set">
		<IconButton label="Previous image set" icon={ChevronLeft} onclick={prevImageSet} disabled={imageSetIndex <= 0} />
		<Select label="Image set" value={selectedImageSet} options={imageSets.map((s) => ({ value: s, label: s }))} onchange={(v) => (selectedImageSet = v)} data-testid="heatmap-imageset" />
		<IconButton label="Next image set" icon={ChevronRight} onclick={nextImageSet} disabled={imageSetIndex >= imageSets.length - 1} />
		<span class="ctx-count">{imageSetIndex + 1} / {imageSets.length}</span>
	</CtxItem>
	<CtxItem label="Channel">
		<Select label="Channel" value={selectedChannel} options={channelOptions} onchange={(v) => (selectedChannel = v)} data-testid="heatmap-channel" />
	</CtxItem>
	<span class="ctx-spacer"></span>
	<CtxItem fold>
		<span class="ctx-hint">Hover to inspect · click to select · IDs match the Results CellID</span>
	</CtxItem>
	<Button icon={RefreshCw} onclick={reload} data-testid="heatmap-reload">Reload</Button>
{/snippet}

<!-- Tooltip -->
{#if showTooltip && hoveredCellId > 0}
	<div class="cell-tooltip" style:left="{tooltipX + 14}px" style:top="{tooltipY - 10}px">
		<span class="tt-head">Cell {hoveredCellId}</span>
		{#if cellData[String(hoveredCellId)]}
			{@const cell = cellData[String(hoveredCellId)]}
			{#each KEY_METRICS as m}
				{@const col = Object.keys(cell).find(k => k.endsWith('_' + m))}
				{#if col}
					<span class="tt-val">{metricLabel(col)}: {fmt(cell[col])}</span>
				{/if}
			{/each}
		{:else if cellDataError}
			<span class="tt-val tt-err">{cellDataError}</span>
		{/if}
	</div>
{/if}

<Workspace id="heatmaps">
	{#if !$sessionId}
		<div class="whole">
			<PanelState
				state="empty"
				empty={{ title: 'No experiment open', body: 'Open an experiment folder in Setup first.', action: { label: 'Go to Setup', run: () => goto('/experiment') } }}
			>
				{#snippet children()}{/snippet}
			</PanelState>
		</div>
	{:else if hasResults === false}
		<div class="whole" data-testid="heatmap-no-results">
			<PanelState
				state="empty"
				empty={{ title: 'No results yet', body: 'The heatmaps colour each cell by its quantified values: run the quantification first.', action: { label: 'Go to Quantify', run: () => goto('/quantification') } }}
			>
				{#snippet children()}{/snippet}
			</PanelState>
		</div>
	{:else}
		<WorkspaceDock id="heatmaps" sides={['inspector']}>
			<DockColumn id="centre" fill label="Heatmaps">
				<div class="grid" data-testid="heatmap-grid">
					{#each PANELS as panel (panel.metric)}
						{@const panelUrl = heatmapUrl(panel.metric)}
						{@const range = rangeOf(panel.metric)}
						<Panel id="heatmap-{panel.metric}" title={panel.label} data-testid="heatmap-{panel.metric}">
							{#snippet actions()}
								<Button variant="ghost" icon={Download} onclick={() => downloadImage(panel.metric)} disabled={!panelUrl}>Save PNG…</Button>
							{/snippet}
							<div class="legend-strip">
								<ScaleBar gradient={panel.gradient} min={range?.min ?? null} max={range?.max ?? null} title="{selectedChannel} {panel.measure} (a.u.)" />
							</div>
							<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
							<div
								class="heat-body"
								onmousemove={handleMouseMove}
								onmouseleave={handleMouseLeave}
								onclick={handleClick}
								role="img"
								aria-label="{panel.label} heatmap"
							>
								{#if panelUrl}
									<div class="img-wrap" class:loading={loadingOf(panel.metric)}>
										<img src={panelUrl} alt="{panel.label} heatmap" class="heatmap-img" draggable="false" />
										{#if hoveredCellId > 0}<span class="hover-badge">Cell {hoveredCellId}</span>{/if}
									</div>
								{:else}
									<p class="hint">Select a condition, image set and channel.</p>
								{/if}
							</div>
						</Panel>
					{/each}
				</div>
			</DockColumn>
			<DockColumn id="inspector" size={300} min={220} max={440} collapsible label="Cell inspector">
				<Panel id="inspector" title="Cell inspector" meta={selectedCellId > 0 ? `Cell #${selectedCellId}` : undefined} data-testid="heatmap-inspector">
					{#snippet actions()}
						{#if selectedCellId > 0}<IconButton label="Clear the selected cell" icon={X} size={12} onclick={() => (selectedCellId = 0)} />{/if}
					{/snippet}
					<div class="inspector">
						{#if selectedCellId > 0 && selectedCell}
							<KeyValue>
								{#each Object.entries(selectedCell) as [key, val] (key)}
									<KVRow {key} mono={typeof val !== 'boolean'}>
										{#if typeof val === 'boolean'}
											{#if val}<Tag tone="bad">TRUE</Tag>{:else}<span class="muted">false</span>{/if}
										{:else}{fmt(val)}{/if}
									</KVRow>
								{/each}
							</KeyValue>
						{:else if selectedCellId > 0}
							<p class="hint">{cellDataError || 'No data yet. Run quantification first.'}</p>
						{:else}
							<p class="hint">Click a cell in any heatmap to see its values.</p>
						{/if}
						<p class="legend">
							Viridis: dark purple = low, yellow = high. RdYlBu: blue = low background, red = high.
						</p>
					</div>
				</Panel>
			</DockColumn>
		</WorkspaceDock>
	{/if}
</Workspace>

<style>
	.whole {
		display: flex;
		flex-direction: column;
		height: 100%;
		background: var(--cq-p1);
	}
	.ctx-count,
	.ctx-hint {
		color: var(--cq-faint-aa);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}
	.ctx-hint {
		font-family: var(--cq-font-ui);
		font-size: var(--cq-fs-base);
	}
	.ctx-spacer {
		flex: 1;
	}
	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
		grid-auto-rows: minmax(0, 1fr);
		gap: 1px;
		flex: 1;
		min-height: 0;
		background: var(--cq-gutter);
		overflow: auto;
	}
	.legend-strip {
		display: flex;
		align-items: center;
		height: 34px;
		padding: 0 8px;
		border-bottom: 1px solid var(--cq-line-2);
		flex: none;
		min-width: 0;
	}
	.heat-body {
		flex: 1;
		min-height: 0;
		display: grid;
		place-items: center;
		background: var(--cq-canvas);
		cursor: crosshair;
		overflow: hidden;
	}
	.img-wrap {
		position: relative;
		max-width: 100%;
		max-height: 100%;
		display: flex;
	}
	.img-wrap.loading {
		opacity: 0.5;
	}
	.heatmap-img {
		max-width: 100%;
		max-height: 100%;
		object-fit: contain;
		image-rendering: pixelated;
		user-select: none;
	}
	.hover-badge {
		position: absolute;
		left: 6px;
		top: 6px;
		padding: 1px 6px;
		border-radius: var(--cq-r-xs);
		background: var(--cq-hint);
		color: var(--cq-ink);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		pointer-events: none;
	}
	.inspector {
		flex: 1;
		min-height: 0;
		overflow: auto;
	}
	.hint,
	.legend {
		margin: 0;
		padding: var(--cq-s5) 8px;
		color: var(--cq-faint-aa);
		line-height: 1.4;
	}
	.legend {
		border-top: 1px solid var(--cq-line-2);
		font-size: var(--cq-fs-xs);
	}
	.muted {
		color: var(--cq-faint-aa);
	}
	.cell-tooltip {
		position: fixed;
		z-index: var(--cq-z-tooltip);
		display: flex;
		flex-direction: column;
		gap: 2px;
		max-width: 220px;
		padding: 5px 8px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-md);
		background: var(--cq-tooltip);
		box-shadow: var(--cq-e1);
		color: var(--cq-ink);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		pointer-events: none;
		line-height: 1.4;
	}
	.tt-val {
		color: var(--cq-muted);
	}
	.tt-err {
		color: var(--cq-bad);
	}
</style>

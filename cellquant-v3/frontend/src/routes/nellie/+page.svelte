<script lang="ts">
	import { onMount, onDestroy } from 'svelte';
	import { get } from 'svelte/store';
	import { Activity, Play, RotateCcw, ChevronRight, ChevronLeft, FolderOpen, History } from 'lucide-svelte';
	import { goto } from '$app/navigation';
	import Workspace from '$lib/shell/Workspace.svelte';
	import WorkspaceDock from '$lib/shell/WorkspaceDock.svelte';
	import { useContextBar } from '$lib/shell/context-bar';
	import { registerCommands } from '$lib/shell/commands';
	import { useControls } from '$lib/shell/controls';
	import { boolValue, choiceValue, ControlValueError, numberValue, textValue } from '$lib/shell/control-values';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import DockStack from '$lib/ui/DockStack.svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import NumberField from '$lib/ui/NumberField.svelte';
	import Select from '$lib/ui/Select.svelte';
	import Checkbox from '$lib/ui/Checkbox.svelte';
	import Button from '$lib/ui/Button.svelte';
	import IconButton from '$lib/ui/IconButton.svelte';
	import VirtualTable, { type Column } from '$lib/ui/VirtualTable.svelte';
	import { arraySource, pagedSource, type Row } from '$lib/ui/sources';
	import ParamRow from '$lib/components/workspace/ParamRow.svelte';
	import TextField from '$lib/components/workspace/TextField.svelte';
	import { runNellie, getNellieSummary, getNellieResultsPage, maskRenderUrl, openResultFolder } from '$api/client';
	import { ProgressSocket } from '$api/websocket';
	import type { ProgressMessage } from '$api/types';
	import { sessionId } from '$stores/session';
	import { detection, projectAccess } from '$stores/experiment';
	import {
		nellieTaskId, nellieLogs, nellieCompletedImages, nellieRunning,
		nellieProgress, nellieMessage, nellieStage, nellieWsStatus, nellieElapsed,
		nellieResult, nellieSummary, resetNellieState,
		type NellieCompletedImage
	} from '$stores/nellie';
	import TaskStatus from '$components/progress/TaskStatus.svelte';

	// Channel selection
	let channelSuffix = $state('');

	// Nellie params
	let device = $state('auto');
	let removeEdges = $state(false);
	let otsuThresh = $state(false);
	let lowMemory = $state(false);
	let includeOrganelle = $state(true);
	let includeBranch = $state(true);

	// Pixel size overrides
	let pixelSizeXY = $state('');
	let pixelSizeZ = $state('');
	let timeInterval = $state('');

	// Collapsible panels
	let advancedExpanded = $state(false);
	let pixelExpanded = $state(false);

	// WS / socket
	let socket: ProgressSocket | null = null;
	let logPre: HTMLPreElement | undefined = $state();

	// Image preview state
	let previewIndex = $state(0);
	let activeCondition = $state('');
	let overlayStyle: 'filled' | 'outline' = $state('outline');

	// Results state
	let summaryData = $state<Record<string, unknown>[] | null>(null);
	let resultColumns = $state<string[]>([]);
	let resultRows = $state<Record<string, unknown>[]>([]);
	let totalCells = $state(0);
	let loadingResults = $state(false);

	// Track progress across WS messages
	let prevCurrent = -1;
	let prevCondition = '';
	let prevImageSet = '';

	// Available channels from session
	let availableChannels = $derived($detection?.suggested_markers ?? []);

	let previewConditions = $derived(
		[...new Set($nellieCompletedImages.map((img: NellieCompletedImage) => img.condition))]
	);

	let filteredImages = $derived(
		activeCondition
			? $nellieCompletedImages.filter((img: NellieCompletedImage) => img.condition === activeCondition)
			: $nellieCompletedImages
	);

	let currentPreview = $derived(filteredImages[previewIndex] ?? null);

	let previewSrc = $derived(
		currentPreview && $sessionId
			? maskRenderUrl($sessionId, currentPreview.condition, currentPreview.baseName, 800, overlayStyle)
			: null
	);

	// Clamp index when filter changes
	$effect(() => {
		if (previewIndex >= filteredImages.length && filteredImages.length > 0) {
			previewIndex = filteredImages.length - 1;
		}
	});

	// Auto-select first condition tab
	$effect(() => {
		if (!activeCondition && previewConditions.length > 0) {
			activeCondition = previewConditions[0];
		}
	});

	function connectWebSocket() {
		if (!$sessionId || socket) return;
		socket = new ProgressSocket($sessionId);
		socket.onMessage(handleWSMessage);
		socket.connect();
	}

	function disconnectWebSocket() {
		socket?.disconnect();
		socket = null;
	}

	function handleWSMessage(msg: ProgressMessage) {
		if (msg.task_id && msg.task_id !== $nellieTaskId) return;

		// Capture logs
		if (msg.logs && msg.logs.length > 0) {
			$nellieLogs = msg.logs;
			if (logPre) {
				requestAnimationFrame(() => {
					if (logPre) logPre.scrollTop = logPre.scrollHeight;
				});
			}
		}

		if (msg.type === 'progress') {
			$nellieProgress = msg.progress ?? 0;
			$nellieMessage = msg.message ?? '';
			$nellieStage = msg.stage ?? '';
			$nellieWsStatus = 'running';
			$nellieElapsed = msg.elapsed_seconds ?? 0;

			// Detect newly completed image
			const cur = msg.current ?? 0;
			if (cur > prevCurrent && prevCurrent >= 0 && prevCondition && prevImageSet) {
				const images = get(nellieCompletedImages);
				const already = images.some(
					(img: NellieCompletedImage) => img.condition === prevCondition && img.baseName === prevImageSet
				);
				if (!already) {
					$nellieCompletedImages = [...images, { condition: prevCondition, baseName: prevImageSet }];
					previewIndex = filteredImages.length;
				}
			}
			prevCurrent = cur;
			prevCondition = msg.condition ?? '';
			prevImageSet = msg.image_set ?? '';

		} else if (msg.type === 'task_complete') {
			$nellieStage = '';
			// Capture last image
			if (prevCondition && prevImageSet) {
				const images = get(nellieCompletedImages);
				const already = images.some(
					(img: NellieCompletedImage) => img.condition === prevCondition && img.baseName === prevImageSet
				);
				if (!already) {
					$nellieCompletedImages = [...images, { condition: prevCondition, baseName: prevImageSet }];
				}
			}
			$nellieProgress = 100;
			$nellieWsStatus = msg.status ?? 'complete';
			$nellieMessage = msg.message ?? '';
			$nellieElapsed = msg.elapsed_seconds ?? 0;
			$nellieResult = (msg.data as Record<string, unknown>) ?? null;
			$nellieRunning = false;
			disconnectWebSocket();
			if ($nellieWsStatus === 'complete') loadResults();
		}
	}

	async function handleRun() {
		if (!$sessionId) return;
		$nellieRunning = true;
		$nellieProgress = 0;
		$nellieMessage = 'Submitting...';
		$nellieStage = '';
		$nellieWsStatus = 'pending';
		$nellieResult = null;
		summaryData = null;
		prevCurrent = -1;
		prevCondition = '';
		prevImageSet = '';

		connectWebSocket();

		const includeLevels: string[] = [];
		if (includeOrganelle) includeLevels.push('organelle');
		if (includeBranch) includeLevels.push('branch');

		try {
			const { task_id } = await runNellie($sessionId, {
				channel_suffix: channelSuffix || undefined,
				device,
				remove_edges: removeEdges,
				otsu_thresh_intensity: otsuThresh,
				low_memory: lowMemory,
				pixel_size_xy: pixelSizeXY ? parseFloat(pixelSizeXY) : null,
				pixel_size_z: pixelSizeZ ? parseFloat(pixelSizeZ) : null,
				time_interval: timeInterval ? parseFloat(timeInterval) : null,
				include_levels: includeLevels,
			});
			$nellieTaskId = task_id;
			$nellieWsStatus = 'running';
		} catch (e) {
			$nellieRunning = false;
			$nellieWsStatus = 'error';
			$nellieMessage = e instanceof Error ? e.message : 'Failed to start nellie analysis';
			disconnectWebSocket();
		}
	}

	async function loadResults() {
		if (!$sessionId) return;
		loadingResults = true;
		try {
			const [summary, page] = await Promise.all([
				getNellieSummary($sessionId),
				getNellieResultsPage($sessionId, 0, 500),
			]);
			summaryData = summary.per_condition;
			$nellieSummary = summary.per_condition;
			totalCells = summary.total_cells;
			resultColumns = page.columns;
			resultRows = page.data;
			resultTotal = page.total_rows;
			resultsEpoch++;
		} catch {
			// No results yet
		} finally {
			loadingResults = false;
		}
	}

	// Cancelled while waiting for the GPU: back to idle, nothing to report.
	function handleCancelledWaiting() {
		disconnectWebSocket();
		handleReset();
	}

	function handleReset() {
		resetNellieState();
		activeCondition = '';
		previewIndex = 0;
		summaryData = null;
		resultRows = [];
		prevCurrent = -1;
		prevCondition = '';
		prevImageSet = '';
	}

	function prevPreview() { if (previewIndex > 0) previewIndex--; }
	function nextPreview() { if (previewIndex < filteredImages.length - 1) previewIndex++; }

	function prettyCol(col: string): string {
		return col
			.replace(/^nellie_org_/, '')
			.replace(/^nellie_branch_/, 'branch/')
			.replace(/^nellie_img_/, 'img/')
			.replace(/_mean$/, ' (mean)')
			.replace(/_std$/, ' (std)')
			.replace(/_sum$/, ' (sum)')
			.replace(/_/g, ' ');
	}

	let summaryNellieKeys = $derived(
		summaryData && summaryData.length > 0
			? Object.keys(summaryData[0]).filter(
					(k) => k !== 'condition' && k !== 'n_cells' && !k.endsWith('_std')
				)
			: []
	);

	onMount(() => {
		if ($nellieRunning && $nellieTaskId && $sessionId) {
			connectWebSocket();
		}
	});

	onDestroy(() => {
		disconnectWebSocket();
	});

	// ── Studio Panels ─────────────────────────────────────────────
	/** Rows in the per-cell table and the load they came from (a new load replaces the source). */
	let resultTotal = $state(0);
	let resultsEpoch = $state(0);

	const canRun = $derived(!$nellieRunning && !!$sessionId && !$projectAccess.readOnly);

	onMount(() =>
		registerCommands([{ id: 'run.main', title: 'Run Nellie', group: 'Analyze', run: handleRun, enabled: () => canRun }])
	);

	const fmtNum = (d: number) => (v: unknown) => (typeof v === 'number' ? v.toFixed(d) : v == null ? '—' : String(v));

	// Per-cell features: every row, fetched a page at a time from the existing endpoint (was the first 500).
	const featureColumns = $derived<Column[]>(
		resultColumns.map((col) => ({
			id: col,
			label: prettyCol(col),
			width: Math.max(80, Math.min(180, prettyCol(col).length * 7 + 16)),
			align: 'right' as const,
			mono: true,
			format: fmtNum(3),
			explain: { kind: 'column' as const, id: col, label: prettyCol(col) }
		}))
	);
	const featureSource = $derived.by(() => {
		const sid = $sessionId;
		const epoch = resultsEpoch;
		if (!sid || epoch === 0) return arraySource([]);
		return pagedSource(
			async (page, perPage) => {
				const res = await getNellieResultsPage(sid, page, perPage);
				return { rows: res.data as Row[], total: res.total_rows, version: String(epoch) };
			},
			{ perPage: 500 }
		);
	});

	const summaryColumns = $derived<Column[]>([
		{ id: 'condition', label: 'Condition', width: 130 },
		{ id: 'n_cells', label: 'Cells', width: 56, align: 'right', mono: true },
		{ id: 'mean_n_organelles', label: 'Organelles / cell', width: 110, align: 'right', mono: true, format: fmtNum(1) },
		...summaryNellieKeys.slice(2).map((key) => ({ id: key, label: prettyCol(key), width: 110, align: 'right' as const, mono: true, format: fmtNum(3) }))
	]);
	const summarySource = $derived(arraySource((summaryData ?? []) as Row[]));

	const deviceOptions = [
		{ value: 'auto', label: 'Auto (GPU if available, else CPU)' },
		{ value: 'cpu', label: 'CPU' },
		{ value: 'gpu', label: 'GPU (CUDA)' }
	];
	const channelOptions = $derived([{ value: '', label: 'Auto (first available)' }, ...availableChannels.map((c: string) => ({ value: c, label: c }))]);
	const optNum = (s: string) => (s ? parseFloat(s) : null);
	const fromNum = (v: number | null) => (v === null ? '' : String(v));

	// The assistant's handles: this page's own state with each control's own rules.
	const textNum = (x: unknown) => fromNum(numberValue(x, { min: 0, allowEmpty: true }));
	const flag = (get: () => boolean, set: (v: boolean) => void) => ({ get, set: (x: unknown) => set(boolValue(x)) });
	useControls({
		'nellie.channel_suffix': {
			get: () => channelSuffix || null,
			set: (x) => {
				const v = x === null ? '' : textValue(x);
				channelSuffix = availableChannels.length > 0 ? choiceValue(v, channelOptions.map((o) => o.value)) : v;
			}
		},
		'nellie.device': { get: () => device, set: (x) => (device = choiceValue(x, deviceOptions.map((o) => o.value))) },
		'nellie.include_levels': {
			get: () => [...(includeOrganelle ? ['organelle'] : []), ...(includeBranch ? ['branch'] : [])],
			set: (x) => {
				if (!Array.isArray(x)) throw new ControlValueError('Not a list of levels.');
				const levels = x.map((l) => choiceValue(l, ['organelle', 'branch'] as const));
				includeOrganelle = levels.includes('organelle');
				includeBranch = levels.includes('branch');
			}
		},
		'nellie.remove_edges': flag(() => removeEdges, (v) => (removeEdges = v)),
		'nellie.otsu_thresh_intensity': flag(() => otsuThresh, (v) => (otsuThresh = v)),
		'nellie.low_memory': flag(() => lowMemory, (v) => (lowMemory = v)),
		'nellie.pixel_size_xy': { get: () => optNum(pixelSizeXY), set: (x) => (pixelSizeXY = textNum(x)) },
		'nellie.pixel_size_z': { get: () => optNum(pixelSizeZ), set: (x) => (pixelSizeZ = textNum(x)) },
		'nellie.time_interval': { get: () => optNum(timeInterval), set: (x) => (timeInterval = textNum(x)) }
	});

	useContextBar(contextBar);
</script>

{#snippet contextBar()}
	<span class="ctx-count">{$nellieCompletedImages.length} images processed</span>
	{#if summaryData}<span class="ctx-count">{totalCells} cells</span>{/if}
	<span class="ctx-spacer"></span>
	{#if !$nellieRunning && $nellieWsStatus === 'pending' && !summaryData}
		<span data-fold><Button icon={History} onclick={loadResults} disabled={loadingResults}>Load previous</Button></span>
	{/if}
	{#if !$nellieRunning && $nellieWsStatus !== 'pending'}
		<span data-fold><Button icon={RotateCcw} onclick={handleReset}>Reset</Button></span>
	{/if}
	<Button
		variant="primary"
		icon={Play}
		keys="Ctrl+R"
		onclick={handleRun}
		disabled={!canRun}
		title={$projectAccess.readOnly ? 'Read-only project' : undefined}
		data-testid="nellie-run"
	>Run Nellie</Button>
{/snippet}

<Workspace id="nellie">
	{#if !$sessionId}
		<div class="whole">
			<PanelState
				state="empty"
				empty={{ title: 'No experiment open', body: 'Open an experiment folder in Setup first.', action: { label: 'Go to Setup', run: () => goto('/experiment') } }}
			>
				{#snippet children()}{/snippet}
			</PanelState>
		</div>
	{:else}
		<WorkspaceDock id="nellie" sides={['params', 'summary']}>
			<DockColumn id="params" size={300} min={240} max={440} collapsible label="Parameters">
				<Panel id="params" title="Parameters" data-testid="nellie-params">
					<div class="scroll">
						<KeyValue>
							<ParamRow key="Organelle channel" control="nellie.channel_suffix" value={channelSuffix}>
								{#if availableChannels.length > 0}
									<Select id="channel-suffix" label="Organelle channel" value={channelSuffix} options={channelOptions} onchange={(v) => (channelSuffix = v)} />
								{:else}
									<TextField id="channel-suffix" label="Organelle channel" mono value={channelSuffix} placeholder="e.g. C1, mito, GFP" oninput={(v) => (channelSuffix = v)} />
								{/if}
							</ParamRow>
							<ParamRow key="Device" control="nellie.device" value={device}>
								<Select id="device" label="Compute device" value={device} options={deviceOptions} onchange={(v) => (device = v)} />
							</ParamRow>
						</KeyValue>
						<div class="group" data-cq-control="nellie.include_levels">
							<h3 class="group-title">Feature levels</h3>
							<Checkbox label="Organelle-level (area, shape, solidity per organelle)" checked={includeOrganelle} onchange={(v) => (includeOrganelle = v)} />
							<Checkbox label="Branch-level (network connectivity, skeleton metrics)" checked={includeBranch} onchange={(v) => (includeBranch = v)} />
						</div>
						<div class="group">
							<h3 class="group-title">Advanced</h3>
							<span data-cq-control="nellie.remove_edges"><Checkbox label="Remove edge organelles" checked={removeEdges} onchange={(v) => (removeEdges = v)} /></span>
							<span data-cq-control="nellie.otsu_thresh_intensity"><Checkbox label="Use Otsu thresholding (instead of adaptive)" checked={otsuThresh} onchange={(v) => (otsuThresh = v)} /></span>
							<span data-cq-control="nellie.low_memory"><Checkbox label="Low-memory mode (slower, for large images)" checked={lowMemory} onchange={(v) => (lowMemory = v)} /></span>
						</div>
						<div class="group">
							<h3 class="group-title">Pixel size override</h3>
							<p class="hint">Leave blank to read OME-TIFF / ND2 metadata. Required for plain TIFFs.</p>
						</div>
						<KeyValue>
							<ParamRow key="XY pixel size" control="nellie.pixel_size_xy" value={pixelSizeXY}>
								<NumberField id="pxy" label="XY pixel size (µm)" value={optNum(pixelSizeXY)} allowEmpty min={0} step={0.001} unit="µm" placeholder="e.g. 0.108" onchange={(v) => (pixelSizeXY = fromNum(v))} />
							</ParamRow>
							<ParamRow key="Z step" control="nellie.pixel_size_z" value={pixelSizeZ}>
								<NumberField id="pz" label="Z step size (µm, 3D only)" value={optNum(pixelSizeZ)} allowEmpty min={0} step={0.01} unit="µm" placeholder="e.g. 0.3" onchange={(v) => (pixelSizeZ = fromNum(v))} />
							</ParamRow>
							<ParamRow key="Time interval" control="nellie.time_interval" value={timeInterval}>
								<NumberField id="ti" label="Time interval (s, timelapse only)" value={optNum(timeInterval)} allowEmpty min={0} step={1} unit="s" placeholder="e.g. 30" onchange={(v) => (timeInterval = fromNum(v))} />
							</ParamRow>
						</KeyValue>
						<p class="about">
							Full nellie pipeline (Nature Methods 2025): adaptive filtering → instance labelling → network skeleton →
							motion capture → Hu-moment tracking → hierarchical feature extraction. Features are aggregated per cell
							and merged into the results table alongside CTCF data. Supports 2D, 3D and timelapse — mitochondria, ER
							and other network organelles.
						</p>
					</div>
				</Panel>
			</DockColumn>
			<DockColumn id="centre" fill label="Status and preview">
				<DockStack id="centre">
					<Panel id="status" title="Status" fill data-testid="nellie-status">
						{#snippet actions()}
							{#if $nellieCompletedImages.length > 0}
								<span class="seg" role="group" aria-label="Overlay style">
									<button type="button" aria-pressed={overlayStyle === 'filled'} onclick={() => (overlayStyle = 'filled')}>Filled</button>
									<button type="button" aria-pressed={overlayStyle === 'outline'} onclick={() => (overlayStyle = 'outline')}>Outline</button>
								</span>
							{/if}
						{/snippet}
						{#if $nellieTaskId}
							<div class="status-body">
								<div class="task">
									<TaskStatus
										taskId={$nellieTaskId}
										status={$nellieWsStatus}
										progress={$nellieProgress}
										message={$nellieMessage}
										stage={$nellieStage}
										elapsed={$nellieElapsed}
										result={$nellieResult}
										oncancelled={handleCancelledWaiting}
									/>
								</div>
								{#if $nellieCompletedImages.length > 0}
									{#if previewConditions.length > 1}
										<div class="cond-tabs" role="tablist" aria-label="Preview condition">
											{#each previewConditions as cName (cName)}
												<button type="button" role="tab" aria-selected={activeCondition === cName} onclick={() => { activeCondition = cName; previewIndex = 0; }}>{cName}</button>
											{/each}
										</div>
									{/if}
									<div class="preview-frame">
										{#if previewSrc}
											{#key previewSrc}
												<img src={previewSrc} alt="{currentPreview?.condition}/{currentPreview?.baseName}" class="preview-img" />
											{/key}
										{/if}
									</div>
									<div class="preview-nav">
										<IconButton label="Previous image" icon={ChevronLeft} onclick={prevPreview} disabled={previewIndex === 0} />
										<span class="preview-label">{currentPreview?.condition} / {currentPreview?.baseName}</span>
										<span class="ctx-count">{previewIndex + 1}/{filteredImages.length}</span>
										<IconButton label="Next image" icon={ChevronRight} onclick={nextPreview} disabled={previewIndex >= filteredImages.length - 1} />
										<IconButton
											label="Open result folder"
											icon={FolderOpen}
											disabled={!currentPreview}
											onclick={() => {
												if (currentPreview && $sessionId) openResultFolder($sessionId, currentPreview.condition, currentPreview.baseName);
											}}
										/>
									</div>
								{/if}
								<details class="log-panel">
									<summary>Terminal output {#if $nellieLogs.length > 0}<span class="ctx-count">{$nellieLogs.length} lines</span>{/if}</summary>
									<pre class="log-output" bind:this={logPre}>{$nellieLogs.length > 0 ? $nellieLogs.join('\n') : 'Waiting for output...'}</pre>
								</details>
							</div>
						{:else}
							<div class="placeholder">
								<Activity size={32} strokeWidth={1} aria-hidden="true" />
								<p>Configure and run Nellie organelle analysis.</p>
								<p class="hint">Results merge into the Results page alongside CTCF data.</p>
							</div>
						{/if}
					</Panel>
					<Panel id="features" title="Per-cell features" meta={resultTotal ? `${resultTotal.toLocaleString()} rows · ${resultColumns.length} columns` : undefined} size={240} min={100} collapsible data-testid="nellie-features">
						<PanelState
							state={loadingResults && resultsEpoch === 0 ? 'loading' : resultsEpoch === 0 || resultColumns.length === 0 ? 'empty' : 'ready'}
							empty={{ title: 'No per-cell features yet', body: 'Run Nellie, or load the previous results.' }}
						>
							{#key featureSource}
								<VirtualTable id="nellie.features" label="Per-cell features" columns={featureColumns} source={featureSource} data-testid="nellie-features-table" />
							{/key}
						</PanelState>
					</Panel>
				</DockStack>
			</DockColumn>
			<DockColumn id="summary" size={340} min={240} max={560} collapsible label="Per-condition summary">
				<Panel id="summary" title="Per-condition summary" meta={summaryData ? `${totalCells} cells` : undefined} data-testid="nellie-summary">
					<PanelState
						state={summaryData && summaryData.length > 0 ? 'ready' : 'empty'}
						empty={{ title: 'No summary yet', body: 'The per-condition summary appears when Nellie finishes.' }}
					>
						<VirtualTable id="nellie.summary" label="Per-condition summary" columns={summaryColumns} source={summarySource} />
					</PanelState>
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
	.ctx-count {
		color: var(--cq-faint-aa);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		flex: none;
	}
	.ctx-spacer {
		flex: 1;
	}
	.scroll,
	.status-body {
		flex: 1;
		min-height: 0;
		overflow: auto;
	}
	.scroll {
		overflow-x: hidden;
	}
	/* Long option labels end in an ellipsis instead of widening the column. */
	.group :global(.cq-check) {
		max-width: 100%;
		min-width: 0;
	}
	.group :global(.cq-check-label) {
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.group {
		min-width: 0;
		display: flex;
		flex-direction: column;
		gap: 2px;
		padding: var(--cq-s3) 8px var(--cq-s4);
		border-bottom: 1px solid var(--cq-line-2);
	}
	.group-title {
		margin: 0 0 2px;
		font-size: var(--cq-fs-base);
		font-weight: 500;
		color: var(--cq-muted);
	}
	.hint,
	.about {
		margin: 0;
		color: var(--cq-faint-aa);
		line-height: 1.4;
	}
	.about {
		padding: var(--cq-s5) 8px;
	}
	.task {
		padding: var(--cq-s4) 8px;
	}
	.seg {
		display: inline-flex;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-sm);
		overflow: hidden;
	}
	.seg button,
	.cond-tabs button {
		height: 18px;
		padding: 0 7px;
		border: 0;
		background: transparent;
		color: var(--cq-muted);
		font-size: var(--cq-fs-xs);
		cursor: default;
	}
	.seg button[aria-pressed='true'],
	.cond-tabs button[aria-selected='true'] {
		background: var(--cq-p3);
		color: var(--cq-ink);
	}
	.cond-tabs {
		display: flex;
		flex-wrap: wrap;
		gap: 2px;
		padding: 0 8px var(--cq-s3);
	}
	.preview-frame {
		margin: 0 8px;
		height: clamp(160px, 40vh, 520px);
		display: grid;
		place-items: center;
		background: var(--cq-canvas);
		overflow: hidden;
	}
	.preview-img {
		max-width: 100%;
		max-height: 100%;
		object-fit: contain;
	}
	.preview-nav {
		display: flex;
		align-items: center;
		gap: var(--cq-s3);
		padding: var(--cq-s3) 8px;
	}
	.preview-label {
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		color: var(--cq-ink);
	}
	.log-panel {
		margin: var(--cq-s4) 8px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-sm);
	}
	.log-panel summary {
		display: flex;
		gap: var(--cq-s4);
		align-items: center;
		height: var(--cq-h-th);
		padding: 0 8px;
		color: var(--cq-muted);
		cursor: default;
	}
	.log-output {
		margin: 0;
		max-height: 240px;
		overflow: auto;
		padding: var(--cq-s4) 8px;
		background: var(--cq-p0);
		color: var(--cq-muted);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		line-height: 1.5;
		white-space: pre-wrap;
		user-select: text;
	}
	.placeholder {
		flex: 1;
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		gap: var(--cq-s3);
		color: var(--cq-faint-aa);
	}
	.placeholder p {
		margin: 0;
	}
</style>

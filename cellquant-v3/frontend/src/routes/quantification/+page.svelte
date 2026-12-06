<script lang="ts">
	import { onDestroy, onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { Play, RotateCcw, FolderOpen } from 'lucide-svelte';
	import { runQuantification, configurePreprocessing, getMaskStatus } from '$api/client';
	import Workspace from '$lib/shell/Workspace.svelte';
	import WorkspaceDock from '$lib/shell/WorkspaceDock.svelte';
	import { useContextBar } from '$lib/shell/context-bar';
	import { registerCommands } from '$lib/shell/commands';
	import { useControls } from '$lib/shell/controls';
	import { boolValue, choiceValue, numberValue, requiredNumber } from '$lib/shell/control-values';
	import type { ExplainTarget } from '$lib/shell/explain';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import DockStack from '$lib/ui/DockStack.svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import { PLATES } from '$lib/art/catalog';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import KVRow from '$lib/ui/KVRow.svelte';
	import Select from '$lib/ui/Select.svelte';
	import NumberField from '$lib/ui/NumberField.svelte';
	import Switch from '$lib/ui/Switch.svelte';
	import Slider from '$lib/ui/Slider.svelte';
	import Button from '$lib/ui/Button.svelte';
	import Tag from '$lib/ui/Tag.svelte';
	import ExplainButton from '$lib/ui/ExplainButton.svelte';
	import AboutPanel from '$lib/components/quantification/AboutPanel.svelte';
	import '$lib/components/studio/studio.css';
	import { pickFile } from '$lib/desktop';
	import { ProgressSocket } from '$api/websocket';
	import type { ProgressMessage } from '$api/types';
	import { DEFAULT_QC_SETTINGS as QC0, qcFilterRequest, quantRunChoices } from './request';
	import { segParams } from '$stores/segmentation';
	import { sessionId } from '$stores/session';
	import { detection, channelRoles, projectAccess } from '$stores/experiment';
	import { quantTaskId, quantRunning } from '$stores/quantification';
	import { maskCoverage } from '$lib/masks/summary';
	import { countOf } from '$lib/ui/number';
	import type { MaskStatusResponse } from '$lib/api/types';
	import TaskStatus from '$components/progress/TaskStatus.svelte';

	let bgMethod = $state('auto');
	let running = $state(false);
	let wsProgress = $state(0);
	let wsMessage = $state('');
	let wsStage = $state('');
	let wsStatus = $state('pending');
	let wsElapsed = $state(0);
	let wsResult = $state<Record<string, unknown> | null>(null);
	let socket: ProgressSocket | null = null;

	// QC filter state
	let qcEnabled = $state(QC0.enabled);
	let removeBorder = $state(QC0.removeBorder);
	// Morphological filters are opt-in (off by default)
	let filterSolidity = $state(QC0.filterSolidity);
	let minSolidity = $state(QC0.minSolidity);
	let filterEccentricity = $state(QC0.filterEccentricity);
	let maxEccentricity = $state(QC0.maxEccentricity);
	let filterCircularity = $state(QC0.filterCircularity);
	let minCircularity = $state(QC0.minCircularity);
	let filterAspectRatio = $state(QC0.filterAspectRatio);
	let maxAspectRatio = $state(QC0.maxAspectRatio);
	let filterArea = $state(QC0.filterArea);
	let areaIqrFactor = $state(QC0.areaIqrFactor);
	let outlierThreshold = $state(3.5);

	// Preprocessing state
	let hasDark = $state(false);
	let hasFlat = $state(false);
	let ppWarnings = $state<string[]>([]);

	// Negative control / manual BG
	let negControlPath = $state('');
	let manualBgValue = $state<string>('');

	let channelsToQuantify = $derived(
		quantRunChoices($channelRoles, $detection?.suggested_markers ?? [], $segParams.use_gpu)
	);
	let markerSuffixes = $derived(channelsToQuantify.marker_suffixes);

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
		if (msg.task_id && msg.task_id !== $quantTaskId) return;

		if (msg.type === 'progress') {
			wsProgress = msg.progress ?? 0;
			wsMessage = msg.message ?? '';
			wsStage = msg.stage ?? '';
			wsStatus = 'running';
			wsElapsed = msg.elapsed_seconds ?? 0;
		} else if (msg.type === 'task_complete') {
			wsStage = '';
			wsProgress = 100;
			wsStatus = msg.status ?? 'complete';
			wsMessage = msg.message ?? '';
			wsElapsed = msg.elapsed_seconds ?? 0;
			wsResult = (msg.data as Record<string, unknown>) ?? null;
			running = false;
			disconnectWebSocket();
			// The results on disk changed: the idle state reads them again.
			void checkMasks();
		}
	}

	async function handleRun() {
		if (!$sessionId) return;
		running = true;
		wsProgress = 0;
		wsMessage = 'Submitting...';
		wsStage = '';
		wsStatus = 'pending';
		wsResult = null;

		connectWebSocket();

		const qcFilters = qcFilterRequest({
			enabled: qcEnabled,
			removeBorder,
			filterArea, areaIqrFactor,
			filterSolidity, minSolidity,
			filterEccentricity, maxEccentricity,
			filterCircularity, minCircularity,
			filterAspectRatio, maxAspectRatio,
		});

		try {
			const { task_id } = await runQuantification($sessionId, {
				background_method: bgMethod,
				...channelsToQuantify,
				qc_filters: qcFilters,
				negative_control_path: negControlPath || null,
				manual_background_value: manualBgValue ? parseFloat(manualBgValue) : null,
				outlier_threshold: outlierThreshold,
			});
			$quantTaskId = task_id;
			wsStatus = 'running';
		} catch (e) {
			running = false;
			wsStatus = 'error';
			wsMessage = e instanceof Error ? e.message : 'Failed to start quantification';
			disconnectWebSocket();
		}
	}

	// Cancelled while waiting for the GPU: back to idle, nothing to report.
	function handleCancelledWaiting() {
		disconnectWebSocket();
		running = false;
		handleReset();
	}

	function handleReset() {
		wsStage = '';
		$quantTaskId = null;
		wsProgress = 0;
		wsMessage = '';
		wsStatus = 'pending';
		wsResult = null;
	}

	// Dark and flat frames are image files (the engine reads them as images),
	// so these pick a file, not a folder.
	const CALIBRATION_FILTERS = [{ name: 'TIFF images', extensions: ['tif', 'tiff'] }];

	async function browseDark() {
		const path = await pickFile({ title: 'Dark-frame image', filters: CALIBRATION_FILTERS });
		if (path && $sessionId) {
			const res = await configurePreprocessing($sessionId, [path], []);
			hasDark = res.has_dark;
			ppWarnings = res.warnings;
		}
	}

	async function browseFlat() {
		const path = await pickFile({ title: 'Flat-field image', filters: CALIBRATION_FILTERS });
		if (path && $sessionId) {
			const res = await configurePreprocessing($sessionId, [], [path]);
			hasFlat = res.has_flat;
			ppWarnings = res.warnings;
		}
	}

	// Let the window-wide folder drop know whether switching experiments would interrupt a run.
	$effect(() => {
		$quantRunning = running;
	});

	async function browseNegControl() {
		const path = await pickFile({
			title: 'Negative control image',
			filters: [{ name: 'Images', extensions: ['tif', 'tiff', 'png', 'jpg', 'jpeg'] }]
		});
		if (path) negControlPath = path;
	}

	onDestroy(() => {
		$quantRunning = false;
		disconnectWebSocket();
	});

	// ── Studio Panels: masks, context bar, commands, control anchors ──

	// What is on disk: the masks to quantify (the empty state points to Segment when there
	// are none) and whether results exist (a run started from Segment's "Run quantification
	// after" leaves results without this page having seen the task).
	let maskStatus = $state<MaskStatusResponse | null>(null);
	const maskCount = $derived(typeof maskStatus?.total_masks === 'number' ? maskStatus.total_masks : null);
	async function checkMasks() {
		const sid = $sessionId;
		if (!sid) {
			maskStatus = null;
			return;
		}
		try {
			maskStatus = (await getMaskStatus(sid)) ?? null;
		} catch {
			maskStatus = null;
		}
	}
	$effect(() => {
		void $sessionId;
		void checkMasks();
	});
	// A run started on Segment may still be going: listen for it, so its progress shows here
	// and its end refreshes the state.
	onMount(() => {
		if ($quantTaskId && !running) connectWebSocket();
	});

	const canRun = $derived(!running && !!$sessionId && !$projectAccess.readOnly);
	const ex = (id: string, label: string, value?: unknown): ExplainTarget => ({ kind: 'parameter', id, label, value });
	const BG_LABELS: Record<string, string> = {
		auto: 'Auto-detect',
		annular_ring: 'Annular ring',
		masked_annular_ring: 'Masked annular ring',
		voronoi: 'Voronoi partition',
		rolling_ball: 'Rolling ball',
		white_tophat: 'White top-hat',
		polynomial_surface: 'Polynomial surface',
		global_roi: 'Global ROI (median)'
	};
	const toNum = (s: string) => (s.trim() === '' ? null : Number(s));
	const activeFilters = $derived(
		qcEnabled
			? [removeBorder, filterArea, filterSolidity, filterEccentricity, filterCircularity, filterAspectRatio].filter(Boolean).length
			: 0
	);

	useContextBar(contextBar);

	onMount(() =>
		registerCommands([
			{ id: 'run.main', title: 'Run quantification', group: 'Analyze', run: () => handleRun(), enabled: () => canRun }
		])
	);

	// The assistant's handles: the page's own state, with each control's own rules. Every QC
	// filter has two controls, like on screen: its on/off switch (`use_*`) and its value.
	const v = <T,>(get: () => T, set: (x: T) => void, check: (x: unknown) => T) => ({
		get,
		set: (x: unknown) => set(check(x))
	});
	const BG_METHODS = Object.keys(BG_LABELS);
	/** Each filter value's on/off switch, as the knowledge base names it. */
	const USE_OF: Record<string, string> = {
		'quantification.qc.area_iqr_factor': 'quantification.qc.use_area_iqr',
		'quantification.qc.min_solidity': 'quantification.qc.use_solidity',
		'quantification.qc.max_eccentricity': 'quantification.qc.use_eccentricity',
		'quantification.qc.min_circularity': 'quantification.qc.use_circularity',
		'quantification.qc.max_aspect_ratio': 'quantification.qc.use_aspect_ratio'
	};
	const qcValue = (min: number, max: number) => (x: unknown) => requiredNumber(x, { min, max });
	useControls({
		'quantification.background_method': v(() => bgMethod, (x: string) => (bgMethod = x), (x) => choiceValue(x, BG_METHODS)),
		'quantification.outlier_threshold': v(() => outlierThreshold, (x: number) => (outlierThreshold = x), (x) => requiredNumber(x, { min: 1, max: 10 })),
		'quantification.negative_control_path': { get: () => negControlPath || null, activate: browseNegControl },
		'quantification.manual_background_value': v(
			() => toNum(manualBgValue),
			(x: number | null) => (manualBgValue = x === null ? '' : String(x)),
			(x) => numberValue(x, { allowEmpty: true })
		),
		'quantification.qc.enabled': v(() => qcEnabled, (x: boolean) => (qcEnabled = x), boolValue),
		'quantification.qc.remove_border_objects': v(() => removeBorder, (x: boolean) => (removeBorder = x), boolValue),
		'quantification.qc.use_area_iqr': v(() => filterArea, (x: boolean) => (filterArea = x), boolValue),
		'quantification.qc.area_iqr_factor': v(() => areaIqrFactor, (x: number) => (areaIqrFactor = x), qcValue(0.5, 5)),
		'quantification.qc.use_solidity': v(() => filterSolidity, (x: boolean) => (filterSolidity = x), boolValue),
		'quantification.qc.min_solidity': v(() => minSolidity, (x: number) => (minSolidity = x), qcValue(0, 1)),
		'quantification.qc.use_eccentricity': v(() => filterEccentricity, (x: boolean) => (filterEccentricity = x), boolValue),
		'quantification.qc.max_eccentricity': v(() => maxEccentricity, (x: number) => (maxEccentricity = x), qcValue(0, 1)),
		'quantification.qc.use_circularity': v(() => filterCircularity, (x: boolean) => (filterCircularity = x), boolValue),
		'quantification.qc.min_circularity': v(() => minCircularity, (x: number) => (minCircularity = x), qcValue(0, 1)),
		'quantification.qc.use_aspect_ratio': v(() => filterAspectRatio, (x: boolean) => (filterAspectRatio = x), boolValue),
		'quantification.qc.max_aspect_ratio': v(() => maxAspectRatio, (x: number) => (maxAspectRatio = x), qcValue(1, 10)),
		// File choices: the assistant may point at them (Take me there) and press Browse, never set
		// a path (the page keeps only whether a file is loaded, not its path).
		'preprocessing.dark_frame_paths': { activate: browseDark },
		'preprocessing.flat_field_paths': { activate: browseFlat },
		'quantification.run': { activate: () => handleRun() }
	});
</script>

{#snippet contextBar()}
	<span class="summary cq-mono" data-fold>
		{BG_LABELS[bgMethod] ?? bgMethod} · outlier MAD {outlierThreshold} · QC {qcEnabled ? `${activeFilters} filter${activeFilters === 1 ? '' : 's'}` : 'off'}{hasDark || hasFlat ? ' · flat-field' : ''}
	</span>
	<span class="cq-ctx-grow"></span>
	{#if !running && wsStatus !== 'pending'}
		<Button icon={RotateCcw} onclick={handleReset}>Reset</Button>
	{/if}
	<Button
		variant="primary"
		icon={Play}
		keys="Ctrl+R"
		onclick={handleRun}
		disabled={!canRun}
		title={$projectAccess.readOnly ? 'Read-only project' : undefined}
		data-cq-control="quantification.run">Run quantification</Button
	>
	<ExplainButton target={{ kind: 'command', id: 'quantification.run', label: 'Run quantification' }} />
{/snippet}

{#snippet filter(
	label: string,
	id: string,
	on: boolean,
	setOn: (x: boolean) => void,
	value: number,
	setValue: (x: number) => void,
	range: [number, number, number],
	decimals: number,
	hint: string
)}
	<div class="filter" data-cq-control={id}>
		<div class="filter-head" data-cq-control={USE_OF[id]}>
			<Switch {label} checked={on} disabled={!qcEnabled} onchange={setOn} />
			<ExplainButton target={ex(id, label, on ? value : null)} />
		</div>
		<Slider
			label={label}
			{value}
			min={range[0]}
			max={range[1]}
			step={range[2]}
			{decimals}
			withNumber
			disabled={!qcEnabled || !on}
			onchange={setValue}
		/>
		<p class="hint">{hint}</p>
	</div>
{/snippet}

<Workspace id="quantify">
	<WorkspaceDock id="quantify" sides={['left', 'right']} data-testid="quantify-dock">
		<DockColumn id="left" size={330} min={260} max={480} collapsible label="Settings column">
			<DockStack id="left">
				<Panel id="parameters" title="Parameters" size={250} min={120} collapsible data-testid="quantify-parameters">
					<div class="cq-scroll">
						<KeyValue>
							<KVRow key="Background" explain={ex('quantification.background_method', 'Background method', bgMethod)}>
								<span class="cq-anchor" data-cq-control="quantification.background_method">
									<select class="cq-field-input" aria-label="Background method" bind:value={bgMethod}>
										<optgroup label="Automatic">
											<option value="auto">Auto-detect (recommended)</option>
										</optgroup>
										<optgroup label="Per cell (local)">
											<option value="annular_ring">Annular ring</option>
											<option value="masked_annular_ring">Masked annular ring</option>
											<option value="voronoi">Voronoi partition</option>
										</optgroup>
										<optgroup label="Surface estimation">
											<option value="rolling_ball">Rolling ball</option>
											<option value="white_tophat">White top-hat</option>
											<option value="polynomial_surface">Polynomial surface</option>
										</optgroup>
										<optgroup label="Global">
											<option value="global_roi">Global ROI (median)</option>
										</optgroup>
									</select>
								</span>
							</KVRow>
							<KVRow key="Outlier MAD" explain={ex('quantification.outlier_threshold', 'Outlier threshold (MAD)', outlierThreshold)}>
								<span class="cq-anchor" data-cq-control="quantification.outlier_threshold">
									<NumberField
										label="Outlier threshold (MAD)"
										value={outlierThreshold}
										min={1}
										max={10}
										step={0.5}
										onchange={(x) => x !== null && (outlierThreshold = x)}
									/>
								</span>
							</KVRow>
							<KVRow key="Manual BG" explain={ex('quantification.manual_background_value', 'Manual background value', toNum(manualBgValue))}>
								<span class="cq-anchor" data-cq-control="quantification.manual_background_value">
									<NumberField
										label="Manual background value"
										value={toNum(manualBgValue)}
										allowEmpty
										placeholder="none"
										onchange={(x) => (manualBgValue = x === null ? '' : String(x))}
									/>
								</span>
							</KVRow>
							<KVRow key="Neg. control" explain={ex('quantification.negative_control_path', 'Negative control path', negControlPath)}>
								<span class="cq-anchor" data-cq-control="quantification.negative_control_path">
									<input
										class="cq-field-input mono"
										aria-label="Negative control image"
										placeholder="none"
										title={negControlPath || undefined}
										bind:value={negControlPath}
									/>
									<Button onclick={browseNegControl}>Browse…</Button>
								</span>
							</KVRow>
							<KVRow key="Markers">
								<span class="tags">
									{#each markerSuffixes as suffix (suffix)}<Tag tone="accent">{suffix}</Tag>{:else}<span class="muted">auto-detect</span>{/each}
								</span>
							</KVRow>
						</KeyValue>
						{#if channelsToQuantify.mitochondrial_markers.length > 0}
							<p class="cq-note">
								Mito correction: nuclei are found on the {channelsToQuantify.use_gpu ? 'GPU' : 'CPU'} (Segment's "Use GPU" setting).
							</p>
						{/if}
					</div>
				</Panel>
				<Panel id="qc" title="QC filters" fill collapsible meta={qcEnabled ? `${activeFilters} on` : 'off'} data-testid="quantify-qc">
					<div class="cq-scroll qc">
						<div class="filter-head top" data-cq-control="quantification.qc.enabled">
							<Switch label="Enable QC filtering" checked={qcEnabled} onchange={(x) => (qcEnabled = x)} />
							<ExplainButton target={ex('quantification.qc.enabled', 'Enable QC filtering', qcEnabled)} />
						</div>
						<div class="filter-head" data-cq-control="quantification.qc.remove_border_objects">
							<Switch label="Remove border objects" checked={removeBorder} disabled={!qcEnabled} onchange={(x) => (removeBorder = x)} />
							<ExplainButton target={ex('quantification.qc.remove_border_objects', 'Remove border objects', removeBorder)} />
						</div>
						{@render filter('Area filter (IQR fences)', 'quantification.qc.area_iqr_factor', filterArea, (x) => (filterArea = x), areaIqrFactor, (x) => (areaIqrFactor = x), [0.5, 5, 0.5], 1,
							'Applied last, per image, to the cells left after the border and shape filters (skipped when fewer than 4 remain). Higher is more permissive (1.5 standard, 3.0 lenient). Careful where large cells are the phenotype (e.g. senescence).')}
						{@render filter('Solidity filter', 'quantification.qc.min_solidity', filterSolidity, (x) => (filterSolidity = x), minSolidity, (x) => (minSolidity = x), [0, 1, 0.05], 2,
							'Minimum solidity: rejects cells with concavities (low is permissive).')}
						{@render filter('Eccentricity filter', 'quantification.qc.max_eccentricity', filterEccentricity, (x) => (filterEccentricity = x), maxEccentricity, (x) => (maxEccentricity = x), [0, 1, 0.05], 2,
							'Maximum eccentricity: rejects elongated cells (high is permissive).')}
						{@render filter('Circularity filter', 'quantification.qc.min_circularity', filterCircularity, (x) => (filterCircularity = x), minCircularity, (x) => (minCircularity = x), [0, 1, 0.05], 2,
							'Minimum circularity: rejects irregular shapes (low is permissive).')}
						{@render filter('Aspect ratio filter', 'quantification.qc.max_aspect_ratio', filterAspectRatio, (x) => (filterAspectRatio = x), maxAspectRatio, (x) => (maxAspectRatio = x), [1, 10, 0.5], 1,
							'Maximum aspect ratio: rejects very elongated cells (high is permissive).')}
					</div>
				</Panel>
				<Panel id="preprocessing" title="Flat-field" size={130} min={60} collapsible meta={hasDark || hasFlat ? 'Active' : 'Off'} data-testid="quantify-preprocessing">
					<div class="cq-scroll">
						<p class="cq-note">Optional dark-frame subtraction and flat-field correction before quantification. Choose one TIFF for each.</p>
						<KeyValue>
							<KVRow key="Dark frame" explain={ex('preprocessing.dark_frame_paths', 'Dark frame')} class="pp-row">
								<span class="cq-anchor" data-cq-control="preprocessing.dark_frame_paths">
									<Button icon={FolderOpen} onclick={browseDark}>Browse…</Button>
									{#if hasDark}<Tag tone="ok">Loaded</Tag>{/if}
								</span>
							</KVRow>
							<KVRow key="Flat field" explain={ex('preprocessing.flat_field_paths', 'Flat field')} class="pp-row">
								<span class="cq-anchor" data-cq-control="preprocessing.flat_field_paths">
									<Button icon={FolderOpen} onclick={browseFlat}>Browse…</Button>
									{#if hasFlat}<Tag tone="ok">Loaded</Tag>{/if}
								</span>
							</KVRow>
						</KeyValue>
						{#each ppWarnings as w (w)}<p class="cq-note warn">{w}</p>{/each}
					</div>
				</Panel>
			</DockStack>
		</DockColumn>
		<DockColumn id="centre" fill label="Status">
			<Panel id="status" title="Status" fill data-testid="quantify-status">
				{#if !$sessionId}
					<PanelState
						state="empty"
						art={{ id: PLATES.quantify, motif: 'light' }}
						empty={{ title: 'No experiment open', body: 'Open an experiment folder in Setup first.', action: { label: 'Go to Setup', run: () => void goto('/experiment') } }}
					>
						{#snippet children()}{/snippet}
					</PanelState>
				{:else if $quantTaskId && (running || wsStatus !== 'pending')}
					<!-- A task this page has not heard from since it mounted (one started on Segment) is not shown as "Queued". -->
					<div class="cq-scroll job">
						<TaskStatus
							taskId={$quantTaskId}
							status={wsStatus}
							progress={wsProgress}
							message={wsMessage}
							stage={wsStage}
							elapsed={wsElapsed}
							result={wsResult}
							oncancelled={handleCancelledWaiting}
						/>
					</div>
				{:else if maskCount === 0}
					<PanelState
						state="empty"
						art={{ id: PLATES.segment, motif: 'static' }}
						empty={{ title: 'No masks yet', body: 'Segment images first.', action: { label: 'Go to Segment', run: () => void goto('/segmentation') } }}
					>
						{#snippet children()}{/snippet}
					</PanelState>
				{:else if maskStatus?.has_results}
					<PanelState
						state="empty"
						empty={{
							title: 'Quantified',
							body: `${countOf(maskStatus.results_n_cells, 'cell')} measured. ${maskCoverage(maskStatus)}. To measure again, change the parameters and press Run quantification.`,
							action: { label: 'View results', run: () => void goto('/results') }
						}}
					>
						{#snippet children()}{/snippet}
					</PanelState>
				{:else}
					<PanelState
						state="empty"
						empty={{
							title: 'Ready to quantify',
							body: `${maskStatus ? maskCoverage(maskStatus) : 'Masks are on disk'}. Set the parameters, then press Run quantification; results appear in Results.`
						}}
					>
						{#snippet children()}{/snippet}
					</PanelState>
				{/if}
			</Panel>
		</DockColumn>
		<DockColumn id="right" size={280} min={220} max={420} collapsible label="About">
			<AboutPanel />
		</DockColumn>
	</WorkspaceDock>
</Workspace>

<style>
	.summary {
		color: var(--cq-muted);
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	select.cq-field-input {
		width: 100%;
		color-scheme: dark;
	}
	.tags {
		display: inline-flex;
		flex-wrap: wrap;
		gap: var(--cq-s4);
	}
	.muted {
		color: var(--cq-faint-aa);
	}
	.qc {
		padding: var(--cq-s3) 0;
	}
	.filter {
		padding: var(--cq-s3) var(--cq-s4);
		border-bottom: 1px solid var(--cq-line-2);
	}
	.filter-head {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--cq-s3);
		min-height: var(--cq-h-kv);
		padding: 0 var(--cq-s4);
	}
	.filter .filter-head {
		padding: 0;
	}
	.filter :global(.cq-slider) {
		display: flex;
		width: calc(100% - 30px);
		margin: var(--cq-s2) 0 0 30px;
	}
	.hint {
		margin: var(--cq-s2) 0 0 30px;
		color: var(--cq-faint-aa);
		line-height: 1.4;
	}
	.job {
		padding: var(--cq-s4);
	}
</style>

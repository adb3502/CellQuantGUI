<script lang="ts">
	import { onDestroy, onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { Play } from 'lucide-svelte';
	import { ProgressSocket } from '$lib/api/websocket';
	import { runSABetaGal, getSABetaGalSummary } from '$lib/api/client';
	import { sessionId } from '$lib/stores/session';
	import GpuWait from '$lib/components/progress/GpuWait.svelte';
	import { isWaitingForGpu } from '$lib/stage';
	import { projectAccess } from '$lib/stores/experiment';
	import { sabetagalTaskId, sabetagalSummary, sabetagalThreshold } from '$lib/stores/sabetagal';
	import Workspace from '$lib/shell/Workspace.svelte';
	import WorkspaceDock from '$lib/shell/WorkspaceDock.svelte';
	import { useContextBar } from '$lib/shell/context-bar';
	import { registerCommands } from '$lib/shell/commands';
	import { useControls } from '$lib/shell/controls';
	import { numberValue, requiredNumber } from '$lib/shell/control-values';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import DockStack from '$lib/ui/DockStack.svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import NumberField from '$lib/ui/NumberField.svelte';
	import Button from '$lib/ui/Button.svelte';
	import VirtualTable, { type Column } from '$lib/ui/VirtualTable.svelte';
	import { arraySource } from '$lib/ui/sources';
	import ParamRow from '$lib/components/workspace/ParamRow.svelte';
	import CtxItem from '$lib/components/workspace/CtxItem.svelte';
	import JobProgress from '$lib/components/workspace/JobProgress.svelte';
	import { conditionPrefs, conditionSetKey, viewOf } from '$lib/components/charts/figure/conditions';
	import { figureStyle } from '$lib/components/charts/figure/prefs';
	import { resolvePalette } from '$lib/components/charts/figure/palettes';

	let running = $state(false);
	let wsProgress = $state(0);
	let wsMessage = $state('');
	let wsStage = $state('');
	let waiting = $derived(running && isWaitingForGpu({ stage: wsStage, message: wsMessage }));
	let socket: ProgressSocket | null = null;

	let whitePercentile = $state(95.0);
	let threshold = $state<number | null>(null);
	let minArea = $state(10);
	let diameter = $state(30.0);

	// The assistant's handles: this page's own state with each NumberField's own rules.
	useControls({
		'sabetagal.white_percentile': { get: () => whitePercentile, set: (x) => (whitePercentile = requiredNumber(x, { min: 50, max: 100 })) },
		'sabetagal.threshold': { get: () => threshold, set: (x) => (threshold = numberValue(x, { min: 0, allowEmpty: true })) },
		'sabetagal.min_area': { get: () => minArea, set: (x) => (minArea = requiredNumber(x, { min: 1, integer: true })) },
		'sabetagal.diameter': { get: () => diameter, set: (x) => (diameter = requiredNumber(x, { min: 5 })) }
	});

	function connectWebSocket() {
		if (!$sessionId) return;
		socket = new ProgressSocket($sessionId);
		socket.onMessage(handleWSMessage);
		socket.connect();
	}

	function disconnectWebSocket() {
		socket?.disconnect();
		socket = null;
	}

	function handleWSMessage(msg: any) {
		if (msg.task_id && msg.task_id !== $sabetagalTaskId) return;
		if (msg.type === 'progress') {
			wsProgress = msg.progress ?? 0;
			wsMessage = msg.message ?? '';
			wsStage = msg.stage ?? '';
		} else if (msg.type === 'task_complete') {
			wsStage = '';
			wsProgress = 100;
			running = false;
			disconnectWebSocket();
			loadSummary();
		}
	}

	async function loadSummary() {
		if (!$sessionId) return;
		try {
			const data = await getSABetaGalSummary($sessionId);
			sabetagalSummary.set(data.summary ?? []);
		} catch (e) {
			console.error('Failed to load SA-beta-gal summary', e);
		}
	}

	async function start() {
		if (!$sessionId) return;
		running = true;
		wsProgress = 0;
		wsMessage = '';
		wsStage = '';
		connectWebSocket();
		try {
			const res = await runSABetaGal($sessionId, {
				white_percentile: whitePercentile,
				threshold,
				min_area: minArea,
				diameter
			});
			sabetagalTaskId.set(res.task_id);
			sabetagalThreshold.set(threshold);
		} catch (e) {
			console.error('SA-beta-gal run failed', e);
			running = false;
			disconnectWebSocket();
		}
	}

	// Cancelled while waiting for the GPU: back to idle, nothing to report.
	function handleCancelledWaiting() {
		disconnectWebSocket();
		running = false;
		wsProgress = 0;
		wsMessage = '';
		wsStage = '';
		sabetagalTaskId.set(null);
	}

	onDestroy(disconnectWebSocket);

	// ── Studio Panels ────────────────────────────────────────────
	const canRun = $derived(!running && !!$sessionId && !$projectAccess.readOnly);

	onMount(() =>
		registerCommands([
			{ id: 'run.main', title: 'Run SA-β-gal', group: 'Analyze', run: start, enabled: () => canRun }
		])
	);

	const columns: Column[] = [
		{ id: 'Condition', label: 'Condition', width: 200 },
		{ id: 'n_cells', label: 'Cells', width: 80, align: 'right', mono: true },
		{ id: 'n_positive', label: 'Positive', width: 80, align: 'right', mono: true },
		{
			id: 'percent_positive',
			label: '% positive',
			width: 90,
			align: 'right',
			mono: true,
			format: (v) => (typeof v === 'number' ? `${v.toFixed(1)}%` : '')
		}
	];
	const source = $derived(arraySource($sabetagalSummary));
	// Bars on a 0-100 % scale (a share is read against the whole, not against the largest bar),
	// in the conditions' shared order and colours (reference first, in the neutral).
	const sbNames = $derived($sabetagalSummary.map((r) => String(r.Condition)));
	const sbView = $derived(viewOf(sbNames, $conditionPrefs[conditionSetKey(sbNames)], 'dark', resolvePalette($figureStyle.palette, sbNames)));
	const sbRows = $derived([...$sabetagalSummary].sort((a, b) => sbView.order.indexOf(String(a.Condition)) - sbView.order.indexOf(String(b.Condition))));

	useContextBar(contextBar);
</script>

{#snippet contextBar()}
	<CtxItem label="Threshold" fold>
		<span class="ctx-value">{threshold === null ? 'auto (Otsu)' : threshold}</span>
	</CtxItem>
	<span class="ctx-spacer"></span>
	<Button
		variant="primary"
		icon={Play}
		keys="Ctrl+R"
		onclick={start}
		disabled={!canRun}
		title={$projectAccess.readOnly ? 'Read-only project' : undefined}
		data-testid="sabetagal-run"
	>
		{running ? 'Running…' : 'Run SA-β-gal'}
	</Button>
{/snippet}

<Workspace id="sabetagal">
	{#if !$sessionId}
		<div class="whole">
			<PanelState
				state="empty"
				empty={{
					title: 'No experiment open',
					body: 'Open an experiment folder in Setup first.',
					action: { label: 'Go to Setup', run: () => goto('/experiment') }
				}}
			>
				{#snippet children()}{/snippet}
			</PanelState>
		</div>
	{:else}
		<WorkspaceDock id="sabetagal" sides={['params']}>
			<DockColumn id="params" size={300} min={240} max={420} collapsible label="Parameters">
				<Panel id="params" title="Parameters" data-testid="sabetagal-params">
					<div class="scroll">
						<KeyValue>
							<ParamRow key="White percentile" control="sabetagal.white_percentile" value={whitePercentile}>
								<NumberField label="White reference percentile" value={whitePercentile} min={50} max={100} step={1} onchange={(v) => (whitePercentile = v ?? whitePercentile)} />
							</ParamRow>
							<ParamRow key="OD threshold" control="sabetagal.threshold" value={threshold}>
								<NumberField label="OD threshold" value={threshold} min={0} step={0.01} allowEmpty placeholder="auto (Otsu)" onchange={(v) => (threshold = v)} />
							</ParamRow>
							<ParamRow key="Min area" control="sabetagal.min_area" value={minArea}>
								<NumberField label="Min area (px)" value={minArea} min={1} step={1} unit="px" onchange={(v) => (minArea = v ?? minArea)} />
							</ParamRow>
							<ParamRow key="Cell diameter" control="sabetagal.diameter" value={diameter}>
								<NumberField label="Cell diameter (px)" value={diameter} min={5} step={1} unit="px" onchange={(v) => (diameter = v ?? diameter)} />
							</ParamRow>
						</KeyValue>
						<p class="note">
							Provisional: stain vectors are literature defaults, not calibrated to this lab's X-gal
							staining. Set the threshold against a negative control before reporting these numbers.
						</p>
					</div>
				</Panel>
			</DockColumn>
			<DockColumn id="centre" fill label="Percent positive by condition">
				<DockStack id="centre">
					<Panel id="status" title="Status" size={72} min={48} collapsible>
						{#if waiting}
							<GpuWait taskId={$sabetagalTaskId} message={wsMessage} oncancelled={handleCancelledWaiting} />
						{:else if running || wsProgress > 0}
							<JobProgress progress={wsProgress} message={wsMessage} label="SA-β-gal progress" />
						{:else}
							<p class="idle">Not run yet in this session.</p>
						{/if}
					</Panel>
					<Panel id="summary" title="Percent positive by condition" meta={$sabetagalSummary.length ? `${$sabetagalSummary.length} conditions` : undefined} fill>
						<PanelState
							state={$sabetagalSummary.length ? 'ready' : 'empty'}
							empty={{ title: 'No results yet', body: 'Set the parameters and run SA-β-gal.' }}
						>
							<div class="bars" aria-hidden="true">
								{#each sbRows as r (r.Condition)}
									<div class="bar-row">
										<span class="bar-label">{r.Condition}</span>
										<span class="bar-track"><span class="bar-fill" style:width="{Math.min(100, Math.max(0, Number(r.percent_positive) || 0))}%" style:background={sbView.colors.get(String(r.Condition))}></span></span>
										<span class="bar-value">{(Number(r.percent_positive) || 0).toFixed(1)} %</span>
									</div>
								{/each}
							</div>
							<div class="table">
								<VirtualTable id="sabetagal.summary" label="Percent positive by condition" {columns} {source} data-testid="sabetagal-table" />
							</div>
						</PanelState>
					</Panel>
				</DockStack>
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
	.scroll {
		overflow: auto;
		min-height: 0;
		flex: 1;
	}
	.note {
		margin: var(--cq-s4);
		padding: var(--cq-s4);
		border-left: 2px solid var(--cq-warn);
		background: var(--cq-warn-banner);
		color: var(--cq-muted);
		line-height: 1.4;
	}
	.idle {
		margin: 0;
		padding: var(--cq-s4) 8px;
		color: var(--cq-faint-aa);
	}
	.ctx-value {
		color: var(--cq-ink);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}
	.ctx-spacer {
		flex: 1;
	}
	.bars {
		display: flex;
		flex-direction: column;
		gap: 2px;
		padding: var(--cq-s4) 8px;
		border-bottom: 1px solid var(--cq-line-2);
		flex: none;
		max-height: 40%;
		overflow: auto;
	}
	.bar-row {
		display: grid;
		grid-template-columns: minmax(80px, 180px) 1fr 52px;
		align-items: center;
		gap: var(--cq-s4);
		height: var(--cq-h-tree);
	}
	.bar-label {
		color: var(--cq-muted);
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.bar-track {
		height: 8px;
		background: var(--cq-p0);
		border-radius: var(--cq-r);
		overflow: hidden;
	}
	.bar-fill {
		display: block;
		height: 100%;
		background: var(--cq-chart-1);
	}
	.bar-value {
		text-align: right;
		font-variant-numeric: tabular-nums;
	}
	.table {
		flex: 1;
		min-height: 0;
		display: flex;
		flex-direction: column;
	}
</style>

<script lang="ts">
	import { countOf } from '$lib/ui/number';
	import { Trash2, Play, CheckCircle, AlertCircle, RefreshCw } from 'lucide-svelte';
	import { goto } from '$app/navigation';
	import { sessionId } from '$stores/session';
	import {
		getTrainingData, removeTrainingPair, startFinetune,
		getFinetuneStatus, listCustomModels
	} from '$api/client';
	import { onMount } from 'svelte';
	import GpuWait from '$components/progress/GpuWait.svelte';
	import { isWaitingForGpu } from '$lib/stage';
	import { projectAccess } from '$stores/experiment';
	import { recordedModelLabel } from '../segmentation/models';
	import Workspace from '$lib/shell/Workspace.svelte';
	import WorkspaceDock from '$lib/shell/WorkspaceDock.svelte';
	import { useContextBar } from '$lib/shell/context-bar';
	import { registerCommands } from '$lib/shell/commands';
	import { useControls } from '$lib/shell/controls';
	import { choiceValue, ControlValueError, requiredNumber, textValue } from '$lib/shell/control-values';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import NumberField from '$lib/ui/NumberField.svelte';
	import Select from '$lib/ui/Select.svelte';
	import Button from '$lib/ui/Button.svelte';
	import IconButton from '$lib/ui/IconButton.svelte';
	import VirtualTable, { type Column } from '$lib/ui/VirtualTable.svelte';
	import { arraySource, type Row } from '$lib/ui/sources';
	import ConfirmDialog from '$lib/components/ui/ConfirmDialog.svelte';
	import ParamRow from '$lib/components/workspace/ParamRow.svelte';
	import TextField from '$lib/components/workspace/TextField.svelte';
	import JobProgress from '$lib/components/workspace/JobProgress.svelte';

	let pairs = $state<{ key: string; condition: string; base_name: string; collected_at: number }[]>([]);
	let pairCount = $state(0);
	let models = $state<{ name: string; path: string; base_model: string; n_training_images: number; created_at: number; final_loss?: number }[]>([]);

	// Fine-tune form
	let modelName = $state('custom_senescent');
	let baseModel = $state('cpsam');
	let nEpochs = $state(100);
	let learningRate = $state(0.00001);

	// Training state
	let finetuneTaskId = $state<string | null>(null);
	let finetuneStatus = $state<string>('idle');
	let finetuneProgress = $state(0);
	let finetuneMessage = $state('');
	let pollInterval = $state<ReturnType<typeof setInterval> | null>(null);

	// The status endpoint carries only the message, so waiting is read from its wording.
	let waiting = $derived(finetuneStatus === 'running' && isWaitingForGpu({ message: finetuneMessage }));

	// Cancelled while waiting for the GPU: back to idle, nothing to report.
	function handleCancelledWaiting() {
		if (pollInterval) clearInterval(pollInterval);
		pollInterval = null;
		finetuneTaskId = null;
		finetuneStatus = 'idle';
		finetuneProgress = 0;
		finetuneMessage = '';
	}

	let loading = $state(true);

	onMount(() => {
		loadData().finally(() => (loading = false));
		const unregister = registerCommands([
			{ id: 'run.main', title: 'Start fine-tuning', group: 'Analyze', run: handleStartFinetune, enabled: () => canStart }
		]);
		return () => {
			unregister();
			if (pollInterval) clearInterval(pollInterval);
		};
	});

	async function loadData() {
		await Promise.all([loadPairs(), loadModels()]);
	}

	async function loadPairs() {
		if (!$sessionId) return;
		try {
			const data = await getTrainingData($sessionId);
			pairs = data.pairs;
			pairCount = data.pair_count;
		} catch {
			pairs = [];
			pairCount = 0;
		}
	}

	async function loadModels() {
		try {
			const data = await listCustomModels();
			models = data.models;
		} catch {
			models = [];
		}
	}

	async function handleRemovePair(condition: string, baseName: string) {
		if (!$sessionId) return;
		try {
			await removeTrainingPair($sessionId, condition, baseName);
		} catch {
			return; // refused (read-only project): already shown as a notice
		}
		await loadPairs();
	}

	async function handleStartFinetune() {
		if (!$sessionId || pairCount < 1) return;
		finetuneStatus = 'running';
		finetuneProgress = 0;
		finetuneMessage = 'Submitting...';

		try {
			const { task_id } = await startFinetune({
				session_id: $sessionId,
				base_model: baseModel,
				model_name: modelName,
				n_epochs: nEpochs,
				learning_rate: learningRate,
			});
			finetuneTaskId = task_id;

			// Poll for status
			pollInterval = setInterval(async () => {
				if (!finetuneTaskId) return;
				try {
					const status = await getFinetuneStatus(finetuneTaskId);
					finetuneProgress = status.progress;
					finetuneMessage = status.message;
					finetuneStatus = status.status;

					if (status.status === 'complete' || status.status === 'error' || status.status === 'cancelled') {
						if (pollInterval) clearInterval(pollInterval);
						pollInterval = null;
						finetuneTaskId = null;
						if (status.status === 'cancelled') {
							// Cancelled elsewhere: idle again, not a failure.
							finetuneStatus = 'idle';
							finetuneMessage = '';
						}
						if (status.status === 'complete') {
							await loadModels();
						}
					}
				} catch {
					// ignore poll errors
				}
			}, 2000);
		} catch (e) {
			finetuneStatus = 'error';
			finetuneMessage = String(e);
		}
	}

	// The bundled Cellpose has one built-in model; Cyto3, Cyto2 and Nuclei all
	// fine-tuned from Cellpose-SAM, so only it is offered.
	const baseModels = [{ value: 'cpsam', label: 'Cellpose-SAM' }];

	// The assistant's handles: this page's own state with each control's own rules.
	useControls({
		'training.model_name': {
			get: () => modelName,
			set: (x) => {
				const name = textValue(x).trim();
				if (!name) throw new ControlValueError('The model needs a name.');
				modelName = name;
			}
		},
		'training.base_model': { get: () => baseModel, set: (x) => (baseModel = choiceValue(x, baseModels.map((m) => m.value))) },
		'training.n_epochs': { get: () => nEpochs, set: (x) => (nEpochs = requiredNumber(x, { min: 10, max: 1000, integer: true })) },
		'training.learning_rate': { get: () => learningRate, set: (x) => (learningRate = requiredNumber(x, { min: 0.0000001 })) }
	});

	// ── Studio Panels ────────────────────────────────────────────
	const canStart = $derived(pairCount >= 1 && finetuneStatus !== 'running' && !$projectAccess.readOnly && !!$sessionId);

	/** A pair the person asked to remove, waiting for their confirmation. */
	let pendingRemove = $state<{ condition: string; base_name: string } | null>(null);

	async function confirmRemove() {
		const p = pendingRemove;
		pendingRemove = null;
		if (p) await handleRemovePair(p.condition, p.base_name);
	}

	function fmtCreated(v: unknown): string {
		if (typeof v !== 'number' || !v) return '—';
		return new Date(v * 1000).toLocaleString(undefined, { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
	}

	const modelColumns: Column[] = [
		{ id: 'name', label: 'Name', width: 170, mono: true },
		{ id: 'base_model', label: 'Base', width: 200, format: (v) => recordedModelLabel(v as string | undefined) },
		{ id: 'n_training_images', label: 'Images', width: 64, align: 'right', mono: true },
		{ id: 'final_loss', label: 'Loss', width: 72, align: 'right', mono: true, format: (v) => (typeof v === 'number' ? v.toFixed(4) : '—') },
		{ id: 'created_at', label: 'Created', width: 150, mono: true, format: fmtCreated },
		{ id: 'path', label: 'Path', width: 360, mono: true }
	];
	const modelSource = $derived(arraySource(models as unknown as Row[], { keyOf: (r) => r.path as string }));

	useContextBar(contextBar);
</script>

{#snippet contextBar()}
	<!-- No zero counters: the empty panels already say there is nothing yet. -->
	{#if pairCount}<span class="ctx-count">{countOf(pairCount, 'training pair')}</span>{/if}
	{#if models.length}<span class="ctx-count">{countOf(models.length, 'model')} in the library</span>{/if}
	<span class="ctx-spacer"></span>
	<Button
		variant="primary"
		icon={Play}
		keys="Ctrl+R"
		onclick={handleStartFinetune}
		disabled={!canStart}
		title={$projectAccess.readOnly ? 'Read-only project' : undefined}
		data-testid="training-start"
	>
		{finetuneStatus === 'running' ? 'Training…' : `Start fine-tuning (${pairCount} image${pairCount !== 1 ? 's' : ''})`}
	</Button>
{/snippet}

<Workspace id="training">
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
		<WorkspaceDock id="training" sides={['data', 'finetune']}>
			<DockColumn id="data" size={280} min={220} max={420} collapsible label="Training data">
				<Panel id="data" title="Training data" meta="{pairCount} pair{pairCount !== 1 ? 's' : ''}" data-testid="training-data">
					{#snippet actions()}
						<IconButton label="Refresh training data" icon={RefreshCw} size={12} onclick={loadPairs} />
					{/snippet}
					<PanelState
						state={loading && pairs.length === 0 ? 'loading' : pairCount === 0 ? 'empty' : 'ready'}
						empty={{ title: 'No training data yet', body: 'Corrected masks collected from the editor are used as training data. Edit masks in the editor, then move between images to collect pairs.' }}
					>
						<ul class="pairs" aria-label="Training pairs">
							{#each pairs as pair (pair.key ?? `${pair.condition}/${pair.base_name}`)}
								<li class="pair">
									<span class="pair-key" title="{pair.condition}/{pair.base_name}">{pair.condition}/{pair.base_name}</span>
									<IconButton
										label="Remove {pair.condition}/{pair.base_name}"
										icon={Trash2}
										size={12}
										disabled={$projectAccess.readOnly}
										onclick={() => (pendingRemove = { condition: pair.condition, base_name: pair.base_name })}
									/>
								</li>
							{/each}
						</ul>
					</PanelState>
				</Panel>
			</DockColumn>
			<DockColumn id="finetune" size={320} min={260} max={460} collapsible label="Fine-tune">
				<Panel id="finetune" title="Fine-tune" data-testid="training-finetune">
					<div class="scroll">
						<KeyValue>
							<ParamRow key="Model name" control="training.model_name" value={modelName}>
								<TextField label="Model name" mono value={modelName} placeholder="custom_senescent" oninput={(v) => (modelName = v)} />
							</ParamRow>
							<ParamRow key="Base model" control="training.base_model" value={baseModel}>
								<Select label="Base model" value={baseModel} options={baseModels} onchange={(v) => (baseModel = v)} />
							</ParamRow>
							<ParamRow key="Epochs" control="training.n_epochs" value={nEpochs}>
								<NumberField label="Epochs" value={nEpochs} min={10} max={1000} step={10} onchange={(v) => (nEpochs = v ?? nEpochs)} />
							</ParamRow>
							<ParamRow key="Learning rate" control="training.learning_rate" value={learningRate}>
								<NumberField label="Learning rate" value={learningRate} min={0.0000001} step={0.000001} onchange={(v) => (learningRate = v ?? learningRate)} />
							</ParamRow>
						</KeyValue>
						<div class="status">
							{#if waiting}
								<GpuWait taskId={finetuneTaskId} message={finetuneMessage} oncancelled={handleCancelledWaiting} />
							{:else if finetuneStatus === 'running'}
								<JobProgress progress={finetuneProgress} message={finetuneMessage} label="Fine-tuning progress" />
							{:else if finetuneStatus === 'complete'}
								<p class="done" role="status"><CheckCircle size={13} aria-hidden="true" /> Training complete. The model is in the library.</p>
							{:else if finetuneStatus === 'error'}
								<p class="failed" role="alert"><AlertCircle size={13} aria-hidden="true" /> {finetuneMessage}</p>
							{:else}
								<p class="idle">Uses every collected pair. Start from the context bar or with Ctrl+R.</p>
							{/if}
						</div>
					</div>
				</Panel>
			</DockColumn>
			<DockColumn id="library" fill label="Model library">
				<Panel id="library" title="Model library" meta={countOf(models.length, 'model')} data-testid="training-library">
					<PanelState
						state={loading && models.length === 0 ? 'loading' : models.length === 0 ? 'empty' : 'ready'}
						empty={{ title: 'No custom models yet', body: 'Fine-tune a model to add it here.' }}
					>
						<VirtualTable id="training.models" label="Model library" columns={modelColumns} source={modelSource} data-testid="training-models" />
					</PanelState>
				</Panel>
			</DockColumn>
		</WorkspaceDock>
	{/if}
</Workspace>

<ConfirmDialog
	open={pendingRemove !== null}
	title="Remove training pair?"
	message={pendingRemove ? `Remove ${pendingRemove.condition}/${pendingRemove.base_name} from the training data? The image and its masks are not deleted.` : ''}
	actions={[
		{ label: 'Cancel', variant: 'secondary', onclick: () => (pendingRemove = null) },
		{ label: 'Remove', variant: 'danger', onclick: confirmRemove }
	]}
/>

<style>
	.whole {
		display: flex;
		flex-direction: column;
		height: 100%;
		background: var(--cq-p1);
	}
	.ctx-count {
		color: var(--cq-faint-aa);
		flex: none;
	}
	.ctx-spacer {
		flex: 1;
	}
	.scroll {
		flex: 1;
		min-height: 0;
		overflow: auto;
	}
	.pairs {
		list-style: none;
		margin: 0;
		padding: var(--cq-s2) 0;
		overflow: auto;
		flex: 1;
		min-height: 0;
	}
	.pair {
		display: flex;
		align-items: center;
		gap: var(--cq-s3);
		height: var(--cq-h-tree);
		padding: 0 4px 0 8px;
	}
	.pair:hover {
		background: var(--cq-p2);
	}
	.pair-key {
		flex: 1;
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}
	.status {
		padding: var(--cq-s4) 0;
	}
	.status p {
		display: flex;
		align-items: center;
		gap: 6px;
		margin: 0;
		padding: 0 8px;
		line-height: 1.4;
	}
	.idle {
		color: var(--cq-faint-aa);
	}
	.done {
		color: var(--cq-ok);
	}
	.failed {
		color: var(--cq-bad);
	}
</style>

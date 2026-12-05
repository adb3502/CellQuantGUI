<script lang="ts">
	import { onDestroy, onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { Route, Play, Pause, SkipBack, SkipForward, RotateCcw } from 'lucide-svelte';
	import Workspace from '$lib/shell/Workspace.svelte';
	import WorkspaceDock from '$lib/shell/WorkspaceDock.svelte';
	import { useContextBar } from '$lib/shell/context-bar';
	import { registerCommands } from '$lib/shell/commands';
	import { useControls } from '$lib/shell/controls';
	import { choiceValue } from '$lib/shell/control-values';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import DockStack from '$lib/ui/DockStack.svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import KVRow from '$lib/ui/KVRow.svelte';
	import Select from '$lib/ui/Select.svelte';
	import Button from '$lib/ui/Button.svelte';
	import IconButton from '$lib/ui/IconButton.svelte';
	import CtxItem from '$lib/components/workspace/CtxItem.svelte';
	import ParamRow from '$lib/components/workspace/ParamRow.svelte';
	import { runTracking, getTrackingSummary } from '$api/client';
	import { isDesktop } from '$api/base';
	import { editorHref } from '$lib/editor/kinds';
	import { ProgressSocket } from '$api/websocket';
	import type { ProgressMessage } from '$api/types';
	import { sessionId } from '$stores/session';
	import { conditions, selectedCondition, projectAccess } from '$stores/experiment';
	import {
		trackingModel,
		trackingMode,
		trackingSummary,
		currentFrame,
		totalFrames,
		isPlaying,
		trackTaskId
	} from '$stores/tracking';
	import TaskStatus from '$components/progress/TaskStatus.svelte';

	let running = $state(false);
	let wsProgress = $state(0);
	let wsMessage = $state('');
	let wsStage = $state('');
	let wsStatus = $state('pending');
	let wsElapsed = $state(0);
	let wsResult = $state<Record<string, unknown> | null>(null);
	let socket: ProgressSocket | null = null;
	let playInterval: ReturnType<typeof setInterval> | null = null;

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
		if (msg.task_id && msg.task_id !== $trackTaskId) return;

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
			loadTrackingSummary();
		}
	}

	async function handleTrack() {
		if (!$sessionId || !$selectedCondition) return;
		running = true;
		wsProgress = 0;
		wsMessage = 'Submitting...';
		wsStage = '';
		wsStatus = 'pending';
		wsResult = null;

		connectWebSocket();

		try {
			const { task_id } = await runTracking($sessionId, {
				model: $trackingModel,
				mode: $trackingMode,
				condition: $selectedCondition
			});
			$trackTaskId = task_id;
			wsStatus = 'running';
		} catch (e) {
			running = false;
			wsStatus = 'error';
			wsMessage = e instanceof Error ? e.message : 'Failed to start tracking';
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
		wsStatus = 'pending';
		$trackTaskId = null;
	}

	async function loadTrackingSummary() {
		if (!$sessionId || !$selectedCondition) return;
		try {
			const summary = await getTrackingSummary($sessionId, $selectedCondition);
			$trackingSummary = summary;
			$totalFrames = summary.n_frames;
			$currentFrame = 0;
		} catch {
			// No tracking data yet
		}
	}

	function togglePlayback() {
		$isPlaying = !$isPlaying;
		if ($isPlaying) {
			playInterval = setInterval(() => {
				if ($currentFrame < $totalFrames - 1) {
					$currentFrame++;
				} else {
					$isPlaying = false;
					if (playInterval) clearInterval(playInterval);
				}
			}, 200);
		} else if (playInterval) {
			clearInterval(playInterval);
			playInterval = null;
		}
	}

	function stepFrame(delta: number) {
		$currentFrame = Math.max(0, Math.min($totalFrames - 1, $currentFrame + delta));
	}

	function handleReset() {
		$trackTaskId = null;
		$trackingSummary = null;
		wsProgress = 0;
		wsMessage = '';
		wsStatus = 'pending';
		wsResult = null;
		$currentFrame = 0;
		$totalFrames = 0;
	}

	onDestroy(() => {
		disconnectWebSocket();
		if (playInterval) clearInterval(playInterval);
	});

	// ── Studio Panels ─────────────────────────────────────────────
	const canTrack = $derived(!running && !!$sessionId && !!$selectedCondition && !$projectAccess.readOnly);

	onMount(() =>
		registerCommands([
			{ id: 'run.main', title: 'Run tracking', group: 'Analyze', run: handleTrack, enabled: () => canTrack }
			// tracking.view-masks ("View masks", opens the editor's view-only tracked kind) is
			// registered by the desktop/editor branch together with its button: see the marked
			// slot in the context bar.
		])
	);

	const conditionOptions = $derived([
		{ value: '', label: 'Select condition…' },
		...$conditions.map((c) => ({ value: c.name, label: `${c.name} (${c.n_image_sets} images)` }))
	]);
	const MODES = [
		{ value: 'greedy', label: 'Greedy (fast, with divisions)' },
		{ value: 'greedy_nodiv', label: 'Greedy (no divisions)' },
		{ value: 'ilp', label: 'ILP (optimal, requires ilpy)' }
	];

	// The assistant's handles: the tracking stores with the page's own choices.
	useControls({
		'tracking.model': {
			get: () => $trackingModel,
			set: (x) => trackingModel.set(choiceValue(x, ['general_2d']))
		},
		'tracking.mode': {
			get: () => $trackingMode,
			set: (x) => trackingMode.set(choiceValue(x, MODES.map((m) => m.value)) as typeof $trackingMode),
			focus: () =>
				(
					document.querySelector<HTMLElement>('[data-cq-control="tracking.mode"] input:checked') ??
					document.querySelector<HTMLElement>('[data-cq-control="tracking.mode"] input')
				)?.focus()
		}
	});

	useContextBar(contextBar);
</script>

{#snippet contextBar()}
	<CtxItem label="Condition">
		<Select
			label="Condition"
			value={$selectedCondition ?? ''}
			options={conditionOptions}
			onchange={(v) => ($selectedCondition = v || null)}
			data-testid="tracking-condition"
		/>
	</CtxItem>
	<CtxItem label="Frame" data-testid="tracking-playback">
		<IconButton label="Previous frame" icon={SkipBack} onclick={() => stepFrame(-1)} disabled={$totalFrames === 0} />
		<IconButton label={$isPlaying ? 'Pause' : 'Play'} icon={$isPlaying ? Pause : Play} pressed={$isPlaying} onclick={togglePlayback} disabled={$totalFrames === 0} />
		<IconButton label="Next frame" icon={SkipForward} onclick={() => stepFrame(1)} disabled={$totalFrames === 0} />
		<input
			type="range"
			class="frame-slider"
			aria-label="Frame"
			min="0"
			max={Math.max(0, $totalFrames - 1)}
			bind:value={$currentFrame}
			disabled={$totalFrames === 0}
		/>
		<span class="ctx-count">{$totalFrames > 0 ? `${$currentFrame + 1}/${$totalFrames}` : '--/--'}</span>
	</CtxItem>
	<span class="ctx-spacer"></span>
	<!-- ═══ SLOT: "View masks" (tracking.view-masks) from the desktop/editor branch goes here.
	     It opens the ROI editor's view-only tracked kind; the editor route is not in this tree. ═══ -->
	<span class="slot" data-slot="tracking-view-masks" hidden></span>
	{#if !running && wsStatus !== 'pending'}
		<CtxItem fold><Button icon={RotateCcw} onclick={handleReset}>Reset</Button></CtxItem>
	{/if}
	<Button
		variant="primary"
		icon={Route}
		keys="Ctrl+R"
		onclick={handleTrack}
		disabled={!canTrack}
		title={$projectAccess.readOnly ? 'Read-only project' : undefined}
		data-testid="tracking-run"
	>Run tracking</Button>
{/snippet}

<Workspace id="tracking">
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
		<WorkspaceDock id="tracking" sides={['params', 'frames']}>
			<DockColumn id="params" size={280} min={240} max={420} collapsible label="Trackastra">
				<DockStack id="params">
					<Panel id="params" title="Trackastra" fill data-testid="tracking-params">
						<div class="scroll">
							<KeyValue>
								<ParamRow key="Model" control="tracking.model" value={$trackingModel}>
									<Select label="Pretrained model" value={$trackingModel} options={[{ value: 'general_2d', label: 'General 2D' }]} onchange={(v) => ($trackingModel = v)} />
								</ParamRow>
							</KeyValue>
							<fieldset class="modes" data-cq-control="tracking.mode">
								<legend>Linking mode</legend>
								{#each MODES as m (m.value)}
									<label class="mode"><input type="radio" bind:group={$trackingMode} value={m.value} /> {m.label}</label>
								{/each}
							</fieldset>
							{#if $trackTaskId}
								<div class="task">
									<TaskStatus
										taskId={$trackTaskId}
										status={wsStatus}
										progress={wsProgress}
										message={wsMessage}
										stage={wsStage}
										elapsed={wsElapsed}
										result={wsResult}
										oncancelled={handleCancelledWaiting}
									/>
								</div>
							{/if}
						</div>
					</Panel>
					<Panel id="results" title="Results" size={92} min={48} collapsible data-testid="tracking-results">
						{#if $trackingSummary}
							<KeyValue>
								<KVRow key="Tracks" mono>{$trackingSummary.n_tracks}</KVRow>
								<KVRow key="Frames" mono>{$trackingSummary.n_frames}</KVRow>
								<KVRow key="Condition">{$trackingSummary.condition}</KVRow>
							</KeyValue>
						{:else}
							<p class="hint">Results appear after tracking.</p>
						{/if}
					</Panel>
				</DockStack>
			</DockColumn>
			<DockColumn id="centre" fill label="Timelapse viewer">
				<Panel id="viewer" title="Timelapse viewer" meta={$trackingSummary ? `${$trackingSummary.n_frames} frames` : undefined} data-testid="tracking-viewer">
					{#snippet actions()}
						{#if isDesktop() && $selectedCondition && $trackingSummary?.frame_names[$currentFrame]}
							<Button
								data-testid="view-masks"
								title="Open this frame's tracked masks in the editor (view only)"
								onclick={() => goto(editorHref($selectedCondition!, $trackingSummary!.frame_names[$currentFrame], 'tracked'))}
							>
								View masks
							</Button>
						{/if}
					{/snippet}
					<div class="viewer">
						{#if $trackingSummary && $trackingSummary.n_frames > 0}
							<p class="frame-info">Frame: {$trackingSummary.frame_names[$currentFrame] ?? $currentFrame}</p>
						{:else}
							<div class="placeholder">
								<Route size={32} strokeWidth={1} aria-hidden="true" />
								<p>Choose a condition with timelapse data, then run tracking.</p>
							</div>
						{/if}
					</div>
				</Panel>
			</DockColumn>
			<DockColumn id="frames" size={260} min={200} max={400} collapsible label="Frames">
				<Panel id="frames" title="Frames" meta={$totalFrames ? `${$totalFrames}` : undefined} data-testid="tracking-frames">
					{#if $trackingSummary && $trackingSummary.frame_names.length}
						<div class="frames" role="listbox" aria-label="Frames">
							{#each $trackingSummary.frame_names as name, i (i)}
								<div
									role="option"
									class="frame-row"
									aria-selected={i === $currentFrame}
									tabindex={i === $currentFrame ? 0 : -1}
									onclick={() => ($currentFrame = i)}
									onkeydown={(e) => {
										if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
											e.preventDefault();
											stepFrame(e.key === 'ArrowDown' ? 1 : -1);
										}
									}}
								>
									<span class="idx">{i + 1}</span><span class="name" title={name}>{name}</span>
								</div>
							{/each}
						</div>
					{:else}
						<p class="hint">The frames of the tracked condition are listed here.</p>
					{/if}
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
		min-width: 44px;
	}
	.ctx-spacer {
		flex: 1;
	}
	.frame-slider {
		width: 140px;
		accent-color: var(--cq-accent);
	}
	.slot[hidden] {
		display: none;
	}
	.scroll {
		flex: 1;
		min-height: 0;
		overflow: auto;
	}
	.modes {
		margin: 0;
		padding: var(--cq-s3) 8px var(--cq-s4);
		border: 0;
		border-bottom: 1px solid var(--cq-line-2);
		display: flex;
		flex-direction: column;
		gap: 2px;
	}
	.modes legend {
		padding: var(--cq-s3) 0;
		color: var(--cq-muted);
	}
	.mode {
		display: flex;
		align-items: center;
		gap: 6px;
		height: var(--cq-h-tree);
		color: var(--cq-ink);
	}
	.mode input {
		accent-color: var(--cq-accent);
		margin: 0;
	}
	.task {
		padding: var(--cq-s4) 8px;
	}
	.hint {
		margin: 0;
		padding: var(--cq-s5) 8px;
		color: var(--cq-faint-aa);
	}
	.viewer {
		flex: 1;
		min-height: 0;
		display: grid;
		place-items: center;
		background: var(--cq-bg);
	}
	.frame-info {
		margin: 0;
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		color: var(--cq-ink);
	}
	.placeholder {
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: var(--cq-s4);
		color: var(--cq-faint-aa);
	}
	.placeholder p {
		margin: 0;
	}
	.frames {
		flex: 1;
		min-height: 0;
		overflow: auto;
	}
	.frame-row {
		display: flex;
		gap: var(--cq-s4);
		align-items: center;
		height: var(--cq-h-tree);
		padding: 0 8px;
		cursor: default;
	}
	.frame-row:hover {
		background: var(--cq-p2);
	}
	.frame-row[aria-selected='true'] {
		background: var(--cq-sel-soft);
	}
	.frame-row:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.idx {
		width: 28px;
		text-align: right;
		color: var(--cq-faint-aa);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}
	.name {
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
</style>

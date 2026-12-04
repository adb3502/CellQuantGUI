<script lang="ts">
	import ProgressBar from './ProgressBar.svelte';
	import GpuWait from './GpuWait.svelte';
	import { isWaitingForGpu } from '$lib/stage';

	let {
		taskId = null,
		status = 'pending',
		progress = 0,
		message = '',
		stage = '',
		elapsed = 0,
		result = null,
		oncancelled
	}: {
		taskId?: string | null;
		status?: string;
		progress?: number;
		message?: string;
		/** `waiting_gpu` while the task is queued for the GPU. */
		stage?: string;
		elapsed?: number;
		result?: Record<string, unknown> | null;
		/** A task cancelled from its waiting state: the page returns to idle. */
		oncancelled?: () => void;
	} = $props();

	let waiting = $derived(status === 'running' && isWaitingForGpu({ stage, message }));

	// Plain words, like a lab notebook: colour only when something went wrong.
	const STATUS_WORDS: Record<string, string> = {
		pending: 'Queued',
		running: 'Running',
		complete: 'Complete',
		error: 'Failed',
		cancelled: 'Cancelled'
	};
	let exception = $derived(status === 'error' || status === 'cancelled');

	function formatTime(seconds: number): string {
		if (seconds < 60) return `${Math.round(seconds)}s`;
		const m = Math.floor(seconds / 60);
		const s = Math.round(seconds % 60);
		return `${m}m ${s}s`;
	}
</script>

<div class="task-status">
	<div class="status-header">
		<span class="state" class:state-error={exception} title={taskId ? `Task ${taskId}` : undefined}
			>{STATUS_WORDS[status] ?? status}</span
		>
		{#if elapsed > 0}
			<span class="elapsed font-mono">{formatTime(elapsed)}</span>
		{/if}
	</div>

	{#if waiting}
		<GpuWait {taskId} {message} {oncancelled} />
	{:else if status === 'running'}
		<ProgressBar percent={progress} {message} />
	{/if}

	{#if status === 'complete' && result}
		<div class="result-summary font-ui">
			{#if result.total_cells != null}
				<span class="result-item"><strong>{result.total_cells}</strong> cells detected</span>
			{/if}
			{#if result.images_processed != null}
				<span class="result-item"><strong>{result.images_processed}</strong> images processed</span>
			{/if}
		</div>
	{/if}

	{#if status === 'error'}
		<div class="error-msg font-mono">{message}</div>
	{/if}
</div>

<style>
	/* Studio Panels: rows on the panel surface, no box around them. */
	.task-status {
		padding: var(--cq-s2) 0;
		font-family: var(--cq-font-ui);
		font-size: var(--cq-fs-base);
		color: var(--cq-ink);
	}
	.status-header {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
		min-height: var(--cq-h-kv);
		margin-bottom: var(--cq-s2);
	}
	.elapsed {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		color: var(--cq-muted);
		margin-left: auto;
	}
	.state {
		color: var(--cq-ink);
		font-weight: 600;
	}
	.state-error {
		color: var(--cq-bad);
	}
	.result-summary {
		display: flex;
		gap: var(--cq-s7);
		font-size: var(--cq-fs-base);
		color: var(--cq-muted);
		margin-top: var(--cq-s3);
	}
	.result-item strong {
		font-family: var(--cq-font-mono);
		font-weight: 600;
		color: var(--cq-ink);
	}
	.error-msg {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		color: var(--cq-bad);
		margin-top: var(--cq-s4);
		white-space: pre-wrap;
		max-height: 120px;
		overflow-y: auto;
		user-select: text;
	}
</style>

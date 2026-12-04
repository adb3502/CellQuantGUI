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

	const statusColors: Record<string, string> = {
		pending: 'badge-accent',
		running: 'badge-warning',
		complete: 'badge-success',
		error: 'badge-error',
		cancelled: 'badge-error'
	};

	function formatTime(seconds: number): string {
		if (seconds < 60) return `${Math.round(seconds)}s`;
		const m = Math.floor(seconds / 60);
		const s = Math.round(seconds % 60);
		return `${m}m ${s}s`;
	}
</script>

<div class="task-status">
	<div class="status-header">
		{#if taskId}
			<span class="task-id font-mono">{taskId.slice(0, 8)}</span>
		{/if}
		<span class="badge {statusColors[status] || 'badge-accent'}">{status}</span>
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
	/* Studio Panels: a flat inset row group on the panel surface, no card chrome. */
	.task-status {
		padding: var(--cq-s4);
		background: var(--cq-p0);
		border: 1px solid var(--cq-line-2);
		border-radius: var(--cq-r-md);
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
	.task-id {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		color: var(--cq-faint-aa);
	}
	.elapsed {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		color: var(--cq-muted);
		margin-left: auto;
	}
	.badge {
		display: inline-flex;
		align-items: center;
		height: 16px;
		padding: 0 var(--cq-s3);
		border-radius: var(--cq-r-xs);
		font-family: var(--cq-font-ui);
		font-size: var(--cq-fs-xs);
		font-weight: 600;
		text-transform: uppercase;
		letter-spacing: 0.04em;
	}
	.badge-accent { background: var(--cq-accent-soft); color: var(--cq-accent); }
	.badge-warning { background: var(--cq-warn-soft); color: var(--cq-warn); }
	.badge-success { background: rgba(107, 212, 154, 0.14); color: var(--cq-ok); }
	.badge-error { background: var(--cq-bad-soft); color: var(--cq-bad); }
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

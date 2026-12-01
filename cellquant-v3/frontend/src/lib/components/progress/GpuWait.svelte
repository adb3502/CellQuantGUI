<script lang="ts">
	import { Square } from 'lucide-svelte';
	import { apiErrorMessage, cancelTask } from '$api/client';

	let {
		taskId,
		message,
		oncancelled
	}: {
		taskId: string | null;
		/** The engine's own sentence, shown as it is: "Waiting for GPU — in use by <login>". */
		message: string;
		/** The task was cancelled: the page goes back to idle. */
		oncancelled?: () => void;
	} = $props();

	let cancelling = $state(false);
	let failure = $state('');

	async function cancel() {
		if (!taskId || cancelling) return;
		cancelling = true;
		failure = '';
		try {
			if (await cancelTask(taskId)) oncancelled?.();
		} catch (e) {
			failure = apiErrorMessage(e, 'Could not cancel');
		} finally {
			cancelling = false;
		}
	}
</script>

<div class="gpu-wait" role="status">
	<div class="gpu-wait-row">
		<span class="gpu-wait-message font-ui">{message}</span>
		<button class="action font-ui" onclick={cancel} disabled={!taskId || cancelling}>
			<Square size={14} />
			Cancel
		</button>
	</div>
	<div class="gpu-wait-track" role="progressbar" aria-label="Waiting for GPU"></div>
	{#if failure}
		<p class="gpu-wait-failure font-ui">{failure}</p>
	{/if}
</div>

<style>
	.gpu-wait {
		width: 100%;
	}

	.gpu-wait-row {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 12px;
		margin-bottom: 8px;
	}

	.gpu-wait-message {
		font-size: 12px;
		color: var(--text-muted);
	}

	.gpu-wait-track {
		position: relative;
		height: 6px;
		overflow: hidden;
		border-radius: 3px;
		background: var(--border);
	}

	/* No percent: the task has not started, so there is nothing to measure. */
	.gpu-wait-track::after {
		content: '';
		position: absolute;
		top: 0;
		bottom: 0;
		width: 35%;
		border-radius: 3px;
		background: var(--accent);
		animation: gpu-wait-slide 1.4s ease-in-out infinite;
	}

	@keyframes gpu-wait-slide {
		from { left: -35%; }
		to { left: 100%; }
	}

	.gpu-wait-failure {
		margin-top: 6px;
		font-size: 12px;
		color: var(--error);
	}
	.action {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		padding: 6px 12px;
		border-radius: var(--radius-md);
		font-size: 12px;
		font-weight: 600;
		cursor: pointer;
		background: var(--bg);
		color: var(--text);
		border: 1px solid var(--border);
		flex-shrink: 0;
	}

	.action:hover:not(:disabled) {
		border-color: var(--accent);
		color: var(--accent);
	}

	.action:disabled {
		opacity: 0.5;
		cursor: not-allowed;
	}
</style>

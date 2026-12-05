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
			<Square size={11} aria-hidden="true" />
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
		font-family: var(--cq-font-ui);
	}
	.gpu-wait-row {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--cq-s6);
		margin-bottom: var(--cq-s3);
	}
	.gpu-wait-message {
		font-size: var(--cq-fs-base);
		color: var(--cq-warn);
	}
	.gpu-wait-track {
		position: relative;
		height: 4px;
		overflow: hidden;
		border-radius: var(--cq-r);
		background: var(--cq-p3);
	}
	/* No percent: the task has not started, so there is nothing to measure. */
	.gpu-wait-track::after {
		content: '';
		position: absolute;
		top: 0;
		bottom: 0;
		width: 35%;
		border-radius: var(--cq-r);
		background: var(--cq-warn);
		animation: gpu-wait-slide 1.4s ease-in-out infinite;
	}
	@keyframes gpu-wait-slide {
		from { left: -35%; }
		to { left: 100%; }
	}
	@media (prefers-reduced-motion: reduce) {
		.gpu-wait-track::after { animation: none; left: 0; width: 100%; opacity: 0.5; }
	}
	.gpu-wait-failure {
		margin-top: var(--cq-s3);
		font-size: var(--cq-fs-base);
		color: var(--cq-bad);
	}
	.action {
		display: inline-flex;
		align-items: center;
		gap: var(--cq-s3);
		height: var(--cq-h-control);
		padding: 0 var(--cq-s5);
		border-radius: var(--cq-r-sm);
		font-family: var(--cq-font-ui);
		font-size: var(--cq-fs-base);
		font-weight: 500;
		cursor: pointer;
		background: var(--cq-p2);
		color: var(--cq-ink);
		border: 1px solid var(--cq-line);
		flex-shrink: 0;
	}
	.action:hover:not(:disabled) {
		background: var(--cq-p3);
	}
	.action:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: 1px;
	}
	.action:disabled {
		opacity: 0.5;
		cursor: not-allowed;
	}
</style>

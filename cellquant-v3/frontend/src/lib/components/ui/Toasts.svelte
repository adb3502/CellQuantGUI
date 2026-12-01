<script lang="ts">
	import { X } from 'lucide-svelte';
	import { toasts, dismissToast } from '$stores/toast';
</script>

<div class="toasts" aria-live="polite">
	{#each $toasts as toast (toast.id)}
		<div class="toast toast-{toast.kind} font-ui" role={toast.kind === 'error' ? 'alert' : 'status'}>
			<span class="toast-message">{toast.message}</span>
			<button class="toast-close" aria-label="Dismiss" onclick={() => dismissToast(toast.id)}>
				<X size={14} />
			</button>
		</div>
	{/each}
</div>

<style>
	.toasts {
		position: fixed;
		right: 16px;
		bottom: 16px;
		z-index: 1000;
		display: flex;
		flex-direction: column;
		gap: 8px;
		max-width: min(420px, calc(100vw - 32px));
		pointer-events: none;
	}

	.toast {
		display: flex;
		align-items: flex-start;
		gap: 10px;
		padding: 10px 12px;
		font-size: 13px;
		background: var(--bg-elevated);
		color: var(--text);
		border: 1px solid var(--border);
		border-left: 4px solid var(--accent);
		border-radius: var(--radius-md);
		box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
		pointer-events: auto;
	}

	.toast-error {
		border-left-color: var(--error);
	}

	.toast-message {
		flex: 1;
		min-width: 0;
	}

	.toast-close {
		display: inline-flex;
		padding: 2px;
		background: none;
		border: none;
		color: var(--text-muted);
		cursor: pointer;
	}
</style>

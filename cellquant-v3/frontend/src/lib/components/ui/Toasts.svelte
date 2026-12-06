<script lang="ts">
	import { CircleAlert, CircleCheck, Info, X } from 'lucide-svelte';
	import { toasts, dismissToast, type Toast } from '$stores/toast';

	const ICONS = { error: CircleAlert, info: Info, success: CircleCheck } as const;

	// An action runs once, then its toast goes.
	const ran = new Set<number>();
	function act(t: Toast) {
		if (!t.action || ran.has(t.id)) return;
		ran.add(t.id);
		dismissToast(t.id);
		t.action.run();
	}
</script>

<!-- Bottom right, above the status bar. Each toast is its own live region: errors are alerts
     (assertive), the rest polite status messages. -->
<div class="cq-toasts">
	{#each $toasts as toast (toast.id)}
		{@const Icon = ICONS[toast.kind]}
		<div class="cq-toast {toast.kind}" role={toast.kind === 'error' ? 'alert' : 'status'}>
			<Icon size={13} aria-hidden="true" class="icon" />
			<span class="message">{toast.message}</span>
			{#if toast.action}
				<button type="button" class="action" onclick={() => act(toast)}>{toast.action.label}</button>
			{/if}
			<button type="button" class="close" aria-label="Dismiss" onclick={() => dismissToast(toast.id)}>
				<X size={12} aria-hidden="true" />
			</button>
		</div>
	{/each}
</div>

<style>
	.cq-toasts {
		position: fixed;
		right: 12px;
		bottom: calc(var(--cq-h-bottom) + 8px);
		z-index: var(--cq-z-toast);
		display: flex;
		flex-direction: column;
		align-items: flex-end;
		gap: 6px;
		max-width: min(420px, calc(100vw - 24px));
		pointer-events: none;
	}
	.cq-toast {
		display: flex;
		align-items: center;
		gap: 8px;
		min-height: 32px;
		padding: 6px 6px 6px 10px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-lg);
		background: var(--cq-p2);
		box-shadow: var(--cq-e1);
		color: var(--cq-ink);
		font: var(--cq-fs-md) / 1.35 var(--cq-font-ui);
		pointer-events: auto;
		animation: cq-toast-in var(--cq-dur-slow) var(--cq-ease);
	}
	@keyframes cq-toast-in {
		from {
			opacity: 0;
			transform: translateY(6px);
		}
	}
	.cq-toast :global(.icon) {
		flex: none;
	}
	.error :global(.icon) {
		color: var(--cq-bad);
	}
	.info :global(.icon) {
		color: var(--cq-sel);
	}
	.success :global(.icon) {
		color: var(--cq-ok);
	}
	.message {
		flex: 1;
		min-width: 0;
		user-select: text;
	}
	.action {
		height: var(--cq-h-control);
		padding: 0 8px;
		border: 0;
		border-radius: var(--cq-r-sm);
		background: var(--cq-p3);
		color: var(--cq-ink);
		font-size: var(--cq-fs-base);
		white-space: nowrap;
		cursor: default;
	}
	.action:hover {
		background: color-mix(in srgb, var(--cq-p3), var(--cq-ink) 8%);
	}
	.close {
		display: inline-grid;
		place-items: center;
		width: 20px;
		height: 20px;
		padding: 0;
		border: 0;
		border-radius: var(--cq-r-sm);
		background: transparent;
		color: var(--cq-muted);
		cursor: default;
	}
	.close:hover {
		background: var(--cq-p3);
		color: var(--cq-ink);
	}
</style>

<script lang="ts">
	// No spinner for anything under 150 ms (spec §8.5). The label is always written out: the
	// spinning ring is decoration and stands still under reduced motion.
	let { delay = 150, label }: { delay?: number; label: string } = $props();

	let shown = $state(false);
	$effect(() => {
		const t = setTimeout(() => (shown = true), delay);
		return () => clearTimeout(t);
	});
</script>

{#if shown}
	<div class="cq-spinner" role="status">
		<span class="ring" aria-hidden="true"></span>
		<span>{label}</span>
	</div>
{/if}

<style>
	.cq-spinner {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 8px;
		height: 100%;
		min-height: 48px;
		color: var(--cq-muted);
	}
	.ring {
		width: 12px;
		height: 12px;
		border: 2px solid var(--cq-p3);
		border-top-color: var(--cq-accent);
		border-radius: 50%;
		animation: cq-spin 800ms linear infinite;
	}
	@keyframes cq-spin {
		to {
			transform: rotate(360deg);
		}
	}
	@media (prefers-reduced-motion: reduce) {
		.ring {
			animation: none;
		}
	}
</style>

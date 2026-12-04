<script lang="ts">
	import TraceMark from '$lib/art/TraceMark.svelte';
	// No spinner for anything under 150 ms (spec §8.5). The label is always written out: the
	// traced cell is decoration and stands still under reduced motion.
	let { delay = 150, label }: { delay?: number; label: string } = $props();

	let shown = $state(false);
	$effect(() => {
		const t = setTimeout(() => (shown = true), delay);
		return () => clearTimeout(t);
	});
</script>

{#if shown}
	<div class="cq-spinner" role="status">
		<!-- The waiting motif: CellQuant's cell being traced (stands still under reduced motion). -->
		<TraceMark size={14} />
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
</style>

<script lang="ts">
	// The shape of content that is loading (spec §8.5): static bars, no shimmer, so it reads the
	// same over Remote Desktop and with reduced motion.
	let {
		kind,
		count = 8,
		class: klass = ''
	}: { kind: 'rows' | 'kv' | 'grid'; count?: number; class?: string } = $props();

	// Varied widths, the same every time (no layout shift when it re-renders).
	const widths = [72, 54, 64, 80, 47, 68, 58, 76];
</script>

<div class="cq-skeleton {kind} {klass}" aria-hidden="true">
	{#each Array.from({ length: count }, (_, i) => i) as i (i)}
		{#if kind === 'rows'}
			<div class="row"><span class="bar" style:width="{widths[i % widths.length]}%"></span></div>
		{:else if kind === 'kv'}
			<div class="kv"><span class="bar key"></span><span class="bar" style:width="{widths[i % widths.length] / 2}%"></span></div>
		{:else}
			<div class="tile"></div>
		{/if}
	{/each}
</div>

<style>
	.cq-skeleton {
		width: 100%;
	}
	.row,
	.kv {
		display: flex;
		align-items: center;
		gap: 12px;
		padding: 0 6px;
		border-bottom: 1px solid var(--cq-line-2);
	}
	.row {
		height: var(--cq-h-row);
	}
	.kv {
		height: var(--cq-h-kv);
		padding: 0 8px;
	}
	.bar {
		display: block;
		height: 7px;
		border-radius: var(--cq-r-xs);
		background: var(--cq-p3);
	}
	.key {
		width: 80px;
		flex: none;
		background: var(--cq-p2);
	}
	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(96px, 1fr));
		gap: 8px;
		padding: 8px;
	}
	.tile {
		aspect-ratio: 1;
		border-radius: var(--cq-r-sm);
		background: var(--cq-p2);
	}
</style>

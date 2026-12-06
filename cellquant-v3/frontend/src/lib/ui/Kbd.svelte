<script lang="ts">
	import { chordParts } from './seams';

	let { keys, class: klass = '' }: { keys: string; class?: string } = $props();

	const parts = $derived(chordParts(keys));
</script>

<span class="cq-kbd-chord {klass}">
	{#each parts as part, i (i)}<kbd class="cq-kbd">{part}</kbd>{/each}
</span>

<style>
	.cq-kbd-chord {
		display: inline-flex;
		align-items: center;
		gap: 2px;
		flex: none;
	}

	.cq-kbd {
		display: inline-block;
		padding: 0 4px;
		border-radius: var(--cq-r-xs);
		background: var(--cq-p3);
		color: var(--cq-muted);
		font: 500 var(--cq-fs-xs) / 15px var(--cq-font-mono);
	}
</style>

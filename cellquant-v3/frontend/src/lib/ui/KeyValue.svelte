<script lang="ts">
	import type { Snippet } from 'svelte';

	// The inspector grid: KVRow children, a 108 px key column and 22 px rows.
	let {
		children,
		class: klass = '',
		'data-testid': testid
	}: { children: Snippet; class?: string; 'data-testid'?: string } = $props();
</script>

<dl class="cq-kv {klass}" data-testid={testid}>{@render children()}</dl>

<style>
	.cq-kv {
		display: flex;
		flex-direction: column;
		margin: 0;
	}
</style>

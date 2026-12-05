<!--
  Model or dataset text as paragraphs, lists and inline code, bold and italics.
  Built from formatText's tree with text nodes only: no {@html}, no links, no images.
-->
<script lang="ts">
	import { formatText, type Inline } from '$lib/ai/format';

	let { text }: { text: string } = $props();
	let blocks = $derived(formatText(text));
</script>

{#snippet runs(items: Inline[])}{#each items as r, i (i)}{#if r.kind === 'code'}<code>{r.text}</code>{:else if r.kind === 'strong'}<strong>{r.text}</strong>{:else if r.kind === 'em'}<em>{r.text}</em>{:else}{r.text}{/if}{/each}{/snippet}

<div class="safe-text">
	{#each blocks as b, bi (bi)}
		{#if b.kind === 'p'}
			<p>{#each b.lines as l, li (li)}{#if li > 0}<br />{/if}{@render runs(l)}{/each}</p>
		{:else if b.kind === 'ul'}
			<ul>{#each b.items as item, ii (ii)}<li>{@render runs(item)}</li>{/each}</ul>
		{:else}
			<ol>{#each b.items as item, ii (ii)}<li>{@render runs(item)}</li>{/each}</ol>
		{/if}
	{/each}
</div>

<style>
	.safe-text :global(p) {
		margin: 0 0 0.5em;
		white-space: pre-wrap;
		overflow-wrap: anywhere;
	}
	.safe-text :global(ul),
	.safe-text :global(ol) {
		margin: 0 0 0.5em 1.2em;
		padding: 0;
	}
	.safe-text :global(code) {
		font-family: var(--font-mono, monospace);
		font-size: 0.92em;
		padding: 0 3px;
		border-radius: var(--cq-r);
		background: var(--bg-hover, rgba(127, 127, 127, 0.15));
	}
</style>

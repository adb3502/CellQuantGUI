<!--
  The figure legend for a bundled micrograph: what it shows, one line per channel in that
  channel's own colour, how many cells Cellpose outlined, and the credit with its licence.
-->
<script lang="ts">
	import { artImage } from './catalog';

	let {
		id,
		counts = true,
		compact = false,
		class: klass = ''
	}: { id: string; counts?: boolean; compact?: boolean; class?: string } = $props();

	const art = $derived(artImage(id));
</script>

<div class="caption {klass}" class:compact>
	<p class="title">{art.title}</p>
	<dl class="channels">
		{#each art.channels as c (c.structure)}
			<div class="ch">
				<dt><span class="swatch" style:background={c.colour} aria-hidden="true"></span>{c.structure}</dt>
				<dd>{c.stain}</dd>
			</div>
		{/each}
	</dl>
	{#if counts}
		<p class="counts">
			Outlines: Cellpose (cpsam) found {art.cells} cells{#if art.nuclei > 0}, {art.nuclei} with a nucleus{/if}.
		</p>
	{/if}
	<p class="credit">
		{art.author}. {art.licence}{#if art.notes}. {art.notes}{/if}
	</p>
</div>

<style>
	.caption {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s3);
		color: var(--cq-muted);
		font-size: var(--cq-fs-base);
		line-height: 1.45;
		user-select: text;
	}
	.title {
		color: var(--cq-ink);
		font-weight: 600;
	}
	.channels {
		display: grid;
		gap: 1px;
		margin: 0;
	}
	.ch {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr);
		gap: var(--cq-s4);
		padding: 2px 0;
		border-top: 1px solid var(--cq-line-2);
	}
	.ch:last-child {
		border-bottom: 1px solid var(--cq-line-2);
	}
	dt {
		display: flex;
		align-items: center;
		gap: var(--cq-s3);
		color: var(--cq-ink);
	}
	dd {
		margin: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.swatch {
		width: 8px;
		height: 8px;
		flex: none;
	}
	.credit {
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-xs);
	}
	.compact {
		gap: var(--cq-s2);
	}
	.compact .counts {
		display: none;
	}
</style>

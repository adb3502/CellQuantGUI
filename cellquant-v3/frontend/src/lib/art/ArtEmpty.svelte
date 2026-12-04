<!--
  An empty workspace (nothing open yet, nothing measured yet) as a figure plate: a micrograph
  showing what this step does, and beside it what to do now. The motif plays once on arrival
  and is never repeated while the person stays. In a narrow panel the plate goes on top.
-->
<script lang="ts">
	import type { Snippet } from 'svelte';
	import CellPlate from './CellPlate.svelte';
	import PlateCaption from './PlateCaption.svelte';

	type Motif = 'static' | 'trace' | 'light' | 'merge' | 'focus' | 'none';

	let {
		id,
		motif = 'static',
		title,
		body,
		note,
		children,
		'data-testid': testid
	}: {
		id: string;
		motif?: Motif;
		title: string;
		body?: string;
		/** A small line under the actions (where sample data comes from, say). */
		note?: string;
		/** The actions (one primary). */
		children?: Snippet;
		'data-testid'?: string;
	} = $props();
</script>

<section class="art-empty" data-testid={testid}>
	<div class="grid">
	<CellPlate {id} {motif} class="art-empty-plate" />
	<div class="column">
		<h2>{title}</h2>
		{#if body}<p class="body">{body}</p>{/if}
		{#if children}<div class="actions">{@render children()}</div>{/if}
		{#if note}<p class="note">{note}</p>{/if}
		<PlateCaption {id} compact class="art-empty-caption" />
	</div>
	</div>
</section>

<style>
	.art-empty {
		container-type: size;
		flex: 1;
		min-height: 0;
		height: 100%;
		background: #000;
	}
	.grid {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(260px, 320px);
		height: 100%;
	}
	.art-empty :global(.art-empty-plate) {
		min-height: 0;
		height: 100%;
	}
	.column {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s5);
		min-height: 0;
		overflow: auto;
		padding: var(--cq-s8);
		background: var(--cq-p1);
		border-left: 1px solid var(--cq-line);
	}
	h2 {
		margin: 0;
		color: var(--cq-ink);
		font-size: var(--cq-fs-xl);
		font-weight: 600;
		line-height: 1.25;
	}
	.body {
		margin: 0;
		max-width: 40ch;
		color: var(--cq-muted);
		line-height: 1.5;
		user-select: text;
	}
	.actions {
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: var(--cq-s4);
		padding-bottom: var(--cq-s5);
	}
	.note {
		margin: 0;
		max-width: 40ch;
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-base);
		line-height: 1.45;
	}
	.column :global(.art-empty-caption) {
		margin-top: auto;
		padding-top: var(--cq-s6);
		border-top: 1px solid var(--cq-line);
	}

	/* Narrow panels: plate on top, text below. */
	@container (max-width: 620px) {
		.grid {
			grid-template-columns: minmax(0, 1fr);
			grid-template-rows: minmax(120px, 1fr) auto;
		}
		.column {
			border-left: 0;
			border-top: 1px solid var(--cq-line);
			padding: var(--cq-s7);
		}
	}
</style>

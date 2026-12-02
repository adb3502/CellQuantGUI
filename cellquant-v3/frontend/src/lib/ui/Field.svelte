<script lang="ts">
	import type { Snippet } from 'svelte';
	import ExplainButton from './ExplainButton.svelte';
	import type { ExplainTarget } from './seams';

	let {
		label,
		id,
		explain,
		error = null,
		children,
		class: klass = '',
		'data-testid': testid
	}: {
		label?: string;
		/** The id of the control inside, so the label points at it. */
		id?: string;
		explain?: ExplainTarget;
		error?: string | null;
		children: Snippet;
		class?: string;
		'data-testid'?: string;
	} = $props();
</script>

<div class="cq-field {klass}" data-testid={testid}>
	{#if label}<label class="cq-field-label" for={id}>{label}</label>{/if}
	<div class="cq-field-control">
		{@render children()}
		{#if explain}<ExplainButton target={explain} />{/if}
	</div>
	{#if error}<span class="cq-field-error" role="alert">{error}</span>{/if}
</div>

<style>
	.cq-field {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 2px 6px;
		min-height: var(--cq-h-control);
	}
	.cq-field-label {
		color: var(--cq-muted);
		user-select: none;
		white-space: nowrap;
	}
	.cq-field-control {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		min-width: 0;
	}
	.cq-field-error {
		flex-basis: 100%;
		color: var(--cq-bad);
		font-size: var(--cq-fs-xs);
	}
</style>

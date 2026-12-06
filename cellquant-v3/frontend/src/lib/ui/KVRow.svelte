<script lang="ts">
	import type { Snippet } from 'svelte';
	import ExplainButton from './ExplainButton.svelte';
	import type { ExplainTarget } from './seams';

	let {
		key,
		mono = false,
		explain,
		children,
		class: klass = '',
		'data-testid': testid
	}: {
		key: string;
		/** Numbers: the mono face at 10.5 px. */
		mono?: boolean;
		explain?: ExplainTarget;
		/** The value, or a field. */
		children: Snippet;
		class?: string;
		'data-testid'?: string;
	} = $props();
</script>

<div class="cq-kv-row {klass}" data-testid={testid}>
	<dt>{key}</dt>
	<dd class:mono>
		<span class="value">{@render children()}</span>{#if explain}<ExplainButton target={explain} />{/if}
	</dd>
</div>

<style>
	.cq-kv-row {
		display: grid;
		grid-template-columns: 108px minmax(0, 1fr);
		min-height: var(--cq-h-kv);
		border-bottom: 1px solid var(--cq-line-2);
	}
	dt,
	dd {
		display: flex;
		align-items: center;
		gap: 4px;
		min-width: 0;
		margin: 0;
		padding: 0 8px;
	}
	dt {
		color: var(--cq-muted);
		user-select: none;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	dd {
		color: var(--cq-ink);
	}
	.value {
		min-width: 0;
		flex: 1;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.mono {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}
</style>

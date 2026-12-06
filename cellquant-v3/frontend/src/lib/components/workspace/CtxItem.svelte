<script lang="ts">
	/**
	 * One labelled group in a workspace's context bar ("Condition [▾]"), as in the mockup:
	 * a muted label, then its controls. `fold` lets the shell move it into "More" when the bar
	 * is too narrow; the primary action never folds.
	 */
	import type { Snippet } from 'svelte';

	let {
		label,
		fold = false,
		control,
		children,
		'data-testid': testid
	}: {
		label?: string;
		fold?: boolean;
		/** The knowledge-base control id of the parameter inside (the assistant's anchor). */
		control?: string;
		children: Snippet;
		'data-testid'?: string;
	} = $props();
</script>

<span class="cq-ctx-item" data-fold={fold ? '' : undefined} data-cq-control={control} data-testid={testid}>
	{#if label}<span class="cq-ctx-label">{label}</span>{/if}
	{@render children()}
</span>

<style>
	.cq-ctx-item {
		display: inline-flex;
		align-items: center;
		gap: var(--cq-s3);
		flex: none;
		min-width: 0;
	}
	.cq-ctx-label {
		color: var(--cq-faint-aa);
		user-select: none;
		white-space: nowrap;
	}
</style>

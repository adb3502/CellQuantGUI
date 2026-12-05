<script lang="ts">
	import type { Snippet } from 'svelte';

	// The in-panel 28 px bar: stale results, read-only, recovered edits.
	let {
		tone,
		children,
		action,
		class: klass = '',
		'data-testid': testid
	}: {
		tone: 'warn' | 'bad' | 'info';
		children: Snippet;
		/** At most one action, right-aligned. */
		action?: Snippet;
		class?: string;
		'data-testid'?: string;
	} = $props();
</script>

<div class="cq-banner {tone} {klass}" role="status" data-testid={testid}>
	<span class="dot" aria-hidden="true"></span>
	<span class="text">{@render children()}</span>
	{#if action}<span class="action">{@render action()}</span>{/if}
</div>

<style>
	.cq-banner {
		display: flex;
		align-items: center;
		gap: 8px;
		min-height: var(--cq-h-banner);
		padding: 0 8px;
		border-bottom: 1px solid var(--cq-gutter);
		color: var(--cq-ink);
		flex: none;
	}
	.warn {
		background: var(--cq-warn-banner);
	}
	.bad {
		background: var(--cq-bad-soft);
	}
	.info {
		background: var(--cq-sel-soft);
	}
	.dot {
		width: 6px;
		height: 6px;
		border-radius: 50%;
		flex: none;
	}
	.warn .dot {
		background: var(--cq-warn);
	}
	.bad .dot {
		background: var(--cq-bad);
	}
	.info .dot {
		background: var(--cq-sel);
	}
	.text {
		flex: 1;
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.action {
		display: inline-flex;
		gap: 6px;
		flex: none;
	}
</style>

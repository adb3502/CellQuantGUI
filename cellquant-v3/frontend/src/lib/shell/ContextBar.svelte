<script lang="ts">
	/**
	 * The workspace's own bar: the page's snippet, or the workspace name when it has none.
	 * Items a page marks `data-fold` fold, from the end, into "More" when the bar is too narrow;
	 * the More popover renders the same snippet with only the folded items showing (both copies
	 * read the same page state). The primary action never carries `data-fold`.
	 */
	import { onMount, tick } from 'svelte';
	import { MoreHorizontal } from 'lucide-svelte';
	import Popover from '$lib/ui/Popover.svelte';
	import { contextBar } from './context-bar';
	import { currentWorkspace } from './workspaces';

	let row = $state<HTMLDivElement>();
	let folded = $state(0);
	let moreOpen = $state(false);
	let pending = false;

	function foldables(root: Element): HTMLElement[] {
		return [...root.querySelectorAll<HTMLElement>('[data-fold]')];
	}

	/** Unfold everything, then fold from the end until the row fits. */
	async function measure() {
		if (!row || pending) return;
		pending = true;
		try {
			const items = foldables(row);
			for (const el of items) el.removeAttribute('data-folded');
			let n = 0;
			while (n < items.length && row.scrollWidth > row.clientWidth + 1) {
				items[items.length - 1 - n].setAttribute('data-folded', '');
				n++;
			}
			folded = n;
		} finally {
			pending = false;
		}
	}

	onMount(() => {
		if (typeof ResizeObserver === 'undefined' || !row) return;
		const ro = new ResizeObserver(() => void measure());
		ro.observe(row);
		const mo = new MutationObserver(() => void measure());
		mo.observe(row, { childList: true, subtree: true });
		return () => {
			ro.disconnect();
			mo.disconnect();
		};
	});

	// A new page's snippet: measure again once it has rendered.
	$effect(() => {
		void $contextBar;
		tick().then(measure);
	});

	function showOnlyFolded(node: HTMLElement) {
		const items = foldables(node);
		const from = items.length - folded;
		items.forEach((el, i) => (el.style.display = i >= from ? '' : 'none'));
		for (const child of node.querySelectorAll<HTMLElement>(':scope > *'))
			if (!child.matches('[data-fold]') && !child.querySelector('[data-fold]')) child.style.display = 'none';
	}
</script>

<div class="cq-contextbar cq-chrome" data-region="context" role="toolbar" aria-label="{$currentWorkspace?.label ?? 'Workspace'} tools">
	<div class="row" bind:this={row}>
		{#if $contextBar}
			{@render $contextBar()}
		{:else}
			<span class="name">{$currentWorkspace?.label ?? ''}</span>
		{/if}
	</div>
	{#if folded > 0 && $contextBar}
		<Popover bind:open={moreOpen} label="More tools" data-testid="context-more">
			{#snippet trigger()}<MoreHorizontal size={13} aria-hidden="true" /> More{/snippet}
			<div class="more-list" use:showOnlyFolded>
				{@render $contextBar()}
			</div>
		</Popover>
	{/if}
</div>

<style>
	.cq-contextbar {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
		height: var(--cq-h-context);
		padding: 0 var(--cq-s5);
		background: var(--cq-p1);
		border-bottom: 1px solid var(--cq-gutter);
		color: var(--cq-muted);
		min-width: 0;
	}
	.row {
		flex: 1;
		min-width: 0;
		display: flex;
		align-items: center;
		gap: var(--cq-s5);
		overflow: hidden;
		white-space: nowrap;
	}
	.row :global([data-folded]) {
		display: none !important;
	}
	.name {
		color: var(--cq-muted);
	}
	.more-list {
		display: flex;
		flex-direction: column;
		align-items: stretch;
		gap: var(--cq-s3);
		padding: var(--cq-s4);
		max-width: 360px;
	}
	.cq-contextbar :global(.cq-popover-trigger) {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		height: var(--cq-h-control);
		padding: 0 8px;
		border: 0;
		border-radius: var(--cq-r-sm);
		background: var(--cq-p3);
		color: var(--cq-ink);
		flex: none;
	}
</style>

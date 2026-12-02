<script lang="ts">
	import type { Snippet } from 'svelte';
	import { provideGroup } from './dock-group.svelte';

	let {
		id,
		direction = 'row',
		forceCollapsed = [],
		onexpandrequest,
		children,
		class: klass = '',
		'data-testid': testid
	}: {
		/** The workspace (top level) or this stack's name: sizes persist under layout.{id}. */
		id: string;
		/** Read once: a Dock's id and direction are fixed for its life. */
		direction?: 'row' | 'column';
		/**
		 * Columns the shell collapses for the window size (spec 8.1, below 1100 px). They show
		 * collapsed without changing what the person saved; lifting it brings their layout back.
		 */
		forceCollapsed?: readonly string[];
		/** The person tried to expand a column in forceCollapsed (e.g. open it as an overlay). */
		onexpandrequest?: (id: string) => void;
		/** DockColumns (row) or Panels (column), in order; exactly one should fill. */
		children: Snippet;
		class?: string;
		'data-testid'?: string;
	} = $props();

	// svelte-ignore state_referenced_locally
	const group = provideGroup(id, direction);
	let root: HTMLElement;

	$effect(() => group.connect());
	$effect.pre(() => {
		group.forced = new Set(forceCollapsed);
		group.onexpandrequest = onexpandrequest;
	});

	$effect(() => {
		group.root = root;
		if (typeof ResizeObserver === 'undefined') return;
		const read = () => {
			const n = direction === 'row' ? root.clientWidth : root.clientHeight;
			if (n > 0) group.measured = n;
		};
		read();
		const ro = new ResizeObserver(read);
		ro.observe(root);
		return () => ro.disconnect();
	});
</script>

<!-- Items sit on the gutter colour with a 1 px gap: the gap is the line between panels (spec §7.3). -->
<div bind:this={root} class="cq-dock {direction} {klass}" style={group.vars} data-dock={group.key} data-testid={testid}>
	{@render children()}
</div>

<style>
	.cq-dock {
		display: flex;
		gap: 1px;
		width: 100%;
		height: 100%;
		min-width: 0;
		min-height: 0;
		background: var(--cq-gutter);
		overflow: hidden;
	}
	.row {
		flex-direction: row;
	}
	.column {
		flex-direction: column;
	}
</style>

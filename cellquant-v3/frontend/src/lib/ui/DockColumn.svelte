<script lang="ts">
	import { onDestroy, tick, type Snippet } from 'svelte';
	import { ChevronLeft, ChevronRight } from 'lucide-svelte';
	import Splitter from './Splitter.svelte';
	import { endGroup, groupOf, sizeVar } from './dock-group.svelte';

	let {
		id,
		size = 260,
		fill = false,
		min = 180,
		max,
		collapsible = false,
		label,
		children,
		class: klass = '',
		'data-testid': testid
	}: {
		id: string;
		/** Default width in CSS px (ignored for the fill column). */
		size?: number;
		/** Takes the rest of the row: the canvas or the main table. Never under 200 px. */
		fill?: boolean;
		min?: number;
		max?: number;
		collapsible?: boolean;
		/** Names the column's splitter ("Resize {label}") and its expand button. */
		label: string;
		children: Snippet;
		class?: string;
		'data-testid'?: string;
	} = $props();

	const group = groupOf();
	endGroup();
	// svelte-ignore state_referenced_locally
	if (group) onDestroy(group.register({ id, label, size: fill ? 'fill' : size, min: fill ? 0 : min, max, collapsible }));

	const collapsed = $derived(group?.isCollapsed(id) ?? false);
	const side = $derived(group?.side(id) ?? 'before');
	let el: HTMLElement;

	// The control that was used disappears (the expand strip) or becomes inert (the splitter):
	// keep keyboard focus in the column (review I-5).
	async function toggle() {
		if (!group) return;
		const was = collapsed;
		group.toggle(id);
		await tick();
		// The column may have been unmounted during the tick (re-review N-1).
		if (!el?.isConnected || collapsed === was) return; // gone, or the shell kept it collapsed
		const target = collapsed
			? el.querySelector<HTMLElement>('.cq-dock-expand')
			: el.querySelector<HTMLElement>(':scope > [role=separator]');
		target?.focus({ preventScroll: true });
	}
</script>

<div
	bind:this={el}
	class="cq-dock-item cq-dock-column {klass}"
	class:fill
	class:collapsed
	style={fill || !group ? undefined : `flex: 0 0 var(${sizeVar(id)}, ${size}px)`}
	data-dock-item={id}
	data-testid={testid}
>
	{#if collapsed}
		<button
			type="button"
			class="cq-dock-expand"
			aria-label="Expand {label}"
			aria-expanded="false"
			onclick={toggle}
		>
			{#if side === 'before'}<ChevronRight size={13} aria-hidden="true" />{:else}<ChevronLeft size={13} aria-hidden="true" />{/if}
		</button>
	{/if}
	<div class="cq-dock-content" hidden={collapsed}>{@render children()}</div>
	{#if group && !fill}
		<Splitter
			class="cq-split-{side}"
			orientation="vertical"
			label="Resize {label}"
			value={group.expandedSize(id)}
			min={min}
			max={group.maxFor(id)}
			invert={side === 'after'}
			disabled={collapsed}
			onchange={(v) => group.preview(id, v)}
			oncommit={(v) => group.commit(id, v)}
			ontoggle={collapsible ? toggle : undefined}
			onreset={() => group.reset(id)}
		/>
	{/if}
</div>

<style>
	/* contain: size layout — the column's size comes from the dock, never from its content, so a
	   drag re-lays out only the columns' boxes; no paint containment, so the splitter can sit
	   over the gutter. */
	.cq-dock-column {
		position: relative;
		display: flex;
		flex-direction: column;
		min-width: 0;
		min-height: 0;
		background: var(--cq-p1);
		contain: size layout;
	}
	.fill {
		flex: 1 1 0;
	}
	/* A side column's splitter hangs 3 px over its neighbour: paint side columns above the fill
	   column so the whole 5 px hit area is the splitter's (contain makes each column its own
	   stacking context, so the splitter's own z-index cannot lift it out). */
	.cq-dock-column:not(.fill) {
		z-index: 1;
	}
	.cq-dock-content {
		display: flex;
		flex-direction: column;
		flex: 1;
		min-width: 0;
		min-height: 0;
		overflow: hidden;
	}
	.cq-dock-content[hidden] {
		display: none;
	}
	.cq-dock-expand {
		display: grid;
		place-items: center;
		width: 100%;
		height: var(--cq-h-panel-head);
		padding: 0;
		border: 0;
		background: var(--cq-p2);
		color: var(--cq-muted);
		cursor: default;
	}
	.cq-dock-expand:hover {
		color: var(--cq-ink);
	}
	.cq-dock-column :global(.cq-split-before) {
		right: -3px;
	}
	.cq-dock-column :global(.cq-split-after) {
		left: -3px;
	}
</style>

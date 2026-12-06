<script lang="ts">
	import { onDestroy, type Snippet } from 'svelte';
	import { ChevronDown, ChevronRight } from 'lucide-svelte';
	import Splitter from './Splitter.svelte';
	import { dockPath, endGroup, groupOf, sizeVar } from './dock-group.svelte';
	import { persisted } from './seams';

	let {
		id,
		title,
		meta,
		actions,
		collapsible = false,
		size = 200,
		min = 80,
		max,
		fill = false,
		children,
		class: klass = '',
		'data-testid': testid
	}: {
		id: string;
		title: string;
		/** Right-aligned in the header: a count, a zoom level. */
		meta?: string | Snippet;
		/** Small header buttons. */
		actions?: Snippet;
		collapsible?: boolean;
		/** In a DockStack: default height in CSS px. */
		size?: number;
		min?: number;
		max?: number;
		/** In a DockStack: takes the rest of the column. */
		fill?: boolean;
		children: Snippet;
		class?: string;
		'data-testid'?: string;
	} = $props();

	const uid = $props.id();
	const titleId = `${uid}-title`;
	const bodyId = `${uid}-body`;

	const group = groupOf();
	const path = dockPath();
	endGroup();
	// svelte-ignore state_referenced_locally
	if (group) onDestroy(group.register({ id, label: title, size: fill ? 'fill' : size, min: fill ? 0 : min, max, collapsible }));

	// A panel outside a stack but inside a workspace's dock remembers its collapsed state under
	// that workspace (layout.{workspace}.panel.{id}, cleared with the workspace's layout). With no
	// workspace around it, it collapses for the session only (review I-3).
	// svelte-ignore state_referenced_locally
	const own =
		!group && path
			? persisted<boolean>(`layout.${path}.panel.${id}`, false, { validate: (v): v is boolean => typeof v === 'boolean' })
			: null;
	let sessionCollapsed = $state(false);

	const collapsed = $derived(collapsible && (group ? group.isCollapsed(id) : own ? $own === true : sessionCollapsed));

	function toggle() {
		if (!collapsible) return;
		if (group) group.toggle(id);
		else if (own) own.update((c) => !c);
		else sessionCollapsed = !sessionCollapsed;
	}

	function onheaddblclick(e: MouseEvent) {
		// Not when the double-click was on one of the header's own buttons.
		if ((e.target as Element).closest('button, input, select, a')) return;
		toggle();
	}

	const side = $derived(group?.side(id) ?? 'before');
</script>

<section
	class="cq-panel {klass}"
	class:fill={fill || !group}
	class:collapsed
	class:stacked={!!group}
	aria-labelledby={titleId}
	data-region="panel"
	data-dock-item={id}
	style={group && !fill ? `flex: 0 0 var(${sizeVar(id)}, ${size}px)` : undefined}
	data-testid={testid}
>
	<!-- svelte-ignore a11y_no_static_element_interactions -->
	<header class="cq-panel-head cq-chrome" ondblclick={onheaddblclick}>
		{#if collapsible}
			<button
				type="button"
				class="chevron"
				aria-expanded={!collapsed}
				aria-controls={bodyId}
				aria-label="{collapsed ? 'Expand' : 'Collapse'} {title}"
				onclick={toggle}
			>
				{#if collapsed}<ChevronRight size={12} aria-hidden="true" />{:else}<ChevronDown size={12} aria-hidden="true" />{/if}
			</button>
		{/if}
		<h2 class="title" id={titleId}>{title}</h2>
		{#if meta}
			<span class="meta">{#if typeof meta === 'string'}{meta}{:else}{@render meta()}{/if}</span>
		{/if}
		{#if actions}<span class="actions">{@render actions()}</span>{/if}
	</header>
	<!-- The body has a definite size (flex: 1; min-height: 0), so a VirtualTable inside can measure it. -->
	<div class="cq-panel-body" id={bodyId} hidden={collapsed}>{@render children()}</div>
	{#if group && !fill}
		<Splitter
			class="cq-split-{side}"
			orientation="horizontal"
			label="Resize {title}"
			value={group.expandedSize(id)}
			{min}
			max={group.maxFor(id)}
			invert={side === 'after'}
			disabled={collapsed}
			onchange={(v) => group.preview(id, v)}
			oncommit={(v) => group.commit(id, v)}
			ontoggle={collapsible ? toggle : undefined}
			onreset={() => group.reset(id)}
		/>
	{/if}
</section>

<style>
	.cq-panel {
		position: relative;
		display: flex;
		flex-direction: column;
		min-width: 0;
		min-height: 0;
		background: var(--cq-p1);
	}
	.fill {
		flex: 1 1 0;
	}
	.stacked {
		contain: size layout;
	}
	/* As in DockColumn: a sized panel's splitter overhangs the next panel; keep it on top. */
	.stacked:not(.fill) {
		z-index: 1;
	}
	.collapsed.fill {
		flex: 0 0 var(--cq-h-panel-head);
	}
	.cq-panel-head {
		display: flex;
		align-items: center;
		gap: 6px;
		height: var(--cq-h-panel-head);
		padding: 0 8px;
		flex: none;
		background: var(--cq-p2);
		border-bottom: 1px solid var(--cq-gutter);
		color: var(--cq-ink);
	}
	.chevron {
		display: inline-grid;
		place-items: center;
		width: 16px;
		height: 16px;
		margin-left: -4px;
		padding: 0;
		border: 0;
		border-radius: var(--cq-r-xs);
		background: transparent;
		color: var(--cq-muted);
		cursor: default;
	}
	.chevron:hover {
		color: var(--cq-ink);
	}
	.title {
		margin: 0;
		font-size: var(--cq-fs-base);
		font-weight: 600;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.meta {
		margin-left: auto;
		color: var(--cq-faint-aa);
		font-weight: 400;
		white-space: nowrap;
	}
	.actions {
		display: inline-flex;
		align-items: center;
		gap: 2px;
	}
	.meta + .actions {
		margin-left: 6px;
	}
	.title + .actions {
		margin-left: auto;
	}
	.cq-panel-body {
		position: relative;
		display: flex;
		flex-direction: column;
		flex: 1;
		min-width: 0;
		min-height: 0;
		overflow: hidden;
	}
	.cq-panel-body[hidden] {
		display: none;
	}
	.cq-panel :global(.cq-split-before) {
		bottom: -3px;
	}
	.cq-panel :global(.cq-split-after) {
		top: -3px;
	}
</style>

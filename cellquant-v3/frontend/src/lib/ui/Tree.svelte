<script lang="ts">
	import { ChevronRight } from 'lucide-svelte';
	import { flatten, type TreeNode } from './tree';
	import { visibleRange } from './virtual';
	import { measureHeight, scrollRowIntoView } from './viewport';

	let {
		nodes,
		expanded,
		selected,
		label,
		rowHeight = 20,
		ontoggle,
		onselect,
		class: klass = '',
		'data-testid': testid
	}: {
		nodes: TreeNode[];
		expanded: ReadonlySet<string>;
		selected: string | null;
		label: string;
		rowHeight?: number;
		ontoggle: (id: string) => void;
		onselect: (id: string) => void;
		class?: string;
		'data-testid'?: string;
	} = $props();

	const uid = $props.id();
	let scroller: HTMLElement;
	let scrollTop = $state(0);
	let measured = $state(0);
	const viewport = $derived(measured || 600);

	const rows = $derived(flatten(nodes, expanded));
	const range = $derived(visibleRange(scrollTop, viewport, rowHeight, rows.length));
	const selectedIndex = $derived(selected === null ? -1 : rows.findIndex((r) => r.node.id === selected));
	const itemId = (id: string) => `${uid}-${id.replace(/[^\w-]/g, '_')}`;

	$effect(() => measureHeight(scroller, (h) => (measured = h)));

	function go(index: number) {
		if (rows.length === 0) return;
		const i = Math.max(0, Math.min(rows.length - 1, index));
		scrollTop = scrollRowIntoView(scroller, i, rowHeight, viewport);
		onselect(rows[i].node.id);
	}

	function onkeydown(e: KeyboardEvent) {
		if (e.ctrlKey || e.altKey || e.metaKey) return;
		const cur = selectedIndex;
		const row = rows[cur];
		const page = Math.max(1, Math.floor(viewport / rowHeight) - 1);
		switch (e.key) {
			case 'ArrowDown':
				go(cur < 0 ? 0 : cur + 1);
				break;
			case 'ArrowUp':
				go(cur < 0 ? 0 : cur - 1);
				break;
			case 'PageDown':
				go(cur + page);
				break;
			case 'PageUp':
				go(cur - page);
				break;
			case 'Home':
				go(0);
				break;
			case 'End':
				go(rows.length - 1);
				break;
			case 'ArrowRight':
				if (!row) go(0);
				else if (row.hasChildren && !row.expanded) ontoggle(row.node.id);
				else if (row.expanded) go(cur + 1);
				break;
			case 'ArrowLeft':
				if (!row) break;
				if (row.expanded) ontoggle(row.node.id);
				else if (row.parentId !== null) go(rows.findIndex((r) => r.node.id === row.parentId));
				break;
			case 'Enter':
			case ' ':
				if (row?.hasChildren) ontoggle(row.node.id);
				break;
			default:
				return;
		}
		e.preventDefault();
	}
</script>

<div
	bind:this={scroller}
	class="cq-tree {klass}"
	role="tree"
	aria-label={label}
	tabindex="0"
	aria-activedescendant={selectedIndex >= range.start && selectedIndex < range.end ? itemId(rows[selectedIndex].node.id) : undefined}
	data-testid={testid}
	{onkeydown}
	onscroll={() => (scrollTop = scroller.scrollTop)}
>
	<div class="cq-tree-rows" style:padding-top="{range.padTop}px" style:padding-bottom="{range.padBottom}px">
		{#each rows.slice(range.start, range.end) as r (r.node.id)}
			{@const I = r.node.icon}
			<!-- svelte-ignore a11y_click_events_have_key_events -->
			<div
				id={itemId(r.node.id)}
				role="treeitem"
				tabindex="-1"
				class="item"
				class:muted={r.node.muted}
				class:selected={r.node.id === selected}
				aria-level={r.level}
				aria-expanded={r.hasChildren ? r.expanded : undefined}
				aria-selected={r.node.id === selected}
				aria-setsize={r.setsize}
				aria-posinset={r.posinset}
				style:height="{rowHeight}px"
				style:padding-left="{4 + (r.level - 1) * 12}px"
				onclick={() => onselect(r.node.id)}
			>
				<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
				<span
					class="twisty"
					class:open={r.expanded}
					aria-hidden="true"
					onclick={(e) => {
						if (!r.hasChildren) return;
						e.stopPropagation();
						ontoggle(r.node.id);
					}}
				>
					{#if r.hasChildren}<ChevronRight size={11} />{/if}
				</span>
				{#if I}<I size={12} aria-hidden="true" />{/if}
				<span class="label">{r.node.label}</span>
				{#if r.node.meta}<span class="meta">{r.node.meta}</span>{/if}
			</div>
		{/each}
	</div>
</div>

<style>
	.cq-tree {
		height: 100%;
		overflow: auto;
		background: var(--cq-p1);
		user-select: none;
		cursor: default;
		outline-offset: -2px;
	}
	.item {
		display: flex;
		align-items: center;
		gap: 4px;
		padding-right: 8px;
		color: var(--cq-ink);
		white-space: nowrap;
	}
	.item.muted {
		color: var(--cq-faint-aa);
		text-decoration: line-through;
	}
	.item.selected {
		background: var(--cq-sel-soft);
	}
	.cq-tree:focus-visible .item.selected {
		box-shadow: inset 0 0 0 1px var(--cq-sel);
	}
	.twisty {
		display: inline-grid;
		place-items: center;
		width: 12px;
		height: 12px;
		flex: none;
		color: var(--cq-muted);
	}
	.twisty.open {
		transform: rotate(90deg);
	}
	.label {
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.meta {
		margin-left: auto;
		padding-left: 8px;
		color: var(--cq-faint-aa);
		font: var(--cq-fs-mono) / 1 var(--cq-font-mono);
	}
</style>

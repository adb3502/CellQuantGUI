<script lang="ts" module>
	import type { TagTone } from './Tag.svelte';
	import type { ExplainTarget } from './seams';
	import type { Row } from './sources';

	export interface Column {
		id: string;
		label: string;
		width: number;
		minWidth?: number;
		align?: 'left' | 'right';
		mono?: boolean;
		format?: (v: unknown, row: Row) => string;
		/** A flag cell: a tag with its word, or nothing. */
		tag?: (v: unknown) => { tone: TagTone; text: string } | null;
		explain?: ExplainTarget;
	}

	export type SortState = { col: string; desc: boolean };

	/** The most rows Ctrl+C copies at once. */
	export const MAX_COPY_ROWS = 10_000;
	const MIN_WIDTH = 40;
	const HEADER_HEIGHT = 22;
</script>

<script lang="ts">
	import type { Snippet } from 'svelte';
	import { ArrowDown, ArrowUp } from 'lucide-svelte';
	import Tag from './Tag.svelte';
	import ExplainButton from './ExplainButton.svelte';
	import { persisted } from './seams';
	import type { RowSource } from './sources';
	import type { MenuItem } from './menu';
	import ContextMenu from './ContextMenu.svelte';
	import { visibleRange } from './virtual';
	import { measureHeight, scrollRowIntoView } from './viewport';
	import { showToast } from '$stores/toast';

	let {
		id,
		columns,
		source,
		rowHeight = 21,
		label,
		sort = null,
		onsort,
		filterRow,
		selection,
		onselect,
		onactivate,
		rowMenu,
		empty,
		class: klass = '',
		'data-testid': testid
	}: {
		/** Names the persisted column widths: table.{id}.columns. */
		id: string;
		columns: Column[];
		source: RowSource;
		rowHeight?: number;
		label: string;
		sort?: SortState | null;
		onsort?: (s: SortState | null) => void;
		/** A 22 px row under the header (filters): one role="gridcell" element per column. */
		filterRow?: Snippet;
		selection?: ReadonlySet<number>;
		onselect?: (sel: Set<number>, active: number) => void;
		onactivate?: (i: number) => void;
		/** Right-click (or the Menu key) on a row: that row's menu. Right-clicking an unselected row selects it first. */
		rowMenu?: (i: number) => MenuItem[];
		empty?: Snippet;
		class?: string;
		'data-testid'?: string;
	} = $props();

	const uid = $props.id();

	// ── data ───────────────────────────────────────────────────────
	const countStore = $derived(source.count);
	const versionStore = $derived(source.version);
	const loadedStore = $derived(source.loaded);
	const count = $derived($countStore);

	// ── viewport and window ────────────────────────────────────────
	let grid: HTMLElement;
	let scrollTop = $state(0);
	let measured = $state(0);
	const viewport = $derived(measured || 600);
	const headerHeight = $derived(HEADER_HEIGHT * (filterRow ? 2 : 1));
	const range = $derived(visibleRange(scrollTop, viewport - headerHeight, rowHeight, count));

	$effect(() => measureHeight(grid, (h) => (measured = h)));
	$effect(() => source.ensure(range.start, range.end));

	const shown = $derived.by(() => {
		void $loadedStore; // re-read rows whenever a page lands
		const out: { i: number; row: Row | undefined }[] = [];
		for (let i = range.start; i < range.end; i++) out.push({ i, row: source.get(i) });
		return out;
	});

	// ── columns ────────────────────────────────────────────────────
	const isWidths = (v: unknown): v is Record<string, number> => typeof v === 'object' && v !== null && !Array.isArray(v);
	// svelte-ignore state_referenced_locally
	const savedWidths = persisted<Record<string, number>>(`table.${id}.columns`, {}, { scope: 'login', validate: isWidths });
	let dragWidths = $state<Record<string, number>>({});

	function widthOf(c: Column): number {
		const min = c.minWidth ?? MIN_WIDTH;
		const saved = $savedWidths[c.id];
		const w = dragWidths[c.id] ?? (typeof saved === 'number' && Number.isFinite(saved) ? saved : c.width);
		return Math.max(min, Math.round(w));
	}
	const widths = $derived(columns.map(widthOf));
	const template = $derived(widths.map((w) => `${w}px`).join(' '));
	const totalWidth = $derived(widths.reduce((a, b) => a + b, 0));

	function commitWidth(c: Column, w: number) {
		const width = Math.max(c.minWidth ?? MIN_WIDTH, Math.round(w));
		savedWidths.update((s) => {
			const next: Record<string, number> = {};
			for (const [k, v] of Object.entries(s)) if (typeof v === 'number') next[k] = v;
			next[c.id] = width;
			return next;
		});
		delete dragWidths[c.id];
	}

	let drag: { col: Column; startX: number; startW: number } | null = null;
	function onResizeDown(e: PointerEvent, c: Column, i: number) {
		if (e.button !== 0) return;
		e.preventDefault();
		e.stopPropagation();
		(e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
		drag = { col: c, startX: e.clientX, startW: widths[i] };
	}
	function onResizeMove(e: PointerEvent) {
		if (!drag) return;
		dragWidths[drag.col.id] = Math.max(drag.col.minWidth ?? MIN_WIDTH, drag.startW + e.clientX - drag.startX);
	}
	function onResizeUp(e: PointerEvent) {
		if (!drag) return;
		commitWidth(drag.col, drag.startW + e.clientX - drag.startX);
		drag = null;
	}
	function onResizeKey(e: KeyboardEvent, c: Column, i: number) {
		const step = e.shiftKey ? 50 : 10;
		if (e.key === 'ArrowRight') commitWidth(c, widths[i] + step);
		else if (e.key === 'ArrowLeft') commitWidth(c, widths[i] - step);
		else return;
		e.preventDefault();
		e.stopPropagation();
	}

	function nextSort(col: string): SortState | null {
		if (!sort || sort.col !== col) return { col, desc: false };
		return sort.desc ? null : { col, desc: true };
	}

	// ── selection and keyboard ─────────────────────────────────────
	let internal = $state<Set<number>>(new Set());
	let active = $state(-1);
	let anchor = -1;
	const selected = $derived(selection ?? internal);

	function emit(sel: Set<number>, act: number) {
		internal = sel;
		active = act;
		onselect?.(sel, act);
	}

	function moveTo(index: number, extend: boolean) {
		if (count === 0) return;
		const i = Math.max(0, Math.min(count - 1, index));
		if (extend && anchor >= 0) {
			const sel = new Set<number>();
			for (let k = Math.min(anchor, i); k <= Math.max(anchor, i); k++) sel.add(k);
			emit(sel, i);
		} else {
			anchor = i;
			emit(new Set([i]), i);
		}
		scrollTop = scrollRowIntoView(grid, i, rowHeight, viewport, headerHeight);
	}

	function cellText(c: Column, row: Row): string {
		const v = row[c.id];
		if (v === null || v === undefined) return '';
		return String(v).replace(/[\t\r\n]+/g, ' ');
	}

	async function copySelection() {
		const indices = [...selected].sort((a, b) => a - b);
		if (indices.length === 0) return;
		const take = indices.slice(0, MAX_COPY_ROWS);
		const lines = [columns.map((c) => c.label).join('\t')];
		let missing = 0;
		for (const i of take) {
			const row = source.get(i);
			if (row) lines.push(columns.map((c) => cellText(c, row)).join('\t'));
			else missing++;
		}
		const fmt = (n: number) => n.toLocaleString('en-US');
		if (indices.length > MAX_COPY_ROWS) {
			showToast(`Copied the first ${fmt(MAX_COPY_ROWS)} of ${fmt(indices.length)} selected rows`, 'info');
		} else if (missing > 0) {
			showToast(`Copied ${fmt(take.length - missing)} rows; ${fmt(missing)} were still loading`, 'info');
		}
		try {
			await navigator.clipboard.writeText(lines.join('\n'));
		} catch {
			showToast('Could not copy the rows: the clipboard is not available', 'error');
		}
	}

	function onkeydown(e: KeyboardEvent) {
		if (e.target !== grid) return; // a control inside a cell or the filter row has the key
		const page = Math.max(1, Math.floor((viewport - headerHeight) / rowHeight) - 1);
		const from = active < 0 ? -1 : Math.min(active, count - 1);
		const ctrl = e.ctrlKey || e.metaKey;
		switch (e.key) {
			case 'ArrowDown':
				moveTo(from + 1, e.shiftKey);
				break;
			case 'ArrowUp':
				moveTo(from < 0 ? 0 : from - 1, e.shiftKey);
				break;
			case 'PageDown':
				moveTo(Math.max(0, from) + page, e.shiftKey);
				break;
			case 'PageUp':
				moveTo(Math.max(0, from) - page, e.shiftKey);
				break;
			case 'Home':
				moveTo(0, e.shiftKey);
				break;
			case 'End':
				moveTo(count - 1, e.shiftKey);
				break;
			case 'Enter':
				if (active >= 0) onactivate?.(active);
				break;
			case 'a':
			case 'A':
				if (!ctrl) return;
				emit(new Set(Array.from({ length: count }, (_, k) => k)), Math.max(0, active));
				break;
			case 'c':
			case 'C':
				if (!ctrl) return;
				void copySelection();
				break;
			default:
				return;
		}
		e.preventDefault();
	}

	function onRowClick(e: MouseEvent, i: number) {
		grid.focus({ preventScroll: true });
		if (e.shiftKey && anchor >= 0) {
			moveTo(i, true);
		} else if (e.ctrlKey || e.metaKey) {
			const sel = new Set(selected);
			if (sel.has(i)) sel.delete(i);
			else sel.add(i);
			anchor = i;
			emit(sel, i);
		} else {
			anchor = i;
			emit(new Set([i]), i);
		}
	}

	// The row a context menu is for: the one right-clicked, or the active row for the Menu key.
	let menuRow = -1;
	function onRowContextMenu(i: number) {
		menuRow = i;
		if (!selected.has(i)) {
			anchor = i;
			emit(new Set([i]), i);
		}
	}
	function menuItems(): MenuItem[] {
		const i = menuRow >= 0 ? menuRow : active;
		menuRow = -1;
		return rowMenu && i >= 0 && i < count ? rowMenu(i) : [];
	}

	const rowId = (i: number) => `${uid}-r${i}`;
	// The header is row 1, the filter row (if any) row 2; data rows follow.
	const firstDataRow = $derived(filterRow ? 3 : 2);
	const activeShown = $derived(active >= range.start && active < range.end);
</script>

{#snippet table()}
<div
	bind:this={grid}
	class="cq-vtable {klass}"
	role="grid"
	aria-label={label}
	aria-rowcount={count + firstDataRow - 1}
	aria-colcount={columns.length}
	aria-multiselectable="true"
	aria-activedescendant={activeShown ? rowId(active) : undefined}
	tabindex="0"
	data-testid={testid}
	style:--cq-vt-cols={template}
	style:--cq-vt-row="{rowHeight}px"
	{onkeydown}
	onscroll={() => (scrollTop = grid.scrollTop)}
>
	<div class="cq-vt-head" style:min-width="{totalWidth}px">
		<!-- svelte-ignore a11y_interactive_supports_focus -->
		<div
			class="cq-vt-row header"
			role="row"
			aria-rowindex="1"
			oncontextmenu={(e) => {
				// Headers have no menu: neither ours nor the browser's.
				e.preventDefault();
				e.stopPropagation();
			}}
		>
			{#each columns as c, ci (c.id)}
				<div
					class="th"
					class:right={c.align === 'right'}
					role="columnheader"
					aria-colindex={ci + 1}
					aria-sort={sort?.col === c.id ? (sort.desc ? 'descending' : 'ascending') : 'none'}
				>
					<button type="button" class="sort" tabindex="-1" disabled={!onsort} onclick={() => onsort?.(nextSort(c.id))}>
						<span class="th-label">{c.label}</span>
						{#if sort?.col === c.id}
							{#if sort.desc}<ArrowDown size={11} aria-hidden="true" />{:else}<ArrowUp size={11} aria-hidden="true" />{/if}
						{/if}
					</button>
					{#if c.explain}<ExplainButton target={c.explain} />{/if}
					<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
					<div
						class="resize"
						role="separator"
						aria-orientation="vertical"
						aria-label="Resize {c.label}"
						aria-valuenow={widths[ci]}
						aria-valuemin={c.minWidth ?? MIN_WIDTH}
						tabindex="0"
						onpointerdown={(e) => onResizeDown(e, c, ci)}
						onpointermove={onResizeMove}
						onpointerup={onResizeUp}
						onpointercancel={onResizeUp}
						onkeydown={(e) => onResizeKey(e, c, ci)}
					></div>
				</div>
			{/each}
		</div>
		{#if filterRow}
			<div class="cq-vt-row filter" role="row" aria-rowindex="2">{@render filterRow()}</div>
		{/if}
	</div>

	{#if count === 0 && $versionStore !== '' && empty}
		<div class="cq-vt-empty">{@render empty()}</div>
	{:else}
		<div
			class="cq-vt-body"
			role="rowgroup"
			style:min-width="{totalWidth}px"
			style:padding-top="{range.padTop}px"
			style:padding-bottom="{range.padBottom}px"
		>
			{#each shown as { i, row } (i)}
				<!-- svelte-ignore a11y_click_events_have_key_events, a11y_interactive_supports_focus -->
				<div
					id={rowId(i)}
					class="cq-vt-row"
					class:selected={selected.has(i)}
					class:active={i === active}
					role="row"
					data-row={i}
					aria-rowindex={i + firstDataRow}
					aria-selected={selected.has(i)}
					aria-busy={row ? undefined : 'true'}
					onclick={(e) => onRowClick(e, i)}
					ondblclick={() => onactivate?.(i)}
					oncontextmenu={() => onRowContextMenu(i)}
				>
					{#each columns as c (c.id)}
						<div class="td" class:right={c.align === 'right'} class:mono={c.mono} role="gridcell">
							{#if !row}
								<span class="cq-skel"></span>
							{:else if c.tag}
								{@const t = c.tag(row[c.id])}
								{#if t}<Tag tone={t.tone}>{t.text}</Tag>{/if}
							{:else}
								{c.format ? c.format(row[c.id], row) : (row[c.id] ?? '')}
							{/if}
						</div>
					{/each}
				</div>
			{/each}
		</div>
	{/if}
</div>
{/snippet}

{#if rowMenu}
	<ContextMenu items={menuItems}>{@render table()}</ContextMenu>
{:else}
	{@render table()}
{/if}

<style>
	.cq-vtable {
		position: relative;
		height: 100%;
		overflow: auto;
		background: var(--cq-p1);
		cursor: default;
		user-select: none;
		outline-offset: -2px;
		/* Scrolling a 2 M px tall list must not repaint the header. */
		contain: strict;
	}
	.cq-vt-head {
		position: sticky;
		top: 0;
		z-index: var(--cq-z-sticky);
		background: var(--cq-p1);
	}
	.cq-vt-row {
		display: grid;
		grid-template-columns: var(--cq-vt-cols);
		height: var(--cq-vt-row);
	}
	.cq-vt-row.header,
	.cq-vt-row.filter {
		height: var(--cq-h-th);
	}
	.th {
		position: relative;
		display: flex;
		align-items: center;
		min-width: 0;
		padding: 0 6px;
		border-bottom: 1px solid var(--cq-line);
		background: var(--cq-p1);
		color: var(--cq-faint-aa);
		font-weight: 500;
	}
	.th.right .sort {
		justify-content: flex-end;
	}
	.sort {
		display: flex;
		align-items: center;
		gap: 3px;
		flex: 1;
		min-width: 0;
		height: 100%;
		padding: 0;
		border: 0;
		background: none;
		color: inherit;
		font: inherit;
		cursor: default;
	}
	.sort:hover:not(:disabled) {
		color: var(--cq-ink);
	}
	.th-label {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.resize {
		position: absolute;
		top: 0;
		right: -3px;
		width: 5px;
		height: 100%;
		z-index: 1;
		cursor: col-resize;
	}
	.resize::after {
		content: '';
		position: absolute;
		top: 4px;
		bottom: 4px;
		left: 2px;
		width: 1px;
		background: var(--cq-line);
	}
	.resize:hover::after,
	.resize:focus-visible::after {
		background: var(--cq-sel);
	}
	.resize:focus-visible {
		outline-offset: -2px;
	}
	.filter {
		border-bottom: 1px solid var(--cq-line);
		align-items: center;
	}
	.td {
		display: flex;
		align-items: center;
		min-width: 0;
		padding: 0 6px;
		border-bottom: 1px solid var(--cq-line-2);
		color: var(--cq-ink);
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.right {
		justify-content: flex-end;
		text-align: right;
	}
	.mono {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}
	.cq-vt-row.selected .td {
		background: var(--cq-sel-soft);
	}
	.cq-vtable:focus-visible .cq-vt-row.active {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.cq-skel {
		display: block;
		width: 70%;
		height: 7px;
		border-radius: var(--cq-r-xs);
		background: var(--cq-p3);
	}
	.right .cq-skel {
		margin-left: auto;
		width: 50%;
	}
	.cq-vt-empty {
		position: sticky;
		left: 0;
		padding: var(--cq-s7);
		color: var(--cq-muted);
	}
</style>

<script lang="ts" module>
	/** Height of one row, in CSS pixels: the list is virtualised on it. */
	export const ROW_HEIGHT = 22;
	/** Rows drawn above and below the visible ones. */
	const OVERSCAN = 8;

	/** A flag as the list shows it (text only: flags come from the dataset). */
	export function flagLabel(flag: string): string {
		if (flag === 'qc_rejected') return 'QC rejected';
		if (flag.startsWith('outlier:')) return `outlier (${flag.slice('outlier:'.length)})`;
		return flag;
	}
</script>

<script lang="ts">
	/**
	 * The open image's cells: a virtualised list (only the visible rows exist
	 * in the DOM), with a sort selector and an **Only flagged** toggle.
	 *
	 * Self-contained: the caller hands in the rows already sorted and filtered
	 * (the same order Tab follows) and hears `onselect` / `onactivate`.
	 */
	import { untrack } from 'svelte';
	import { hashColor, rgbToHex } from '$lib/editor/display';
	import { actionFor } from '$lib/editor/keys';
	import type { CellSort } from '$lib/editor/nav';
	import type { CellStat } from '$lib/editor/protocol';

	let {
		rows,
		total,
		flaggedCount,
		flags,
		selected,
		sort = $bindable<CellSort>('id'),
		onlyFlagged = $bindable(false),
		status = null,
		note = null,
		onselect,
		onactivate
	}: {
		/** The cells in list order (sorted, and filtered when only flagged ones are shown). */
		rows: readonly CellStat[];
		/** Cells in the image. */
		total: number;
		flaggedCount: number;
		flags: ReadonlyMap<number, readonly string[]>;
		selected: ReadonlySet<number>;
		sort?: CellSort;
		onlyFlagged?: boolean;
		/** Shown instead of the counts: "Indexing cells…", or why the cells are unknown. */
		status?: string | null;
		/** A line under the header about the results (not quantified, out of date, …). */
		note?: string | null;
		/** A row was clicked: select it (`additive` with Shift or Ctrl). */
		onselect: (id: number, additive: boolean) => void;
		/** Show this cell: centre the image on it. */
		onactivate: (id: number) => void;
	} = $props();

	let scroller: HTMLDivElement | undefined = $state();
	let scrollTop = $state(0);
	let height = $state(0);

	let first = $derived(Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - OVERSCAN));
	let last = $derived(Math.min(rows.length, Math.ceil((scrollTop + height) / ROW_HEIGHT) + OVERSCAN));
	let visible = $derived(rows.slice(first, last));

	/** The single selected cell, kept in view when it changes (Tab, a click on the image). */
	let focusId = $derived(selected.size === 1 ? selected.values().next().value! : null);
	// Only when the selected cell changes: an edit (new rows) must not drag the list back to it.
	$effect(() => {
		const id = focusId;
		if (id === null || !scroller) return;
		const i = untrack(() => rows.findIndex((c) => c.id === id));
		if (i < 0) return;
		const top = i * ROW_HEIGHT;
		const el = scroller;
		if (top < el.scrollTop) el.scrollTop = top;
		else if (top + ROW_HEIGHT > el.scrollTop + el.clientHeight) el.scrollTop = top + ROW_HEIGHT - el.clientHeight;
		scrollTop = el.scrollTop;
	});

	function click(e: MouseEvent, id: number) {
		const additive = e.shiftKey || e.ctrlKey;
		onselect(id, additive);
		if (!additive) onactivate(id);
	}

	/** A listbox: Up and Down move to the next row (select and centre it), without wrapping. Tab leaves. */
	function onkeydown(e: KeyboardEvent) {
		const action = actionFor(e, { tool: 'select', typing: false, mode: 'cell-list' });
		if (action !== 'next-cell' && action !== 'prev-cell') return;
		e.preventDefault();
		if (rows.length === 0) return;
		const at = focusId === null ? -1 : rows.findIndex((c) => c.id === focusId);
		const next = at < 0 ? 0 : at + (action === 'next-cell' ? 1 : -1);
		if (next < 0 || next >= rows.length) return;
		onselect(rows[next].id, false);
		onactivate(rows[next].id);
	}

	function flagText(id: number): string {
		return (flags.get(id) ?? []).map(flagLabel).join(', ');
	}
</script>

<div class="cell-list font-ui" data-testid="cell-list">
	<div class="header">
		<span class="count" data-testid="cell-list-count" aria-live="polite">
			{status ?? `${total} cells · ${flaggedCount} flagged`}
		</span>
		<div class="controls">
			<label class="sort">
				<span>Sort</span>
				<select bind:value={sort} aria-label="Sort cells by">
					<option value="id">Id</option>
					<option value="area">Area</option>
					<option value="flag">Flagged first</option>
				</select>
			</label>
			<label class="only">
				<input type="checkbox" bind:checked={onlyFlagged} />
				<span>Only flagged</span>
			</label>
		</div>
		{#if note}
			<p class="note" data-testid="cell-list-note">{note}</p>
		{/if}
	</div>
	<div
		class="scroller"
		bind:this={scroller}
		bind:clientHeight={height}
		onscroll={() => (scrollTop = scroller?.scrollTop ?? 0)}
		{onkeydown}
		role="listbox"
		aria-label="Cells"
		aria-multiselectable="true"
		aria-activedescendant={focusId === null ? undefined : `cell-row-${focusId}`}
		tabindex="0"
	>
		<div class="spacer" style="height: {rows.length * ROW_HEIGHT}px">
			{#each visible as c, k (c.id)}
				{@const text = flagText(c.id)}
				<!-- svelte-ignore a11y_click_events_have_key_events (keys: Up and Down, on the list) -->
				<div
					class="row"
					class:selected={selected.has(c.id)}
					class:flagged={flags.has(c.id)}
					style="transform: translateY({(first + k) * ROW_HEIGHT}px)"
					role="option"
					tabindex="-1"
					aria-selected={selected.has(c.id)}
					data-id={c.id}
					id="cell-row-{c.id}"
					onclick={(e) => click(e, c.id)}
				>
					<span class="swatch" style="background: {rgbToHex(hashColor(c.id))}"></span>
					<span class="id font-mono">{c.id}</span>
					<span class="area font-mono">{c.area}</span>
					<span class="flags" title={text}>{text}</span>
				</div>
			{/each}
		</div>
		{#if rows.length === 0 && !status}
			<p class="empty">{onlyFlagged && total > 0 ? 'No flagged cells' : 'No cells'}</p>
		{/if}
	</div>
</div>

<style>
	.cell-list {
		display: flex;
		flex-direction: column;
		min-height: 0;
		height: 100%;
		font-size: 11px;
	}

	.header {
		padding: 8px 10px 6px;
		border-bottom: 1px solid var(--border);
		display: flex;
		flex-direction: column;
		gap: 6px;
		min-width: 0;
	}

	.count {
		color: var(--text);
		font-weight: 500;
	}

	.controls {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 8px;
		flex-wrap: wrap;
	}

	.controls label {
		display: flex;
		align-items: center;
		gap: 4px;
		color: var(--text-muted);
	}

	.controls select {
		font-size: 11px;
		padding: 2px 4px;
		background: var(--bg);
		color: var(--text);
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
	}

	.note {
		margin: 0;
		color: var(--text-muted);
		line-height: 1.35;
		overflow-wrap: anywhere;
	}

	.scroller {
		position: relative;
		flex: 1;
		min-height: 0;
		overflow-y: auto;
		overflow-x: hidden;
		outline: none;
	}

	.scroller:focus-visible {
		box-shadow: inset 0 0 0 1px var(--accent);
	}

	.spacer {
		position: relative;
		width: 100%;
	}

	.row {
		position: absolute;
		left: 0;
		right: 0;
		top: 0;
		height: 22px;
		display: grid;
		grid-template-columns: 10px 6ch 7ch minmax(0, 1fr);
		align-items: center;
		gap: 6px;
		padding: 0 10px;
		cursor: pointer;
		color: var(--text-muted);
		white-space: nowrap;
	}

	.row:hover {
		background: var(--bg-hover);
	}

	.row.selected {
		background: var(--accent-muted, rgba(80, 140, 255, 0.2));
		color: var(--text);
	}

	.swatch {
		width: 10px;
		height: 10px;
		border-radius: var(--cq-r);
	}

	.id,
	.area {
		overflow: hidden;
		text-overflow: ellipsis;
		text-align: right;
	}

	.flags {
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		color: var(--warning, #d29922);
	}

	.empty {
		padding: 10px;
		color: var(--text-faint);
	}
</style>

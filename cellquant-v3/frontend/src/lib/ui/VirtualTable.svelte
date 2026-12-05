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
	import { untrack, type Snippet } from 'svelte';
	import { ArrowDown, ArrowUp } from 'lucide-svelte';
	import Tag from './Tag.svelte';
	import ExplainButton from './ExplainButton.svelte';
	import { persisted } from './seams';
	import type { RowKey, RowSource } from './sources';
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
		onerror,
		onexport,
		reveal = null,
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
		/** Rows could not be loaded (the table also shows the message with Retry). */
		onerror?: (message: string) => void;
		/** Offered when a copy is too big for the clipboard. */
		onexport?: () => void;
		/** Select row `index` and scroll it into view, once per new `seq` (a click on a chart point). */
		reveal?: { index: number; seq: number } | null;
		class?: string;
		'data-testid'?: string;
	} = $props();

	const uid = $props.id();

	// ── data ───────────────────────────────────────────────────────
	const countStore = $derived(source.count);
	const versionStore = $derived(source.version);
	const loadedStore = $derived(source.loaded);
	const epochStore = $derived(source.epoch);
	const errorStore = $derived(source.error);
	const count = $derived($countStore);
	const loadError = $derived($errorStore);

	$effect(() => {
		if (loadError) untrack(() => onerror?.(loadError));
	});

	// ── viewport and window ────────────────────────────────────────
	let grid: HTMLElement;
	// Focus that came from the mouse shows no ring: the browser's own :focus-visible heuristic
	// still matches when a script moves focus here after a field had it.
	let pointerFocus = $state(false);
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
	function onResizeCancel() {
		if (!drag) return;
		delete dragWidths[drag.col.id];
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
	// The selection is by index within the current rows. When the rows change under it (a new
	// version, invalidate(), another sort or source: review I-3) it never silently shrinks:
	// - "all rows" (Ctrl+A) stays all rows;
	// - with row keys, and a key known for every selected row, it follows its rows by key;
	// - otherwise it is cleared and the person is told.
	// Any selection the person makes replaces whatever was still being looked for. Indices past the
	// end are always dropped.
	let internal = $state<Set<number>>(new Set());
	let active = $state(-1);
	let anchor = -1;
	let allSelected = false;
	const selected = $derived(selection ?? internal);

	let selKeys = new Map<number, RowKey>(); // keys of the selected rows, as rows load
	let activeKey: RowKey | null = null;
	// Selected rows not found again yet after a change. (Duplicate keys collapse: the first row
	// with that key is the one found.)
	let pendingKeys = new Set<RowKey>();
	let pendingActive: RowKey | null = null;

	/** Emits that the table makes itself (following rows, clamping) keep what is still pending. */
	const SYSTEM = true;

	function keyAt(i: number): RowKey | null {
		const row = source.keyOf && i >= 0 ? source.get(i) : undefined;
		return row ? source.keyOf!(row) : null;
	}

	function emit(sel: Set<number>, act: number, all = false, system = false) {
		if (!system) {
			pendingKeys = new Set();
			pendingActive = null;
		}
		internal = sel;
		active = act;
		allSelected = all;
		selKeys = new Map();
		if (source.keyOf && !all) {
			for (const i of sel) {
				const k = keyAt(i);
				if (k !== null) selKeys.set(i, k);
			}
		}
		activeKey = keyAt(act);
		onselect?.(sel, act);
	}

	// Rows selected while not loaded get their keys when they load (bounded work per page).
	function fillKeys() {
		if (!source.keyOf || allSelected || selKeys.size >= internal.size || internal.size > MAX_COPY_ROWS * 2) return;
		for (const i of internal) {
			if (selKeys.has(i)) continue;
			const k = keyAt(i);
			if (k !== null) selKeys.set(i, k);
		}
	}

	const allRows = (n: number) => new Set(Array.from({ length: n }, (_, k) => k));

	function rowsChanged() {
		anchor = -1;
		if (allSelected) {
			pendingKeys = new Set();
			pendingActive = null;
			emit(allRows(count), -1, true, SYSTEM);
			return;
		}
		const had = internal.size > 0 || pendingKeys.size > 0;
		// Rows still being looked for from an earlier change cannot be followed through another one:
		// the whole selection is cleared, never shrunk to the rows that were found (batch B I-4).
		const stillLooking = pendingKeys.size > 0 || pendingActive !== null;
		const followable = !!source.keyOf && !stillLooking && selKeys.size === internal.size;
		pendingKeys = followable ? new Set(selKeys.values()) : new Set();
		pendingActive = followable ? activeKey : null;
		emit(new Set(), -1, false, SYSTEM);
		if (!followable && had) showToast('Selection cleared because the table changed', 'info');
		remap();
	}

	// Find rows selected before the change among the rows loaded now. Once every row is loaded,
	// keys that were not found are gone from the table and are dropped.
	function remap() {
		const keyOf = source.keyOf;
		if (!keyOf || (pendingKeys.size === 0 && pendingActive === null)) return;
		const sel = new Set(internal);
		let act = active;
		let found = false;
		// Before the first page of a new source lands its count is 0: nothing is known yet.
		let complete = $versionStore !== '';
		for (let i = 0; i < count && (pendingKeys.size > 0 || pendingActive !== null); i++) {
			const row = source.get(i);
			if (!row) {
				complete = false;
				continue;
			}
			const k = keyOf(row);
			if (pendingKeys.delete(k)) {
				sel.add(i);
				found = true;
			}
			if (k === pendingActive) {
				act = anchor = i;
				pendingActive = null;
				found = true;
			}
		}
		if (complete) {
			pendingKeys = new Set();
			pendingActive = null;
		}
		if (found) emit(sel, act, false, SYSTEM);
	}

	function clampTo(n: number) {
		if (allSelected) {
			if (internal.size !== n) emit(allRows(n), Math.min(active, n - 1), true, SYSTEM);
			return;
		}
		let dropped = false;
		const sel = new Set<number>();
		for (const i of internal) {
			if (i < n) sel.add(i);
			else dropped = true;
		}
		if (!dropped && active < n) return;
		const act = active < n ? active : sel.size ? Math.max(...sel) : n - 1;
		anchor = Math.min(anchor, n - 1);
		emit(sel, act, false, SYSTEM);
	}

	let seen: { epoch: number; source: RowSource; col?: string; desc?: boolean } | null = null;
	$effect.pre(() => {
		const now = { epoch: $epochStore, source, col: sort?.col, desc: sort?.desc };
		const prev = seen;
		seen = now;
		if (prev && (now.epoch !== prev.epoch || now.source !== prev.source || now.col !== prev.col || now.desc !== prev.desc)) {
			untrack(rowsChanged);
		}
	});
	$effect(() => {
		const n = count;
		untrack(() => clampTo(n));
	});
	$effect(() => {
		void $loadedStore;
		void count;
		untrack(() => {
			fillKeys();
			remap();
		});
	});

	function moveTo(index: number, extend: boolean) {
		if (count === 0) return;
		const i = Math.max(0, Math.min(count - 1, index));
		if (extend && anchor < 0 && active >= 0) anchor = Math.min(active, count - 1);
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

	let revealed = -1;
	$effect(() => {
		const r = reveal;
		if (!r || r.seq === revealed || count === 0) return;
		revealed = r.seq;
		untrack(() => moveTo(r.index, false));
	});

	// Spreadsheet formula injection: text whose first character after any leading whitespace
	// (space, tab, CR, LF, NBSP, zero-width characters) is = + - @ or " gets a leading apostrophe,
	// so a spreadsheet shows it as text. That includes names like "+FCCP": a + or - before a letter
	// can still be a formula (the DDE payload +cmd|' /C calc'!A0). Numbers, and strings that are
	// numbers ("-3.25", "+1e3"), are never touched. Tabs and line breaks become spaces, and the
	// test is applied to that converted text too.
	const LEADING_SPACE = /^[\s ​-‍⁠﻿]+/;
	const FORMULA_START = /^[=+\-@"]/;

	function formulaSafe(text: string, isNumber: boolean): string {
		const flat = text.replace(/[\t\r\n]+/g, ' ');
		if (isNumber) return flat;
		const risky = [text, flat].some((t) => FORMULA_START.test(t.replace(LEADING_SPACE, '')));
		return risky ? `'${flat}` : flat;
	}

	function cellText(c: Column, row: Row): string {
		const v = row[c.id];
		if (v === null || v === undefined) return '';
		const text = String(v);
		const isNumber = typeof v === 'number' || (text.trim() !== '' && Number.isFinite(Number(text)));
		return formulaSafe(text, isNumber);
	}

	const fmt = (n: number) => n.toLocaleString('en-US');

	// Copies exactly the selected rows or nothing, and says why not (review I-4).
	async function copySelection() {
		const indices = [...selected].sort((a, b) => a - b);
		if (indices.length === 0) return;
		if (pendingKeys.size > 0) {
			showToast(
				`${fmt(pendingKeys.size)} selected rows moved when the table changed and have not loaded yet. Scroll to them or select them again to copy.`,
				'info'
			);
			return;
		}
		if (indices.length > MAX_COPY_ROWS) {
			const what = `Copy takes at most ${fmt(MAX_COPY_ROWS)} rows and ${fmt(indices.length)} are selected.`;
			if (onexport) showToast(`${what} Export them instead.`, 'info', { action: { label: 'Export…', run: onexport } });
			else showToast(`${what} Select fewer rows to copy.`, 'info');
			return;
		}
		let rows: Row[];
		try {
			rows = await source.read(indices);
		} catch (e) {
			const reason = e instanceof Error ? e.message : String(e);
			showToast(`Could not copy the rows: ${reason}`, 'error', { action: { label: 'Retry', run: () => void copySelection() } });
			return;
		}
		const lines = [columns.map((c) => c.label).join('\t')];
		for (const row of rows) lines.push(columns.map((c) => cellText(c, row)).join('\t'));
		try {
			await navigator.clipboard.writeText(lines.join('\n'));
		} catch {
			showToast('Could not copy the rows: the clipboard is not available', 'error');
		}
	}

	function onkeydown(e: KeyboardEvent) {
		pointerFocus = false;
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
			case ' ':
				// Ctrl+Space adds or removes the active row: non-contiguous selection from the keyboard.
				if (!ctrl || active < 0) return;
				{
					const sel = new Set(selected);
					if (sel.has(active)) sel.delete(active);
					else sel.add(active);
					anchor = active;
					emit(sel, active);
				}
				break;
			case 'a':
			case 'A':
				if (!ctrl) return;
				emit(allRows(count), Math.max(0, active), true);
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
	class="cq-vtable"
	class:pointer-focus={pointerFocus}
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
	onpointerdown={() => (pointerFocus = true)}
	onfocusout={(e) => {
		if (!grid.contains(e.relatedTarget as Node | null)) pointerFocus = false;
	}}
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
					<button type="button" class="sort" disabled={!onsort} onclick={() => onsort?.(nextSort(c.id))}>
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
						onpointercancel={onResizeCancel}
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
					aria-busy={row || loadError ? undefined : 'true'}
					onclick={(e) => onRowClick(e, i)}
					ondblclick={() => onactivate?.(i)}
					oncontextmenu={() => onRowContextMenu(i)}
				>
					{#each columns as c (c.id)}
						<div class="td" class:right={c.align === 'right'} class:mono={c.mono} role="gridcell">
							{#if !row}
								<span class="cq-skel" class:failed={!!loadError}></span>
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

<div class="cq-vt-wrap {klass}">
	{#if loadError}
		<div class="cq-vt-error" role="alert">
			<span class="cq-vt-error-text">{loadError}</span>
			<button type="button" class="cq-vt-retry" onclick={() => source.retry()}>Retry</button>
		</div>
	{/if}
	{#if rowMenu}
		<ContextMenu items={menuItems}>{@render table()}</ContextMenu>
	{:else}
		{@render table()}
	{/if}
</div>

<style>
	/* Needs a sized parent (a dock panel body: flex: 1; min-height: 0): size containment below
	   gives the table no intrinsic height of its own. */
	.cq-vt-wrap {
		display: flex;
		flex-direction: column;
		height: 100%;
		min-height: 0;
	}
	.cq-vt-error {
		display: flex;
		align-items: center;
		gap: 8px;
		min-height: var(--cq-h-banner);
		padding: 0 8px;
		border-bottom: 1px solid var(--cq-gutter);
		background: var(--cq-bad-soft);
		color: var(--cq-ink);
		flex: none;
	}
	.cq-vt-error-text {
		flex: 1;
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.cq-vt-retry {
		height: var(--cq-h-control);
		padding: 0 8px;
		border: 0;
		border-radius: var(--cq-r-sm);
		background: var(--cq-p3);
		color: var(--cq-ink);
		cursor: default;
	}
	.cq-vtable {
		position: relative;
		flex: 1;
		min-height: 0;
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
	.cq-vtable.pointer-focus:focus-visible {
		outline: none;
	}
	.cq-vtable:focus-visible:not(.pointer-focus) .cq-vt-row.active {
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
	.cq-skel.failed {
		background: transparent;
		border: 1px dashed var(--cq-bad);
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

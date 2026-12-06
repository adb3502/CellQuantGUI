<script lang="ts">
	/**
	 * The Results table: every row, virtualised and fetched 500 at a time from the engine's
	 * sorted and filtered view. Header click sorts; the filter row narrows by condition, a
	 * lower bound per numeric column, and TRUE / false per flag column.
	 */
	import VirtualTable, { type Column, type SortState } from '$lib/ui/VirtualTable.svelte';
	import NumberField from '$lib/ui/NumberField.svelte';
	import type { RowSource } from '$lib/ui/sources';
	import type { MenuItem } from '$lib/ui/menu';
	import { isTagColumn, type ViewFilters } from './results-query';

	let {
		source,
		columns,
		sort,
		filters,
		conditions,
		selection,
		onsort,
		onfilters,
		onselect,
		rowMenu,
		reveal = null,
		onexport
	}: {
		source: RowSource;
		columns: Column[];
		sort: SortState | null;
		filters: ViewFilters;
		conditions: string[];
		selection: ReadonlySet<number>;
		onsort: (s: SortState | null) => void;
		onfilters: (f: ViewFilters) => void;
		onselect: (sel: Set<number>, active: number) => void;
		rowMenu: (i: number) => MenuItem[];
		/** Select and scroll to this row (a new seq each time). */
		reveal?: { index: number; seq: number } | null;
		onexport?: () => void;
	} = $props();

	function setMin(col: string, v: number | null) {
		const min = { ...filters.min };
		if (v === null) delete min[col];
		else min[col] = v;
		onfilters({ ...filters, min });
	}
	function setFlag(col: string, v: string) {
		const flags = { ...filters.flags };
		if (v === 'true' || v === 'false') flags[col] = v;
		else delete flags[col];
		onfilters({ ...filters, flags });
	}
</script>

{#snippet filterRow()}
	{#each columns as c (c.id)}
		<div role="gridcell" class="fcell">
			{#if c.id === 'Condition'}
				<select
					class="f"
					aria-label="Show condition"
					value={filters.condition}
					onchange={(e) => onfilters({ ...filters, condition: e.currentTarget.value })}
				>
					<option value="">all</option>
					{#each conditions as cond (cond)}<option value={cond}>{cond}</option>{/each}
				</select>
			{:else if isTagColumn(c.id)}
				<select class="f" aria-label="Filter {c.id}" value={filters.flags[c.id] ?? ''} onchange={(e) => setFlag(c.id, e.currentTarget.value)}>
					<option value="">any</option>
					<option value="true">TRUE</option>
					<option value="false">false</option>
				</select>
			{:else if c.mono}
				<NumberField
					class="f-num"
					label="{c.id} at least"
					value={filters.min[c.id] ?? null}
					allowEmpty
					placeholder="≥"
					onchange={(v) => setMin(c.id, v)}
				/>
			{/if}
		</div>
	{/each}
{/snippet}

<VirtualTable
	id="results.cells"
	label="Results"
	data-testid="results-table"
	{columns}
	{source}
	{sort}
	{onsort}
	{filterRow}
	{selection}
	{onselect}
	{rowMenu}
	{reveal}
	{onexport}
	class="results-grid"
/>

<style>
	:global(.results-grid) {
		flex: 1;
		min-height: 0;
	}
	.fcell {
		display: flex;
		align-items: center;
		padding: 0 3px;
		min-width: 0;
	}
	.f {
		width: 100%;
		height: 17px;
		padding: 0 4px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-xs);
		background: var(--cq-p0);
		color: var(--cq-faint-aa);
		font: inherit;
		font-weight: 400;
		color-scheme: dark;
	}
	.f:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -1px;
	}
	.fcell :global(.f-num) {
		width: 100%;
	}
	.fcell :global(.f-num input) {
		height: 17px;
	}
</style>

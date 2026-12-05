<script lang="ts">
	/**
	 * The Edit workspace's Inspector: the open image, its mask kind and whether it can be
	 * edited, then the selected cell (id, area, bounding box, flags) or how many are selected.
	 * Text only: names and flags come from the dataset.
	 */
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import KVRow from '$lib/ui/KVRow.svelte';
	import { countOf } from '$lib/ui/number';
	import type { CellStat } from '$lib/editor/protocol';
	import { flagLabel } from './CellList.svelte';

	let {
		image,
		kindLabel,
		editState,
		cells,
		selection,
		flags
	}: {
		/** `condition / base`, or null with no image open. */
		image: string | null;
		kindLabel: string;
		/** Editable, or why not (view only, indexing, a conflict, …). */
		editState: string;
		cells: readonly CellStat[];
		selection: ReadonlySet<number>;
		flags: ReadonlyMap<number, readonly string[]>;
	} = $props();

	let one = $derived.by(() => {
		if (selection.size !== 1) return null;
		const id = selection.values().next().value!;
		return cells.find((c) => c.id === id) ?? null;
	});
	let selectedArea = $derived(
		selection.size > 1 ? cells.reduce((a, c) => (selection.has(c.id) ? a + c.area : a), 0) : 0
	);
</script>

<div class="cell-inspector" data-testid="cell-inspector">
	{#if image === null}
		<p class="none">No image open.</p>
	{:else}
		<KeyValue>
			<KVRow key="Image">{image}</KVRow>
			<KVRow key="Mask">{kindLabel}</KVRow>
			<KVRow key="Editing">{editState}</KVRow>
			<KVRow key="Cells" mono>{cells.length.toLocaleString()}</KVRow>
		</KeyValue>
		<div class="sel">
			{#if one}
				<KeyValue>
					<KVRow key="Cell" mono>{one.id}</KVRow>
					<KVRow key="Area (px)" mono>{one.area.toLocaleString()}</KVRow>
					<KVRow key="Box (x, y)" mono>{one.bbox[0]}, {one.bbox[1]} to {one.bbox[2]}, {one.bbox[3]}</KVRow>
					<KVRow key="Flags">{(flags.get(one.id) ?? []).map(flagLabel).join(', ') || 'none'}</KVRow>
				</KeyValue>
			{:else if selection.size > 1}
				<KeyValue>
					<KVRow key="Selected">{countOf(selection.size, 'cell')}</KVRow>
					<KVRow key="Area (px)" mono>{selectedArea.toLocaleString()}</KVRow>
				</KeyValue>
			{:else}
				<p class="none">No cell selected. Click a cell, or pick one in the cell list.</p>
			{/if}
		</div>
	{/if}
</div>

<style>
	.cell-inspector {
		overflow-wrap: anywhere;
	}
	.sel {
		border-top: 1px solid var(--cq-line-2);
	}
	.none {
		margin: 0;
		padding: var(--cq-s4) var(--cq-s5);
		color: var(--cq-muted);
	}
</style>

<script lang="ts">
	/**
	 * Results' Summary by condition: the statistic the chart draws (mean ± SEM of cells, mean ±
	 * SD, a 95% CI, median and IQR, or for the SuperPlot the mean ± SEM of field medians),
	 * computed by the same function as the chart, in the chart's order and colours, so the line on
	 * the chart and the row here are the same number. The header says which statistic it is.
	 * Beside it, the field level from the engine (`cellquant/core/stats`): the number of fields and
	 * the mean ± SEM of the field medians (or means), so cell and field summaries sit side by side.
	 * Rows can be dragged (or moved with Alt+Up/Down) to reorder the conditions everywhere.
	 */
	import { GripVertical } from 'lucide-svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import { formatMeanError, formatPercent } from '$lib/components/charts/figure/format';
	import type { EngineStats } from '$lib/components/charts/figure/engine-stats';
	import { moveCondition } from '$lib/components/charts/figure/conditions';
	import type { SummaryTable } from '$lib/components/charts/figure/summary';

	let {
		table,
		valueTitle,
		order,
		reference,
		colors,
		onorder,
		engine = null
	}: {
		table: SummaryTable | null;
		/** The value's axis title with its unit: "Mito CTCF (a.u.)". */
		valueTitle: string;
		order: string[];
		reference: string | null;
		colors: Map<string, string>;
		onorder: (order: string[]) => void;
		/** The engine's statistics for the same cells: the field-level summary. */
		engine?: EngineStats | null;
	} = $props();

	const fieldsOf = $derived(new Map((engine?.summary ?? []).map((s) => [s.condition, s])));
	const fieldWord = $derived(engine?.field_value === 'mean' ? 'means' : 'medians');
	/**
	 * The cell columns: the graph's statistic when the graph summarises cells; when it summarises
	 * fields (SuperPlot, per-field view), the engine's mean ± SEM of the cells.
	 */
	const fromEngine = $derived(table?.statistic === 'fields-sem' || !(table?.label ?? '').endsWith(' of cells'));
	const cellLabel = $derived(fromEngine ? 'Mean ± SEM of cells' : (table?.label ?? ''));
	function cellText(r: { name: string; text: string }): string {
		if (!fromEngine) return r.text;
		const s = fieldsOf.get(r.name)?.cells;
		return s && s.mean !== null ? formatMeanError(s.mean, s.sem ?? NaN) : '–';
	}
	function fieldText(name: string): string {
		const s = fieldsOf.get(name)?.fields;
		return s && s.mean !== null ? formatMeanError(s.mean, s.sem ?? NaN) : '–';
	}

	const shown = $derived.by(() => {
		const rows = table?.rows ?? [];
		const rank = (n: string) => {
			const i = order.indexOf(n);
			return i < 0 ? Infinity : i;
		};
		return [...rows].sort((a, b) => rank(a.name) - rank(b.name));
	});

	let dragging = $state<string | null>(null);
	let over = $state<string | null>(null);

	function drop(target: string) {
		if (dragging && dragging !== target) onorder(moveCondition(order, dragging, target));
		dragging = null;
		over = null;
	}

	function keymove(e: KeyboardEvent, name: string) {
		if (!e.altKey || (e.key !== 'ArrowUp' && e.key !== 'ArrowDown')) return;
		e.preventDefault();
		const i = order.indexOf(name);
		const j = e.key === 'ArrowUp' ? i - 1 : i + 1;
		if (i < 0 || j < 0 || j >= order.length) return;
		const next = [...order];
		[next[i], next[j]] = [next[j], next[i]];
		onorder(next);
		queueMicrotask(() => (document.querySelector(`[data-condition-row="${CSS.escape(name)}"]`) as HTMLElement | null)?.focus());
	}
</script>

<Panel id="summary" title="Summary by condition" size={150} min={70} collapsible meta={valueTitle} data-testid="results-summary">
	<div class="cq-scroll">
		{#if shown.length}
			<table class="cq-table summary" aria-label="Summary by condition">
				<thead>
					<tr>
						<th class="grip" rowspan="2" aria-label="Drag to reorder"></th>
						<th rowspan="2">Condition</th>
						<th class="grp" colspan="3" scope="colgroup">Cells</th>
						<th class="grp" colspan="3" scope="colgroup">Field {fieldWord}</th>
					</tr>
					<tr class="sub">
						<th class="n" title="Number of cells">n</th>
						<th class="n" title="{cellLabel}, {valueTitle}">{cellLabel.replace(/ of cells$/, '')}</th>
						<th class="n" title="Coefficient of variation of the cells">CV (%)</th>
						<th class="n" title="Number of fields of view">n</th>
						<th class="n" title="Mean ± SEM of the field {fieldWord}, {valueTitle}">Mean ± SEM</th>
						<th class="n" title="Coefficient of variation of the field {fieldWord}">CV (%)</th>
					</tr>
				</thead>
				<tbody>
					{#each shown as r (r.name)}
						{@const name = r.name}
						<tr
							data-condition-row={name}
							tabindex="0"
							draggable="true"
							class:over={over === name && dragging !== name}
							class:dragging={dragging === name}
							title="Drag, or Alt+Up / Alt+Down, to reorder the conditions"
							ondragstart={(e) => {
								dragging = name;
								e.dataTransfer?.setData('text/plain', name);
							}}
							ondragover={(e) => {
								e.preventDefault();
								over = name;
							}}
							ondragleave={() => over === name && (over = null)}
							ondrop={(e) => {
								e.preventDefault();
								drop(name);
							}}
							ondragend={() => {
								dragging = null;
								over = null;
							}}
							onkeydown={(e) => keymove(e, name)}
						>
							<td class="grip"><GripVertical size={11} aria-hidden="true" /></td>
							<td class="cond">
								<span class="swatch" style:background={colors.get(name) ?? 'transparent'} aria-hidden="true"></span>
								<span>{name}</span>
								{#if name === reference}<span class="ref">reference</span>{/if}
							</td>
							<td class="n">{fromEngine ? (fieldsOf.get(name)?.n_cells.toLocaleString('en-US') ?? '–') : r.nCells.toLocaleString('en-US')}</td>
							<td class="n">{cellText(r)}</td>
							<td class="n">{formatPercent(fromEngine ? (fieldsOf.get(name)?.cells.cv_percent ?? NaN) : r.cv)}</td>
							<td class="n">{fieldsOf.get(name)?.n_fields ?? r.fields.length}</td>
							<td class="n">{fieldText(name)}</td>
							<td class="n">{formatPercent(fieldsOf.get(name)?.fields.cv_percent ?? NaN)}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		{:else}
			<p class="cq-note">The summary appears after quantification.</p>
		{/if}
	</div>
</Panel>

<style>
	.summary .n {
		font-family: var(--cq-font-ui);
		font-size: var(--cq-fs-base);
		font-variant-numeric: tabular-nums;
	}
	.summary th.n {
		font-family: var(--cq-font-ui);
	}
	.summary th.grp {
		text-align: center;
		border-bottom-color: var(--cq-line-2);
	}
	.summary tr.sub th {
		top: var(--cq-h-th);
	}
	.grip {
		width: 14px;
		padding: 0 0 0 4px;
		color: var(--cq-faint-aa);
	}
	tbody tr {
		cursor: grab;
	}
	tbody tr:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	tr.dragging td {
		opacity: 0.5;
	}
	tr.over td {
		border-top: 2px solid var(--cq-sel);
	}
	.cond {
		display: flex;
		align-items: center;
		gap: 6px;
		height: var(--cq-h-row);
	}
	.swatch {
		width: 9px;
		height: 9px;
		border-radius: 50%;
		flex: none;
	}
	.ref {
		color: var(--cq-faint-aa);
	}
</style>

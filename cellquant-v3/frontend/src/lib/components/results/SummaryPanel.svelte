<script lang="ts">
	/**
	 * Results' Summary by condition: the engine's hierarchical summary (cells -> fields ->
	 * conditions) for the metric the chart shows, in the chart's order and colours, so the bar on
	 * the chart and the row here are the same number. Rows can be dragged (or moved with
	 * Alt+Up/Down) to reorder the conditions everywhere.
	 */
	import { GripVertical } from 'lucide-svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import { formatMeanError, formatPercent, metricName, metricUnit } from '$lib/components/charts/figure/format';
	import { moveCondition } from '$lib/components/charts/figure/conditions';

	let {
		rows,
		metric,
		order,
		reference,
		colors,
		onorder
	}: {
		rows: Record<string, unknown>[];
		/** The chart's column, e.g. "Mito_CTCF": the table shows that marker. */
		metric: string;
		order: string[];
		reference: string | null;
		colors: Map<string, string>;
		onorder: (order: string[]) => void;
	} = $props();

	const marker = $derived(metric.replace(/_CTCF$/, ''));
	const shown = $derived.by(() => {
		const mine = rows.filter((r) => String(r.Marker ?? '') === marker);
		const list = mine.length ? mine : rows.filter((r, i, a) => a.findIndex((x) => x.Condition === r.Condition) === i);
		const rank = (r: Record<string, unknown>) => {
			const i = order.indexOf(String(r.Condition));
			return i < 0 ? Infinity : i;
		};
		return [...list].sort((a, b) => rank(a) - rank(b));
	});
	const unit = $derived(metricUnit(metric));
	const num = (v: unknown) => (typeof v === 'number' ? v : Number(v));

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

<Panel id="summary" title="Summary by condition" size={150} min={70} collapsible meta="Mean of field medians ± SEM" data-testid="results-summary">
	<div class="cq-scroll">
		{#if shown.length}
			<table class="cq-table summary" aria-label="Summary by condition">
				<thead>
					<tr>
						<th class="grip" aria-label="Drag to reorder"></th>
						<th>Condition</th>
						<th class="n">Cells</th>
						<th class="n">Fields</th>
						<th class="n">{metricName(metric)}{unit ? ` (${unit})` : ''}</th>
						<th class="n" title="Coefficient of variation of the field medians">CV (%)</th>
					</tr>
				</thead>
				<tbody>
					{#each shown as r (String(r.Condition) + String(r.Marker))}
						{@const name = String(r.Condition)}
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
							<td class="n">{num(r.N_cells).toLocaleString('en-US')}</td>
							<td class="n">{num(r.N_FOVs)}</td>
							<td class="n">{formatMeanError(num(r.mean_of_fov_medians), num(r.sem))}</td>
							<td class="n">{formatPercent(num(r.cv_percent))}</td>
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

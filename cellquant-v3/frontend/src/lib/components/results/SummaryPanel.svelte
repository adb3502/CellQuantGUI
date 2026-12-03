<script lang="ts">
	/** Results' Summary by condition: the hierarchical summary (cells → FOVs → conditions). */
	import Panel from '$lib/ui/Panel.svelte';
	import { formatValue } from './results-query';

	let { rows }: { rows: Record<string, unknown>[] } = $props();
	const markers = $derived(new Set(rows.map((r) => r.Marker)).size);
</script>

<Panel id="summary" title="Summary by condition" size={170} min={70} collapsible meta="Mean of FOV medians" data-testid="results-summary">
	<div class="cq-scroll">
		{#if rows.length}
			<table class="cq-table" aria-label="Summary by condition">
				<thead>
					<tr>
						<th>Condition</th>
						{#if markers > 1}<th>Marker</th>{/if}
						<th class="n">N cells</th>
						<th class="n">FOVs</th>
						<th class="n">Mean</th>
						<th class="n">SEM</th>
						<th class="n">CV%</th>
					</tr>
				</thead>
				<tbody>
					{#each rows as r, i (i)}
						<tr>
							<td>{r.Condition}</td>
							{#if markers > 1}<td>{r.Marker}</td>{/if}
							<td class="n">{formatValue(r.N_cells)}</td>
							<td class="n">{formatValue(r.N_FOVs)}</td>
							<td class="n">{formatValue(r.mean_of_fov_medians)}</td>
							<td class="n">{formatValue(r.sem)}</td>
							<td class="n">{formatValue(r.cv_percent)}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		{:else}
			<p class="cq-note">The summary appears after quantification.</p>
		{/if}
	</div>
</Panel>

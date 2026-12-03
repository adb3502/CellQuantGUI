<script lang="ts">
	/**
	 * Population response metrics: one row per recording or per condition.
	 *
	 * Every metric is mean ± SEM over RESPONDING cells (hover for median and
	 * n). Times are in seconds when a frame interval was set, else frames.
	 */
	import type { PopulationStats, ResponseMetricKey, MetricStat } from '$lib/api/client';

	interface Row {
		label: string;
		sub?: string;
		stats: PopulationStats;
		onOpen?: () => void;
	}

	let { rows }: { rows: Row[] } = $props();

	// Seconds if any row has a time in seconds; otherwise frames.
	let secs = $derived(rows.some((r) => (r.stats.response?.latency_s?.n ?? 0) > 0
		|| (r.stats.response?.fwhm_s?.n ?? 0) > 0));
	let unit = $derived(secs ? 's' : 'frames');

	type Col = { title: string; hint: string; key: (s: boolean) => ResponseMetricKey; digits: number };
	const cols: Col[] = [
		{ title: 'Response time', hint: 'Latency: stimulus to the first frame of the response',
			key: (s) => (s ? 'latency_s' : 'latency_frames'), digits: 1 },
		{ title: 'Time to peak', hint: 'Stimulus to the highest point of the response',
			key: (s) => (s ? 'time_to_peak_from_stim_s' : 'time_to_peak_from_stim_frames'), digits: 1 },
		{ title: 'Amplitude ΔF/F₀', hint: 'Peak ΔF/F₀ after the stimulus',
			key: () => 'amplitude_dF_F0', digits: 3 },
		{ title: 'Duration (FWHM)', hint: 'Width of the main peak at half its height',
			key: (s) => (s ? 'fwhm_s' : 'fwhm_frames'), digits: 1 },
		{ title: 'Time above threshold', hint: 'Total time the cell stayed above the response threshold',
			key: (s) => (s ? 'time_above_threshold_s' : 'time_above_threshold_frames'), digits: 1 },
		{ title: 'Oscillations / cell', hint: 'Separate peaks after the stimulus',
			key: () => 'n_oscillations', digits: 2 },
		{ title: 'Frequency (/min)', hint: 'Oscillations per minute after the stimulus (needs a frame interval)',
			key: () => 'oscillation_freq_per_min', digits: 2 },
		{ title: 'Inter-peak interval', hint: 'Mean time between successive peaks (cells with 2+ peaks)',
			key: (s) => (s ? 'mean_interpeak_s' : 'mean_interpeak_frames'), digits: 1 }
	];
	const timeCols = new Set(['Response time', 'Time to peak', 'Duration (FWHM)', 'Time above threshold', 'Inter-peak interval']);

	function cell(st: MetricStat | undefined, d: number): string {
		if (!st || st.mean === null) return '–';
		return st.sem === null ? st.mean.toFixed(d) : `${st.mean.toFixed(d)} ± ${st.sem.toFixed(d)}`;
	}
	function tip(st: MetricStat | undefined, d: number): string {
		if (!st || st.mean === null) return 'No responding cells with this measurement';
		return `median ${st.median?.toFixed(d) ?? '–'} · n = ${st.n} cells`;
	}
</script>

<div class="table-wrap">
	<table class="data-table font-ui">
		<thead>
			<tr>
				<th></th>
				<th class="r">Cells</th>
				<th class="r" title="Cells whose ΔF/F₀ crossed the threshold after the stimulus">Responding</th>
				{#each cols as c}
					<th class="r" title={c.hint}>{c.title}{timeCols.has(c.title) ? ` (${unit})` : ''}</th>
				{/each}
				<th></th>
			</tr>
		</thead>
		<tbody>
			{#each rows as r}
				<tr>
					<td class="name">
						{r.label}
						{#if r.sub}<span class="muted"> · {r.sub}</span>{/if}
					</td>
					<td class="r font-mono">{r.stats.n_cells}</td>
					<td class="r font-mono">
						{r.stats.n_responders} <span class="muted">({r.stats.pct_responders.toFixed(0)}%)</span>
					</td>
					{#each cols as c}
						{@const st = r.stats.response?.[c.key(secs)]}
						<td class="r font-mono" title={tip(st, c.digits)}>{cell(st, c.digits)}</td>
					{/each}
					<td class="r">
						{#if r.onOpen}<button class="link-btn" onclick={r.onOpen}>View →</button>{/if}
					</td>
				</tr>
			{/each}
		</tbody>
	</table>
</div>
<p class="note font-ui">
	Mean ± SEM over responding cells; hover a value for its median and n. A cell responds when its
	ΔF/F₀ stays above the threshold for 3+ frames after the stimulus.
</p>

<style>
	/* Studio Panels: 22 px header, 21 px rows, mono numbers, token colours. */
	.table-wrap {
		max-height: 420px;
		overflow: auto;
		border-top: 1px solid var(--cq-line-2);
		border-bottom: 1px solid var(--cq-line-2);
	}
	.data-table {
		width: 100%;
		border-collapse: collapse;
		font-size: var(--cq-fs-base);
	}
	.data-table th {
		position: sticky;
		top: 0;
		z-index: var(--cq-z-sticky);
		height: var(--cq-h-th);
		padding: 0 6px;
		background: var(--cq-p1);
		border-bottom: 1px solid var(--cq-line);
		color: var(--cq-faint-aa);
		text-align: left;
		font-weight: 500;
		white-space: nowrap;
		cursor: help;
		user-select: none;
	}
	.data-table td {
		height: var(--cq-h-row);
		padding: 0 6px;
		border-bottom: 1px solid var(--cq-line-2);
		white-space: nowrap;
	}
	.data-table td.font-mono {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}
	.data-table tr:hover td {
		background: var(--cq-p2);
	}
	.r {
		text-align: right;
	}
	.name {
		max-width: 300px;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.muted {
		color: var(--cq-faint-aa);
	}
	.note {
		margin: var(--cq-s3) 0 0;
		padding: 0 8px;
		font-size: var(--cq-fs-xs);
		color: var(--cq-faint-aa);
		line-height: 1.4;
	}
	.link-btn {
		background: none;
		border: none;
		padding: 0;
		cursor: default;
		color: var(--cq-sel);
		font-size: var(--cq-fs-base);
	}
	.link-btn:hover {
		text-decoration: underline;
	}
</style>

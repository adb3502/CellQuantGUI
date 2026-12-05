<script lang="ts">
	/**
	 * Population-average ΔF/F₀ over time with an SEM band and the stimulus
	 * marked. One recording, or a whole condition when baseName is null.
	 */
	import { onDestroy, untrack } from 'svelte';
	import { getMeanTrace, type MeanTrace } from '$lib/api/client';
	import { figureAxis, figureColors, figureLayout, SCREEN_METRICS, withAlpha, yTitleAnnotation } from '$lib/components/charts/figure/theme';

	let {
		sessionId,
		condition,
		baseName = null,
		height = 280,
		refresh = ''
	}: {
		sessionId: string; condition: string; baseName?: string | null; height?: number;
		/** Change to refetch, e.g. after a new analysis run. */
		refresh?: string;
	} = $props();

	let cells = $state<'responders' | 'all'>('responders');
	let data = $state<MeanTrace | null>(null);
	let error = $state('');
	let el = $state<HTMLDivElement | null>(null);
	let plotly: any = null;
	let token = 0;

	function cssVar(name: string, fallback: string): string {
		if (typeof window === 'undefined') return fallback;
		return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
	}

	$effect(() => {
		const key = [sessionId, condition, baseName, cells, refresh];
		untrack(() => load(key));
	});

	async function load(_key: unknown[]) {
		const my = ++token;
		error = '';
		try {
			const d = await getMeanTrace(sessionId, condition, baseName, cells);
			if (my !== token) return;
			data = d;
			await draw();
		} catch (e: any) {
			if (my !== token) return;
			data = null;
			error = e?.message ?? String(e);
		}
	}

	async function draw() {
		if (!el || !data) return;
		if (!plotly) plotly = await import('plotly.js-dist-min');
		if (!data.n_cells) {
			plotly.purge(el);
			return;
		}
		const useTime = !!data.time_s && data.time_s.every((v) => v !== null);
		const x = useTime ? (data.time_s as number[]) : data.frames;
		const m = data.mean.map((v) => v ?? NaN);
		const s = data.sem.map((v) => v ?? 0);
		const upper = m.map((v, i) => v + s[i]);
		const lower = m.map((v, i) => v - s[i]);
		const c = figureColors('dark');
		const fm = { ...SCREEN_METRICS, tick: 11, title: 11.5, label: 11.5, margin: { l: 52, r: 14, t: 26, b: 40 } };
		const accent = c.series[0];

		const shapes: any[] = [];
		const annotations: any[] = [yTitleAnnotation('ΔF/F₀ (mean ± SEM)', c, fm)];
		if (data.stimulus_frame !== null && data.stimulus_frame !== undefined) {
			const idx = data.frames.indexOf(data.stimulus_frame);
			const sx = idx >= 0 ? x[idx] : data.stimulus_frame;
			// The stimulus as a solid hairline with a plain label, not a dashed rule.
			shapes.push({ type: 'line', x0: sx, x1: sx, yref: 'paper', y0: 0, y1: 1,
				line: { color: c.muted, width: 1 } });
			annotations.push({ x: sx, yref: 'paper', y: 1, text: 'stimulus', showarrow: false,
				xanchor: 'left', yanchor: 'top', xshift: 3, font: { family: fm.font, size: fm.small, color: c.muted } });
		}

		await plotly.react(el, [
			{ x, y: upper, mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
			{ x, y: lower, mode: 'lines', line: { width: 0 }, fill: 'tonexty',
				fillcolor: withAlpha(accent, 0.22), hoverinfo: 'skip', showlegend: false },
			{ x, y: m, mode: 'lines', line: { color: accent, width: 2 }, name: 'mean',
				customdata: s,
				hovertemplate: `%{x}: %{y:.3f} ± %{customdata:.3f}<extra></extra>` }
		], {
			...figureLayout(c, fm, true),
			height,
			dragmode: 'zoom',
			xaxis: { ...figureAxis(c, fm), fixedrange: false,
				title: { text: useTime ? 'Time (s)' : 'Frame', font: { family: fm.font, size: fm.title, color: c.ink }, standoff: 6 } },
			yaxis: { ...figureAxis(c, fm), fixedrange: false, zeroline: true, zerolinecolor: c.grid, zerolinewidth: 1 },
			shapes, annotations,
			showlegend: false
		}, { displaylogo: false, responsive: true, displayModeBar: false });
	}

	onDestroy(() => {
		token++;
		if (plotly && el) plotly.purge(el);
	});
</script>

<div class="mean-trace">
	<div class="controls font-ui">
		<span class="style-toggle">
			<button class="style-btn" class:active={cells === 'responders'} onclick={() => (cells = 'responders')}>Responding cells</button>
			<button class="style-btn" class:active={cells === 'all'} onclick={() => (cells = 'all')}>All cells</button>
		</span>
		{#if data}
			<span class="muted">Mean ± SEM of {data.n_cells} cells{baseName ? '' : ' pooled across recordings'}</span>
		{/if}
	</div>
	{#if error}
		<p class="muted font-ui">{error}</p>
	{:else if data && data.n_cells === 0}
		<p class="muted font-ui">No {cells === 'responders' ? 'responding ' : ''}cells here.</p>
	{/if}
	<div bind:this={el} style="height: {data && data.n_cells ? height : 0}px"></div>
</div>

<style>
	/* Studio Panels: dense, token-only chrome. */
	.controls {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
		flex-wrap: wrap;
		padding: 0 8px;
		margin-bottom: var(--cq-s3);
		font-size: var(--cq-fs-base);
	}
	.style-toggle {
		display: inline-flex;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-sm);
		overflow: hidden;
	}
	.style-btn {
		height: 19px;
		padding: 0 7px;
		border: none;
		background: transparent;
		color: var(--cq-muted);
		font-size: var(--cq-fs-xs);
		cursor: default;
	}
	.style-btn.active {
		background: var(--cq-p3);
		color: var(--cq-ink);
	}
	.style-btn:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.muted {
		margin: 0;
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-base);
	}
</style>

<script lang="ts">
	import { Maximize2, Minimize2, Download } from 'lucide-svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import type { Snippet } from 'svelte';

	let {
		title,
		subtitle = '',
		loading = false,
		error = '',
		empty = false,
		emptyMessage = 'No data available',
		children,
		actions,
	}: {
		title: string;
		subtitle?: string;
		loading?: boolean;
		error?: string;
		empty?: boolean;
		emptyMessage?: string;
		children: Snippet;
		actions?: Snippet;
	} = $props();

	let expanded = $state(false);
	let cardEl: HTMLDivElement | undefined = $state();

	function toggleExpand() {
		expanded = !expanded;
	}

	async function handleExport() {
		if (!cardEl) return;
		const plotEl = cardEl.querySelector('.js-plotly-plot') as HTMLElement | null;
		if (!plotEl) return;

		const Plotly = await import('plotly.js-dist-min');

		// Temporary relayout for export: white bg + title
		await (Plotly as any).relayout(plotEl, {
			'paper_bgcolor': '#ffffff',
			'plot_bgcolor': '#ffffff',
			'title.text': title + (subtitle ? `: ${subtitle}` : ''),
			'title.font': { size: 16, color: '#1E293B', family: 'Inter, system-ui, sans-serif' },
			'margin.t': 50,
		});

		const dataUrl = await (Plotly as any).toImage(plotEl, {
			format: 'svg',
			width: 1200,
			height: 800,
		});

		// Restore
		await (Plotly as any).relayout(plotEl, {
			'paper_bgcolor': 'rgba(0,0,0,0)',
			'plot_bgcolor': 'rgba(0,0,0,0)',
			'title.text': '',
			'margin.t': 20,
		});

		// Download
		const a = document.createElement('a');
		a.href = dataUrl;
		a.download = `${title.replace(/\s+/g, '_')}.svg`;
		a.click();
	}
</script>

<div
	class="chart-card"
	class:expanded
	bind:this={cardEl}
>
	{#if expanded}
		<div class="backdrop" onclick={toggleExpand}></div>
	{/if}
	<div class="card-inner">
		<div class="card-header">
			<div class="header-text">
				<h3 class="card-title font-ui">{title}</h3>
				{#if subtitle}
					<span class="card-subtitle font-ui">{subtitle}</span>
				{/if}
			</div>
			<div class="header-actions">
				{#if actions}
					{@render actions()}
				{/if}
				{#if !loading && !error && !empty}
					<button class="card-btn" onclick={handleExport} title="Export SVG" aria-label="Export SVG">
						<Download size={12} />
					</button>
				{/if}
				<button class="card-btn" onclick={toggleExpand} title={expanded ? 'Collapse' : 'Expand'} aria-label={expanded ? 'Collapse chart' : 'Expand chart'}>
					{#if expanded}<Minimize2 size={12} />{:else}<Maximize2 size={12} />{/if}
				</button>
			</div>
		</div>
		<div class="card-body">
			{#if loading}
				<!-- The shape of what is coming, not a spinner (static bars, same with reduced motion). -->
				<div class="card-loading" role="status" aria-busy="true">
					<span class="cq-visually-hidden">Loading chart…</span>
					<Skeleton kind="rows" count={10} />
				</div>
			{:else if error}
				<div class="card-state card-error">
					<span class="font-ui">{error}</span>
				</div>
			{:else if empty}
				<div class="card-state">
					<span class="font-ui">{emptyMessage}</span>
				</div>
			{:else}
				{@render children()}
			{/if}
		</div>
	</div>
</div>

<style>
	.chart-card {
		position: relative;
		font-family: var(--cq-font-ui);
	}
	.chart-card.expanded {
		position: fixed;
		inset: 0;
		z-index: 1000;
		display: flex;
		align-items: center;
		justify-content: center;
	}
	.backdrop {
		position: fixed;
		inset: 0;
		background: rgba(0, 0, 0, 0.55);
		z-index: -1;
	}
	/* Studio Panels: the chart sits on the panel surface; a thin header row, no rounded card. */
	.card-inner {
		background: var(--cq-p1);
		border: 1px solid var(--cq-line-2);
		border-radius: var(--cq-r-sm);
		display: flex;
		flex-direction: column;
		overflow: hidden;
	}
	.expanded .card-inner {
		width: 92vw;
		height: 88vh;
		border-color: var(--cq-line);
		border-radius: var(--cq-r-lg);
		box-shadow: var(--cq-e2);
	}
	.card-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--cq-s4);
		min-height: var(--cq-h-panel-head);
		padding: 0 var(--cq-s2) 0 var(--cq-s4);
		background: var(--cq-p2);
		border-bottom: 1px solid var(--cq-line-2);
	}
	.header-text {
		display: flex;
		align-items: baseline;
		gap: var(--cq-s4);
		min-width: 0;
	}
	.card-title {
		font-size: var(--cq-fs-base);
		font-weight: 600;
		color: var(--cq-ink);
		margin: 0;
		white-space: nowrap;
	}
	.card-subtitle {
		font-size: var(--cq-fs-xs);
		color: var(--cq-faint-aa);
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.header-actions {
		display: flex;
		align-items: center;
		gap: var(--cq-s1);
	}
	.card-btn {
		display: flex;
		align-items: center;
		justify-content: center;
		width: 20px;
		height: 20px;
		border-radius: var(--cq-r-xs);
		border: none;
		background: none;
		color: var(--cq-muted);
		cursor: pointer;
	}
	.card-btn:hover {
		color: var(--cq-ink);
		background: var(--cq-p3);
	}
	.card-btn:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: 1px;
	}
	.card-body {
		flex: 1;
		min-height: 0;
		padding: var(--cq-s4);
	}
	.expanded .card-body {
		padding: var(--cq-s7);
	}
	.card-state {
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		gap: var(--cq-s4);
		min-height: 240px;
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-base);
	}
	.card-error {
		color: var(--cq-bad);
	}
	.card-loading {
		min-height: 240px;
		overflow: hidden;
	}
	.cq-visually-hidden {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip: rect(0 0 0 0);
		white-space: nowrap;
	}
</style>

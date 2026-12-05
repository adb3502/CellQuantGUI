<script lang="ts">
	/**
	 * A figure on screen: draws a FigureBuilder with the screen metrics and the app's dark ink,
	 * filling its container and redrawing when the container changes size. The export path calls
	 * the same builder with print metrics (export.ts), so what is saved is what is shown.
	 */
	import { onDestroy } from 'svelte';
	import { SCREEN_CONFIG, SCREEN_METRICS } from './theme';
	import type { FigureBuilder } from './export';

	let {
		build,
		label,
		caption = $bindable(''),
		'data-testid': testid
	}: {
		build: FigureBuilder | null;
		/** Set to the figure's caption (what is drawn, the test, what was left out). */
		caption?: string;
		/** What the figure shows, for screen readers. */
		label: string;
		'data-testid'?: string;
	} = $props();

	let el = $state<HTMLDivElement | null>(null);
	let width = $state(0);
	let height = $state(0);
	let P: any = null;
	let drawn = false;
	let token = 0;

	async function draw(b: FigureBuilder | null, w: number, h: number) {
		const my = ++token;
		if (!el || !b || w < 40 || h < 40) return;
		P ??= await import('plotly.js-dist-min');
		if (my !== token || !el) return;
		const plotWidth = w - SCREEN_METRICS.margin.l - SCREEN_METRICS.margin.r;
		const fig = b({ mode: 'dark', metrics: SCREEN_METRICS, transparent: true, gl: true, width: plotWidth });
		caption = fig.caption ?? '';
		await P.react(el, fig.data, { ...fig.layout, width: w, height: h, autosize: false }, SCREEN_CONFIG);
		drawn = true;
	}

	$effect(() => {
		void draw(build, width, height);
	});

	onDestroy(() => {
		token++;
		if (P && el && drawn) P.purge(el);
	});
</script>

<div class="figure" bind:clientWidth={width} bind:clientHeight={height} data-testid={testid}>
	<div class="plot" bind:this={el} role="img" aria-label={label}></div>
</div>

<style>
	.figure {
		position: relative;
		flex: 1;
		min-width: 0;
		min-height: 200px;
		overflow: hidden;
	}
	.plot {
		position: absolute;
		inset: 0;
	}
</style>

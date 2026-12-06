<script lang="ts">
	/**
	 * A colour scale with numbers: the gradient, outside ticks at nice values between the
	 * limits, and the measure with its unit. Replaces "low [bar] high", which says nothing about
	 * what a colour is worth.
	 */
	import { formatTicks, niceTicks } from './format';

	let {
		gradient,
		min,
		max,
		title
	}: {
		/** CSS gradient of the colormap, low to high. */
		gradient: string;
		min: number | null;
		max: number | null;
		/** "Mito CTCF (a.u.)" */
		title: string;
	} = $props();

	const ticks = $derived.by(() => {
		if (min === null || max === null || !(max > min)) return [];
		const v = niceTicks(min, max, 4).filter((t) => t >= min - 1e-9 && t <= max + 1e-9);
		const labels = formatTicks(v);
		return v.map((t, i) => ({ pos: ((t - min) / (max - min)) * 100, label: labels[i] }));
	});
</script>

<div class="scale" role="img" aria-label="{title}: colour scale from {min ?? '?'} to {max ?? '?'}">
	<span class="title">{title}</span>
	<span class="bar-wrap">
		<span class="bar" style:background={gradient}></span>
		{#each ticks as t (t.pos)}
			<span class="tick" style:left="{t.pos}%"><span class="label">{t.label}</span></span>
		{/each}
	</span>
</div>

<style>
	.scale {
		flex: 1;
		display: flex;
		align-items: flex-start;
		gap: var(--cq-s4);
		min-width: 0;
		height: 30px;
		padding-top: 4px;
	}
	.title {
		color: var(--cq-ink);
		font-size: var(--cq-fs-base);
		white-space: nowrap;
		line-height: 10px;
	}
	.bar-wrap {
		position: relative;
		flex: 1;
		min-width: 90px;
		max-width: 180px;
		height: 10px;
	}
	.bar {
		position: absolute;
		inset: 0;
	}
	.tick {
		position: absolute;
		top: 10px;
		width: 1px;
		height: 4px;
		background: var(--cq-muted);
	}
	.label {
		position: absolute;
		top: 4px;
		left: 0;
		transform: translateX(-50%);
		color: var(--cq-muted);
		font-size: var(--cq-fs-xs);
		font-variant-numeric: tabular-nums;
		white-space: nowrap;
	}
</style>

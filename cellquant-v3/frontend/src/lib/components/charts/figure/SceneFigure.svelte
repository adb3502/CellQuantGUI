<script lang="ts">
	/**
	 * A Scene on screen: the export's own SVG, on its page, scaled to fit the panel (never
	 * stretched: the figure keeps its print proportions). Hover shows the cell or summary under
	 * the pointer; clicking a cell hands its row to `onpick` (Results selects it in the table).
	 */
	import { sceneToSvg, type Hit, type Scene } from './scene';

	let {
		scene,
		label,
		onpick,
		'data-testid': testid
	}: {
		scene: Scene;
		/** What the figure shows, for screen readers. */
		label: string;
		onpick?: (row: number) => void;
		'data-testid'?: string;
	} = $props();

	let width = $state(0);
	let height = $state(0);
	let tip = $state<{ x: number; y: number; hit: Hit } | null>(null);
	let svgEl = $state<HTMLDivElement | null>(null);

	// Fit inside the panel; a small figure is enlarged at most 3x so text stays a sensible size.
	const scale = $derived(width > 0 && height > 0 ? Math.max(0.3, Math.min(3, (width - 16) / scene.width, (height - 16) / scene.height)) : 1);
	const svg = $derived(sceneToSvg(scene, { rootAttrs: { role: 'img', 'aria-label': label } }).replace(/^<svg([^>]*?) width="[^"]*" height="[^"]*"/, `<svg$1 width="${scene.width * scale}" height="${scene.height * scale}"`));

	function nearest(e: MouseEvent): Hit | null {
		if (!svgEl) return null;
		const r = svgEl.getBoundingClientRect();
		const x = (e.clientX - r.left) / scale;
		const y = (e.clientY - r.top) / scale;
		// A cell under the pointer wins over a summary mark (mean line, box) it sits on.
		let best: Hit | null = null;
		let bestScore = Infinity;
		const reach = 4 / scale; // at least 4 screen px beyond the mark
		for (const h of scene.hits) {
			const d = Math.hypot(h.x - x, h.y - y);
			if (d > h.r + reach) continue;
			const score = (h.row !== undefined ? 0 : 1000) + d;
			if (score < bestScore) {
				best = h;
				bestScore = score;
			}
		}
		return best;
	}

	function move(e: MouseEvent) {
		const hit = nearest(e);
		if (!hit || !svgEl) {
			tip = null;
			return;
		}
		const host = svgEl.parentElement!.getBoundingClientRect();
		const x = e.clientX - host.left;
		// Near the right edge the tooltip opens to the left of the pointer.
		tip = { x: x + 250 > host.width ? x - 262 : x, y: e.clientY - host.top, hit };
	}

	function click(e: MouseEvent) {
		const hit = nearest(e);
		if (hit?.row !== undefined) onpick?.(hit.row);
	}
</script>

<div class="scene-figure" bind:clientWidth={width} bind:clientHeight={height} data-testid={testid}>
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
	<div
		class="page"
		class:pick={tip?.hit.row !== undefined}
		bind:this={svgEl}
		onmousemove={move}
		onmouseleave={() => (tip = null)}
		onclick={click}
	>
		{@html svg}
	</div>
	{#if tip}
		<div class="tip" style:left="{tip.x + 12}px" style:top="{tip.y + 12}px" role="tooltip">
			{#each tip.hit.lines as line, i (i)}<div class:head={i === 0}>{line}</div>{/each}
			{#if tip.hit.row !== undefined && onpick}<div class="hint">Click to select in the table</div>{/if}
		</div>
	{/if}
</div>

<style>
	.scene-figure {
		position: relative;
		flex: 1;
		min-width: 0;
		min-height: 200px;
		display: flex;
		align-items: center;
		justify-content: center;
		overflow: hidden;
	}
	.page {
		line-height: 0;
		box-shadow: 0 0 0 1px rgb(0 0 0 / 0.35), 0 2px 10px rgb(0 0 0 / 0.35);
	}
	.page.pick {
		cursor: pointer;
	}
	.tip {
		position: absolute;
		z-index: 5;
		width: max-content;
		max-width: 240px;
		padding: 5px 8px;
		border: 1px solid #38393f;
		border-radius: var(--cq-r-sm);
		background: #0f1012;
		color: #e8e8ea;
		font-size: var(--cq-fs-xs);
		line-height: 1.4;
		pointer-events: none;
		font-variant-numeric: tabular-nums;
	}
	.head {
		font-weight: 600;
	}
	.hint {
		color: #a6a8ae;
	}
</style>

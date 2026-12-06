<!--
  A micrograph with its real Cellpose outlines drawn over it, like a figure plate.

  motif
    none      the image alone (outlines hidden)
    static    every outline drawn
    trace     outlines draw themselves once, one after another (arrival)
    progress  outlines are drawn as far as `progress` (0..1) says (booting, a running job)
    light     cells light up one by one, as if measured (quantification)
    merge     the channels arrive side by side, then merge into the image (setup)
    focus     one cell is selected and redrawn, the rest stay faint (ROI editing)

  Final frames are the base styles; animations only run from an initial state towards them,
  so prefers-reduced-motion simply shows the final frame.
-->
<script lang="ts">
	import { artImage, artSrc, cachedOutlines, layerSrc, loadOutlines, scaleBar, type Outlines } from './catalog';
	import { stagger, traceAmounts } from './motion';

	type Motif = 'none' | 'static' | 'trace' | 'progress' | 'light' | 'merge' | 'focus';

	let {
		id,
		motif = 'static',
		progress = 0,
		fit = 'cover',
		nuclei = true,
		scalebar = true,
		maxCells = 90,
		focus = -1,
		delay = 0,
		alt,
		class: klass = '',
		'data-testid': testid
	}: {
		id: string;
		motif?: Motif;
		/** For motif="progress": how much of the drawing is done (0..1). */
		progress?: number;
		fit?: 'cover' | 'contain';
		/** Draw nucleus outlines too. */
		nuclei?: boolean;
		/** Draw a scale bar when the image's pixel size is known. */
		scalebar?: boolean;
		maxCells?: number;
		/** For motif="focus": the index of the selected cell (-1: the largest whole cell). */
		focus?: number;
		/** Milliseconds before a one-shot motif starts. */
		delay?: number;
		/** Overrides the generated description. */
		alt?: string;
		class?: string;
		'data-testid'?: string;
	} = $props();

	const art = $derived(artImage(id));

	let outlines = $state<Outlines | null>(null);
	$effect(() => {
		const want = id;
		const hit = cachedOutlines(want);
		if (hit) {
			outlines = hit;
			return;
		}
		outlines = null;
		let stale = false;
		loadOutlines(want)
			.then((o) => !stale && (outlines = o))
			.catch(() => {});
		return () => (stale = true);
	});

	// Whole cells first (they make the picture); edge fragments after.
	const cells = $derived.by(() => {
		if (!outlines) return [];
		const all = outlines.cells;
		const whole = all.filter((c) => !c.edge);
		const edge = all.filter((c) => c.edge);
		return [...whole, ...edge].slice(0, maxCells).sort((a, b) => all.indexOf(a) - all.indexOf(b));
	});

	const focusIndex = $derived.by(() => {
		if (motif !== 'focus' || cells.length === 0) return -1;
		if (focus >= 0) return Math.min(focus, cells.length - 1);
		let best = -1;
		cells.forEach((c, i) => {
			if (!c.edge && (best < 0 || c.a > cells[best].a)) best = i;
		});
		return best < 0 ? 0 : best;
	});

	const amounts = $derived(motif === 'progress' ? traceAmounts(cells.length, progress) : []);

	// The figure's size on screen, for the scale bar.
	let cw = $state(0);
	let ch = $state(0);
	let figure = $state<HTMLElement | null>(null);
	// Measured only for the scale bar, and only where ResizeObserver exists (not in jsdom).
	$effect(() => {
		const el = figure;
		if (!el || !scalebar || !art.umPerPx || typeof ResizeObserver === 'undefined') return;
		const ro = new ResizeObserver(() => {
			cw = el.clientWidth;
			ch = el.clientHeight;
		});
		ro.observe(el);
		return () => ro.disconnect();
	});
	const bar = $derived.by(() => {
		if (!scalebar || !art.umPerPx || !cw || !ch) return null;
		const k = fit === 'cover' ? Math.max(cw / art.w, ch / art.h) : Math.min(cw / art.w, ch / art.h);
		return scaleBar(art.umPerPx, k);
	});

	const description = $derived(
		alt ??
			`${art.title}: ${art.channels.map((c) => c.structure.toLowerCase()).join(', ')}` +
				(motif !== 'none' && outlines ? `, with ${outlines.cells.length} cells outlined by Cellpose` : '')
	);

	const nucleusColour = $derived(art.channels.find((c) => /^nucle/i.test(c.structure))?.colour ?? '#ffffff');
	const showOutlines = $derived(motif !== 'none');
	const layers = $derived(motif === 'merge' ? art.channels.filter((c) => c.layer) : []);
	const aspect = $derived(fit === 'cover' ? 'xMidYMid slice' : 'xMidYMid meet');
	// In "merge" the outlines wait for the channels to come together.
	const traceDelay = $derived(motif === 'merge' ? delay + 1500 : delay);
</script>

<figure
	class="plate {klass}"
	class:contain={fit === 'contain'}
	data-motif={motif}
	data-testid={testid}
	bind:this={figure}
	style:--nuc={nucleusColour}
>
	{#if layers.length > 0}
		<div class="layers" role="img" aria-label={description}>
			{#each layers as l, k (l.layer)}
				<img
					class="layer"
					src={layerSrc(l.layer!)}
					alt=""
					draggable="false"
					style:--dx="{(k - (layers.length - 1) / 2) * 36}%"
					style:animation-delay="{delay}ms"
				/>
			{/each}
			{#each layers as l, k (l.layer)}
				<span
					class="layer-label"
					style:--dx="{(k - (layers.length - 1) / 2) * 36}%"
					style:color={l.colour}
					style:animation-delay="{delay}ms">{l.structure}</span
				>
			{/each}
		</div>
	{:else}
		<img class="merged" src={artSrc(id)} alt={description} draggable="false" />
	{/if}

	{#if showOutlines && outlines}
		<svg
			class="outlines"
			viewBox="0 0 {outlines.w} {outlines.h}"
			preserveAspectRatio={aspect}
			aria-hidden="true"
		>
			{#each cells as c, i (c.d)}
				{@const amt = motif === 'progress' ? amounts[i] : 1}
				{@const d = stagger(i, cells.length)}
				<g class="cell" class:focused={i === focusIndex} style:animation-delay="{traceDelay + d}ms">
					<path
						class="cell-line"
						d={c.d}
						pathLength="1"
						style:stroke-dashoffset={motif === 'progress' ? 1 - amt : undefined}
						style:animation-delay="{traceDelay + (motif === 'focus' && i === focusIndex ? 300 : d)}ms"
					/>
					{#if nuclei && c.n}
						<path
							class="nuc-line"
							d={c.n}
							pathLength="1"
							style:stroke-dashoffset={motif === 'progress' ? 1 - Math.max(0, amt * 2 - 1) : undefined}
							style:animation-delay="{traceDelay + d + 380}ms"
						/>
					{/if}
				</g>
			{/each}
		</svg>
	{/if}

	{#if bar}
		<div class="scalebar" aria-label="Scale bar, {bar.um} micrometres">
			<span class="bar" style:width="{bar.px}px"></span>
			<span class="len">{bar.um} µm</span>
		</div>
	{/if}
</figure>

<style>
	.plate {
		position: relative;
		margin: 0;
		overflow: hidden;
		background: #000;
		contain: paint;
	}
	.merged,
	.layer {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		object-fit: cover;
		user-select: none;
	}
	.contain .merged,
	.contain .layer {
		object-fit: contain;
	}
	.layers {
		position: absolute;
		inset: 0;
	}
	/* Additive light: three single-channel layers screen-blended are the merged image. */
	.layer {
		mix-blend-mode: screen;
		transform-origin: 50% 50%;
		animation: merge 1100ms var(--cq-ease, ease-out) backwards;
	}
	.layer-label {
		position: absolute;
		left: 50%;
		bottom: 14%;
		transform: translateX(calc(-50% + var(--dx) * 2.2));
		font-size: var(--cq-fs-md);
		font-weight: 500;
		opacity: 0;
		animation: label 1100ms linear backwards;
		pointer-events: none;
	}
	@keyframes merge {
		0%,
		30% {
			transform: translateX(var(--dx)) scale(0.42);
		}
		100% {
			transform: none;
		}
	}
	@keyframes label {
		0%,
		30% {
			opacity: 1;
		}
		55%,
		100% {
			opacity: 0;
		}
	}

	.outlines {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		pointer-events: none;
	}
	path {
		fill: none;
		vector-effect: non-scaling-stroke;
		stroke-linejoin: round;
		stroke-dasharray: 1;
		stroke-dashoffset: 0;
	}
	.cell-line {
		stroke: rgba(255, 255, 255, 0.82);
		stroke-width: 1.1px;
	}
	.nuc-line {
		stroke: color-mix(in srgb, var(--nuc), white 35%);
		stroke-width: 1px;
		stroke-opacity: 0.9;
	}

	/* trace and merge: draw once, one after another */
	[data-motif='trace'] path,
	[data-motif='merge'] path {
		animation: draw 900ms cubic-bezier(0.45, 0, 0.2, 1) backwards;
	}
	@keyframes draw {
		from {
			stroke-dashoffset: 1;
		}
	}
	/* progress: driven by the caller; a short transition smooths the steps */
	[data-motif='progress'] path {
		transition: stroke-dashoffset 240ms linear;
	}

	/* light: each cell fills briefly, as if measured, and keeps a faint fill */
	[data-motif='light'] .cell-line {
		fill: #fff;
		fill-opacity: 0.1;
		animation: lit 700ms ease-out backwards;
	}
	@keyframes lit {
		from {
			fill-opacity: 0;
			stroke-opacity: 0;
		}
		35% {
			fill-opacity: 0.34;
			stroke-opacity: 1;
		}
	}

	/* focus: the selected cell in the selection colour, the rest faint */
	[data-motif='focus'] .cell:not(.focused) path {
		stroke-opacity: 0.32;
	}
	[data-motif='focus'] .focused .cell-line {
		stroke: var(--cq-sel, #4f8eff);
		stroke-width: 2px;
		fill: var(--cq-sel, #4f8eff);
		fill-opacity: 0.16;
		animation: draw 1000ms cubic-bezier(0.45, 0, 0.2, 1) backwards;
	}

	.scalebar {
		position: absolute;
		left: 16px;
		bottom: 14px;
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: 3px;
		color: #fff;
		font-size: var(--cq-fs-xs, 10px);
		pointer-events: none;
	}
	.bar {
		display: block;
		height: 3px;
		background: #fff;
	}

	@media (prefers-reduced-motion: reduce) {
		.layer,
		.layer-label,
		path,
		.cell-line {
			animation: none !important;
			transition: none !important;
		}
	}
</style>

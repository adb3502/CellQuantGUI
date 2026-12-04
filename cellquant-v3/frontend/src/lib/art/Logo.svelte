<!--
  CellQuant's mark: one real cell and its nucleus, as Cellpose outlined them in a bundled
  micrograph (see logo.ts), simplified until it reads at 16 px.
  tone="colour": the cell outline in the F-actin (phalloidin) green, the nucleus in the DAPI blue.
  tone="mono": everything in currentColor (single-colour uses).
  drag: the title bar's drag region must cover the mark's own shapes (Tauri reads the target).
-->
<script lang="ts">
	import { LOGO } from './logo';

	let {
		size = 18,
		tone = 'colour',
		title,
		drag = false,
		class: klass = ''
	}: {
		size?: number;
		tone?: 'colour' | 'mono';
		/** Spoken name; without one the mark is decorative. */
		title?: string;
		drag?: boolean;
		class?: string;
	} = $props();

	// Thicker outline at small sizes so it survives 16 px.
	const stroke = $derived(size <= 20 ? LOGO.strokeSmall : LOGO.stroke);
	const region = $derived(drag ? '' : undefined);
</script>

<svg
	class="cq-logo {klass}"
	width={size}
	height={size}
	viewBox={LOGO.viewBox}
	role={title ? 'img' : undefined}
	aria-label={title}
	aria-hidden={title ? undefined : 'true'}
	data-tone={tone}
	data-tauri-drag-region={region}
>
	<path class="nucleus" d={LOGO.nucleus} data-tauri-drag-region={region} />
	<path class="cell" d={LOGO.cell} stroke-width={stroke} data-tauri-drag-region={region} />
</svg>

<style>
	.cq-logo {
		display: block;
		flex: none;
		overflow: visible;
	}
	.cell {
		fill: none;
		stroke: currentColor;
		stroke-linejoin: round;
	}
	.nucleus {
		fill: currentColor;
	}
	[data-tone='colour'] .cell {
		stroke: var(--cq-logo-cell, #6fd46a);
	}
	[data-tone='colour'] .nucleus {
		fill: var(--cq-logo-nucleus, #5a8cff);
	}
	/* On a light ground the stain colours are darkened to keep their contrast. */
	:global(:root[data-theme='light']) [data-tone='colour'] .cell {
		stroke: var(--cq-logo-cell, #1f7a3a);
	}
	:global(:root[data-theme='light']) [data-tone='colour'] .nucleus {
		fill: var(--cq-logo-nucleus, #2f5fd0);
	}
</style>

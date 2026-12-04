<!--
  The waiting motif: CellQuant's cell (the logo's real Cellpose outline) being traced.
  With `progress` it is drawn that far and no further; without, it traces and clears in a
  loop for as long as it is mounted, which is only while something is actually being waited
  for. Reduced motion: the whole outline, still. Hidden window: the loop is paused.
-->
<script lang="ts">
	import { LOGO } from './logo';
	import { pageVisible } from './motion';

	let {
		size = 16,
		progress = null,
		label
	}: {
		size?: number;
		/** 0..1 when the amount done is known. */
		progress?: number | null;
		/** Spoken text; without one the mark is decorative (the caller writes the status out). */
		label?: string;
	} = $props();

	const stroke = $derived(size <= 20 ? LOGO.strokeSmall : LOGO.stroke);
	const p = $derived(progress === null ? null : Math.min(1, Math.max(0, progress)));
</script>

<svg
	class="trace-mark"
	class:looping={p === null}
	class:paused={!$pageVisible}
	width={size}
	height={size}
	viewBox={LOGO.viewBox}
	role={label ? 'img' : undefined}
	aria-label={label}
	aria-hidden={label ? undefined : 'true'}
>
	<path class="ghost" d={LOGO.cell} stroke-width={stroke} />
	<path
		class="line"
		d={LOGO.cell}
		pathLength="1"
		stroke-width={stroke}
		style:stroke-dashoffset={p === null ? undefined : 1 - p}
	/>
	<path class="nucleus" d={LOGO.nucleus} style:opacity={p === null ? undefined : p >= 1 ? 1 : 0.25} />
</svg>

<style>
	.trace-mark {
		display: inline-block;
		flex: none;
		overflow: visible;
		vertical-align: middle;
	}
	path {
		fill: none;
		stroke-linejoin: round;
		stroke-linecap: round;
	}
	.ghost {
		stroke: var(--cq-p3, #3a3b41);
	}
	.line {
		stroke: var(--cq-logo-cell, #6fd46a);
		stroke-dasharray: 1;
		stroke-dashoffset: 0;
		transition: stroke-dashoffset 240ms linear;
	}
	.nucleus {
		fill: var(--cq-logo-nucleus, #5a8cff);
		transition: opacity 240ms linear;
	}
	.looping .line {
		animation: trace 1800ms cubic-bezier(0.45, 0, 0.2, 1) infinite;
	}
	.looping .nucleus {
		animation: nucleus 1800ms linear infinite;
	}
	.paused .line,
	.paused .nucleus {
		animation-play-state: paused;
	}
	@keyframes trace {
		0% {
			stroke-dashoffset: 1;
		}
		55%,
		80% {
			stroke-dashoffset: 0;
		}
		100% {
			stroke-dashoffset: -1;
		}
	}
	@keyframes nucleus {
		0%,
		45% {
			opacity: 0.25;
		}
		60%,
		85% {
			opacity: 1;
		}
		100% {
			opacity: 0.25;
		}
	}
	@media (prefers-reduced-motion: reduce) {
		.line,
		.nucleus {
			animation: none !important;
			transition: none !important;
			stroke-dashoffset: 0 !important;
			opacity: 1 !important;
		}
	}
</style>

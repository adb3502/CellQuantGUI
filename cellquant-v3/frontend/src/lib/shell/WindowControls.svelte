<script lang="ts" module>
	/**
	 * Edge handles calling startResizeDragging. Off: Tauri's undecorated resize border covers
	 * every edge (set true only if the manual check at 125 / 150 % finds a dead edge).
	 */
	export const RESIZE_HANDLES = false;
	/** How long the pointer rests on Maximize before the snap layouts flyout is asked for. */
	export const SNAP_HOVER_MS = 400;
</script>

<script lang="ts">
	import { Minus, Square, Copy, X } from 'lucide-svelte';
	import { closeWindow, maximized, minimize, requestSnapLayouts, startResize, toggleMaximize, type ResizeDirection } from './window';

	let timer: ReturnType<typeof setTimeout> | null = null;

	function hoverStart() {
		hoverEnd();
		timer = setTimeout(() => {
			timer = null;
			requestSnapLayouts();
		}, SNAP_HOVER_MS);
	}
	function hoverEnd() {
		if (timer) clearTimeout(timer);
		timer = null;
	}

	const edges: ResizeDirection[] = ['North', 'South', 'East', 'West', 'NorthEast', 'NorthWest', 'SouthEast', 'SouthWest'];
</script>

<div class="cq-winctl" data-testid="window-controls">
	<button type="button" class="wb" aria-label="Minimize" title="Minimize" onclick={() => minimize()}>
		<Minus size={14} strokeWidth={1.25} aria-hidden="true" />
	</button>
	<button
		type="button"
		class="wb"
		aria-label={$maximized ? 'Restore' : 'Maximize'}
		title={$maximized ? 'Restore' : 'Maximize'}
		onclick={() => {
			hoverEnd();
			toggleMaximize();
		}}
		onpointerenter={hoverStart}
		onpointerleave={hoverEnd}
	>
		{#if $maximized}
			<Copy size={11} strokeWidth={1.25} aria-hidden="true" />
		{:else}
			<Square size={11} strokeWidth={1.25} aria-hidden="true" />
		{/if}
	</button>
	<button type="button" class="wb close" aria-label="Close" title="Close" onclick={() => closeWindow()}>
		<X size={15} strokeWidth={1.25} aria-hidden="true" />
	</button>
</div>

{#if RESIZE_HANDLES && !$maximized}
	{#each edges as dir (dir)}
		<div class="edge {dir}" aria-hidden="true" onpointerdown={() => startResize(dir)}></div>
	{/each}
{/if}

<style>
	.cq-winctl {
		display: flex;
		align-self: stretch;
		flex: none;
	}
	.wb {
		width: var(--cq-w-winbtn);
		height: 100%;
		display: grid;
		place-items: center;
		border: 0;
		padding: 0;
		background: transparent;
		color: var(--cq-muted);
		cursor: default;
		border-radius: 0;
	}
	.wb:hover {
		background: var(--cq-p2);
		color: var(--cq-ink);
	}
	.wb:focus-visible {
		outline-offset: -2px;
	}
	/* The Windows convention for Close (not a token: it is the system's colour). */
	.wb.close:hover {
		background: #c42b1c;
		color: #ffffff;
	}
	.edge {
		position: fixed;
		z-index: var(--cq-z-tooltip);
	}
	.North { top: 0; left: 8px; right: 8px; height: 4px; cursor: n-resize; }
	.South { bottom: 0; left: 8px; right: 8px; height: 4px; cursor: s-resize; }
	.West { left: 0; top: 8px; bottom: 8px; width: 4px; cursor: w-resize; }
	.East { right: 0; top: 8px; bottom: 8px; width: 4px; cursor: e-resize; }
	.NorthWest { top: 0; left: 0; width: 8px; height: 8px; cursor: nw-resize; }
	.NorthEast { top: 0; right: 0; width: 8px; height: 8px; cursor: ne-resize; }
	.SouthWest { bottom: 0; left: 0; width: 8px; height: 8px; cursor: sw-resize; }
	.SouthEast { bottom: 0; right: 0; width: 8px; height: 8px; cursor: se-resize; }
</style>

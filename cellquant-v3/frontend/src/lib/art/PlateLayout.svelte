<!--
  Launch, sign-in and engine-down screens: the micrograph fills the window edge to edge, and a
  ruled column on the right holds the name, the one thing to do, and the figure legend, like a
  plate in a journal with its caption.
-->
<script lang="ts">
	import type { Snippet } from 'svelte';
	import CellPlate from './CellPlate.svelte';
	import PlateCaption from './PlateCaption.svelte';
	import Logo from './Logo.svelte';

	let {
		id,
		motif = 'static',
		progress = 0,
		stalled = false,
		children,
		'data-testid': testid
	}: {
		id: string;
		motif?: 'static' | 'trace' | 'progress' | 'light' | 'none';
		progress?: number;
		/** The drawing stopped (the engine failed): dim the plate, keep what was drawn. */
		stalled?: boolean;
		children: Snippet;
		'data-testid'?: string;
	} = $props();
</script>

<!-- cq-workspace: the shell gives it the whole main area, without page padding. -->
<div class="plate-layout cq-workspace" class:stalled data-testid={testid}>
	<CellPlate {id} {motif} {progress} class="hero" />
	<aside class="column">
		<header class="brand">
			<Logo size={30} />
			<span class="word">CellQuant</span>
		</header>
		<div class="body">
			{@render children()}
		</div>
		<PlateCaption {id} class="legend" />
	</aside>
</div>

<style>
	.plate-layout {
		display: grid;
		grid-template-columns: minmax(0, 1fr) 344px;
		flex: 1;
		height: 100%;
		min-height: 0;
		background: #000;
	}
	.plate-layout :global(.hero) {
		height: 100%;
		min-height: 0;
		transition: opacity var(--cq-dur-slow) var(--cq-ease);
	}
	.stalled :global(.hero) {
		opacity: 0.42;
	}
	.column {
		display: flex;
		flex-direction: column;
		min-height: 0;
		overflow: auto;
		background: var(--cq-p0);
		border-left: 1px solid var(--cq-line);
	}
	.brand {
		display: flex;
		align-items: center;
		gap: var(--cq-s5);
		padding: var(--cq-s8) var(--cq-s8) var(--cq-s7);
		border-bottom: 1px solid var(--cq-line);
	}
	.word {
		font-size: 26px;
		font-weight: 600;
		letter-spacing: -0.01em;
		color: var(--cq-ink);
	}
	.body {
		flex: 1;
		padding: var(--cq-s8);
	}
	.column :global(.legend) {
		padding: var(--cq-s7) var(--cq-s8) var(--cq-s8);
		border-top: 1px solid var(--cq-line);
	}
</style>

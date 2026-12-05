<!--
  The engine is restarting while the person was working. Their screen stays as it was (nothing
  is covered); a note sits at the bottom left of the main area until the engine is back.
-->
<script lang="ts">
	import TraceMark from './TraceMark.svelte';
	import { pageVisible } from './motion';

	const started = performance.now();
	let seconds = $state(0);
	$effect(() => {
		if (!$pageVisible) return;
		const t = setInterval(() => (seconds = Math.floor((performance.now() - started) / 1000)), 1000);
		return () => clearInterval(t);
	});
</script>

<div class="reconnecting" data-testid="engine-reconnecting">
	<TraceMark size={18} />
	<p>
		Reconnecting to the analysis engine{#if seconds >= 2}<span class="secs">{seconds} s</span>{/if}
	</p>
	<p class="sub">Your open work stays as it is. Actions that need the engine wait until it is back.</p>
</div>

<style>
	.reconnecting {
		position: fixed;
		left: var(--cq-s7);
		bottom: calc(var(--cq-h-bottom) + var(--cq-s7));
		z-index: var(--cq-z-float);
		display: grid;
		grid-template-columns: auto minmax(0, 1fr);
		column-gap: var(--cq-s5);
		row-gap: 2px;
		align-items: center;
		max-width: 340px;
		padding: var(--cq-s5) var(--cq-s6);
		background: var(--cq-float);
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-sm);
		box-shadow: var(--cq-e1);
		pointer-events: none;
	}
	p {
		margin: 0;
		color: var(--cq-ink);
	}
	.secs {
		margin-left: var(--cq-s4);
		color: var(--cq-faint-aa);
		font-variant-numeric: tabular-nums;
	}
	.sub {
		grid-column: 2;
		color: var(--cq-muted);
		font-size: var(--cq-fs-base);
		line-height: 1.4;
	}
</style>

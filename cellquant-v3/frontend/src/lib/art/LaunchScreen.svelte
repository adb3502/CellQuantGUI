<!--
  What the window shows from the first paint until the person is signed in: the launch plate,
  its outlines drawn as far as the engine start has got (boot.ts), and one plain status line.
  A failed start is EngineDown's (shown by EngineGate over this).
-->
<script lang="ts">
	import { engine } from '$api/base';
	import PlateLayout from './PlateLayout.svelte';
	import { PLATES } from './catalog';
	import { bootDrawn, bootElapsed } from './boot';

	const ready = $derived($engine.state === 'Ready');
	const seconds = $derived(Math.floor($bootElapsed / 1000));
</script>

<PlateLayout id={PLATES.launch} motif="progress" progress={$bootDrawn} data-testid="launch-screen">
	<p class="status" role="status" aria-live="polite">
		{ready ? 'Checking your sign-in' : 'Starting the analysis engine'}{#if !ready && seconds >= 3}<span
				class="secs">{seconds} s</span
			>{/if}
	</p>
</PlateLayout>

<style>
	.status {
		display: flex;
		align-items: baseline;
		gap: var(--cq-s4);
		margin: 0;
		color: var(--cq-ink);
		font-size: var(--cq-fs-lg);
	}
	.secs {
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-base);
		font-variant-numeric: tabular-nums;
	}
</style>

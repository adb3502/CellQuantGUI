<script lang="ts">
	import { onDestroy } from 'svelte';

	let {
		percent = 0,
		message = ''
	}: {
		percent?: number;
		message?: string;
	} = $props();

	// Smooth interpolation: gradually approach the target percent
	let display = $state(0);
	let timer: ReturnType<typeof setInterval> | null = null;

	function startTick() {
		if (timer) return;
		timer = setInterval(() => {
			const gap = percent - display;
			if (gap <= 0.1) {
				display = percent;
				stopTick();
			} else {
				// Ease toward target: move ~8% of remaining gap per tick
				display += gap * 0.08;
			}
		}, 50);
	}

	function stopTick() {
		if (timer) { clearInterval(timer); timer = null; }
	}

	$effect(() => {
		if (percent > display) {
			startTick();
		} else {
			display = percent;
		}
	});

	onDestroy(stopTick);
</script>

<div class="progress-wrapper">
	{#if message}
		<div class="progress-msg font-ui">
			<span>{message}</span>
			<span class="font-mono">{Math.round(display)}%</span>
		</div>
	{/if}
	<div class="progress-track">
		<div class="progress-fill" style="width: {display}%"></div>
	</div>
</div>

<style>
	.progress-wrapper {
		width: 100%;
	}
	.progress-msg {
		display: flex;
		justify-content: space-between;
		gap: var(--cq-s4);
		font-family: var(--cq-font-ui);
		font-size: var(--cq-fs-base);
		color: var(--cq-muted);
		margin-bottom: var(--cq-s3);
	}
	.progress-msg .font-mono {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		color: var(--cq-ink);
	}
	.progress-track {
		height: 4px;
		background: var(--cq-p3);
		border-radius: var(--cq-r);
		overflow: hidden;
	}
	.progress-fill {
		height: 100%;
		background: var(--cq-accent);
		border-radius: var(--cq-r);
		transition: width var(--cq-dur-slow) ease;
	}
	@media (prefers-reduced-motion: reduce) {
		.progress-fill { transition: none; }
	}
</style>

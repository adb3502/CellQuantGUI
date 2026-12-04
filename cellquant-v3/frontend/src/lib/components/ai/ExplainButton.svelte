<!--
  A small ⓘ button beside a parameter control that opens its ExplainPopover.
  Studio Panels brings its own ExplainButton; this one is the stand-in until
  then. Props: controlId, aiAvailable.
-->
<script lang="ts">
	import ExplainPopover from './ExplainPopover.svelte';

	let { controlId, aiAvailable = false }: { controlId: string; aiAvailable?: boolean } = $props();
	let open = $state(false);
	const popId = `explain-${Math.random().toString(36).slice(2)}`;
</script>

<span class="explain-wrap">
	<button
		type="button"
		class="explain-btn"
		aria-label="Explain this setting"
		aria-expanded={open}
		aria-controls={popId}
		onclick={() => (open = !open)}
		onkeydown={(e) => e.key === 'Escape' && (open = false)}
	>
		ⓘ
	</button>
	{#if open}
		<span class="pop" id={popId}>
			<ExplainPopover {controlId} {aiAvailable} />
		</span>
	{/if}
</span>

<style>
	.explain-wrap {
		position: relative;
		display: inline-block;
	}
	.explain-btn {
		border: none;
		background: none;
		cursor: pointer;
		padding: 0 2px;
		font-size: 0.9em;
		line-height: 1;
		opacity: 0.7;
	}
	.pop {
		position: absolute;
		z-index: 50;
		top: 1.4em;
		left: 0;
	}
</style>

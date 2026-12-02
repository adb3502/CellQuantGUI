<script lang="ts">
	import { CircleHelp } from 'lucide-svelte';
	import IconButton from './IconButton.svelte';
	import { assistantAvailable, requestExplain, type ExplainTarget } from './seams';

	// Reserved for the Phase 5 assistant (spec §16): renders nothing until it is available.
	let { target, class: klass = '' }: { target: ExplainTarget; class?: string } = $props();
</script>

{#if $assistantAvailable}
	<IconButton
		label={`Explain ${target.label}`}
		icon={CircleHelp}
		size={11}
		class="cq-explain {klass}"
		onclick={() => requestExplain(target)}
	/>
{/if}

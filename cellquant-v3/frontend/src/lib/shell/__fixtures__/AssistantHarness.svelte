<script lang="ts">
	// The assistant's two shell pieces side by side, plus a control to come back to (tests only).
	import AssistantSlot from '../AssistantSlot.svelte';
	import AssistantToggle from '../AssistantToggle.svelte';
	import type { AiStatus } from '$lib/ai/types';

	let { loadStatus }: { loadStatus: () => Promise<AiStatus> } = $props();
</script>

<div data-region="main">
	<span data-cq-control="segmentation.flow_threshold"><input id="flow" aria-label="Flow" /></span>
</div>
<AssistantToggle />
<AssistantSlot {loadStatus} />

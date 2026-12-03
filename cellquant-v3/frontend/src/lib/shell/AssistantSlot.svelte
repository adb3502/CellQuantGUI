<script lang="ts">
	/**
	 * The shell's reserved right-hand column for the Phase 5 assistant (spec §16). Renders
	 * nothing (width 0) until the assistant is available; the AI branch fills it.
	 */
	import { assistantAvailable } from './explain';
</script>

{#if $assistantAvailable}
	<aside class="cq-assistant-slot" data-region="panel" aria-label="Assistant" data-testid="assistant-slot"></aside>
{/if}

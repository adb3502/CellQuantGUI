<script lang="ts">
	/** The title-bar button that shows or hides the assistant panel (Ctrl+Shift+A). */
	import { Sparkles } from 'lucide-svelte';
	import { assistantOffered, assistantShown, toggleAssistant } from './assistant';
</script>

{#if $assistantOffered}
	<button
		type="button"
		class="cq-assistant-toggle"
		class:on={$assistantShown}
		aria-pressed={$assistantShown}
		title="Assistant (Ctrl+Shift+A)"
		data-testid="assistant-toggle"
		onclick={() => toggleAssistant(true)}
	>
		<Sparkles size={12} aria-hidden="true" />
		<span>Assistant</span>
	</button>
{/if}

<style>
	.cq-assistant-toggle {
		display: inline-flex;
		align-items: center;
		gap: var(--cq-s3);
		height: var(--cq-h-control);
		padding: 0 var(--cq-s4);
		border: 0;
		border-radius: var(--cq-r-sm);
		background: transparent;
		color: var(--cq-muted);
		font: var(--cq-fs-base) var(--cq-font-ui);
		cursor: default;
	}
	.cq-assistant-toggle:hover {
		background: var(--cq-p2);
		color: var(--cq-ink);
	}
	.cq-assistant-toggle.on {
		color: var(--cq-accent);
	}
	.cq-assistant-toggle:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
</style>

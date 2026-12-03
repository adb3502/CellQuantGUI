<!--
  For a newly opened experiment: ask the assistant for a set-up, and show its
  channel-table suggestions as cards here as well as in the panel.

  Props:
    aiAvailable  hide the card when the assistant cannot be used
    chat         ChatStore (default: the app's)
    onask        (message, feature) => void (default: open the panel and send it)
    deps         ApplyDeps for the cards
-->
<script lang="ts">
	import { applyDeps, askAssistant, assistantChat, SETUP_MESSAGE } from '$lib/ai/assistant';
	import type { ApplyDeps } from '$lib/ai/apply';
	import type { ChatStore } from '$lib/ai/chat';
	import type { Feature, Proposal } from '$lib/ai/types';
	import ProposalCard from './ProposalCard.svelte';

	let {
		aiAvailable = false,
		chat = assistantChat,
		onask = askAssistant,
		deps = applyDeps
	}: {
		aiAvailable?: boolean;
		chat?: ChatStore;
		onask?: (message: string, feature: Feature) => void;
		deps?: ApplyDeps;
	} = $props();

	let roles = $derived(
		$chat.messages.flatMap((m) => m.proposals).filter((p: Proposal) => p.kind === 'channel_roles').slice(-1)
	);
	let busy = $derived($chat.phase !== 'idle');
</script>

{#if aiAvailable}
	<section class="setup-helper" aria-label="Set-up helper">
		<p>The assistant can suggest which channel is which and starting settings, from your file names and images.</p>
		<button type="button" disabled={busy} onclick={() => onask(SETUP_MESSAGE, 'setup')}>Suggest set-up</button>
		{#each roles as p (p.id)}<ProposalCard proposal={p} {deps} />{/each}
	</section>
{/if}

<style>
	.setup-helper {
		border: 1px dashed var(--border, #ccc);
		border-radius: 6px;
		padding: 8px 10px;
	}
	.setup-helper p {
		margin: 0 0 6px;
	}
</style>

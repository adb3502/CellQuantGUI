<script lang="ts">
	/**
	 * The ⓘ beside a control (spec §16). For a control the knowledge base has notes on, it opens
	 * those notes in a popover: this works with the assistant off. The popover offers "Ask the
	 * assistant about this" when the assistant is available. For anything else (a results column,
	 * a flag) it shows only while the assistant is available, and asks the assistant.
	 */
	import { CircleHelp } from 'lucide-svelte';
	import { Popover } from 'bits-ui';
	import IconButton from './IconButton.svelte';
	import { assistantAvailable, requestExplain, type ExplainTarget } from './seams';
	import { explainOpenFor } from '$lib/shell/explain';
	import { kbParamsLoaded } from '$lib/ai/kb';
	import { askAssistant } from '$lib/ai/assistant';
	import ExplainPopover from '$lib/components/ai/ExplainPopover.svelte';

	let { target, class: klass = '' }: { target: ExplainTarget; class?: string } = $props();

	const hasNotes = $derived(!!$kbParamsLoaded?.some((p) => p.control === target.id));
	let open = $state(false);

	// "Explain this control" (palette) opens the popover of the control it names.
	$effect(() => {
		if ($explainOpenFor !== null && $explainOpenFor === target.id && hasNotes) {
			open = true;
			explainOpenFor.set(null);
		}
	});
</script>

{#if hasNotes}
	<Popover.Root bind:open>
		<Popover.Trigger class="cq-explain-trigger cq-explain {klass}" aria-label={`Explain ${target.label}`} data-explain={target.id}>
			<CircleHelp size={11} aria-hidden="true" />
		</Popover.Trigger>
		<Popover.Portal>
			<Popover.Content class="cq-popover cq-explain-pop" sideOffset={4} align="start" collisionPadding={8}>
				<ExplainPopover
					controlId={target.id}
					aiAvailable={$assistantAvailable}
					loadParams={async () => $kbParamsLoaded ?? []}
					onask={(message, feature) => {
						open = false;
						askAssistant(message, feature);
					}}
				/>
			</Popover.Content>
		</Popover.Portal>
	</Popover.Root>
{:else if $assistantAvailable}
	<IconButton
		label={`Explain ${target.label}`}
		icon={CircleHelp}
		size={11}
		class="cq-explain {klass}"
		onclick={() => requestExplain(target)}
	/>
{/if}

<style>
	:global(.cq-explain-trigger) {
		display: inline-grid;
		place-items: center;
		width: var(--cq-h-control);
		height: var(--cq-h-control);
		padding: 0;
		border: 0;
		border-radius: var(--cq-r-sm);
		background: transparent;
		color: var(--cq-muted);
		cursor: default;
		flex: none;
	}
	:global(.cq-explain-trigger:hover),
	:global(.cq-explain-trigger[data-state='open']) {
		background: var(--cq-p3);
		color: var(--cq-ink);
	}
	:global(.cq-explain-pop) {
		max-width: 340px;
		padding: 0;
	}
</style>

<script lang="ts">
	/**
	 * The shell's right-hand column for the assistant (spec §16): AssistantPanel docked beside
	 * the workspace, resizable from its left edge, open state and width remembered per login.
	 * It never takes focus by itself: only an explicit open (toggle, Ctrl+Shift+A, palette)
	 * moves focus to its input. Escape inside it closes it and puts focus back where it was.
	 */
	import { tick } from 'svelte';
	import { get } from 'svelte/store';
	import AssistantPanel from '$lib/components/ai/AssistantPanel.svelte';
	import { pendingAsk } from '$lib/ai/assistant';
	import type { AiStatus } from '$lib/ai/types';
	import { getAiStatus } from '$lib/ai/client';
	import Splitter from '$lib/ui/Splitter.svelte';
	import {
		ASSISTANT_WIDTH,
		assistantShown,
		assistantWidth,
		focusAssistantInput,
		setAssistantOpen,
		takeReturnFocus
	} from './assistant';

	let { loadStatus = getAiStatus }: { loadStatus?: () => Promise<AiStatus> } = $props();

	let el = $state<HTMLElement | null>(null);
	let preview = $state<number | null>(null);
	const width = $derived(preview ?? $assistantWidth);

	// An explicit open asks for the input; it may render a moment later (status loading).
	// Requests made before this mount are not ours to act on.
	let handledFocus = get(focusAssistantInput);
	$effect(() => {
		const n = $focusAssistantInput;
		if (!$assistantShown || n === handledFocus || !el) return;
		handledFocus = n;
		void focusInput();
	});

	async function focusInput() {
		for (let i = 0; i < 20; i++) {
			await tick();
			const t = el?.querySelector<HTMLElement>('textarea:not([disabled]), .ai-panel button:not(.close)');
			if (t) {
				t.focus();
				return;
			}
			await new Promise((r) => setTimeout(r, 50));
		}
	}

	async function close() {
		const back = takeReturnFocus();
		const hadFocus = !!el?.contains(document.activeElement);
		setAssistantOpen(false);
		await tick();
		if (!hadFocus) return;
		(back ?? document.querySelector<HTMLElement>('[data-region="main"] [tabindex], [data-region="main"] button, [data-region="main"] input'))?.focus();
	}

	function onkeydown(e: KeyboardEvent) {
		if (e.key === 'Escape' && !e.defaultPrevented) {
			e.preventDefault();
			e.stopPropagation();
			void close();
		}
	}
</script>

{#if $assistantShown}
	<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
	<aside
		bind:this={el}
		class="cq-assistant-slot"
		data-region="panel"
		aria-label="Assistant"
		data-testid="assistant-slot"
		style:width="{width}px"
		{onkeydown}
	>
		<Splitter
			class="cq-assistant-split"
			orientation="vertical"
			label="Resize assistant"
			value={width}
			min={ASSISTANT_WIDTH.min}
			max={ASSISTANT_WIDTH.max}
			invert
			onchange={(v) => (preview = v)}
			oncommit={(v) => {
				preview = null;
				$assistantWidth = v;
			}}
			onreset={() => ($assistantWidth = ASSISTANT_WIDTH.initial)}
			ontoggle={() => void close()}
		/>
		<AssistantPanel {loadStatus} ask={$pendingAsk} onasked={() => pendingAsk.set(null)} onclose={() => void close()} />
	</aside>
{/if}

<style>
	.cq-assistant-slot {
		position: relative;
		flex: none;
		display: flex;
		flex-direction: column;
		min-height: 0;
		max-width: 45vw;
		background: var(--cq-p1);
		border-left: 1px solid var(--cq-gutter);
		z-index: 1;
	}
	.cq-assistant-slot :global(.cq-assistant-split) {
		left: -3px;
	}
	/* "Take me there" and applied proposals highlight the control (lib/ai/controls.ts). */
	:global(.cq-ai-highlight) {
		outline: 2px solid var(--cq-accent) !important;
		outline-offset: 2px;
		transition: outline-color var(--cq-dur) var(--cq-ease);
	}
</style>

<!--
  The thin mount for now: a toggle button and Ctrl+Shift+A open AssistantPanel
  as an overlay drawer on the right. Under Studio Panels the panel mounts in
  the reserved right-hand slot instead and this file goes.

  The toggle is shown to an administrator always, and to everyone else only
  when the assistant is usable or just needs the notice accepted (spec §10.2:
  "non-admin: toggle hidden" when it is not set up). Props: loadStatus, admin.
-->
<script lang="ts">
	import { tick } from 'svelte';
	import { assistantOpen, pendingAsk } from '$lib/ai/assistant';
	import { getAiStatus } from '$lib/ai/client';
	import type { AiStatus } from '$lib/ai/types';
	import { authToken } from '$stores/auth';
	import AssistantPanel from './AssistantPanel.svelte';

	let { loadStatus = getAiStatus, admin = false }: { loadStatus?: () => Promise<AiStatus>; admin?: boolean } =
		$props();

	let status = $state<AiStatus | null>(null);
	let toggle = $state<HTMLButtonElement | null>(null);
	let drawer = $state<HTMLElement | null>(null);

	// The status needs a login: ask only once signed in, again for every new login and
	// whenever the panel closes (an administrator may have just turned the assistant on).
	// Asking before sign-in got a 401 (seen in the live smoke) and hid the toggle for good.
	$effect(() => {
		const signedIn = !!$authToken;
		void $assistantOpen;
		if (!signedIn) {
			status = null;
			return;
		}
		loadStatus().then(
			(s) => (status = s),
			() => (status = null)
		);
	});

	let showToggle = $derived(admin || !!status?.available);

	async function setOpen(open: boolean) {
		assistantOpen.set(open);
		await tick();
		if (open) drawer?.querySelector<HTMLElement>('textarea, button')?.focus();
		else toggle?.focus();
	}

	function onKey(e: KeyboardEvent) {
		if (e.ctrlKey && e.shiftKey && (e.key === 'A' || e.key === 'a')) {
			e.preventDefault();
			void setOpen(!$assistantOpen);
		} else if (e.key === 'Escape' && $assistantOpen) {
			void setOpen(false);
		}
	}
</script>

<svelte:window onkeydown={onKey} />

{#if showToggle}
	<button
		type="button"
		class="ai-toggle"
		bind:this={toggle}
		aria-expanded={$assistantOpen}
		aria-controls="ai-drawer"
		title="Assistant (Ctrl+Shift+A)"
		onclick={() => setOpen(!$assistantOpen)}
	>
		Assistant
	</button>
{/if}

{#if $assistantOpen}
	<aside id="ai-drawer" class="ai-drawer" bind:this={drawer} aria-label="Assistant panel">
		<AssistantPanel {loadStatus} ask={$pendingAsk} onasked={() => pendingAsk.set(null)} onclose={() => setOpen(false)} />
	</aside>
{/if}

<style>
	.ai-toggle {
		position: fixed;
		right: 16px;
		bottom: 16px;
		z-index: 900;
		padding: 6px 12px;
		border-radius: 16px;
		border: 1px solid var(--border, #ccc);
		background: var(--bg-card, #fff);
		cursor: pointer;
	}
	/* "Take me there" and applied proposals highlight the control (lib/ai/controls.ts). */
	:global(.cq-ai-highlight) {
		outline: 2px solid var(--accent, #f5b400);
		outline-offset: 2px;
		transition: outline-color 0.3s;
	}
	.ai-drawer {
		position: fixed;
		top: 0;
		right: 0;
		bottom: 0;
		width: min(420px, 100vw);
		z-index: 950;
		background: var(--bg-card, #fff);
		border-left: 1px solid var(--border, #ccc);
		box-shadow: -4px 0 16px rgba(0, 0, 0, 0.15);
	}
</style>

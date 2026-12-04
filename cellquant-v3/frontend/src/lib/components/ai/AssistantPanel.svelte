<!--
  The assistant panel: a column that mounts anywhere (an overlay drawer now,
  the Studio Panels right-hand slot later).

  Props (all optional; defaults are the app's real ones):
    chat         ChatStore                  the conversation
    loadStatus   () => Promise<AiStatus>    GET /ai/status
    accept       (version) => Promise       POST /ai/consent
    context      () => Promise<SendContext> route, screen, focused control, settings
    deps         ApplyDeps                  for proposal cards
    ask          {message, feature} | null  a question to send once (Explain, Setup helper)
    onclose      () => void                 shows a Close button when given

  States: loading, offline (status unreachable), unavailable (the engine's
  reason: not set up, turned off, test connection problems), consent (first-use
  notice), over budget, ready. Model text is rendered with SafeText only.
-->
<script lang="ts">
	import './ai.css';
	import { onMount } from 'svelte';
	import { applyDeps, assistantChat, currentContext } from '$lib/ai/assistant';
	import { fmtUnits, MSG_OFFLINE, type ChatStore, type SendContext } from '$lib/ai/chat';
	import { getAiStatus, postConsent } from '$lib/ai/client';
	import type { ApplyDeps } from '$lib/ai/apply';
	import type { AiStatus, Feature } from '$lib/ai/types';
	import ConsentNotice from './ConsentNotice.svelte';
	import ProposalCard from './ProposalCard.svelte';
	import SafeText from './SafeText.svelte';

	let {
		chat = assistantChat,
		loadStatus = getAiStatus,
		accept = postConsent,
		context = currentContext,
		deps = applyDeps,
		ask = null,
		onasked,
		onclose
	}: {
		chat?: ChatStore;
		loadStatus?: () => Promise<AiStatus>;
		accept?: (version: number) => Promise<unknown>;
		context?: () => Promise<SendContext>;
		deps?: ApplyDeps;
		ask?: { message: string; feature: Feature } | null;
		onasked?: () => void;
		onclose?: () => void;
	} = $props();

	const MAX_CHARS = 4000;
	let status = $state<AiStatus | null>(null);
	let offline = $state(false);
	let declined = $state(false);
	let draft = $state('');
	let input = $state<HTMLTextAreaElement | null>(null);
	let list = $state<HTMLElement | null>(null);

	async function refresh() {
		try {
			status = await loadStatus();
			offline = false;
		} catch {
			offline = true;
		}
	}
	onMount(() => {
		void refresh();
	});

	let used = $derived($chat.usage?.used ?? status?.used_today ?? 0);
	let budget = $derived($chat.usage?.budget ?? status?.daily_budget ?? 0);
	let overBudget = $derived(budget > 0 && used >= budget);
	let busy = $derived($chat.phase !== 'idle');
	let isTestConnection = $derived(status?.provider === 'claude-cli');
	let view = $derived(
		offline
			? 'offline'
			: !status
				? 'loading'
				: !status.available
					? 'unavailable'
					: status.consent_required || $chat.consentRequired
						? 'consent'
						: 'ready'
	);

	async function send(message: string, feature: Feature = 'chat') {
		if (!message.trim() || busy || view !== 'ready' || overBudget) return;
		const ctx = await context();
		await chat.send(message.slice(0, MAX_CHARS), feature, ctx);
		void refresh();
	}

	function submit(e: Event) {
		e.preventDefault();
		const m = draft;
		draft = '';
		void send(m);
	}

	function onKey(e: KeyboardEvent) {
		if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) submit(e);
	}

	// A question from elsewhere (Explain, Setup helper) is sent once the panel is ready.
	// Each question object is sent once, even if the caller keeps passing it.
	let handled: object | null = null;
	$effect(() => {
		if (ask && ask !== handled && view === 'ready' && !busy) {
			const q = ask;
			handled = q;
			onasked?.();
			void send(q.message, q.feature);
		}
	});

	// Keep the newest message in view while text streams in.
	$effect(() => {
		void $chat.messages.length;
		void $chat.messages[$chat.messages.length - 1]?.text;
		list?.scrollTo?.({ top: list.scrollHeight });
	});

	async function onAccepted() {
		await refresh();
		input?.focus();
	}
</script>

<section class="ai-panel cq-ai" aria-label="Assistant">
	<header class="bar">
		<h2 class="name">Assistant</h2>
		{#if status?.provider_label}
			<span class="provider" class:test={isTestConnection}>{status.provider_label}</span>
		{/if}
		{#if onclose}<button type="button" class="close ghost" onclick={() => onclose?.()} aria-label="Close assistant" title="Close (Esc)">×</button>{/if}
	</header>

	{#if view === 'loading'}
		<p class="state">Loading…</p>
	{:else if view === 'offline'}
		<p class="state" role="alert">{MSG_OFFLINE}</p>
		<button type="button" onclick={refresh}>Try again</button>
	{:else if view === 'unavailable'}
		<p class="state">{status?.reason}</p>
	{:else if view === 'consent' && status}
		{#if declined}
			<p class="state">The assistant stays off until you accept the notice.</p>
			<button type="button" onclick={() => (declined = false)}>Show the notice again</button>
		{:else}
			<ConsentNotice
				notice={status.notice}
				version={status.notice_version}
				{accept}
				onaccepted={onAccepted}
				ondeclined={() => {
					declined = true;
					onclose?.();
				}}
			/>
		{/if}
	{:else}
		<div class="messages" bind:this={list}>
			{#if $chat.messages.length === 0}
				<p class="empty">Ask how to set up your experiment, where a setting is, or what a setting does.</p>
			{/if}
			{#each $chat.messages as m (m.id)}
				<div class="msg {m.role}">
					{#if m.role === 'user'}
						<p class="you">{m.text}</p>
					{:else}
						{#if m.text}<SafeText text={m.text} />{/if}
						{#each m.proposals as p (p.id)}<ProposalCard proposal={p} {deps} />{/each}
						{#if m.error}<p class="error" role="alert">{m.error.message}</p>{/if}
					{/if}
				</div>
			{/each}
		</div>

		<p class="live" role="status" aria-live="polite">
			{#if $chat.phase === 'cancelling'}Stopping…{:else if busy}{$chat.status ?? 'Thinking…'}{/if}
		</p>

		{#if overBudget}
			<p class="state">You have used today's AI allowance ({fmtUnits(used)} of {fmtUnits(budget)}). It resets at midnight. An administrator can raise it.</p>
		{/if}

		<form class="ask" onsubmit={submit}>
			<label for="ai-input">Ask the assistant</label>
			<textarea
				id="ai-input"
				bind:this={input}
				bind:value={draft}
				maxlength={MAX_CHARS}
				rows="3"
				disabled={overBudget}
				onkeydown={onKey}
			></textarea>
			<div class="actions">
				{#if busy}
					<button type="button" onclick={() => chat.cancel()} disabled={$chat.phase === 'cancelling'}>Stop</button>
				{:else}
					<button type="submit" class="primary" disabled={!draft.trim() || overBudget}>Send</button>
				{/if}
				<button type="button" class="ghost" onclick={() => chat.reset()} disabled={$chat.messages.length === 0}>New conversation</button>
			</div>
		</form>
	{/if}

	<!-- Usage only where the assistant can be used: no "0 of 300k" beside an unavailable assistant. -->
	{#if status?.available && budget > 0}
		<p class="usage">Today: {fmtUnits(used)} of {fmtUnits(budget)}</p>
	{/if}
</section>

<style>
	.ai-panel {
		display: flex;
		flex-direction: column;
		height: 100%;
		min-height: 0;
		box-sizing: border-box;
	}
	.bar {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
		min-height: var(--cq-h-panel-head);
		padding: 0 var(--cq-s2) 0 var(--cq-s5);
		background: var(--cq-p2);
		border-bottom: 1px solid var(--cq-line-2);
		flex: none;
	}
	.name {
		flex: 1;
		margin: 0;
		font-size: var(--cq-fs-base);
		font-weight: 600;
		color: var(--cq-ink);
	}
	.provider {
		font-size: var(--cq-fs-xs);
		color: var(--cq-faint-aa);
	}
	.provider.test {
		font-weight: 600;
		color: var(--cq-warn);
	}
	.close {
		width: 20px;
		justify-content: center;
		padding: 0;
		font-size: 14px;
	}
	.state {
		margin: var(--cq-s5);
		color: var(--cq-muted);
	}
	.ai-panel > button,
	.ai-panel > :global(.consent) {
		margin: 0 var(--cq-s5) var(--cq-s5);
	}
	.ai-panel > button {
		align-self: flex-start;
	}
	.messages {
		flex: 1;
		min-height: 0;
		overflow-y: auto;
		padding: var(--cq-s4) var(--cq-s5);
		user-select: text;
	}
	.empty {
		color: var(--cq-faint-aa);
	}
	.msg {
		margin-bottom: var(--cq-s5);
	}
	.msg.user .you {
		margin: 0;
		padding: var(--cq-s3) var(--cq-s4);
		border-radius: var(--cq-r-sm);
		background: var(--cq-p0);
		white-space: pre-wrap;
		overflow-wrap: anywhere;
	}
	.msg.assistant {
		overflow-wrap: anywhere;
	}
	.live {
		min-height: 1.4em;
		margin: 0;
		padding: 0 var(--cq-s5);
		font-size: var(--cq-fs-xs);
		color: var(--cq-muted);
		flex: none;
	}
	.ask {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s3);
		padding: var(--cq-s4) var(--cq-s5);
		border-top: 1px solid var(--cq-line-2);
		flex: none;
	}
	.ask label {
		font-size: var(--cq-fs-xs);
		color: var(--cq-faint-aa);
	}
	.ask textarea {
		width: 100%;
		box-sizing: border-box;
		resize: vertical;
		min-height: 48px;
	}
	.actions {
		display: flex;
		gap: var(--cq-s3);
	}
	.usage {
		margin: 0;
		padding: 0 var(--cq-s5) var(--cq-s3);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		color: var(--cq-faint-aa);
		flex: none;
	}
</style>

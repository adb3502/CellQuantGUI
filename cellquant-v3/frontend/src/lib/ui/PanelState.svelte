<script lang="ts">
	import type { Snippet } from 'svelte';
	import Button from './Button.svelte';
	import Skeleton from './Skeleton.svelte';
	import DelayedSpinner from './DelayedSpinner.svelte';
	import ArtEmpty from '$lib/art/ArtEmpty.svelte';

	let {
		state,
		empty,
		error,
		onretry,
		skeleton = 'rows',
		art,
		children
	}: {
		state: 'ready' | 'loading' | 'empty' | 'error';
		/** A title, one sentence saying what to do, and at most one action. */
		empty?: { title: string; body?: string; action?: { label: string; run: () => void } };
		/** What failed, in plain words (the engine's detail when there is one). */
		error?: string;
		onretry?: () => void;
		/** The loading shape; 'none' shows a spinner after 150 ms instead. */
		skeleton?: 'rows' | 'kv' | 'grid' | 'none';
		/** Empty only: show the message beside a bundled micrograph (lib/art), for a whole empty workspace. */
		art?: { id: string; motif?: 'static' | 'trace' | 'light' | 'merge' | 'focus' };
		children: Snippet;
	} = $props();
</script>

{#if state === 'ready'}
	{@render children()}
{:else if state === 'loading'}
	{#if skeleton === 'none'}
		<DelayedSpinner label="Loading…" />
	{:else}
		<div class="cq-state loading" role="status" aria-busy="true">
			<span class="cq-visually-hidden">Loading…</span>
			<Skeleton kind={skeleton} />
		</div>
	{/if}
{:else if state === 'empty' && art && empty}
	<ArtEmpty id={art.id} motif={art.motif} title={empty.title} body={empty.body}>
		{#if empty.action}<Button variant="primary" onclick={empty.action.run}>{empty.action.label}</Button>{/if}
	</ArtEmpty>
{:else if state === 'empty'}
	<div class="cq-state message">
		{#if empty}
			<p class="title">{empty.title}</p>
			{#if empty.body}<p class="body">{empty.body}</p>{/if}
			{#if empty.action}<Button onclick={empty.action.run}>{empty.action.label}</Button>{/if}
		{/if}
	</div>
{:else}
	<div class="cq-state message" role="alert">
		<p class="title">Could not load this</p>
		{#if error}<p class="body error">{error}</p>{/if}
		{#if onretry}<Button onclick={onretry}>Retry</Button>{/if}
	</div>
{/if}

<style>
	.cq-state {
		flex: 1;
		min-height: 0;
	}
	.loading {
		overflow: hidden;
	}
	.message {
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		gap: 6px;
		padding: var(--cq-s8) var(--cq-s7);
		text-align: center;
	}
	.title {
		margin: 0;
		color: var(--cq-ink);
		font-weight: 600;
	}
	.body {
		max-width: 46ch;
		margin: 0 0 6px;
		color: var(--cq-muted);
		user-select: text;
	}
	.cq-visually-hidden {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip: rect(0 0 0 0);
		white-space: nowrap;
	}
</style>

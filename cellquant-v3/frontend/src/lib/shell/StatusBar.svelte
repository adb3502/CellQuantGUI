<script lang="ts">
	/**
	 * The status area (spec §8.4): engine state, then what the workspace adds. Failed offers
	 * Restart engine and Open engine log (the EngineGate commands).
	 */
	import { invoke } from '@tauri-apps/api/core';
	import { engine, isDesktop } from '$api/base';
	import { unsavedEdits } from '$lib/editor/state';
	import { statusExtra } from './context-bar';
	import { currentWorkspace } from './workspaces';
	import type { Snippet } from 'svelte';
	import type { SystemStatus } from '$api/types';
	import { gpuLabel, systemStatus } from './status';
	import type { Readable } from 'svelte/store';

	let { extra, status = systemStatus }: { extra?: Snippet; status?: Readable<SystemStatus | null> } = $props();

	const gpu = $derived(gpuLabel($status));

	let busy = $state(false);

	async function run(command: 'engine_restart' | 'open_engine_log') {
		if (!isDesktop()) return;
		busy = true;
		try {
			await invoke(command);
		} catch {
			// The engine state event (or the unchanged status) says what happened.
		} finally {
			busy = false;
		}
	}

	const engineState = $derived($engine.state);
	const label = $derived(engineState === 'Starting' ? 'Starting engine…' : engineState === 'Ready' ? 'Ready' : 'Failed');
	const showUnsaved = $derived($unsavedEdits && $currentWorkspace?.id !== 'edit');
</script>

<div class="cq-status cq-chrome" role="status">
	<span class="item engine" data-testid="status-engine" data-state={engineState} title={$engine.error ?? undefined}>
		<span class="dot {engineState}" aria-hidden="true"></span>
		{label}
	</span>
	{#if engineState === 'Failed'}
		<button type="button" class="link" disabled={busy} onclick={() => run('engine_restart')}>Restart engine</button>
		<button type="button" class="link" disabled={busy} onclick={() => run('open_engine_log')}>Open engine log</button>
	{/if}
	{#if gpu && engineState === 'Ready'}
		<span class="item" class:warn={gpu.startsWith('Waiting')} data-testid="status-gpu">{gpu}</span>
	{/if}
	{#if extra}{@render extra()}{/if}
	{#if showUnsaved}
		<a class="item warn" href="/editor" data-testid="status-unsaved">Unsaved edits</a>
	{/if}
	{#if $statusExtra}<span class="item">{@render $statusExtra()}</span>{/if}
</div>

<style>
	.cq-status {
		display: flex;
		align-items: center;
		gap: 14px;
		margin-left: auto;
		padding-right: var(--cq-s4);
		color: var(--cq-muted);
		white-space: nowrap;
		flex: none;
	}
	.item {
		display: inline-flex;
		align-items: center;
		gap: var(--cq-s3);
	}
	.dot {
		width: 7px;
		height: 7px;
		border-radius: 50%;
		background: var(--cq-faint);
	}
	.dot.Ready {
		background: var(--cq-ok);
	}
	.dot.Starting {
		background: var(--cq-accent);
	}
	.dot.Failed {
		background: var(--cq-bad);
	}
	.link {
		height: 20px;
		padding: 0 var(--cq-s3);
		border: 0;
		border-radius: var(--cq-r-sm);
		background: var(--cq-p3);
		color: var(--cq-ink);
		cursor: default;
	}
	.link:hover:not(:disabled) {
		background: var(--cq-palette-line);
	}
	.link:disabled {
		color: var(--cq-faint);
	}
	.warn {
		color: var(--cq-warn);
		text-decoration: none;
	}
</style>

<script lang="ts">
	import type { Snippet } from 'svelte';
	import { invoke } from '@tauri-apps/api/core';
	import { engine } from '$api/base';

	let { children }: { children: Snippet } = $props();

	let busy = $state(false);

	async function run(command: 'engine_restart' | 'open_engine_log') {
		busy = true;
		try {
			await invoke(command);
		} catch {
			// The state event (or the unchanged panel) tells the user what happened.
		} finally {
			busy = false;
		}
	}
</script>

{#if $engine.state === 'Starting'}
	<div class="engine-bar font-ui" role="status">Starting analysis engine…</div>
{/if}

<!-- Children stay mounted through Starting and Failed so a transient engine
     restart does not throw away what is on screen. -->
{@render children()}

{#if $engine.state === 'Failed'}
	<div class="engine-failed" role="alertdialog" aria-labelledby="engine-failed-title">
		<div class="panel font-ui">
			<h2 id="engine-failed-title">The analysis engine stopped</h2>
			<p class="detail">{$engine.error ?? 'It did not start.'}</p>
			<div class="actions">
				<button type="button" disabled={busy} onclick={() => run('engine_restart')}>Retry</button>
				<button type="button" disabled={busy} onclick={() => run('open_engine_log')}>Show log</button>
			</div>
		</div>
	</div>
{/if}

<style>
	.engine-bar {
		position: fixed;
		top: var(--cq-h-title);
		left: 0;
		right: 0;
		z-index: 1000;
		padding: 4px 12px;
		font-size: 12px;
		text-align: center;
		color: var(--text);
		background: var(--accent-soft);
		border-bottom: 1px solid var(--border);
	}

	/* Below the title bar and above the status bar, so the window can still be closed. */
	.engine-failed {
		position: fixed;
		inset: var(--cq-h-title) 0 var(--cq-h-bottom) 0;
		z-index: 2000;
		display: flex;
		align-items: center;
		justify-content: center;
		background: var(--bg);
	}

	.panel {
		max-width: 520px;
		padding: 24px 28px;
		background: var(--bg-elevated);
		border: 1px solid var(--border);
		border-radius: 8px;
		color: var(--text);
	}

	h2 {
		margin: 0 0 8px;
		font-size: 16px;
	}

	.detail {
		margin: 0 0 16px;
		font-size: 13px;
		white-space: pre-wrap;
		word-break: break-word;
		color: var(--text-muted);
	}

	.actions {
		display: flex;
		gap: 8px;
	}

	button {
		padding: 6px 14px;
		border: 1px solid var(--border);
		border-radius: 6px;
		background: var(--bg-hover);
		color: var(--text);
		cursor: pointer;
	}

	button:disabled {
		opacity: 0.6;
		cursor: default;
	}
</style>

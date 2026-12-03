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
	<div class="engine-bar" role="status">Starting analysis engine…</div>
{/if}

<!-- Children stay mounted through Starting and Failed so a transient engine
     restart does not throw away what is on screen. -->
{@render children()}

{#if $engine.state === 'Failed'}
	<div class="engine-failed" role="alertdialog" aria-labelledby="engine-failed-title">
		<div class="panel">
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
	/* The status bar shows "Starting engine…"; this stays for screen readers (and its text). */
	.engine-bar {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip: rect(0 0 0 0);
		white-space: nowrap;
	}

	/* Below the title bar and above the status bar, so the window can still be closed. */
	.engine-failed {
		position: fixed;
		inset: var(--cq-h-title) 0 var(--cq-h-bottom) 0;
		z-index: var(--cq-z-dialog);
		display: flex;
		align-items: center;
		justify-content: center;
		background: var(--cq-bg);
	}

	.panel {
		max-width: 520px;
		padding: var(--cq-s8);
		background: var(--cq-p1);
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-xl);
		box-shadow: var(--cq-e1);
		color: var(--cq-ink);
	}

	h2 {
		margin: 0 0 var(--cq-s4);
		font-size: var(--cq-fs-lg);
		font-weight: 600;
	}

	.detail {
		margin: 0 0 var(--cq-s7);
		font-size: var(--cq-fs-md);
		white-space: pre-wrap;
		word-break: break-word;
		color: var(--cq-muted);
		user-select: text;
	}

	.actions {
		display: flex;
		gap: var(--cq-s4);
	}

	button {
		height: var(--cq-h-control);
		padding: 0 var(--cq-s5);
		border: 0;
		border-radius: var(--cq-r-sm);
		background: var(--cq-p3);
		color: var(--cq-ink);
		cursor: default;
	}

	button:first-child {
		background: var(--cq-accent);
		color: var(--cq-on-accent);
		font-weight: 600;
	}

	button:disabled {
		color: var(--cq-faint);
	}
</style>

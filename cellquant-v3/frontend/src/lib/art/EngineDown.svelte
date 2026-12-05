<!--
  The analysis engine did not start, or stopped. The launch plate stays, dimmed, with the
  outlines it had: nothing more will be drawn until the engine is back. The column says what
  happened in the engine's own words and offers the two things that help.
-->
<script lang="ts">
	import Button from '$lib/ui/Button.svelte';
	import PlateLayout from './PlateLayout.svelte';
	import { PLATES } from './catalog';

	let {
		error = null,
		logPath = '',
		everReady = false,
		busy = false,
		onretry,
		onlog
	}: {
		error?: string | null;
		logPath?: string;
		/** The engine ran earlier in this session (it stopped, rather than never started). */
		everReady?: boolean;
		busy?: boolean;
		onretry: () => void;
		onlog: () => void;
	} = $props();

	let retry = $state<HTMLElement | null>(null);
	$effect(() => {
		retry?.querySelector('button')?.focus();
	});
</script>

<!-- cq-workspace: no page padding from the shell (this is a direct child of the main area). -->
<div class="engine-down engine-failed cq-workspace" role="alertdialog" aria-labelledby="engine-down-title" aria-describedby="engine-down-detail">
	<PlateLayout id={PLATES.launch} motif="static" stalled data-testid="engine-down">
		<div class="body">
			<h1 id="engine-down-title">
				{everReady ? 'The analysis engine stopped' : 'The analysis engine did not start'}
			</h1>
			<p id="engine-down-detail" class="detail">{error ?? 'It exited without saying why.'}</p>
			<p class="help">
				Retry starts it again. If it fails the same way, the log has the full message for whoever looks
				after this computer.
			</p>
			<div class="actions" bind:this={retry}>
				<Button variant="primary" disabled={busy} onclick={onretry} data-testid="engine-retry">Retry</Button>
				<Button disabled={busy} onclick={onlog}>Show log</Button>
			</div>
			{#if logPath}<p class="path" title={logPath}>{logPath}</p>{/if}
		</div>
	</PlateLayout>
</div>

<style>
	/* Below the title bar and above the status bar, so the window can still be moved and closed. */
	.engine-down {
		position: fixed;
		inset: var(--cq-h-title) 0 var(--cq-h-bottom) 0;
		z-index: var(--cq-z-dialog);
		display: flex;
		background: #000;
	}
	.engine-down > :global(*) {
		flex: 1;
	}
	.body {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s5);
	}
	h1 {
		margin: 0;
		color: var(--cq-ink);
		font-size: var(--cq-fs-xl);
		font-weight: 600;
		line-height: 1.25;
	}
	.detail {
		margin: 0;
		padding: var(--cq-s4) 0;
		border-top: 1px solid var(--cq-line);
		border-bottom: 1px solid var(--cq-line);
		color: var(--cq-bad);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		line-height: 1.5;
		white-space: pre-wrap;
		word-break: break-word;
		max-height: 30vh;
		overflow: auto;
		user-select: text;
	}
	.help {
		margin: 0;
		color: var(--cq-muted);
		line-height: 1.5;
	}
	.actions {
		display: flex;
		gap: var(--cq-s4);
	}
	.path {
		margin: 0;
		color: var(--cq-faint-aa);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-xs);
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		user-select: text;
	}
</style>

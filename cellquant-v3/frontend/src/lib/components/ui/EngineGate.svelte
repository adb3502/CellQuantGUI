<script lang="ts">
	import type { Snippet } from 'svelte';
	import { invoke } from '@tauri-apps/api/core';
	import { engine } from '$api/base';
	import EngineDown from '$lib/art/EngineDown.svelte';
	import Reconnecting from '$lib/art/Reconnecting.svelte';

	let { children }: { children: Snippet } = $props();

	let busy = $state(false);
	// Once Ready, a later Starting is a reconnect and a later Failed is a stop, not a failed start.
	let everReady = $state(false);
	$effect(() => {
		if ($engine.state === 'Ready') everReady = true;
	});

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

{#if $engine.state === 'Starting' && everReady}
	<Reconnecting />
{/if}

{#if $engine.state === 'Failed'}
	<EngineDown
		error={$engine.error}
		logPath={$engine.log_path}
		{everReady}
		{busy}
		onretry={() => run('engine_restart')}
		onlog={() => run('open_engine_log')}
	/>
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
</style>

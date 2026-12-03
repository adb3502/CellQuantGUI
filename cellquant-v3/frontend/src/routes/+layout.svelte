<script lang="ts">
	import { onMount } from 'svelte';
	import '../app.css';
	import '$lib/ui/fonts';
	import { page } from '$app/stores';
	import { sessionId } from '$stores/session';
	import { segRunning } from '$stores/segmentation';
	import { authToken, isAdmin, restoreSession } from '$stores/auth';
	import { experimentPath } from '$stores/experiment';
	import { getMe } from '$api/client';
	import { engine, isDesktop } from '$api/base';
	import { onExitRequested } from '$lib/desktop';
	import { flushAll } from '$lib/editor/core';
	import { unsavedEdits, watchSaveEvents } from '$lib/editor/state';
	import { watchEngineRestart } from '$lib/engineRestart';
	import { releaseCurrentExperiment } from '$lib/signout';
	import { get } from 'svelte/store';
	import EngineGate from '$components/ui/EngineGate.svelte';
	import FolderDrop from '$components/ui/FolderDrop.svelte';
	import ReadOnlyBanner from '$components/ui/ReadOnlyBanner.svelte';
	import Toasts from '$components/ui/Toasts.svelte';
	import { ApiError } from '$api/client';
	import { goto, preloadCode } from '$app/navigation';
	import type { Snippet } from 'svelte';
	import AppShell from '$lib/shell/AppShell.svelte';
	import { installAppKeys } from '$lib/keys/dispatch';
	import { runCommand } from '$lib/shell/commands';
	import { registerWorkspaceCommands, WORKSPACES } from '$lib/shell/workspaces';
	import { noteSwitchInput } from '$lib/shell/perf';
	import { watchJobs } from '$lib/shell/status';
	import { installNativeGuard } from '$lib/shell/native';
	import { setNativeTitle, signalReady } from '$lib/shell/window';

	let { children }: { children: Snippet } = $props();

	let authReady = $state(false);

	// Pages that don't need auth
	const publicPaths = ['/login'];

	// Sign in from a remembered login (desktop) once the engine can check it.
	let restoreStarted = false;
	$effect(() => {
		if ($engine.state !== 'Ready' || restoreStarted) return;
		restoreStarted = true;
		void (async () => {
			await restoreSession(getMe);
			const here = $page.url.pathname;
			if (!$authToken && !publicPaths.includes(here)) goto('/login');
			else if ($authToken && publicPaths.includes(here)) goto('/experiment');
			authReady = true;
		})();
	});

	// The webview behaves like a window, not a browser page (no reload, back, browser menu).
	onMount(() => installNativeGuard());

	// The window is hidden until the shell has painted (two frames: laid out, then shown).
	onMount(() => {
		requestAnimationFrame(() => requestAnimationFrame(() => signalReady()));
	});

	// App shortcuts run commands; Shift+1…5 run the workspace commands registered here.
	onMount(() => {
		const offCmds = registerWorkspaceCommands((href) => goto(href), () => get(isAdmin));
		const offKeys = installAppKeys((a, e) => {
			if (a.startsWith('workspace.')) noteSwitchInput(e.timeStamp);
			void runCommand(a);
		});
		return () => {
			offKeys();
			offCmds();
		};
	});

	// Route code for every workspace loads right after sign-in, so a switch never waits for it.
	let preloaded = false;
	$effect(() => {
		if (!authReady || !$authToken || preloaded) return;
		preloaded = true;
		for (const w of WORKSPACES) void preloadCode(w.href).catch(() => {});
	});

	// The open experiment's folder name, for the title bar, the window title and Alt+Tab.
	const project = $derived($experimentPath ? ($experimentPath.split(/[\/]/).filter(Boolean).pop() ?? null) : null);
	$effect(() => {
		const title = project ? `CellQuant — ${project}` : 'CellQuant';
		document.title = title;
		void setNativeTitle(title).catch(() => {});
	});

	// Taskbar progress and job notifications (desktop only).
	onMount(() => watchJobs());

	// A restarted engine has forgotten the open folder: start over from Experiment.
	onMount(() => watchEngineRestart());

	// The editor's save states, for every image (closing ones save in the background).
	onMount(() => watchSaveEvents());

	// Closing the window saves the editor's unsaved edits, then releases the
	// open experiment's lock (never for long).
	onMount(() =>
		onExitRequested({
			pending: () => (get(sessionId) !== null && get(authToken) !== null) || get(unsavedEdits),
			flush: async () => {
				const report = await flushAll();
				// The window is closing: nobody would see a notice. Each of these is in its
				// image's journal, and the next open of that image offers to recover it.
				if (report.failed.length) console.warn('Not saved before closing (kept in the edit journal):', report.failed);
				return report;
			},
			cleanup: releaseCurrentExperiment
		})
	);

	// Redirect to login if token disappears mid-session
	$effect(() => {
		if (authReady && !$authToken && !publicPaths.includes($page.url.pathname)) {
			goto('/login');
		}
	});

	// Browser dev only: in the desktop app a beforeunload prompt hangs the
	// WebView2 renderer on full-page navigation (sign-out reloads the page).
	function handleBeforeUnload(e: BeforeUnloadEvent) {
		if (isDesktop()) return;
		if ($sessionId || $segRunning) {
			e.preventDefault();
		}
	}

	// A refusal (read-only project, busy project) was already shown as a notice
	// where the call was made; a call nobody awaited must not also log an
	// unhandled rejection.
	function handleUnhandledRejection(e: PromiseRejectionEvent) {
		if (e.reason instanceof ApiError && (e.reason.status === 423 || e.reason.status === 409)) {
			e.preventDefault();
		}
	}

	// On login page: render bare (no shell)
	let isPublic = $derived(publicPaths.includes($page.url.pathname));
</script>

<svelte:window onbeforeunload={handleBeforeUnload} onunhandledrejection={handleUnhandledRejection} />

<AppShell {project} bare={!isPublic && !authReady}>
	{#snippet banner()}{#if !isPublic && authReady}<ReadOnlyBanner />{/if}{/snippet}
	<EngineGate>
		{#if isPublic || authReady}
			{@render children()}
		{/if}
	</EngineGate>
</AppShell>
<FolderDrop />
<Toasts />

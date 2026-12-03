<script lang="ts">
	import { onMount } from 'svelte';
	import '../app.css';
	import '$lib/ui/fonts';
	import Sidebar from '$components/layout/Sidebar.svelte';
	import Header from '$components/layout/Header.svelte';
	import { sidebarCollapsed } from '$stores/ui';
	import { page } from '$app/stores';
	import { sessionId } from '$stores/session';
	import { segRunning } from '$stores/segmentation';
	import { authToken, restoreSession } from '$stores/auth';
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
	import { goto } from '$app/navigation';
	import type { Snippet } from 'svelte';
	import TitleBar from '$lib/shell/TitleBar.svelte';
	import { installNativeGuard } from '$lib/shell/native';
	import { signalReady } from '$lib/shell/window';

	let { children }: { children: Snippet } = $props();

	let collapsed = $derived($sidebarCollapsed);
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

	// Page titles
	const pageTitles: Record<string, string> = {
		'/experiment': 'Experiment Setup',
		'/segmentation': 'Segmentation',
		'/tracking': 'Cell Tracking',
		'/video': 'Video Analytics',
		'/sabetagal': 'SA-β-gal Analytics',
		'/editor': 'Mask Editor',
		'/training': 'Model Training',
		'/quantification': 'Quantification',
		'/results': 'Results & Export',
		'/logs': 'Analysis Log',
		'/admin': 'Administration'
	};

	let pageTitle = $derived(pageTitles[$page.url.pathname] ?? 'CellQuant');

	// On login page: render bare (no shell)
	let isPublic = $derived(publicPaths.includes($page.url.pathname));
</script>

<svelte:window onbeforeunload={handleBeforeUnload} onunhandledrejection={handleUnhandledRejection} />

<div class="cq-frame">
<TitleBar workspace={isPublic ? null : pageTitle} />
<div class="cq-frame-body">
<EngineGate>
{#if isPublic}
	{@render children()}
{:else if authReady}
	<div class="app-shell" class:collapsed>
		<Sidebar />
		<div class="app-main">
			<Header title={pageTitle} />
			<ReadOnlyBanner />
			<main class="app-content">
				{@render children()}
			</main>
		</div>
	</div>
{/if}
	<FolderDrop />
</EngineGate>
</div>
</div>
<Toasts />

<style>
	.cq-frame {
		display: grid;
		grid-template-rows: var(--cq-h-title) minmax(0, 1fr);
		height: 100vh;
		overflow: hidden;
	}
	.cq-frame-body {
		min-height: 0;
		overflow: auto;
	}
	.app-shell {
		display: flex;
		height: 100%;
		overflow: hidden;
	}
	/* Until the shell replaces the sidebar (Task 4), it starts below the title bar. */
	.app-shell :global(.sidebar) {
		top: var(--cq-h-title) !important;
	}

	.app-main {
		flex: 1;
		margin-left: var(--sidebar-width);
		display: flex;
		flex-direction: column;
		transition: margin-left 0.25s ease;
		min-width: 0;
	}

	.app-shell.collapsed .app-main {
		margin-left: var(--sidebar-collapsed);
	}

	.app-content {
		flex: 1;
		overflow-y: auto;
		padding: 14px 16px 14px 12px;
		background: var(--bg);
		display: flex;
		flex-direction: column;
	}
</style>

<script lang="ts">
	import { onMount } from 'svelte';
	import { resetRunState } from '$lib/runState';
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
	import { writeCurrentRoiset } from '$lib/editor/imagej';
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
	import { projectName } from '$lib/shell/project';
	import { installNativeGuard } from '$lib/shell/native';
	import { closeWindow, setNativeTitle, signalReady } from '$lib/shell/window';
	import MenuBar from '$lib/shell/MenuBar.svelte';
	import Dialog from '$lib/ui/Dialog.svelte';
	import { aboutOpen, registerAppCommands } from '$lib/shell/app-commands';
	import { registerBuiltInProviders } from '$lib/shell/providers';
	import { registerAssistantProviders } from '$lib/shell/assistant-palette';
	import { watchAssistant } from '$lib/shell/assistant';
	import { kbParams } from '$lib/ai/kb';
	import { recents } from '$lib/shell/recents';
	import type { DynamicMenus } from '$lib/shell/menus';
	import { invoke } from '@tauri-apps/api/core';
	import { showToast } from '$stores/toast';
	import { conditions, detection, pendingScanFolder, scanInProgress } from '$stores/experiment';
	import { authUser } from '$stores/auth';
	import { registerCommands } from '$lib/shell/commands';
	import { migrateFijiPath, noteWorkspace, reopenLast, restoreAfterSignIn, type ScanOutcome } from '$lib/shell/restore';
	import { workspaceFor } from '$lib/shell/workspaces';
	import { signOut, reloadAtLogin } from '$lib/signout';
	import LaunchScreen from '$lib/art/LaunchScreen.svelte';
	import Tour from '$lib/art/Tour.svelte';
	import ArtCredits from '$lib/art/ArtCredits.svelte';
	import { offerTourOnce, registerTourCommands } from '$lib/art/tour';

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

	// The menu bar, the palette and the shortcut sheet run these (spec §8.3).
	onMount(() => {
		const offApp = registerAppCommands({
			goto: (href) => goto(href),
			pathname: () => get(page).url.pathname,
			hasExperiment: () => get(sessionId) !== null,
			closeExperiment: async () => {
				await releaseCurrentExperiment();
				sessionId.set(null);
				experimentPath.set(null);
				conditions.set([]);
				detection.set(null);
				resetRunState();
			},
			signOut: async () => {
				const r = await signOut();
				if (r.ok) reloadAtLogin();
				else showToast(r.message);
			},
			exit: () => closeWindow(),
			openEngineLog: async () => {
				if (isDesktop()) await invoke('open_engine_log').catch(() => {});
			},
			notify: (m) => showToast(m)
		});
		const offProviders = registerBuiltInProviders((href) => goto(href));
		const offAssistantProviders = registerAssistantProviders();
		const offAssistant = watchAssistant();
		return () => {
			offApp();
			offProviders();
			offAssistantProviders();
			offAssistant();
		};
	});

	// The knowledge base's notes for Explain (no sign-in needed; works with the assistant off).
	$effect(() => {
		if ($engine.state === 'Ready') void kbParams().catch(() => {});
	});

	// ── State restore (spec §10) ──
	// Every navigation records the workspace, per login.
	$effect(() => {
		if (authReady && $authToken) noteWorkspace(workspaceFor($page.url.pathname)?.id ?? null);
	});

	/** Scan a folder the way an Explorer drop does (the Setup page's own scan), and say how it went. */
	async function scanForRestore(path: string): Promise<ScanOutcome> {
		if (isDesktop()) {
			const kind = await invoke<'dir' | 'file' | 'missing'>('path_kind', { path }).catch(() => 'dir' as const);
			if (kind !== 'dir') return 'missing';
		}
		pendingScanFolder.set(path);
		await goto('/experiment');
		// Wait for the page to start and finish that scan (2 min at most).
		const started = await new Promise<boolean>((resolve) => {
			let seen = get(scanInProgress);
			const timer = setTimeout(() => {
				off();
				resolve(seen);
			}, 120_000);
			const off = scanInProgress.subscribe((v) => {
				if (v) seen = true;
				else if (seen) {
					clearTimeout(timer);
					queueMicrotask(() => off());
					resolve(true);
				}
			});
		});
		return started && get(sessionId) !== null && get(experimentPath) === path ? 'ok' : 'failed';
	}

	// After sign-in, once per login: reopen the last experiment and go back to the last workspace.
	let restoredFor: string | null = null;
	$effect(() => {
		const login = $authUser?.username ?? null;
		if (!authReady || !$authToken || !login || restoredFor === login || isPublic) return;
		restoredFor = login;
		migrateFijiPath();
		if (get(sessionId) !== null) return; // an experiment is already open in this window
		const startedOn = $page.url.pathname;
		void restoreAfterSignIn({
			scan: scanForRestore,
			// Never pull the person away from a workspace they chose meanwhile.
			goto: (href) => {
				const here = get(page).url.pathname;
				if (here === href || (here !== startedOn && here !== '/experiment')) return;
				return goto(href);
			},
			isAdmin: get(isAdmin),
			notify: (m) => showToast(m, 'info')
		});
	});

	// The first-run tour: Help > Take the tour; offered once per login after sign-in.
	onMount(() => registerTourCommands());
	$effect(() => {
		if (authReady && $authToken && $authUser && !isPublic) offerTourOnce();
	});

	onMount(() =>
		registerCommands([
			{
				id: 'file.reopen-last',
				title: 'Reopen last experiment on sign-in',
				group: 'File',
				checked: () => get(reopenLast),
				run: () => reopenLast.update((v) => !v)
			}
		])
	);

	// The menu bar's dynamic entries: recent experiments and the workspaces.
	const dynamicMenus = $derived<DynamicMenus>({
		recents: $recents.map((r) => ({
			kind: 'item' as const,
			id: `recent:${r.path}`,
			label: r.name,
			run: () => {
				pendingScanFolder.set(r.path);
				void goto('/experiment');
			}
		})),
		workspaces: WORKSPACES.filter((w) => !w.adminOnly || $isAdmin).map((w) => ({
			kind: 'item' as const,
			id: `workspace.${w.id}`,
			label: w.label,
			keys: w.keys,
			run: () => void runCommand(`workspace.${w.id}`)
		}))
	});

	// Route code for every workspace loads right after sign-in, so a switch never waits for it.
	let preloaded = false;
	$effect(() => {
		if (!authReady || !$authToken || preloaded) return;
		preloaded = true;
		for (const w of WORKSPACES) void preloadCode(w.href).catch(() => {});
	});

	// The open experiment's folder name, for the title bar, the window title and Alt+Tab.
	const project = $derived(projectName($experimentPath));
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
				// The open image's RoiSet, best effort, inside the same time cap as the flush.
				else await writeCurrentRoiset();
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
	{#snippet menus()}<MenuBar dynamic={dynamicMenus} only={isPublic || !authReady ? ['help'] : undefined} />{/snippet}
	{#snippet banner()}{#if !isPublic && authReady}<ReadOnlyBanner />{/if}{/snippet}
	<EngineGate>
		{#if isPublic || authReady}
			{@render children()}
		{:else}
			<LaunchScreen />
		{/if}
	</EngineGate>
</AppShell>
<FolderDrop />
<Dialog open={$aboutOpen} title="About CellQuant" onclose={() => ($aboutOpen = false)} data-testid="about-dialog">
	<p class="about">CellQuant: cell segmentation, ROI editing and fluorescence quantification for the lab's TIFF experiments.</p>
	<p class="about">Engine: {$engine.state}. Analysis runs on this computer. Only the optional assistant, when an administrator turns it on, sends your questions and the details you allow to Anthropic.</p>
	<ArtCredits />
</Dialog>
<Tour />
<Toasts />

<style>
	.about {
		margin: 0 0 var(--cq-s4);
		color: var(--cq-muted);
		line-height: 1.45;
	}
</style>

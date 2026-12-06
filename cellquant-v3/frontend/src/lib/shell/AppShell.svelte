<script lang="ts">
	/**
	 * The Studio Panels frame (spec §8.1): title bar, context bar, the workspace's main area,
	 * then the bottom bar (workspace tabs left, status right). A migrated route's root is
	 * <Workspace> and gets the whole main area; any other page gets the legacy padding.
	 */
	import type { Snippet } from 'svelte';
	import { page } from '$app/stores';
	import { authUser } from '$stores/auth';
	import TitleBar from './TitleBar.svelte';
	import ContextBar from './ContextBar.svelte';
	import WorkspaceTabs from './WorkspaceTabs.svelte';
	import StatusBar from './StatusBar.svelte';
	import UserChip from './UserChip.svelte';
	import { currentWorkspace } from './workspaces';
	import JobsPopover from './JobsPopover.svelte';
	import { activeJobs } from './status';
	import { onMount } from 'svelte';
	import { markShell } from './perf';
	import CommandPalette from './CommandPalette.svelte';
	import ShortcutSheet from './ShortcutSheet.svelte';
	import AssistantSlot from './AssistantSlot.svelte';
	import AssistantToggle from './AssistantToggle.svelte';
	import { shortcutsOpen } from './palette';

	// The first frame of the shell (login or engine start): the launch budget ends here.
	onMount(() => markShell('shell-painted'));

	let {
		children,
		project = null,
		banner,
		titleRight,
		menus,
		statusLeft,
		bare = false
	}: {
		children: Snippet;
		/** The open experiment's name, for the title. */
		project?: string | null;
		/** Shown at the top of the main area (the read-only banner). */
		banner?: Snippet;
		/** Extra title-bar items before the user chip (the queue chip). */
		titleRight?: Snippet;
		menus?: Snippet;
		/** Extra status items (GPU). */
		statusLeft?: Snippet;
		/** Only the title and status bars (login, engine start). */
		bare?: boolean;
	} = $props();

	const onLogin = $derived($page?.url?.pathname === '/login');
	const withTabs = $derived(!bare && !onLogin);
</script>

<div class="cq-app cq-shell" class:bare={!withTabs}>
	<TitleBar project={withTabs ? project : null} workspace={withTabs ? ($currentWorkspace?.label ?? null) : null} {menus}>
		{#snippet right()}
			{#if withTabs}<JobsPopover jobs={$activeJobs} />{/if}
			{#if titleRight}{@render titleRight()}{/if}
			{#if withTabs && $authUser}<AssistantToggle />{/if}
			{#if withTabs && $authUser}<UserChip />{/if}
		{/snippet}
	</TitleBar>
	{#if withTabs}
		<ContextBar />
	{/if}
	<div class="cq-body">
		<main class="cq-main" data-region="main">
			{#if banner}<div class="cq-banner-slot">{@render banner()}</div>{/if}
			{@render children()}
		</main>
		{#if withTabs && $authUser}<AssistantSlot />{/if}
	</div>
	<footer class="cq-bottom" data-region="bottom">
		{#if withTabs}<WorkspaceTabs />{/if}
		<StatusBar extra={statusLeft} />
	</footer>
</div>
<CommandPalette />
<ShortcutSheet open={$shortcutsOpen} onclose={() => ($shortcutsOpen = false)} />

<style>
	.cq-shell {
		display: grid;
		grid-template-rows: var(--cq-h-title) var(--cq-h-context) minmax(0, 1fr) var(--cq-h-bottom);
		grid-template-columns: minmax(0, 1fr);
		height: 100vh;
		overflow: hidden;
	}
	.cq-shell.bare {
		grid-template-rows: var(--cq-h-title) minmax(0, 1fr) var(--cq-h-bottom);
	}
	.cq-body {
		display: flex;
		min-height: 0;
		min-width: 0;
	}
	.cq-main {
		flex: 1 1 auto;
		position: relative;
		display: flex;
		flex-direction: column;
		min-height: 0;
		min-width: 0;
		overflow: hidden;
		background: var(--cq-bg);
	}
	/* An unmigrated page keeps its old padding and scrolls inside the main area. */
	.cq-main > :global(:not(.cq-workspace):not(.cq-banner-slot)) {
		flex: 1 1 auto;
		min-height: 0;
		padding: 14px 16px 14px 12px;
		overflow: auto;
	}
	.cq-main > :global(.cq-workspace) {
		flex: 1;
	}
	.cq-banner-slot {
		flex: none;
	}
	.cq-banner-slot:empty {
		display: none;
	}
	.cq-bottom {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
		padding: 0 var(--cq-s4);
		background: var(--cq-p0);
		border-top: 1px solid var(--cq-gutter);
		min-width: 0;
		font-size: var(--cq-fs-base);
	}
</style>

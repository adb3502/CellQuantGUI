<script lang="ts" module>
	/** Below this window width the secondary workspaces fold into "More". */
	export const FOLD_BELOW = 1280;
</script>

<script lang="ts">
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { isAdmin } from '$stores/auth';
	import Menu from '$lib/ui/Menu.svelte';
	import type { MenuItem } from '$lib/ui/menu';
	import { currentWorkspace, visibleWorkspaces } from './workspaces';

	let width = $state(typeof window === 'undefined' ? FOLD_BELOW : window.innerWidth);
	let nav = $state<HTMLElement>();
	/** Width every tab needs, measured while unfolded (0 until measured). */
	let needed = $state(0);
	/** Width the bar leaves the tabs. */
	let room = $state(Infinity);

	onMount(() => {
		if (typeof ResizeObserver === 'undefined') return;
		const ro = new ResizeObserver((entries) => {
			for (const e of entries) {
				if (e.target === document.documentElement) width = e.contentRect.width;
				else room = e.contentRect.width;
			}
			if (nav && !folded) {
				// The tabs' own extent (the nav itself stretches to fill the bar).
				const last = nav.lastElementChild?.getBoundingClientRect();
				const content = last ? Math.ceil(last.right - nav.getBoundingClientRect().left) : 0;
				if (content > 0) needed = content;
			}
		});
		ro.observe(document.documentElement);
		if (nav) ro.observe(nav);
		return () => ro.disconnect();
	});

	const all = $derived(visibleWorkspaces($isAdmin));
	// Below 1280 px, or whenever the status area leaves too little room for every tab.
	const folded = $derived(width < FOLD_BELOW || (needed > 0 && room < needed));
	const primary = $derived(all.filter((w) => w.primary));
	const secondary = $derived(all.filter((w) => !w.primary));
	const moreItems = $derived<MenuItem[]>(
		secondary.map((w) => ({
			kind: 'item',
			id: `workspace.${w.id}`,
			label: w.label,
			checked: $currentWorkspace?.id === w.id ? true : undefined,
			run: () => void goto(w.href)
		}))
	);
	const currentFolded = $derived(folded && secondary.some((w) => w.id === $currentWorkspace?.id));
</script>

{#snippet tab(w: (typeof all)[number])}
	{@const I = w.icon}
	<a
		href={w.href}
		class="tab"
		class:on={$currentWorkspace?.id === w.id}
		aria-current={$currentWorkspace?.id === w.id ? 'page' : undefined}
		data-sveltekit-preload-code="eager"
	>
		<I size={13} aria-hidden="true" />
		<span>{w.label}</span>
		{#if w.keys}<span class="keys" aria-hidden="true">{w.keys}</span>{/if}
	</a>
{/snippet}

<nav class="cq-workspaces cq-chrome" aria-label="Workspaces" bind:this={nav}>
	{#each primary as w (w.id)}{@render tab(w)}{/each}
	<span class="gap" aria-hidden="true"></span>
	{#if folded}
		<span class="more" class:on={currentFolded}>
			<Menu items={moreItems} data-testid="workspaces-more" label="More workspaces">
				{#snippet trigger()}{currentFolded ? $currentWorkspace?.label : 'More'}{/snippet}
			</Menu>
		</span>
	{:else}
		{#each secondary as w (w.id)}{@render tab(w)}{/each}
	{/if}
</nav>

<style>
	.cq-workspaces {
		flex: 1 1 auto;
		display: flex;
		align-items: center;
		gap: 2px;
		min-width: 0;
		overflow: hidden;
	}
	.tab {
		display: flex;
		align-items: center;
		gap: var(--cq-s3);
		height: 22px;
		padding: 0 var(--cq-s5);
		border-radius: var(--cq-r-sm);
		color: var(--cq-muted);
		text-decoration: none;
		white-space: nowrap;
		flex: none;
	}
	.tab:hover {
		background: var(--cq-p1);
		color: var(--cq-ink);
	}
	.tab.on {
		background: var(--cq-p2);
		color: var(--cq-ink);
		box-shadow: inset 0 -2px 0 var(--cq-accent);
	}
	.tab:focus-visible {
		outline-offset: -2px;
	}
	.keys {
		font: 500 var(--cq-fs-xs) / 15px var(--cq-font-mono);
		color: var(--cq-faint-aa);
	}
	.gap {
		width: var(--cq-s5);
		flex: none;
	}
	.more :global(.cq-menu-trigger) {
		background: transparent;
		color: var(--cq-muted);
		height: 22px;
	}
	.more.on :global(.cq-menu-trigger) {
		background: var(--cq-p2);
		color: var(--cq-ink);
		box-shadow: inset 0 -2px 0 var(--cq-accent);
	}
</style>

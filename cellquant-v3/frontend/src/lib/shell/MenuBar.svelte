<script lang="ts" module>
	/**
	 * Alt alone focuses the menu bar; an Alt used as a modifier (Alt+1…9, Alt+drag, Alt+Tab
	 * away) never does (Review Focus 2). Pure, so it is tested on its own.
	 */
	export function altTracker(onAltAlone: () => void) {
		let armed = false;
		return {
			keydown(e: KeyboardEvent) {
				if (e.key === 'Alt' && !e.repeat) armed = !e.ctrlKey && !e.shiftKey && !e.metaKey;
				else armed = false;
			},
			keyup(e: KeyboardEvent) {
				if (e.key === 'Alt' && armed) {
					armed = false;
					e.preventDefault();
					onAltAlone();
				}
			},
			/** A pointer button, wheel or the window losing focus while Alt is down. */
			cancel() {
				armed = false;
			}
		};
	}
</script>

<script lang="ts">
	import { onMount, tick } from 'svelte';
	import { Menubar } from 'bits-ui';
	import MenuItems from '$lib/ui/MenuItems.svelte';
	import { commands } from './commands';
	import { MENUS, menuItemsFor, type DynamicMenus } from './menus';
	import { markShell } from './perf';

	let {
		dynamic = {},
		only
	}: {
		/** The contents of the dynamic entries (recent experiments, workspaces). */
		dynamic?: DynamicMenus;
		/** Show only these menus (the login screen shows Help). */
		only?: string[];
	} = $props();

	const menus = $derived(MENUS.filter((m) => !only || only.includes(m.id)));
	let value = $state('');
	let altDown = $state(false);
	let bar = $state<HTMLElement>();
	let returnTo: HTMLElement | null = null;

	$effect(() => {
		if (value) markShell('menu-open');
	});

	// Esc (or a click outside) closes: focus goes back to where it was before the menu bar took it.
	let wasOpen = false;
	$effect(() => {
		const open = !!value;
		if (wasOpen && !open && returnTo) {
			const el = returnTo;
			returnTo = null;
			void tick().then(() => el.isConnected && el.focus());
		}
		wasOpen = open;
	});

	function remember() {
		const a = document.activeElement as HTMLElement | null;
		if (a && !bar?.contains(a)) returnTo = a;
	}

	function focusFirst() {
		remember();
		bar?.querySelector<HTMLElement>('[data-menubar-trigger], button')?.focus();
	}

	onMount(() => {
		const alt = altTracker(focusFirst);
		const onDown = (e: KeyboardEvent) => {
			alt.keydown(e);
			altDown = e.altKey && !e.ctrlKey;
			if (e.altKey && !e.ctrlKey && !e.metaKey && /^[a-z]$/i.test(e.key)) {
				const m = menus.find((x) => x.mnemonic.toLowerCase() === e.key.toLowerCase());
				if (m) {
					e.preventDefault();
					remember();
					value = m.id;
				}
			}
		};
		const onUp = (e: KeyboardEvent) => {
			alt.keyup(e);
			if (e.key === 'Alt') altDown = false;
		};
		const cancel = () => {
			alt.cancel();
			altDown = false;
		};
		window.addEventListener('keydown', onDown, true);
		window.addEventListener('keyup', onUp, true);
		window.addEventListener('pointerdown', cancel, true);
		window.addEventListener('wheel', cancel, { capture: true, passive: true });
		window.addEventListener('blur', cancel);
		return () => {
			window.removeEventListener('keydown', onDown, true);
			window.removeEventListener('keyup', onUp, true);
			window.removeEventListener('pointerdown', cancel, true);
			window.removeEventListener('wheel', cancel, true);
			window.removeEventListener('blur', cancel);
		};
	});
</script>

<div bind:this={bar} class="cq-menubar" class:alt={altDown} data-testid="menubar">
	<Menubar.Root {value} onValueChange={(v) => (value = v)}>
		{#each menus as m (m.id)}
			<Menubar.Menu value={m.id}>
				<Menubar.Trigger class="cq-menubar-trigger" data-menubar-trigger aria-keyshortcuts="Alt+{m.mnemonic}">
					<span class="mn">{m.label.slice(0, 1)}</span>{m.label.slice(1)}
				</Menubar.Trigger>
				<Menubar.Portal>
					<Menubar.Content class="cq-menu" sideOffset={2} align="start">
						{@const items = menuItemsFor(m, $commands, dynamic)}
						{#if items.length}
							<MenuItems {items} />
						{:else}
							<Menubar.Item class="cq-menu-item" disabled><span class="cq-menu-check"></span><span class="label">Nothing here in this workspace</span></Menubar.Item>
						{/if}
					</Menubar.Content>
				</Menubar.Portal>
			</Menubar.Menu>
		{/each}
	</Menubar.Root>
</div>

<style>
	.cq-menubar :global([role='menubar']) {
		display: flex;
		align-items: center;
		gap: 2px;
	}
	.cq-menubar :global(.cq-menubar-trigger) {
		height: 22px;
		padding: 0 8px;
		border: 0;
		border-radius: var(--cq-r-sm);
		background: transparent;
		color: var(--cq-muted);
		font: inherit;
		cursor: default;
	}
	.cq-menubar :global(.cq-menubar-trigger:hover),
	.cq-menubar :global(.cq-menubar-trigger[data-state='open']) {
		background: var(--cq-p2);
		color: var(--cq-ink);
	}
	.cq-menubar :global(.cq-menubar-trigger:focus-visible) {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.alt .mn {
		text-decoration: underline;
	}
</style>

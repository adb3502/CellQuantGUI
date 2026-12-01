<script lang="ts">
	import { tick } from 'svelte';
	import { authUser, isAdmin } from '$stores/auth';
	import { signOut, reloadAtLogin } from '$lib/signout';
	import { Shield } from 'lucide-svelte';

	let open = $state(false);
	let busy = $state(false);
	let error = $state('');
	let chip = $state<HTMLButtonElement>();
	let menu = $state<HTMLDivElement>();

	let initial = $derived(($authUser?.username ?? '?').trim().charAt(0).toUpperCase() || '?');

	function items(): HTMLButtonElement[] {
		return menu ? Array.from(menu.querySelectorAll<HTMLButtonElement>('[role="menuitem"]')) : [];
	}

	async function openMenu() {
		open = true;
		error = '';
		await tick();
		items()[0]?.focus();
	}

	function closeMenu(returnFocus = true) {
		open = false;
		if (returnFocus) chip?.focus();
	}

	function onMenuKeydown(e: KeyboardEvent) {
		if (e.key === 'Escape') {
			e.preventDefault();
			closeMenu();
		} else if (e.key === 'Tab') {
			closeMenu(false);
		} else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
			e.preventDefault();
			const all = items();
			const at = all.indexOf(document.activeElement as HTMLButtonElement);
			const next = (at + (e.key === 'ArrowDown' ? 1 : -1) + all.length) % all.length;
			all[next]?.focus();
		}
	}

	function onWindowPointerDown(e: PointerEvent) {
		if (open && !(e.target as Element).closest?.('.user-menu')) closeMenu(false);
	}

	// Phase 1: Switch user and Sign out are the same action (a later phase may
	// keep the project open for Switch user). Switch user and Sign out do the same in this phase: the app and engine
	// keep running and the next person signs in.
	async function leave() {
		busy = true;
		error = '';
		const result = await signOut();
		busy = false;
		if (result.ok) reloadAtLogin();
		else error = result.message;
	}
</script>

<svelte:window onpointerdown={onWindowPointerDown} />

<div class="user-menu">
	<button
		bind:this={chip}
		class="user-chip font-ui"
		type="button"
		aria-haspopup="menu"
		aria-expanded={open}
		onclick={() => (open ? closeMenu() : openMenu())}
	>
		<span class="initial" aria-hidden="true">{initial}</span>
		{#if $isAdmin}<Shield size={12} aria-label="Administrator" />{/if}
		<span class="user-name">{$authUser?.username}</span>
	</button>

	{#if open}
		<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
		<div bind:this={menu} class="menu font-ui" role="menu" tabindex="-1" onkeydown={onMenuKeydown}>
			<button class="item" role="menuitem" type="button" disabled={busy} onclick={leave}>
				Switch user
			</button>
			<button class="item" role="menuitem" type="button" disabled={busy} onclick={leave}>
				Sign out
			</button>
			{#if error}
				<p class="menu-error" role="alert">{error}</p>
			{/if}
		</div>
	{/if}
</div>

<style>
	.user-menu {
		position: relative;
	}

	.user-chip {
		display: flex;
		align-items: center;
		gap: 6px;
		background: var(--accent-soft);
		border: 1px solid transparent;
		border-radius: var(--radius-pill);
		color: var(--accent);
		cursor: pointer;
		font-size: 11px;
		font-weight: 600;
		padding: 2px 10px 2px 3px;
	}

	.user-chip:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}

	.initial {
		align-items: center;
		background: var(--accent);
		border-radius: 50%;
		color: var(--bg-elevated);
		display: inline-flex;
		font-size: 11px;
		height: 20px;
		justify-content: center;
		width: 20px;
	}

	.user-name {
		max-width: 120px;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.menu {
		background: var(--bg-elevated);
		border: 1px solid var(--border-strong);
		border-radius: var(--radius-md);
		box-shadow: var(--shadow-dropdown);
		display: flex;
		flex-direction: column;
		min-width: 180px;
		padding: 4px;
		position: absolute;
		right: 0;
		top: calc(100% + 6px);
		z-index: 50;
	}

	.item {
		background: none;
		border: none;
		border-radius: var(--radius-sm);
		color: var(--text);
		cursor: pointer;
		font-size: 13px;
		padding: 8px 12px;
		text-align: left;
	}

	.item:hover:not(:disabled),
	.item:focus-visible {
		background: var(--accent-soft);
		color: var(--accent);
		outline: none;
	}

	.item:disabled {
		cursor: wait;
		opacity: 0.6;
	}

	.menu-error {
		border-top: 1px solid var(--border);
		color: var(--error);
		font-size: 12px;
		margin: 4px 0 0;
		max-width: 260px;
		padding: 8px 12px 6px;
	}
</style>

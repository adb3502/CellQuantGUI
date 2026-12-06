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
		class="user-chip"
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
		<div bind:this={menu} class="menu" role="menu" tabindex="-1" onkeydown={onMenuKeydown}>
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
	/* Studio Panels: the title bar's user chip (initials on --cq-accent-deep, then the login). */
	.user-menu {
		position: relative;
	}

	.user-chip {
		display: flex;
		align-items: center;
		gap: var(--cq-s3);
		height: 24px;
		padding: 0 var(--cq-s3) 0 2px;
		background: transparent;
		border: 0;
		border-radius: var(--cq-r-sm);
		color: var(--cq-muted);
		cursor: default;
		font-size: var(--cq-fs-base);
	}

	.user-chip:hover,
	.user-chip[aria-expanded='true'] {
		background: var(--cq-p2);
		color: var(--cq-ink);
	}

	.initial {
		display: inline-grid;
		place-items: center;
		width: 20px;
		height: 20px;
		border-radius: var(--cq-r-sm);
		background: var(--cq-accent-deep);
		color: var(--cq-accent);
		font-size: var(--cq-fs-xs);
		font-weight: 600;
	}

	.user-name {
		max-width: 120px;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.menu {
		position: absolute;
		right: 0;
		top: calc(100% + 4px);
		z-index: var(--cq-z-menu);
		display: flex;
		flex-direction: column;
		min-width: 180px;
		padding: var(--cq-s2);
		background: var(--cq-p1);
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-lg);
		box-shadow: var(--cq-e1);
	}

	.item {
		height: 24px;
		padding: 0 var(--cq-s5);
		background: none;
		border: none;
		border-radius: var(--cq-r-sm);
		color: var(--cq-ink);
		cursor: default;
		font-size: var(--cq-fs-base);
		text-align: left;
	}

	.item:hover:not(:disabled),
	.item:focus-visible {
		background: var(--cq-sel-soft);
		outline: none;
	}

	.item:disabled {
		cursor: wait;
		color: var(--cq-faint);
	}

	.menu-error {
		max-width: 260px;
		margin: var(--cq-s2) 0 0;
		padding: var(--cq-s4) var(--cq-s5) var(--cq-s3);
		border-top: 1px solid var(--cq-line);
		color: var(--cq-bad);
		font-size: var(--cq-fs-base);
	}
</style>

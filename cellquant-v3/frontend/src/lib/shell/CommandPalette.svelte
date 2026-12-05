<script lang="ts">
	/**
	 * Ctrl+K (spec §8.3). Mounted once and hidden. The empty query shows the recent commands,
	 * then the workspaces; a query ranks every provider's items. An async provider's group is
	 * appended only if the query has not changed meanwhile. Esc closes and returns focus.
	 */
	import { tick } from 'svelte';
	import { Search } from 'lucide-svelte';
	import Kbd from '$lib/ui/Kbd.svelte';
	import { getCommand } from './commands';
	import { markShell } from './perf';
	import { paletteOpen, paletteProviders, rankItems, recentCommands, MAX_ITEMS, type PaletteItem } from './palette';

	let query = $state('');
	let active = $state(0);
	let groups = $state<{ group: string; items: PaletteItem[] }[]>([]);
	let input = $state<HTMLInputElement>();
	let returnTo: HTMLElement | null = null;
	const uid = $props.id();

	const flat = $derived(groups.flatMap((g) => g.items));

	function emptyGroups(): { group: string; items: PaletteItem[] }[] {
		const out: { group: string; items: PaletteItem[] }[] = [];
		const cmds = $paletteProviders.find((p) => p.id === 'commands');
		if (cmds) {
			const all = cmds.items('') as PaletteItem[];
			const recent = $recentCommands
				.map((id) => all.find((i) => i.id === `cmd:${id}`))
				.filter((i): i is PaletteItem => !!i && !!getCommand(i.id.slice(4)));
			if (recent.length) out.push({ group: 'Recent', items: recent });
		}
		const ws = $paletteProviders.find((p) => p.id === 'workspaces');
		if (ws) out.push({ group: ws.group, items: ws.items('') as PaletteItem[] });
		// The assistant's entries show before anything is typed: "Explain this control" and
		// "Ask the assistant…".
		for (const id of ['explain', 'assistant']) {
			const p = $paletteProviders.find((x) => x.id === id);
			const items = p ? (p.items('') as PaletteItem[]) : [];
			if (p && items.length) out.push({ group: p.group, items });
		}
		return out;
	}

	let gen = 0;
	function refresh(q: string) {
		const mine = ++gen;
		active = 0;
		if (!q.trim()) {
			groups = emptyGroups();
			return;
		}
		const next: { group: string; items: PaletteItem[] }[] = [];
		let left = MAX_ITEMS;
		for (const p of $paletteProviders) {
			if (p.minQueryLength && q.trim().length < p.minQueryLength) continue;
			const res = p.items(q);
			if (res instanceof Promise) {
				res.then((items) => {
					if (mine !== gen) return; // the query changed: drop the late answer
					const ranked = rankItems(q, items).slice(0, Math.max(0, MAX_ITEMS - flat.length));
					if (ranked.length) groups = [...groups, { group: p.group, items: ranked }];
				}).catch(() => {});
				continue;
			}
			const ranked = rankItems(q, res).slice(0, left);
			left -= ranked.length;
			if (ranked.length) next.push({ group: p.group, items: ranked });
		}
		groups = next;
	}

	$effect(() => {
		if ($paletteOpen) {
			returnTo = document.activeElement as HTMLElement | null;
			query = '';
			refresh('');
			markShell('palette-open');
			void tick().then(() => input?.focus());
		}
	});

	function close() {
		$paletteOpen = false;
		const el = returnTo;
		returnTo = null;
		if (el?.isConnected) el.focus();
	}

	async function choose(item: PaletteItem | undefined) {
		if (!item) return;
		close();
		await item.run();
	}

	function onkeydown(e: KeyboardEvent) {
		if (e.key === 'Escape') {
			e.preventDefault();
			e.stopPropagation();
			close();
		} else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
			e.preventDefault();
			if (flat.length) active = (active + (e.key === 'ArrowDown' ? 1 : -1) + flat.length) % flat.length;
			document.getElementById(`${uid}-opt-${active}`)?.scrollIntoView({ block: 'nearest' });
		} else if (e.key === 'Enter') {
			e.preventDefault();
			void choose(flat[active]);
		} else if (e.key === 'Tab') {
			e.preventDefault(); // focus stays in the palette while it is open
		}
	}
</script>

{#if $paletteOpen}
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
	<div class="scrim" onclick={close}></div>
	<div class="cq-palette" role="dialog" aria-modal="true" aria-label="Command palette" data-testid="command-palette">
		<div class="in">
			<Search size={16} aria-hidden="true" />
			<input
				bind:this={input}
				bind:value={query}
				role="combobox"
				aria-expanded="true"
				aria-controls="{uid}-list"
				aria-activedescendant={flat.length ? `${uid}-opt-${active}` : undefined}
				aria-autocomplete="list"
				placeholder="Type a command, a workspace or an image"
				spellcheck="false"
				autocomplete="off"
				oninput={() => {
					markShell('palette-filter');
					refresh(query);
				}}
				{onkeydown}
			/>
			<Kbd keys="Esc" />
		</div>
		<div class="list" id="{uid}-list" role="listbox" aria-label="Results">
			{#each groups as g (g.group)}
				<div class="grp" role="presentation">{g.group}</div>
				{#each g.items as item (item.id)}
					{@const i = flat.indexOf(item)}
					<!-- svelte-ignore a11y_click_events_have_key_events -->
					<div
						id="{uid}-opt-{i}"
						class="it"
						class:on={i === active}
						role="option"
						tabindex="-1"
						aria-selected={i === active}
						onpointermove={() => (active = i)}
						onclick={() => choose(item)}
					>
						<span class="t">{item.title}</span>
						{#if item.subtitle}<span class="sub">{item.subtitle}</span>{/if}
						{#if item.keys}<Kbd keys={item.keys} class="k" />{/if}
					</div>
				{/each}
			{:else}
				<div class="none">Nothing matches “{query}”.</div>
			{/each}
		</div>
	</div>
{/if}

<style>
	.scrim {
		position: fixed;
		inset: 0;
		z-index: var(--cq-z-palette);
	}
	.cq-palette {
		position: fixed;
		left: 50%;
		top: 44px;
		z-index: var(--cq-z-palette);
		width: min(520px, calc(100vw - 32px));
		transform: translateX(-50%);
		background: var(--cq-palette);
		border: 1px solid var(--cq-palette-line);
		border-radius: var(--cq-r-xl);
		box-shadow: var(--cq-e2);
		overflow: hidden;
	}
	.in {
		display: flex;
		align-items: center;
		gap: 8px;
		height: var(--cq-h-palette-in);
		padding: 0 12px;
		border-bottom: 1px solid var(--cq-line);
		color: var(--cq-muted);
	}
	.in input {
		flex: 1;
		min-width: 0;
		border: 0;
		background: transparent;
		color: var(--cq-ink);
		font: inherit;
		font-size: var(--cq-fs-lg);
		outline: none;
	}
	.list {
		max-height: min(420px, 60vh);
		overflow: auto;
		padding-bottom: 4px;
	}
	.grp {
		padding: 8px 12px 4px;
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-mono);
		user-select: none;
	}
	.it {
		display: flex;
		align-items: center;
		gap: 10px;
		height: var(--cq-h-palette-item);
		padding: 0 12px;
		color: var(--cq-muted);
		font-size: var(--cq-fs-md);
		cursor: default;
	}
	.it.on {
		background: var(--cq-sel-soft);
		color: var(--cq-ink);
	}
	.t {
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.sub {
		color: var(--cq-faint-aa);
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.it :global(.k) {
		margin-left: auto;
	}
	.none {
		padding: 12px;
		color: var(--cq-faint-aa);
	}
</style>

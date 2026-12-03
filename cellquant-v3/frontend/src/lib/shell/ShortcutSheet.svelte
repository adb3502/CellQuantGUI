<script lang="ts" module>
	import { ALL_BINDINGS, type Binding } from '$lib/keys/keymap';

	/** Bindings grouped by scope, then group, filtered by label, keys or action. */
	export function sheetGroups(filter: string, all: readonly Binding[] = ALL_BINDINGS): { title: string; rows: Binding[] }[] {
		const f = filter.trim().toLowerCase();
		const out = new Map<string, Binding[]>();
		for (const b of all) {
			if (f && !`${b.label} ${b.keys} ${b.action}`.toLowerCase().includes(f)) continue;
			const title = `${b.scope === 'app' ? 'App' : 'Editor'} · ${b.group}`;
			out.set(title, [...(out.get(title) ?? []), b]);
		}
		return [...out].map(([title, rows]) => ({ title, rows }));
	}
</script>

<script lang="ts">
	import Dialog from '$lib/ui/Dialog.svelte';
	import Kbd from '$lib/ui/Kbd.svelte';
	import '$lib/components/studio/studio.css';

	let { open, onclose }: { open: boolean; onclose: () => void } = $props();
	let filter = $state('');
	const groups = $derived(sheetGroups(filter));
</script>

<Dialog {open} title="Keyboard shortcuts" width={620} {onclose} initialFocus="input" data-testid="shortcut-sheet">
	<input class="cq-field-input filter" type="search" placeholder="Filter shortcuts" aria-label="Filter shortcuts" bind:value={filter} />
	<div class="sheet">
		{#each groups as g (g.title)}
			<h3>{g.title}</h3>
			<dl>
				{#each g.rows as b (b.scope + b.action + b.keys)}
					<div class="row">
						<dt>{b.label}{#if b.when === 'brush'}<span class="when"> while brushing</span>{/if}</dt>
						<dd><Kbd keys={b.keys} /></dd>
					</div>
				{/each}
			</dl>
		{:else}
			<p class="none">No shortcut matches “{filter}”.</p>
		{/each}
	</div>
</Dialog>

<style>
	.filter {
		width: 100%;
		margin-bottom: var(--cq-s4);
	}
	.sheet {
		max-height: min(60vh, 520px);
		overflow: auto;
		columns: 2 260px;
		column-gap: var(--cq-s7);
	}
	h3 {
		margin: var(--cq-s4) 0 var(--cq-s2);
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-mono);
		font-weight: 500;
		break-after: avoid;
	}
	dl {
		margin: 0;
	}
	.row {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: var(--cq-s4);
		min-height: var(--cq-h-row);
		border-bottom: 1px solid var(--cq-line-2);
		break-inside: avoid;
	}
	dt {
		color: var(--cq-ink);
	}
	dd {
		margin: 0;
		flex: none;
	}
	.when {
		color: var(--cq-faint-aa);
	}
	.none {
		color: var(--cq-faint-aa);
	}
</style>

<script lang="ts">
	/** Setup's Image sets panel: one row per image set, a column per channel suffix. */
	import Panel from '$lib/ui/Panel.svelte';
	import VirtualTable, { type Column } from '$lib/ui/VirtualTable.svelte';
	import { arraySource, type Row } from '$lib/ui/sources';
	import type { Snippet } from 'svelte';
	import type { ChannelRole, ConditionInfo } from '$api/types';

	let {
		conditions,
		channels,
		excludedConditions,
		excludedTiffs,
		current,
		banner,
		children,
		onShow
	}: {
		conditions: ConditionInfo[];
		channels: ChannelRole[];
		excludedConditions: ReadonlySet<string>;
		excludedTiffs: ReadonlySet<string>;
		/** The set the preview shows: `{condition}/{base}`. */
		current: string | null;
		/** Shown above the table (the data-type notice). */
		banner?: Snippet;
		/** Replaces the table (empty, loading or error states). */
		children?: Snippet;
		onShow: (condition: string, base: string) => void;
	} = $props();

	type State = 'ok' | 'out' | 'missing';
	const excludedCh = $derived(new Set(channels.filter((c) => c.excluded).map((c) => c.suffix)));
	const suffixes = $derived(channels.map((c) => c.suffix));

	const rows = $derived.by<Row[]>(() => {
		const out: Row[] = [];
		for (const c of conditions) {
			const condOut = excludedConditions.has(c.name);
			for (const s of c.image_sets) {
				const row: Row = { key: `${c.name}/${s.base_name}`, condition: c.name, set: s.base_name };
				let active = 0;
				for (const ch of suffixes) {
					let st: State = 'missing';
					if (ch in s.channels) {
						st = condOut || excludedCh.has(ch) || excludedTiffs.has(`${c.name}/${s.base_name}/${ch}`) ? 'out' : 'ok';
					}
					if (st === 'ok') active++;
					row[`ch:${ch}`] = st;
				}
				row.status = condOut ? 'Excluded' : active === 0 ? 'Excluded' : active < suffixes.length ? 'Partial' : '';
				out.push(row);
			}
		}
		return out;
	});

	const source = $derived(arraySource(rows, { keyOf: (r) => String(r.key) }));
	const missing = $derived(rows.filter((r) => suffixes.some((ch) => r[`ch:${ch}`] === 'missing')).length);

	const columns = $derived<Column[]>([
		{ id: 'condition', label: 'Condition', width: 130 },
		{ id: 'set', label: 'Set', width: 170 },
		...channels.map<Column>((ch) => ({
			id: `ch:${ch.suffix}`,
			label: ch.name && ch.name !== ch.suffix ? `${ch.suffix} ${ch.name}` : ch.suffix,
			width: 96,
			tag: (v) =>
				v === 'ok'
					? { tone: 'muted', text: 'TIFF' }
					: v === 'out'
						? { tone: 'muted', text: 'Excluded' }
						: { tone: 'bad', text: 'Missing' }
		})),
		{
			id: 'status',
			label: 'Status',
			width: 80,
			// Only the exception is marked: a complete set says nothing.
			tag: (v) => (v === 'Partial' ? { tone: 'warn', text: 'Partial' } : v === 'Excluded' ? { tone: 'muted', text: 'Excluded' } : null)
		}
	]);

	const selection = $derived.by(() => {
		const i = current ? rows.findIndex((r) => r.key === current) : -1;
		return new Set(i >= 0 ? [i] : []);
	});

	function show(i: number) {
		const r = rows[i];
		if (r) onShow(String(r.condition), String(r.set));
	}
</script>

<Panel
	id="sets"
	title="Image sets"
	size={190}
	min={120}
	meta={conditions.length ? `${rows.length} sets, ${channels.length} channels, ${missing} missing` : undefined}
	data-testid="setup-image-sets"
>
	{#if children}
		{@render children()}
	{:else}
		{#if banner}{@render banner()}{/if}
		<VirtualTable
			id="setup.sets"
			label="Image sets"
			{columns}
			{source}
			{selection}
			onselect={(_s, active) => show(active)}
			onactivate={show}
			class="sets-table"
		/>
	{/if}
</Panel>

<style>
	:global(.sets-table) {
		flex: 1;
		min-height: 0;
	}
</style>

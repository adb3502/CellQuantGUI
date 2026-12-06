<script lang="ts">
	/** Results' Quality panel: how many cells carry each flag (from the chart data, every row). */
	import Panel from '$lib/ui/Panel.svelte';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import KVRow from '$lib/ui/KVRow.svelte';

	let { columns, rows }: { columns: string[]; rows: Record<string, unknown>[] } = $props();

	const outlierCols = $derived(columns.filter((c) => c.startsWith('is_outlier_')));
	const count = (pred: (r: Record<string, unknown>) => boolean) => rows.reduce((n, r) => n + (pred(r) ? 1 : 0), 0);
	const outliers = $derived(count((r) => outlierCols.some((c) => r[c] === true)));
	const saturated = $derived(columns.includes('is_saturated') ? count((r) => r.is_saturated === true) : null);
	const dim = $derived(columns.includes('is_dim') ? count((r) => r.is_dim === true) : null);
	const bgCols = $derived(columns.filter((c) => c.endsWith('_Background')));
	const cells = (n: number | null) => (n === null ? '—' : `${n} cell${n === 1 ? '' : 's'}`);
</script>

<Panel id="quality" title="Quality" size={130} min={60} collapsible data-testid="results-quality">
	<KeyValue>
		<KVRow key="Outliers" mono explain={{ kind: 'flag', id: 'is_outlier_*', label: 'Outliers', value: outliers }}>{cells(outliers)}</KVRow>
		<KVRow key="Saturated" mono explain={{ kind: 'flag', id: 'is_saturated', label: 'Saturated', value: saturated }}>{cells(saturated)}</KVRow>
		<KVRow key="Dim" mono explain={{ kind: 'flag', id: 'is_dim', label: 'Dim', value: dim }}>{cells(dim)}</KVRow>
		<KVRow key="Background">{bgCols.length ? `${bgCols.length} channel${bgCols.length === 1 ? '' : 's'}, per cell` : '—'}</KVRow>
		<KVRow key="Total">{rows.length} cells</KVRow>
	</KeyValue>
</Panel>

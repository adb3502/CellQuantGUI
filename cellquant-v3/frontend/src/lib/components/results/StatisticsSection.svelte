<script lang="ts" module>
	import { formatP, formatSig } from '$lib/components/charts/figure/format';

	/** P to two significant figures, "< 0.0001" below 1e-4, "> 0.99" at the top; "–" when not computed. */
	export function pText(p: number | null | undefined): string {
		if (p === null || p === undefined || !Number.isFinite(p)) return '–';
		return formatP(p, false).replace(/^= /, '');
	}

	export function effectText(v: number | null | undefined): string {
		if (v === null || v === undefined || !Number.isFinite(v)) return '–';
		return formatSig(v, 2);
	}

	const EFFECT_SHORT: Record<string, string> = {
		'rank-biserial r': 'r',
		"Hedges' g": 'g',
		'epsilon-squared': 'ε²',
		'eta-squared': 'η²'
	};
	export const effectShort = (name: string | null | undefined) => (name ? (EFFECT_SHORT[name] ?? name) : '');
</script>

<script lang="ts">
	/**
	 * Results' Statistics, under the figure: every comparison with the reference at the cell level
	 * and at the field-of-view level side by side, as the engine computed them. The person picks
	 * which level the brackets use and which tests each level runs (remembered per login); the
	 * table always shows both levels. The pseudoreplication caution is said once, here.
	 */
	import { FAMILY_OPTIONS, type StatsPrefs } from '$lib/components/charts/figure/prefs';
	import { familyOf, unitNoun, type EngineFamily, type EngineStats, type StatsLevel } from '$lib/components/charts/figure/engine-stats';

	let {
		stats,
		loading = false,
		error = null,
		prefs,
		level,
		onlevel,
		onprefs
	}: {
		stats: EngineStats | null;
		loading?: boolean;
		error?: string | null;
		prefs: StatsPrefs;
		/** The level the figure's brackets use. */
		level: StatsLevel;
		onlevel: (level: StatsLevel) => void;
		onprefs: (patch: Partial<StatsPrefs>) => void;
	} = $props();

	const cellF = $derived(stats ? familyOf(stats, 'cells', prefs.cellTests) : null);
	const fieldF = $derived(stats ? familyOf(stats, 'fields', prefs.fieldTests) : null);
	const fieldNoun = $derived(unitNoun('fields', prefs.fieldValue));
	const rows = $derived.by(() => {
		if (!stats || !cellF || !fieldF) return [];
		// One row per (condition, reference): a level never shows its P under another level's reference.
		type Cmp = EngineFamily['comparisons'][number];
		const pairs: { condition: string; reference: string }[] = [];
		for (const x of [...cellF.comparisons, ...fieldF.comparisons]) {
			if (!pairs.some((p) => p.condition === x.condition && p.reference === x.reference)) pairs.push({ condition: x.condition, reference: x.reference });
		}
		const at = (c: string) => stats.order.indexOf(c);
		pairs.sort((a, b) => at(a.condition) - at(b.condition) || at(a.reference) - at(b.reference));
		const find = (list: Cmp[], p: { condition: string; reference: string }) => list.find((x) => x.condition === p.condition && x.reference === p.reference);
		return pairs.map((p) => ({ label: `${p.condition} vs ${p.reference}`, cell: find(cellF.comparisons, p), field: find(fieldF.comparisons, p) }));
	});
	const omnibus = $derived(cellF?.omnibus || fieldF?.omnibus ? { cell: cellF?.omnibus ?? null, field: fieldF?.omnibus ?? null } : null);
	const nUsesAdjust = $derived(stats ? stats.order.length > 2 && (prefs.cellTests === 'nonparametric' || prefs.fieldTests === 'nonparametric') : false);

	function testLine(f: EngineFamily | null): string {
		if (!f) return '';
		if (!f.available) return 'not tested';
		const o = f.omnibus ? `${f.omnibus.test}${f.pairwise_test ? ', then ' : ''}` : '';
		const p = f.pairwise_test ? f.pairwise_test.replace(/^Dunn's multiple comparisons test/, "Dunn's test") : '';
		return `${o}${p}`;
	}
	const counts = $derived.by(() => {
		if (!stats) return { cells: '', fields: '' };
		const nf = stats.summary.map((s) => s.n_fields);
		const same = new Set(nf).size === 1;
		return {
			cells: `${stats.n_cells.toLocaleString('en-US')} cells`,
			fields: same ? `${nf[0]} per condition` : `${nf.join(', ')} per condition`
		};
	});
	const notes = $derived([...(cellF?.notes ?? []).map((n) => `Cells: ${n}`), ...(fieldF?.notes ?? []).map((n) => `Fields: ${n}`)]);
</script>

<section class="stats" aria-label="Statistics" data-testid="results-statistics">
	<div class="head cq-chrome">
		<span class="title">Statistics</span>
		<span class="pair">
			<span class="lbl">Brackets use</span>
			<span class="seg-group" role="group" aria-label="Brackets use" data-cq-control="results.stats_level">
				<button type="button" class="seg-btn" aria-pressed={level === 'cells'} onclick={() => onlevel('cells')} data-testid="stats-level-cells">Cells</button>
				<button type="button" class="seg-btn" aria-pressed={level === 'fields'} onclick={() => onlevel('fields')} data-testid="stats-level-fields">Fields</button>
			</span>
		</span>
	</div>
	<div class="head cq-chrome">
		<span class="pair">
			<span class="lbl">Cells</span>
			<select class="opt" aria-label="Tests on cells" value={prefs.cellTests} onchange={(e) => onprefs({ cellTests: e.currentTarget.value as StatsPrefs['cellTests'] })} data-testid="stats-cell-tests">
				{#each FAMILY_OPTIONS as o (o.value)}<option value={o.value} title={o.title}>{o.label}</option>{/each}
			</select>
		</span>
		<span class="pair">
			<span class="lbl">Fields</span>
			<select class="opt" aria-label="Tests on fields" value={prefs.fieldTests} onchange={(e) => onprefs({ fieldTests: e.currentTarget.value as StatsPrefs['fieldTests'] })} data-testid="stats-field-tests">
				{#each FAMILY_OPTIONS as o (o.value)}<option value={o.value} title={o.title}>{o.label}</option>{/each}
			</select>
			<select class="opt" aria-label="Value per field" value={prefs.fieldValue} onchange={(e) => onprefs({ fieldValue: e.currentTarget.value as StatsPrefs['fieldValue'] })} title="The one value each field of view contributes">
				<option value="median">Field medians</option>
				<option value="mean">Field means</option>
			</select>
		</span>
		{#if nUsesAdjust}
			<select class="opt" aria-label="Adjustment for Dunn's test" value={prefs.adjust} onchange={(e) => onprefs({ adjust: e.currentTarget.value as StatsPrefs['adjust'] })} title="Multiple-comparison adjustment for Dunn's test">
				<option value="bonferroni">Bonferroni</option>
				<option value="holm">Holm</option>
			</select>
		{/if}
	</div>
	{#if error}
		<p class="note">The statistics could not be computed: {error}</p>
	{:else if !stats}
		<p class="note">{loading ? 'Computing the statistics…' : 'The statistics appear with the figure.'}</p>
	{:else}
		<table class="cq-table st" aria-label="Comparisons with the reference">
			<thead>
				<tr>
					<th>Comparison</th>
					<th class="n" title={testLine(cellF)}>Cells P</th>
					<th class="n" title="Effect size at the cell level">Effect</th>
					<th class="n" title={testLine(fieldF)}>Fields P</th>
					<th class="n" title="Effect size at the field level">Effect</th>
				</tr>
			</thead>
			<tbody>
				{#if omnibus}
					<tr>
						<td>All conditions</td>
						<td class="n">{pText(omnibus.cell?.p)}</td>
						<td class="n">{effectText(omnibus.cell?.effect)} <span class="unit">{effectShort(omnibus.cell?.effect_name)}</span></td>
						<td class="n">{pText(omnibus.field?.p)}</td>
						<td class="n">{effectText(omnibus.field?.effect)} <span class="unit">{effectShort(omnibus.field?.effect_name)}</span></td>
					</tr>
				{/if}
				{#each rows as r (r.label)}
					<tr data-comparison={r.label}>
						<td>{r.label}</td>
						<td class="n" class:on={level === 'cells'}>{pText(r.cell?.p_adjusted)}</td>
						<td class="n">{effectText(r.cell?.effect)} <span class="unit">{effectShort(r.cell?.effect_name)}</span></td>
						<td class="n" class:on={level === 'fields'}>{pText(r.field?.p_adjusted)}</td>
						<td class="n">{effectText(r.field?.effect)} <span class="unit">{effectShort(r.field?.effect_name)}</span></td>
					</tr>
				{/each}
			</tbody>
		</table>
		<p class="note">
			Cells ({counts.cells}): {testLine(cellF)}. Fields ({fieldNoun}, {counts.fields}): {testLine(fieldF)}.
			{stats.order.length > 2 ? 'P values are adjusted for the comparisons made.' : ''}
		</p>
		{#each notes as n (n)}<p class="note">{n}</p>{/each}
		<p class="note caution" data-testid="stats-caution">{stats.caution}</p>
		<p class="note">{stats.replicate_note}</p>
	{/if}
</section>

<style>
	.stats {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s2);
		margin-top: var(--cq-s4);
		padding-top: var(--cq-s3);
		border-top: 1px solid var(--cq-line-2);
		flex: none;
	}
	.head {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--cq-s2) var(--cq-s3);
	}
	.title {
		color: var(--cq-ink);
		font-weight: 600;
		margin-right: var(--cq-s2);
	}
	.lbl {
		color: var(--cq-faint-aa);
	}
	.pair {
		display: inline-flex;
		align-items: center;
		gap: var(--cq-s2);
		white-space: nowrap;
	}
	.opt {
		height: 19px;
		max-width: 130px;
		padding: 0 4px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-xs);
		background: var(--cq-p0);
		color: var(--cq-ink);
		font: inherit;
		color-scheme: dark;
	}
	.seg-group {
		display: inline-flex;
		padding: 1px;
		border-radius: var(--cq-r-sm);
		background: var(--cq-p0);
	}
	.seg-btn {
		height: 18px;
		padding: 0 6px;
		border: 0;
		border-radius: var(--cq-r-xs);
		background: transparent;
		color: var(--cq-muted);
		font: inherit;
		cursor: default;
	}
	.seg-btn[aria-pressed='true'] {
		background: var(--cq-p3);
		color: var(--cq-ink);
	}
	.seg-btn:focus-visible,
	.opt:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.st .n {
		font-family: var(--cq-font-ui);
		font-size: var(--cq-fs-base);
		font-variant-numeric: tabular-nums;
		text-align: right;
	}
	.st th {
		font-weight: 600;
	}
	.st td.on {
		color: var(--cq-ink);
		font-weight: 600;
	}
	.unit {
		display: inline-block;
		min-width: 1.4em;
		color: var(--cq-faint-aa);
		text-align: left;
	}
	.note {
		margin: 0;
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-xs);
		line-height: 1.4;
	}
	.caution {
		color: var(--cq-muted);
	}
</style>

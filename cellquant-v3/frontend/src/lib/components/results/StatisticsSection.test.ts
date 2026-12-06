import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import StatisticsSection, { effectText, pText } from './StatisticsSection.svelte';
import contract from '$lib/components/charts/figure/stats-contract.json';
import { DEFAULT_STATS, isStatsPrefs, levelKey, type StatsPrefs } from '$lib/components/charts/figure/prefs';
import type { EngineStats } from '$lib/components/charts/figure/engine-stats';

const results = (contract.cases as unknown as { name: string; result: EngineStats }[]).map((c) => c.result);
const four = results[0];
const two = results[4];

let target: HTMLElement | null = null;
let app: ReturnType<typeof mount> | null = null;
afterEach(() => {
	if (app) unmount(app);
	target?.remove();
	app = null;
});

function render(props: Partial<{ stats: EngineStats | null; prefs: StatsPrefs; level: 'cells' | 'fields'; loading: boolean; error: string | null }>, on = { onlevel: vi.fn(), onprefs: vi.fn() }) {
	target = document.createElement('div');
	document.body.append(target);
	app = mount(StatisticsSection, { target, props: { stats: null, prefs: DEFAULT_STATS, level: 'cells', ...props, ...on } });
	flushSync();
	return { el: target, ...on };
}

const cellText = (el: HTMLElement) => [...el.querySelectorAll('tbody tr')].map((tr) => [...tr.querySelectorAll('td')].map((td) => td.textContent!.trim().replace(/\s+/g, ' ')));

describe('Statistics section', () => {
	it('P values to two significant figures, "< 0.0001" below 1e-4', () => {
		expect([0.0032, 0.04567, 0.5, 2e-9, 1, null].map(pText)).toEqual(['0.0032', '0.046', '0.50', '< 0.0001', '> 0.99', '–']);
		expect(effectText(-0.4567)).toBe('−0.46');
	});

	it('every comparison with cell-level and field-level P side by side, from the engine', () => {
		const { el } = render({ stats: four });
		const rows = cellText(el);
		expect(rows[0][0]).toBe('All conditions');
		const cellF = four.levels.cells.nonparametric;
		const fieldF = four.levels.fields.parametric;
		expect(rows.slice(1).map((r) => r[0])).toEqual(cellF.comparisons.map((c) => `${c.condition} vs DMSO`));
		cellF.comparisons.forEach((c, i) => expect(rows[i + 1][1]).toBe(pText(c.p_adjusted)));
		fieldF.comparisons.forEach((c, i) => expect(rows[i + 1][3]).toBe(pText(c.p_adjusted)));
		expect(rows[1][2]).toMatch(/ r$/);
		expect(rows[1][4]).toMatch(/ g$/);
		const heads = [...el.querySelectorAll('th')].map((t) => t.textContent);
		expect(heads).toEqual(['Comparison', 'Cells P', 'Effect', 'Fields P', 'Effect']);
		expect(el.textContent).toContain("Kruskal-Wallis test, then Dunn's test against DMSO, Bonferroni-adjusted");
		expect(el.textContent).toContain("Welch's ANOVA, then Welch's t tests against DMSO, Holm-adjusted");
	});

	it('a field comparison against another reference never fills a row labelled with the cell reference', () => {
		const stats = structuredClone(four);
		const fieldF = stats.levels.fields.parametric;
		fieldF.comparisons = [{ ...fieldF.comparisons[1], reference: 'FCCP' }];
		const { el } = render({ stats });
		const rows = cellText(el);
		const olig = rows.find((r) => r[0] === 'Oligomycin vs DMSO')!;
		expect(olig[3]).toBe(pText(null));
		const other = rows.find((r) => r[0] === 'Oligomycin vs FCCP')!;
		expect(other[1]).toBe(pText(null));
		expect(other[3]).toBe(pText(fieldF.comparisons[0].p_adjusted));
	});

	it('says the pseudoreplication caution once, and what levels exist', () => {
		const { el } = render({ stats: four });
		expect(el.querySelectorAll('[data-testid="stats-caution"]')).toHaveLength(1);
		expect(el.textContent!.match(/pseudoreplication/g)).toHaveLength(1);
		expect(el.textContent).toContain('no replicate-level statistics');
	});

	it('two groups: one row, the field floor stated plainly', () => {
		const { el } = render({ stats: two, prefs: { ...DEFAULT_STATS, fieldTests: 'nonparametric' } });
		const rows = cellText(el);
		expect(rows).toHaveLength(1);
		expect(rows[0][0]).toBe('FCCP vs DMSO');
		expect(el.textContent).toContain('cannot give a P value below 0.1');
	});

	it('the bracket level and the tests are the person’s choice', () => {
		const { el, onlevel, onprefs } = render({ stats: four });
		(el.querySelector('[data-testid="stats-level-fields"]') as HTMLButtonElement).click();
		expect(onlevel).toHaveBeenCalledWith('fields');
		const sel = el.querySelector('[data-testid="stats-cell-tests"]') as HTMLSelectElement;
		sel.value = 'parametric';
		sel.dispatchEvent(new Event('change', { bubbles: true }));
		expect(onprefs).toHaveBeenCalledWith({ cellTests: 'parametric' });
		expect(el.querySelector('[data-testid="stats-level-cells"]')!.getAttribute('aria-pressed')).toBe('true');
	});

	it('while computing, and on an error, says so', () => {
		expect(render({ loading: true }).el.textContent).toContain('Computing the statistics');
		unmount(app!);
		app = null;
		expect(render({ error: 'No results yet' }).el.textContent).toContain('could not be computed: No results yet');
	});

	it('defaults: cells nonparametric (as before), fields parametric; SuperPlot and per-field views bracket fields', () => {
		expect(DEFAULT_STATS.cellTests).toBe('nonparametric');
		expect(DEFAULT_STATS.fieldTests).toBe('parametric');
		expect(DEFAULT_STATS.level).toEqual({ cells: 'cells', fields: 'fields' });
		expect(levelKey('scatter', false)).toBe('cells');
		expect(levelKey('superplot', false)).toBe('fields');
		expect(levelKey('scatter', true)).toBe('fields');
		expect(isStatsPrefs(DEFAULT_STATS)).toBe(true);
		expect(isStatsPrefs({ ...DEFAULT_STATS, cellTests: 'bayes' })).toBe(false);
	});
});

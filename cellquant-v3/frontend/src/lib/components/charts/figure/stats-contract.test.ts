import { describe, expect, it } from 'vitest';
import contract from './stats-contract.json';
import { cellsByCondition, fieldMedianCells, measurementValue, statisticsCells, type StatsRequest } from './cells';
import { bracketStats, type EngineStats, type StatsLevel, type TestFamily } from './engine-stats';
import { buildColumnFigure, type ColumnGroup } from './column';
import { exactP } from './format';
import { sizeById } from './style';
import { fieldMedians, mean, sem } from './stats';
import { sceneToSvg, type Element } from './scene';

/*
 * The figure and the engine agree (`stats-contract.json`, written by the engine's own test
 * `tests/test_stats_engine.py::test_contract_fixture_is_current`):
 * - the cells the figure draws are exactly the cells the engine's statistics use;
 * - the figure's brackets show exactly the engine's P values, at the level and with the tests chosen;
 * - the figure's descriptive numbers are the engine's.
 */
interface Case {
	name: string;
	rows: 'four' | 'two';
	request: StatsRequest;
	cells: [string, string, number, number][];
	result: EngineStats;
}
const cases = contract.cases as unknown as Case[];
const rowsOf = (c: Case) => (contract.rows as unknown as Record<string, Record<string, unknown>[]>)[c.rows];

function figureCells(c: Case) {
	return cellsByCondition(rowsOf(c), 'Condition', measurementValue(c.request.measurement), c.request.exclude_zeros);
}

function flat(els: Element[]): Element[] {
	return els.flatMap((e) => (e.t === 'group' ? flat(e.children) : [e]));
}

describe('figure and engine: one set of cells, one set of P values', () => {
	it('has cases for both group counts, every filter and the ratio', () => {
		expect(cases.map((c) => c.name)).toEqual(['four, defaults', 'four, no zeros, log axis', 'four, JC-1 ratio, Holm, field means', 'four, no reference', 'two groups']);
	});

	for (const c of cases) {
		it(`${c.name}: the figure's cells are the engine's cells`, () => {
			const mine = statisticsCells(figureCells(c), c.request.positive_only).map((x) => [x.condition, x.field, x.value, x.row]);
			expect(mine).toEqual(c.cells);
		});

		it(`${c.name}: the figure's numbers are the engine's`, () => {
			const by = figureCells(c);
			for (const s of c.result.summary) {
				const cells = (by.get(s.condition) ?? []).filter((x) => !c.request.positive_only || x.value > 0);
				expect(cells.length).toBe(s.n_cells);
				expect(mean(cells.map((x) => x.value))).toBeCloseTo(s.cells.mean!, 6);
				expect(sem(cells.map((x) => x.value)) / s.cells.sem! - 1).toBeLessThan(1e-12);
				if (c.request.field_value === 'median') {
					const meds = fieldMedians(cells).map((f) => f.median);
					expect(meds.length).toBe(s.n_fields);
					expect(mean(meds) / s.fields.mean! - 1).toBeLessThan(1e-12);
				}
			}
		});

		if (c.request.field_value === 'median')
			it(`${c.name}: the Per-field figure draws the field medians the engine tests`, () => {
				const drawn = fieldMedianCells(figureCells(c), c.request.positive_only);
				for (const s of c.result.summary) {
					const meds = (drawn.get(s.condition) ?? []).map((x) => x.value);
					expect(meds.length).toBe(s.n_fields);
					expect(mean(meds) / s.fields.mean! - 1).toBeLessThan(1e-12);
				}
			});

		for (const level of ['cells', 'fields'] as StatsLevel[])
			for (const family of ['nonparametric', 'parametric'] as TestFamily[])
				it(`${c.name}: brackets on ${level} (${family}) show the engine's P values`, () => {
					const f = c.result.levels[level][family];
					const b = bracketStats(c.result, level, family)!;
					const want = f.comparisons.filter((x) => x.p_adjusted !== null).map((x) => ({ a: x.reference, b: x.condition, p: x.p_adjusted }));
					expect(b.comparisons).toEqual(want);
					// Drawn: every bracket label is the engine's P, as exact P.
					const by = figureCells(c);
					const groups: ColumnGroup[] = c.result.order.map((name) => ({ name, fill: '#888888', stroke: '#555555', cells: by.get(name) ?? [] }));
					const fig = buildColumnFigure(groups, {
						graph: 'scatter', error: 'sem', whiskers: 'tukey', barFill: 'solid', points: false, significance: 'exact', showN: false,
						varySymbols: false, log: c.request.positive_only, showOutliers: true, reference: c.result.reference, stats: b,
						valueTitle: 'X (a.u.)', palette: 'classic', mode: 'light', size: sizeById('single')
					});
					const labels = flat(fig.scene.elements)
						.filter((e): e is Extract<Element, { t: 'text' }> => e.t === 'text')
						.map((e) => e.runs.map((r) => r.text).join(''))
						.filter((t) => /^P [<=>] /.test(t));
					expect(labels.sort()).toEqual(want.map((w) => exactP(w.p as number)).sort());
					expect(fig.caption).toContain(b.caption);
					expect(b.caption).toContain(level === 'cells' ? 'on cells' : `on field ${c.request.field_value}s`);
					expect(sceneToSvg(fig.scene)).not.toContain('NaN');
				});
	}

	it('a log axis changes the field medians: cells at or below 0 are left out before the median', () => {
		const c = cases.find((x) => x.request.positive_only)!;
		const kept = fieldMedianCells(figureCells(c), true);
		const every = fieldMedianCells(figureCells(c), false);
		expect([...kept.values()].flat().map((x) => x.value)).not.toEqual([...every.values()].flat().map((x) => x.value));
	});

	it('names the tests and levels in the caption', () => {
		const four = cases[0].result;
		expect(bracketStats(four, 'cells', 'nonparametric')!.caption).toMatch(/^Kruskal-Wallis test on cells: H\(3\) = [\d.,]+, P [<=] [\d.]+\. Brackets on cells: Dunn's multiple comparisons test against DMSO, Bonferroni-adjusted\.$/);
		expect(bracketStats(four, 'fields', 'parametric')!.caption).toMatch(/^Welch's ANOVA on field medians: F\(3, [\d.]+\) = [\d.,]+, P [<=>] [\d.]+\. Brackets on field medians: Welch's t tests against DMSO, Holm-adjusted\.$/);
		const two = cases[4].result;
		expect(bracketStats(two, 'cells', 'nonparametric')!.caption).toMatch(/^Brackets on cells: Mann-Whitney test, two-sided, P [<=>] [\d.]+\.$/);
		expect(bracketStats(two, 'fields', 'parametric')!.caption).toMatch(/^Brackets on field medians: Welch's t test, two-sided, t\([\d.]+\) = −?[\d.]+, P [<=>] [\d.]+\.$/);
		const none = cases[3].result;
		expect(bracketStats(none, 'cells', 'nonparametric')!.comparisons).toEqual([]);
		expect(bracketStats(none, 'cells', 'nonparametric')!.caption).toContain('No reference condition is chosen');
		const lost = structuredClone(four);
		const lf = lost.levels.fields.parametric;
		lf.pairwise_test = null;
		lf.comparisons = [];
		lf.notes = [...lf.notes, 'The reference, DMSO, has fewer than 2 fields, so nothing is compared with it at this level.'];
		expect(bracketStats(lost, 'fields', 'parametric')!.caption).toMatch(/ The reference, DMSO, has fewer than 2 fields, so nothing is compared with it at this level\.$/);
		expect(bracketStats(null, 'cells', 'nonparametric')).toBeNull();
	});
});

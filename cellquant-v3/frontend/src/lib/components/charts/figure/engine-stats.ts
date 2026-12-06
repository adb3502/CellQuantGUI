/**
 * The engine's statistics (`POST /quantification/statistics`, `cellquant/core/stats`) as the
 * figure and the Results panel use them. Nothing is computed here: the figure's brackets, its
 * caption and the Statistics table all read the P values the engine returned, at the level
 * (cells or fields) and with the tests the person chose.
 */
import { exactP, formatSig } from './format';

export type StatsLevel = 'cells' | 'fields';
export type TestFamily = 'nonparametric' | 'parametric';

export interface Described {
	n: number;
	mean: number | null;
	sd: number | null;
	sem: number | null;
	median: number | null;
	q1: number | null;
	q3: number | null;
	iqr: number | null;
	ci95_low: number | null;
	ci95_high: number | null;
	cv_percent: number | null;
}

export interface EngineComparison {
	condition: string;
	reference: string;
	n: number;
	n_reference: number;
	test: string;
	method: string | null;
	statistic_name: string;
	statistic: number | null;
	df: number | null;
	p: number | null;
	/** What the bracket shows: the multiplicity-adjusted P (the plain P for two groups). */
	p_adjusted: number | null;
	adjustment: string;
	effect_name: string;
	effect: number | null;
	smallest_p: number | null;
}

export interface EngineOmnibus {
	test: string;
	statistic_name: string;
	statistic: number | null;
	df: number | null;
	df2?: number | null;
	p: number | null;
	effect_name: string;
	effect: number | null;
	smallest_p: number | null;
	method: string | null;
}

export interface EngineFamily {
	family: TestFamily;
	level: string;
	unit: string;
	available: boolean;
	conditions: string[];
	omnibus: EngineOmnibus | null;
	pairwise_test: string | null;
	adjustment: string | null;
	comparisons: EngineComparison[];
	notes: string[];
}

export interface EngineLevel {
	unit: string;
	default: TestFamily;
	nonparametric: EngineFamily;
	parametric: EngineFamily;
}

export interface EngineSummaryRow {
	condition: string;
	n_cells: number;
	n_fields: number;
	cells: Described;
	fields: Described;
}

export interface EngineStats {
	measurement: string;
	order: string[];
	reference: string | null;
	field_value: 'median' | 'mean';
	adjust: 'bonferroni' | 'holm';
	n_cells: number;
	n_fields: number;
	summary: EngineSummaryRow[];
	levels: { cells: EngineLevel; fields: EngineLevel; replicates?: EngineLevel };
	has_replicates: boolean;
	replicate_note: string;
	caution: string;
	filters: { exclude_zeros: boolean; positive_only: boolean };
}

/** What the figure needs to draw brackets: name pairs with the P to show, and the caption's words. */
export interface BracketStats {
	comparisons: { a: string; b: string; p: number }[];
	caption: string;
}

/** "cells", "field medians", "field means". */
export function unitNoun(level: StatsLevel, fieldValue: 'median' | 'mean'): string {
	return level === 'cells' ? 'cells' : fieldValue === 'median' ? 'field medians' : 'field means';
}

/** "H(3) = 12.3", "F(3, 4.21) = 5.07", "t(3.62) = 2.10", "U = 12". */
export function statisticText(name: string, value: number | null, df: number | null | undefined, df2?: number | null): string {
	if (value === null) return '';
	const dfText = (v: number) => (Number.isInteger(v) ? String(v) : formatSig(v, 3));
	const d = df === null || df === undefined ? '' : df2 !== null && df2 !== undefined ? `(${dfText(df)}, ${dfText(df2)})` : `(${dfText(df)})`;
	return `${name}${d} = ${formatSig(value, 3)}`;
}

export function familyOf(r: EngineStats, level: StatsLevel, family: TestFamily): EngineFamily {
	return r.levels[level][family];
}

/**
 * The brackets and the caption sentence for one level and test family. Two groups: the one
 * two-sided test. More: the omnibus test, and comparisons against the reference when one is
 * chosen. A level that cannot be tested says why, and draws nothing.
 */
export function bracketStats(r: EngineStats | null, level: StatsLevel, family: TestFamily): BracketStats | null {
	if (!r) return null;
	const f = familyOf(r, level, family);
	const noun = unitNoun(level, r.field_value);
	if (!f.available) return { comparisons: [], caption: `No brackets: ${f.notes[f.notes.length - 1] ?? `the ${noun} cannot be tested.`}` };
	const comparisons = f.comparisons.filter((c) => c.p_adjusted !== null).map((c) => ({ a: c.reference, b: c.condition, p: c.p_adjusted as number }));
	const parts: string[] = [];
	if (f.omnibus) {
		const o = f.omnibus;
		const stat = statisticText(o.statistic_name, o.statistic, o.df, o.df2);
		parts.push(o.p === null ? `${o.test} on ${noun}: not computed.` : `${o.test} on ${noun}: ${stat ? `${stat}, ` : ''}${exactP(o.p)}.`);
		// Without comparisons, the engine's last note says why (no reference, or one it cannot test).
		parts.push(f.pairwise_test ? `Brackets on ${noun}: ${f.pairwise_test}.` : (f.notes[f.notes.length - 1] ?? 'No reference condition is chosen, so no pairwise comparisons are drawn.'));
	} else if (f.comparisons.length) {
		const c = f.comparisons[0];
		const stat = c.statistic_name === 'U' ? '' : statisticText(c.statistic_name, c.statistic, c.df);
		parts.push(`Brackets on ${noun}: ${f.pairwise_test}, ${stat ? `${stat}, ` : ''}${c.p_adjusted === null ? 'not computed' : exactP(c.p_adjusted)}.`);
	}
	return { comparisons, caption: parts.join(' ') };
}

/**
 * Whether a figure can be exported now, and what its caption must add. When the figure draws
 * brackets (`wanted`), an export made before the engine answers would silently have none, so it
 * waits; when the request failed, the export goes ahead and the caption says why there are none.
 */
export function statsExport(s: { wanted: boolean; loading: boolean; error: string | null; ready: boolean }): { exportable: boolean; note: string } {
	if (!s.wanted || s.ready) return { exportable: true, note: '' };
	if (s.error && !s.loading) {
		const msg = s.error.trim();
		return { exportable: true, note: `Statistics unavailable: ${msg}${/[.!?]$/.test(msg) ? '' : '.'}` };
	}
	return { exportable: false, note: '' };
}

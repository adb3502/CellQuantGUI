/**
 * The cells a Results figure draws, and the request that asks the engine for their statistics.
 *
 * Every row of the results counts (flags never remove a cell from the figure); a cell is drawn
 * when its value is a finite number. "No zeros" leaves out values of exactly 0, a log axis values
 * at or below 0. The JC-1 ratio is red / green CTCF, defined only where both are above 0. The
 * engine applies the same rules (`cellquant/core/stats/selection.py`); `stats-contract.json`
 * pins the two to the same cells.
 */
import type { Cell } from './summary';
import { fieldMedians } from './stats';

export type Measurement = { column: string } | { numerator: string; denominator: string };

export interface StatsRequest {
	measurement: Measurement;
	exclude_zeros: boolean;
	positive_only: boolean;
	order: string[];
	reference: string | null;
	field_value: 'median' | 'mean';
	adjust: 'bonferroni' | 'holm';
}

const num = (v: unknown) => (v === null || v === undefined || v === '' ? NaN : Number(v));

/** The value one row gives for a measurement (NaN when there is none). */
export function measurementValue(m: Measurement): (r: Record<string, unknown>) => number {
	if (!('numerator' in m && m.numerator)) return (r) => num(r[(m as { column: string }).column]);
	return (r) => {
		const g = num(r[m.denominator]);
		const rv = num(r[m.numerator]);
		// Zero or negative CTCF has no meaningful ratio: those cells are left out.
		return g > 0 && rv > 0 ? rv / g : NaN;
	};
}

/** Cells of each condition for a value (zeros dropped when asked), with their row and id. */
export function cellsByCondition(rows: Record<string, unknown>[], condCol: string, value: (r: Record<string, unknown>) => number, excludeZeros: boolean): Map<string, Cell[]> {
	const by = new Map<string, Cell[]>();
	rows.forEach((r, row) => {
		const v = value(r);
		if (!Number.isFinite(v) || (excludeZeros && v === 0)) return;
		const k = String(r[condCol] ?? '');
		if (!k) return;
		let a = by.get(k);
		if (!a) by.set(k, (a = []));
		a.push({ value: v, field: String(r.ImageSet ?? ''), row, id: r.CellID as number | string | undefined });
	});
	return by;
}

/** What the statistics use: the cells drawn, after the log axis drops values at or below 0. */
export function statisticsCells(byCond: Map<string, Cell[]>, positiveOnly: boolean): { condition: string; field: string; value: number; row: number }[] {
	const out: { condition: string; field: string; value: number; row: number }[] = [];
	for (const [condition, cells] of byCond) for (const c of cells) if (!positiveOnly || c.value > 0) out.push({ condition, field: c.field, value: c.value, row: c.row ?? -1 });
	return out.sort((a, b) => a.row - b.row);
}

/**
 * One point per field of view: the median of its cells (the Per-field view). On a log axis the
 * cells at or below 0 are left out first, as the engine does (`positive_only`), so the drawn
 * medians are the ones tested.
 */
export function fieldMedianCells(byCond: Map<string, Cell[]>, positiveOnly: boolean): Map<string, Cell[]> {
	const out = new Map<string, Cell[]>();
	for (const [name, cells] of byCond) {
		const use = positiveOnly ? cells.filter((c) => c.value > 0) : cells;
		out.set(name, fieldMedians(use).map((f) => ({ value: f.median, field: f.field, id: `field ${f.field} (${f.n} cells)` })));
	}
	return out;
}

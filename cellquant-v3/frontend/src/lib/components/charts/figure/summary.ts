/**
 * The numbers a graph shows, per condition, for the graph and the summary table alike: a mean
 * with SEM, SD or a 95% CI of the cells, a median with its IQR, or (SuperPlot) the mean ± SEM of
 * the field medians. One function computes them, so the line on the graph and the row in the
 * table are always the same number.
 */
import { ci95, fieldMedians, mean, median, quantile, sd, sem, type FieldSummary } from './stats';
import { formatMeanError, formatSig } from './format';

export type Statistic = 'sem' | 'sd' | 'ci95' | 'median-iqr' | 'fields-sem';

export interface Cell {
	value: number;
	field: string;
	/** Index of the row in the chart data (click selects it in the table). */
	row?: number;
	/** Cell id for the tooltip. */
	id?: string | number;
}

export interface GroupSummary {
	name: string;
	color: string;
	nCells: number;
	fields: FieldSummary[];
	/** The centre the graph draws (mean or median). */
	center: number;
	/** The error bar's ends (center ± error, a CI, or the quartiles). */
	lo: number;
	hi: number;
	/** "36,200 ± 5,500", "35,900 (25,100–46,800)". */
	text: string;
	/** Coefficient of variation (%) of what the statistic summarises: cells, or field medians. */
	cv: number;
}

export interface SummaryTable {
	statistic: Statistic;
	/** "Mean ± SEM of cells". */
	label: string;
	rows: GroupSummary[];
}

/** What the error bar is, in words: "SEM", "SD", "95% CI", "IQR". */
export function errorName(s: Statistic): string {
	return s === 'sd' ? 'SD' : s === 'ci95' ? '95% CI' : s === 'median-iqr' ? 'interquartile range' : 'SEM';
}

/** "Mean ± SEM of cells", "Median (IQR) of cells", "Mean ± SEM of field medians". */
export function statisticLabel(s: Statistic, noun = 'cells'): string {
	switch (s) {
		case 'sd':
			return `Mean ± SD of ${noun}`;
		case 'ci95':
			return `Mean (95% CI) of ${noun}`;
		case 'median-iqr':
			return `Median (IQR) of ${noun}`;
		case 'fields-sem':
			return 'Mean ± SEM of field medians';
		default:
			return `Mean ± SEM of ${noun}`;
	}
}

const range = (a: number, b: number) => `${formatSig(a, 3)}–${formatSig(b, 3)}`.replace(/(\d)–−/, '$1 to −');

export function summariseGroup(name: string, color: string, cells: Cell[], statistic: Statistic): GroupSummary {
	const values = cells.map((c) => c.value).filter(Number.isFinite);
	const fields = fieldMedians(cells);
	const nCells = values.length;
	if (statistic === 'fields-sem') {
		const meds = fields.map((f) => f.median);
		const m = mean(meds);
		const e = sem(meds);
		return { name, color, nCells, fields, center: m, lo: m - e, hi: m + e, text: formatMeanError(m, e), cv: (100 * sd(meds)) / Math.abs(m) };
	}
	if (statistic === 'median-iqr') {
		const s = [...values].sort((a, b) => a - b);
		const md = median(values);
		const q1 = quantile(s, 0.25);
		const q3 = quantile(s, 0.75);
		return { name, color, nCells, fields, center: md, lo: q1, hi: q3, text: `${formatSig(md, 3)} (${range(q1, q3)})`, cv: (100 * sd(values)) / Math.abs(mean(values)) };
	}
	const m = mean(values);
	const e = statistic === 'sd' ? sd(values) : statistic === 'ci95' ? ci95(values) : sem(values);
	const text = statistic === 'ci95' ? `${formatSig(m, 3)} (${range(m - e, m + e)})` : formatMeanError(m, e);
	return { name, color, nCells, fields, center: m, lo: m - e, hi: m + e, text, cv: (100 * sd(values)) / Math.abs(m) };
}

export function summarise(groups: { name: string; color: string; cells: Cell[] }[], statistic: Statistic, noun = 'cells'): SummaryTable {
	return {
		statistic,
		label: statisticLabel(statistic, noun),
		rows: groups.map((g) => summariseGroup(g.name, g.color, g.cells, statistic))
	};
}

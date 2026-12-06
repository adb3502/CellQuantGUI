/**
 * The Results table's data: a paged source over the engine's sorted/filtered view, and the
 * columns it shows. Sorting and filtering happen in the engine (results_view.py), so the
 * count and the scroll range are always those of the rows shown.
 */
import type { Column } from '$lib/ui/VirtualTable.svelte';
import { pagedSource, type Row, type RowSource } from '$lib/ui/sources';
import type { ResultsPage } from '$api/types';
import type { ResultsQuery } from '$api/client';

/**
 * The page's flag rule, the engine's too (results_view.py): Show flagged hides a row when any of
 * these is true, or, for has_nucleus, false (no nucleus found: its nucleus / cytoplasm values are empty).
 */
export function isFlagColumn(col: string): boolean {
	return (
		col.startsWith('is_outlier_') ||
		col === 'is_saturated' ||
		col === 'is_dim' ||
		col === 'low_confidence_background' ||
		col === 'has_nucleus'
	);
}

/** Whether this value of a flag column flags the row. */
export function isFlagged(col: string, value: unknown): boolean {
	return col === 'has_nucleus' ? value === false : value === true;
}

/** Columns shown as TRUE / false tags. */
export function isTagColumn(col: string): boolean {
	return isFlagColumn(col) || col === 'mito_corrected';
}

/** The stable row key: the row's position in the full results table. */
export const ROW_KEY = '__row';

export interface ViewFilters {
	condition: string; // '' = all
	min: Record<string, number>; // col -> lower bound
	flags: Record<string, 'true' | 'false'>; // col -> required value
}

export const NO_FILTERS: ViewFilters = { condition: '', min: {}, flags: {} };

export function toQuery(
	sort: { col: string; desc: boolean } | null,
	showFlagged: boolean,
	f: ViewFilters
): ResultsQuery {
	const filters: { col: string; op: string; value: unknown }[] = [];
	for (const [col, v] of Object.entries(f.min)) if (Number.isFinite(v)) filters.push({ col, op: 'ge', value: v });
	for (const [col, v] of Object.entries(f.flags)) filters.push({ col, op: v === 'true' ? 'is_true' : 'is_false', value: null });
	return {
		sort: sort?.col ?? null,
		desc: sort ? sort.desc : undefined,
		hideFlagged: !showFlagged, // always sent: the view path gives row ids and the version
		conditions: f.condition ? [f.condition] : undefined,
		filters
	};
}

type Fetch = (page: number, query: ResultsQuery, perPage: number, signal: AbortSignal) => Promise<ResultsPage>;

/**
 * A paged source whose rows carry ROW_KEY. `query()` is read on every fetch; after it changes,
 * call `invalidate()` (the table drops its pages and keeps its selection by key).
 * `oncolumns` receives the table's columns from each page.
 */
export function resultsSource(fetch: Fetch, query: () => ResultsQuery, oncolumns: (cols: string[], total: number, unfiltered: number) => void): RowSource {
	return pagedSource(
		async (page, perPage, signal) => {
			const res = await fetch(page, query(), perPage, signal);
			const ids = res.row_ids ?? [];
			const rows: Row[] = res.data.map((r, i) => ({ ...r, [ROW_KEY]: ids[i] ?? page * perPage + i }));
			oncolumns(res.columns, res.total_rows, res.unfiltered_rows ?? res.total_rows);
			return { rows, total: res.total_rows, version: res.version ?? '' };
		},
		{ perPage: 500, keyOf: (r) => r[ROW_KEY] as number }
	);
}

export function formatValue(val: unknown): string {
	if (val === null || val === undefined) return '--';
	if (typeof val === 'boolean') return val ? 'TRUE' : 'false';
	if (typeof val === 'number') return Number.isInteger(val) ? String(val) : val.toFixed(2);
	return String(val);
}

const NUMERIC_HINT = /(_CTCF|_Background|_IntDen|_Mean|Area|Perimeter|centroid|CellID|ratio|Ratio|Signal)/;

export function buildColumns(cols: string[], sample?: Row): Column[] {
	return cols.map((c) => {
		if (isTagColumn(c))
			return {
				id: c,
				label: c,
				width: Math.max(80, c.length * 7 + 18),
				// Colour only on the exception: the flagging value is bad, the other muted.
				tag: (v) =>
					typeof v !== 'boolean'
						? null
						: { tone: isFlagged(c, v) ? 'bad' : 'muted', text: v ? 'TRUE' : 'false' }
			};
		const numeric = typeof sample?.[c] === 'number' || (sample === undefined && NUMERIC_HINT.test(c));
		return {
			id: c,
			label: c,
			width: numeric ? Math.max(84, c.length * 7 + 16) : c === 'Condition' || c === 'ImageSet' ? 140 : 110,
			align: numeric ? 'right' : 'left',
			mono: numeric,
			format: (v) => formatValue(v)
		};
	});
}

/** The editor deep link for a results row. */
export function editorLink(row: Row): string | null {
	const cond = row.Condition;
	const base = row.ImageSet;
	if (typeof cond !== 'string' || typeof base !== 'string') return null;
	const q = new URLSearchParams({ condition: cond, base, kind: 'cell' });
	return `/editor?${q}`;
}

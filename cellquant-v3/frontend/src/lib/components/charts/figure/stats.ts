/**
 * The descriptive numbers a figure draws: medians, quartiles, mean ± SEM or SD, a 95% CI, and
 * the field medians of the SuperPlot. Hypothesis tests are not computed here: the engine computes
 * them (`cellquant/core/stats`, read through `engine-stats.ts`).
 */

export function median(values: number[]): number {
	if (!values.length) return NaN;
	const s = [...values].sort((a, b) => a - b);
	const m = s.length >> 1;
	return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

export function quantile(sorted: number[], p: number): number {
	if (!sorted.length) return NaN;
	const k = (sorted.length - 1) * p;
	const f = Math.floor(k);
	return sorted[f] + (k - f) * ((sorted[f + 1] ?? sorted[f]) - sorted[f]);
}

export function mean(values: number[]): number {
	return values.length ? values.reduce((a, b) => a + b, 0) / values.length : NaN;
}

/** Sample SD (n - 1). */
export function sd(values: number[]): number {
	if (values.length < 2) return 0;
	const m = mean(values);
	return Math.sqrt(values.reduce((s, v) => s + (v - m) ** 2, 0) / (values.length - 1));
}

export function sem(values: number[]): number {
	return values.length > 1 ? sd(values) / Math.sqrt(values.length) : 0;
}

export interface FieldSummary {
	field: string;
	n: number;
	median: number;
}

/** One median per field of view (ImageSet), in first-seen order. */
export function fieldMedians(cells: { value: number; field: string }[]): FieldSummary[] {
	const by = new Map<string, number[]>();
	for (const c of cells) {
		if (!Number.isFinite(c.value)) continue;
		let a = by.get(c.field);
		if (!a) by.set(c.field, (a = []));
		a.push(c.value);
	}
	return [...by].map(([field, v]) => ({ field, n: v.length, median: median(v) }));
}

// ── Descriptive ────────────────────────────────────────

const T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.16, 2.145, 2.131, 2.12, 2.11, 2.101, 2.093, 2.086, 2.08, 2.074, 2.069, 2.064, 2.06, 2.056, 2.052, 2.048, 2.045, 2.042];

/** The two-sided 95% t quantile for `df` degrees of freedom (table to 30, Cornish-Fisher above). */
export function t975(df: number): number {
	if (!(df >= 1)) return NaN;
	if (df <= 30) return T975[Math.round(df) - 1];
	const z = 1.959963985;
	return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df * df);
}

/** Half-width of the 95% confidence interval of the mean. */
export function ci95(values: number[]): number {
	return values.length > 1 ? t975(values.length - 1) * sem(values) : 0;
}

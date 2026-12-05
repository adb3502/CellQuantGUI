/**
 * The statistics a figure draws: medians, mean ± SEM of field medians (the SuperPlot summary,
 * the same numbers as the engine's hierarchical summary), and the rank tests behind the
 * bracket (Kruskal-Wallis with ε², Dunn's test against the reference).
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

// ── Distributions ──────────────────────────────────────

function logGamma(x: number): number {
	// Lanczos approximation (g = 7, n = 9).
	const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
		-176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
	if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
	x -= 1;
	let a = c[0];
	const t = x + 7.5;
	for (let i = 1; i < 9; i++) a += c[i] / (x + i);
	return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

/** Regularised upper incomplete gamma Q(a, x). */
function gammaQ(a: number, x: number): number {
	if (x <= 0) return 1;
	if (x < a + 1) {
		let sum = 1 / a;
		let term = sum;
		for (let n = 1; n < 500; n++) {
			term *= x / (a + n);
			sum += term;
			if (Math.abs(term) < Math.abs(sum) * 1e-15) break;
		}
		return Math.max(0, 1 - sum * Math.exp(-x + a * Math.log(x) - logGamma(a)));
	}
	// Continued fraction (Lentz).
	let b = x + 1 - a;
	let c = 1 / 1e-300;
	let d = 1 / b;
	let h = d;
	for (let i = 1; i < 500; i++) {
		const an = -i * (i - a);
		b += 2;
		d = an * d + b;
		if (Math.abs(d) < 1e-300) d = 1e-300;
		c = b + an / c;
		if (Math.abs(c) < 1e-300) c = 1e-300;
		d = 1 / d;
		const del = d * c;
		h *= del;
		if (Math.abs(del - 1) < 1e-15) break;
	}
	return Math.exp(-x + a * Math.log(x) - logGamma(a)) * h;
}

/** Upper tail of the chi-square distribution with `df` degrees of freedom. */
export function chiSquareSf(x: number, df: number): number {
	if (!Number.isFinite(x)) return 0;
	return gammaQ(df / 2, x / 2);
}

/** Two-sided normal tail, P(|Z| >= |z|). */
export function normalTwoSided(z: number): number {
	return chiSquareSf(z * z, 1);
}

// ── Rank tests ─────────────────────────────────────────

interface Ranked {
	ranks: number[][];
	N: number;
	tieSum: number;
}

function rankAll(groups: number[][]): Ranked {
	const all: { v: number; g: number; i: number }[] = [];
	groups.forEach((vals, g) => vals.forEach((v, i) => all.push({ v, g, i })));
	all.sort((a, b) => a.v - b.v);
	const ranks = groups.map((vals) => new Array<number>(vals.length).fill(0));
	let tieSum = 0;
	for (let i = 0; i < all.length; ) {
		let j = i;
		while (j + 1 < all.length && all[j + 1].v === all[i].v) j++;
		const r = (i + j) / 2 + 1;
		const t = j - i + 1;
		if (t > 1) tieSum += t ** 3 - t;
		for (let k = i; k <= j; k++) ranks[all[k].g][all[k].i] = r;
		i = j + 1;
	}
	return { ranks, N: all.length, tieSum };
}

export interface KruskalWallis {
	H: number;
	df: number;
	p: number;
	/** ε² = H / (N - 1) (Tomczak & Tomczak 2014), 0 to 1. */
	epsilon2: number;
	N: number;
}

/** Kruskal-Wallis H with the tie correction; groups with no values are ignored. */
export function kruskalWallis(groups: number[][]): KruskalWallis | null {
	const gs = groups.filter((g) => g.length > 0);
	if (gs.length < 2) return null;
	const { ranks, N, tieSum } = rankAll(gs);
	if (N < 3) return null;
	let s = 0;
	for (const r of ranks) {
		const R = r.reduce((a, b) => a + b, 0);
		s += (R * R) / r.length;
	}
	let H = (12 / (N * (N + 1))) * s - 3 * (N + 1);
	const C = 1 - tieSum / (N ** 3 - N);
	H = C > 0 ? Math.max(0, H / C) : 0;
	const df = gs.length - 1;
	return { H, df, p: chiSquareSf(H, df), epsilon2: Math.min(1, H / (N - 1)), N };
}

export interface Comparison {
	/** Index into the groups passed in. */
	a: number;
	b: number;
	z: number;
	/** Adjusted (Bonferroni over the comparisons made). */
	p: number;
}

/**
 * Dunn's test of each group against the reference (index `ref`), Bonferroni-adjusted over
 * k - 1 comparisons: the post-hoc test Prism pairs with Kruskal-Wallis.
 */
export function dunnVsReference(groups: number[][], ref: number): Comparison[] {
	const { ranks, N, tieSum } = rankAll(groups);
	if (N < 3 || !groups[ref]?.length) return [];
	const meanRank = ranks.map((r) => (r.length ? r.reduce((a, b) => a + b, 0) / r.length : NaN));
	const variance = (N * (N + 1)) / 12 - tieSum / (12 * (N - 1));
	const m = groups.filter((g, i) => i !== ref && g.length > 0).length;
	const out: Comparison[] = [];
	groups.forEach((g, i) => {
		if (i === ref || !g.length) return;
		const se = Math.sqrt(variance * (1 / g.length + 1 / groups[ref].length));
		const z = se > 0 ? (meanRank[i] - meanRank[ref]) / se : 0;
		out.push({ a: ref, b: i, z, p: Math.min(1, normalTwoSided(z) * m) });
	});
	return out;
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

/**
 * Two-tailed Mann-Whitney test with the tie correction, by the normal approximation without a
 * continuity correction: for two groups this is the Kruskal-Wallis test (z² = H), so the
 * P value is the same one Kruskal-Wallis reports.
 */
export function mannWhitney(a: number[], b: number[]): { U: number; z: number; p: number } | null {
	if (!a.length || !b.length || a.length + b.length < 3) return null;
	const { ranks, N, tieSum } = rankAll([a, b]);
	const R1 = ranks[0].reduce((s, r) => s + r, 0);
	const n1 = a.length;
	const n2 = b.length;
	const U = R1 - (n1 * (n1 + 1)) / 2;
	const mu = (n1 * n2) / 2;
	const sigma = Math.sqrt(((n1 * n2) / 12) * (N + 1 - tieSum / (N * (N - 1))));
	const z = sigma > 0 ? (U - mu) / sigma : 0;
	return { U, z, p: normalTwoSided(z) };
}

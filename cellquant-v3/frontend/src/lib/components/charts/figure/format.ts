/**
 * Number formatting for figures and the tables beside them: significant figures instead of
 * false precision, journal-style p values, and axis ticks a reader can take in at a glance.
 */

const MINUS = '−'; // a typographic minus, as journals set it

/** Round to `sig` significant figures (0 stays 0, non-finite passes through). */
export function roundSig(v: number, sig = 3): number {
	if (!Number.isFinite(v) || v === 0) return v;
	const p = Math.floor(Math.log10(Math.abs(v))) + 1 - sig;
	const f = 10 ** p;
	return Math.round(v / f) * f;
}

/** Decimal places that show `sig` significant figures of `v` (never negative). */
function decimalsFor(v: number, sig: number): number {
	if (!Number.isFinite(v) || v === 0) return 0;
	return Math.max(0, sig - 1 - Math.floor(Math.log10(Math.abs(v))));
}

function group(v: number, decimals: number): string {
	const s = Math.abs(v).toLocaleString('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
	return v < 0 && Number(s.replace(/,/g, '')) !== 0 ? MINUS + s : s;
}

/** A value to `sig` significant figures with thousands separators: 57652.81 -> "57,700". */
export function formatSig(v: number | null | undefined, sig = 3): string {
	if (v === null || v === undefined || !Number.isFinite(v)) return '–';
	const r = roundSig(v, sig);
	return group(r, decimalsFor(r, sig));
}

/**
 * A mean with its error, the mean rounded to the error's last digit. The error keeps two
 * significant figures, three when it starts with a 1 (so 10,700 does not collapse to 11,000):
 * 57652.81 ± 10684.99 -> "57,700 ± 10,700"; 36192.06 ± 5450.98 -> "36,200 ± 5,500".
 */
export function formatMeanError(mean: number, err: number): string {
	if (!Number.isFinite(mean)) return '–';
	if (!Number.isFinite(err) || err <= 0) return formatSig(mean, 3);
	const lead = Math.abs(err) / 10 ** Math.floor(Math.log10(Math.abs(err)));
	const sig = lead < 2 ? 3 : 2;
	const errR = roundSig(err, sig);
	const step = 10 ** (Math.floor(Math.log10(errR)) - (sig - 1));
	const meanR = Math.round(mean / step) * step;
	const decimals = Math.max(0, -Math.round(Math.log10(step)));
	return `${group(meanR, decimals)} ± ${group(errR, decimals)}`;
}

/** A percentage to whole numbers below 100 with one decimal under 10: 32.1 -> "32", 4.27 -> "4.3". */
export function formatPercent(v: number | null | undefined): string {
	if (v === null || v === undefined || !Number.isFinite(v)) return '–';
	return Math.abs(v) < 10 ? v.toFixed(1) : Math.round(v).toString();
}

/**
 * A p value the way journals print it: "p < 0.0001" below 1e-4, otherwise two significant
 * figures ("p = 0.0023", "p = 0.12"), and "p > 0.99" at the top.
 */
export function formatP(p: number, withSymbol = true): string {
	const lead = withSymbol ? 'p ' : '';
	if (!Number.isFinite(p)) return `${lead}= n/a`;
	if (p < 1e-4) return `${lead}< 0.0001`;
	if (p > 0.99) return `${lead}> 0.99`;
	const r = roundSig(p, 2);
	const s = r >= 0.1 ? r.toFixed(2) : r.toFixed(decimalsFor(r, 2));
	return `${lead}= ${s}`;
}

/** Nice step: 1, 2, 2.5 or 5 x 10^k, giving about `target` intervals over `span`. */
function niceStep(span: number, target: number): number {
	const raw = span / Math.max(1, target);
	const mag = 10 ** Math.floor(Math.log10(raw));
	const f = raw / mag;
	const m = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
	return m * mag;
}

/** Linear ticks covering [lo, hi] with about `target` intervals; the last tick is >= hi. */
export function niceTicks(lo: number, hi: number, target = 4): number[] {
	if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
	if (hi === lo) {
		const d = Math.abs(hi) || 1;
		lo -= d / 2;
		hi += d / 2;
	}
	if (hi < lo) [lo, hi] = [hi, lo];
	const step = niceStep(hi - lo, target);
	const start = Math.floor(lo / step + 1e-9) * step;
	const out: number[] = [];
	for (let v = start; v < hi + step * 0.999; v += step) out.push(Number((Math.round(v / step) * step).toPrecision(12)));
	return out;
}

/**
 * Tick labels for one axis, all in one unit so they read as a set: 0, 50k, 100k; 0, 0.5, 1.0;
 * 0, 1.5M, 3M. Exponents only below 0.001.
 */
export function formatTicks(ticks: number[]): string[] {
	const finite = ticks.filter(Number.isFinite);
	if (!finite.length) return ticks.map(String);
	const maxAbs = Math.max(...finite.map(Math.abs));
	const step = finite.length > 1 ? Math.min(...finite.slice(1).map((v, i) => Math.abs(v - finite[i])).filter((d) => d > 0)) : maxAbs || 1;
	let div = 1;
	let suffix = '';
	if (maxAbs >= 1e6) [div, suffix] = [1e6, 'M'];
	else if (maxAbs >= 1e4) [div, suffix] = [1e3, 'k'];
	if (maxAbs > 0 && maxAbs < 1e-3) {
		return ticks.map((v) => (v === 0 ? '0' : v.toExponential(0).replace('-', MINUS)));
	}
	// Enough decimals to show every tick exactly (1.5M needs one), at least those of the step.
	let decimals = Math.max(0, -Math.floor(Math.log10(step / div) + 1e-9));
	while (decimals < 4 && finite.some((v) => Math.abs(v / div - Number((v / div).toFixed(decimals))) > 1e-9 * Math.max(1, Math.abs(v / div)))) decimals++;
	return ticks.map((v) => {
		if (v === 0) return '0';
		const s = (Math.abs(v) / div).toFixed(decimals);
		return (v < 0 ? MINUS : '') + Number(s).toLocaleString('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals }) + suffix;
	});
}

/** Decades covering [lo, hi] (both > 0) for a log axis, with labels 10^k set as superscripts. */
export function logTicks(lo: number, hi: number): { values: number[]; labels: string[] } {
	if (!(lo > 0) || !(hi > 0)) return { values: [], labels: [] };
	const a = Math.floor(Math.log10(lo) + 1e-9);
	const b = Math.ceil(Math.log10(hi) - 1e-9);
	const values: number[] = [];
	const labels: string[] = [];
	for (let k = a; k <= Math.max(b, a + 1); k++) {
		values.push(10 ** k);
		labels.push(k === 0 ? '1' : k === 1 ? '10' : `10<sup>${k < 0 ? MINUS : ''}${Math.abs(k)}</sup>`);
	}
	return { values, labels };
}

/**
 * Ticks for a log axis spanning [lo, hi] exactly (no padding out to whole decades): the decades
 * inside it, or, when fewer than two fall inside, 1-2-5 steps labelled like linear ticks.
 */
export function logTicksWithin(lo: number, hi: number): { values: number[]; labels: string[] } {
	if (!(lo > 0) || !(hi > lo)) return { values: [], labels: [] };
	const all = logTicks(lo, hi);
	const inside = all.values.map((v, i) => [v, all.labels[i]] as const).filter(([v]) => v >= lo * (1 - 1e-9) && v <= hi * (1 + 1e-9));
	if (inside.length >= 2) return { values: inside.map(([v]) => v), labels: inside.map(([, l]) => l) };
	const values: number[] = [];
	for (let k = Math.floor(Math.log10(lo)); k <= Math.ceil(Math.log10(hi)); k++)
		for (const f of [1, 2, 5]) {
			const v = f * 10 ** k;
			if (v >= lo * (1 - 1e-9) && v <= hi * (1 + 1e-9)) values.push(Number(v.toPrecision(6)));
		}
	return { values, labels: formatTicks(values) };
}

/** "Mito_CTCF" -> "Mito CTCF (a.u.)": a readable axis title with its unit. */
export function metricTitle(column: string): string {
	const m = column.match(/^(.*)_(CTCF|Background|MeanIntensity|IntDen)$/);
	if (m) {
		const what = m[2] === 'MeanIntensity' ? 'mean intensity' : m[2] === 'IntDen' ? 'integrated density' : m[2] === 'Background' ? 'background' : 'CTCF';
		return `${m[1].replace(/_/g, ' ')} ${what} (a.u.)`;
	}
	if (column === 'Area') return 'Cell area (px²)';
	return column.replace(/_/g, ' ');
}

/** The same title without its unit, for a header or caption: "Mito CTCF". */
export function metricName(column: string): string {
	return metricTitle(column).replace(/\s*\([^)]*\)$/, '');
}

/** The unit alone: "a.u.", or '' when the metric has none we know of. */
export function metricUnit(column: string): string {
	return metricTitle(column).match(/\(([^)]*)\)$/)?.[1] ?? '';
}

/** "1 cell", "319 cells". */
export function plural(n: number, one: string, many = `${one}s`): string {
	return `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`;
}

/**
 * Shared chart theme, palettes, and utilities for Plotly.
 * Follows the "aesthetic scientific dashboard" pattern:
 * - Transparent backgrounds (card provides the surface)
 * - No Plotly titles (card header handles that)
 * - Minimal grid, clean typography
 * - Consistent semantic colors across all charts
 */

// ── Color Palettes ────────────────────────────────────

// The Studio Panels chart colours (spec §7.1 --cq-chart-*), used when the page has no tokens.
const CHART_TOKEN_FALLBACK = {
	ink: '#E8E8EA',
	muted: '#8A8C93',
	grid: '#34353B',
	series: ['#F2C14E', '#6BD49A', '#4F8EFF', '#FF7A84'],
} as const;

export const COLOR_PALETTES = {
	default: {
		label: 'Default',
		// --cq-chart-1…4, then the classic set for more groups.
		colors: [...CHART_TOKEN_FALLBACK.series, '#8172B3', '#DD8452', '#64B5CD',
			'#DA8BC3', '#CCB974', '#8C8C8C'],
	},
	classic: {
		label: 'Classic',
		colors: ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3',
			'#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD'],
	},
	vivid: {
		label: 'Vivid',
		colors: ['#3674F6', '#03B6D9', '#8B5CF6', '#F59E0B', '#EC4899',
			'#10B981', '#EF4444', '#6366F1', '#F97316', '#14B8A6'],
	},
	colorblind: {
		label: 'Colorblind Safe',
		colors: ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2',
			'#D55E00', '#CC79A7', '#999999', '#882255', '#44AA99'],
	},
} as const;

export type PaletteId = keyof typeof COLOR_PALETTES;
export const CHART_TYPES = ['box', 'violin', 'half-violin', 'histogram', 'density'] as const;
export type ChartType = (typeof CHART_TYPES)[number];

export function getColor(idx: number, palette: PaletteId = 'default'): string {
	const colors = COLOR_PALETTES[palette].colors;
	return colors[idx % colors.length];
}

// ── Diverging Colorscale ──────────────────────────────

export const DIVERGING_BWR: [number, string][] = [
	[0, '#2166AC'], [0.25, '#67A9CF'], [0.5, '#F7F7F7'],
	[0.75, '#EF8A62'], [1, '#B2182B'],
];

export const VIRIDIS: [number, string][] = [
	[0, '#440154'], [0.25, '#3b528b'], [0.5, '#21918c'],
	[0.75, '#5ec962'], [1, '#fde725'],
];

// ── Layout Builder ────────────────────────────────────

const CHART_FONT = "'Source Sans 3 Variable', 'Segoe UI', system-ui, sans-serif";

export interface ChartTheme {
	text: string;
	textMuted: string;
	grid: string;
	border: string;
	bg: string;
	tooltip: string;
}

/** The chart tokens from the page (spec §7.1), falling back to their literal values. */
export function getChartTheme(): ChartTheme {
	const cs = getComputedStyle(document.documentElement);
	const token = (name: string, fallback: string) => cs.getPropertyValue(name).trim() || fallback;
	return {
		text: token('--cq-chart-ink', CHART_TOKEN_FALLBACK.ink),
		textMuted: token('--cq-chart-muted', CHART_TOKEN_FALLBACK.muted),
		grid: token('--cq-chart-grid', CHART_TOKEN_FALLBACK.grid),
		border: token('--cq-line', '#38393F'),
		bg: token('--cq-p1', '#26272B'),
		tooltip: token('--cq-tooltip', '#0F1012'),
	};
}

export function baseLayout(theme: ChartTheme): Record<string, unknown> {
	return {
		font: { family: CHART_FONT, color: theme.text, size: 12 },
		paper_bgcolor: 'rgba(0,0,0,0)',
		plot_bgcolor: 'rgba(0,0,0,0)',
		margin: { l: 60, r: 20, t: 20, b: 80 },
		xaxis: {
			gridcolor: theme.grid,
			zerolinecolor: theme.grid,
			linecolor: theme.border,
			tickfont: { size: 11, color: theme.textMuted },
			showgrid: false,
		},
		yaxis: {
			gridcolor: theme.grid,
			zerolinecolor: theme.grid,
			linecolor: theme.border,
			tickfont: { size: 11, color: theme.textMuted },
			showgrid: true,
		},
		hoverlabel: {
			bgcolor: theme.tooltip,
			bordercolor: theme.border,
			font: { size: 12, color: theme.text, family: CHART_FONT },
		},
		showlegend: true,
		legend: {
			font: { size: 11, color: theme.textMuted },
			bgcolor: 'rgba(0,0,0,0)',
			borderwidth: 0,
			orientation: 'h',
			y: -0.18,
			x: 0.5,
			xanchor: 'center',
		},
		autosize: true,
		boxgap: 0.3,
		boxgroupgap: 0.15,
		violingap: 0.35,
		violingroupgap: 0.15,
	};
}

/** Config for simple charts (no modebar) */
export const CLEAN_CONFIG = {
	responsive: true,
	displayModeBar: false,
};

/** Config for interactive charts (zoom/pan) */
export const INTERACTIVE_CONFIG = {
	responsive: true,
	displayModeBar: true,
	modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
	displaylogo: false,
	toImageButtonOptions: { format: 'svg', width: 1200, height: 800 },
};

// ── Client-side KDE ───────────────────────────────────

export function computeKDE(values: number[], nPoints = 200): { x: number[]; y: number[] } {
	if (values.length === 0) return { x: [], y: [] };
	const sorted = [...values].sort((a, b) => a - b);
	const n = sorted.length;
	const mean = sorted.reduce((a, b) => a + b, 0) / n;
	const sd = Math.sqrt(sorted.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1 || 1));
	const iqr = sorted[Math.floor(n * 0.75)] - sorted[Math.floor(n * 0.25)];
	const bandwidth = 1.06 * Math.min(sd, (iqr || sd) / 1.34) * Math.pow(n, -0.2);
	if (bandwidth === 0 || !isFinite(bandwidth)) return { x: [sorted[0]], y: [1] };
	const pad = 3 * bandwidth;
	const xMin = sorted[0] - pad;
	const xMax = sorted[n - 1] + pad;
	const step = (xMax - xMin) / (nPoints - 1);
	const xs: number[] = [];
	const ys: number[] = [];
	const coeff = 1 / (n * bandwidth * Math.sqrt(2 * Math.PI));
	for (let i = 0; i < nPoints; i++) {
		const x = xMin + i * step;
		let sum = 0;
		for (let j = 0; j < n; j++) {
			const z = (x - sorted[j]) / bandwidth;
			sum += Math.exp(-0.5 * z * z);
		}
		xs.push(x);
		ys.push(coeff * sum);
	}
	return { x: xs, y: ys };
}

// ── Outlier removal (IQR × 1.5) ──────────────────────

export function removeOutliersIQR(values: number[]): { filtered: number[]; lower: number; upper: number } {
	if (values.length < 4) return { filtered: values, lower: -Infinity, upper: Infinity };
	const sorted = [...values].sort((a, b) => a - b);
	const n = sorted.length;
	const q1 = sorted[Math.floor(n * 0.25)];
	const q3 = sorted[Math.floor(n * 0.75)];
	const iqr = q3 - q1;
	const lower = q1 - 1.5 * iqr;
	const upper = q3 + 1.5 * iqr;
	return {
		filtered: values.filter(v => v >= lower && v <= upper),
		lower,
		upper,
	};
}

export function computeStats(values: number[]) {
	if (values.length === 0) return { n: 0, mean: 0, median: 0, sd: 0, q1: 0, q3: 0, min: 0, max: 0 };
	const sorted = [...values].sort((a, b) => a - b);
	const n = sorted.length;
	const mean = sorted.reduce((a, b) => a + b, 0) / n;
	const pctl = (p: number) => {
		const k = (n - 1) * p;
		const f = Math.floor(k);
		return sorted[f] + (k - f) * ((sorted[f + 1] ?? sorted[f]) - sorted[f]);
	};
	return {
		n,
		mean: Math.round(mean * 100) / 100,
		median: Math.round(pctl(0.5) * 100) / 100,
		sd: n > 1 ? Math.round(Math.sqrt(sorted.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1)) * 100) / 100 : 0,
		q1: Math.round(pctl(0.25) * 100) / 100,
		q3: Math.round(pctl(0.75) * 100) / 100,
		min: sorted[0],
		max: sorted[n - 1],
	};
}

export function erfcApprox(x: number): number {
	if (x < 0) return 2 - erfcApprox(-x);
	const t = 1 / (1 + 0.3275911 * x);
	const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
	return poly * Math.exp(-x * x);
}

export function computeKwPair(vals1: number[], vals2: number[]): { eps: number; H: number; pRaw: number } {
	const n1 = vals1.length;
	const n2 = vals2.length;
	const N = n1 + n2;
	if (n1 < 2 || n2 < 2) return { eps: 0, H: 0, pRaw: 1 };
	const combined = [
		...vals1.map((v) => ({ v, g: 0 })),
		...vals2.map((v) => ({ v, g: 1 })),
	].sort((a, b) => a.v - b.v);
	const ranks = new Array(N).fill(0);
	let i = 0;
	while (i < N) {
		let j = i;
		while (j < N - 1 && combined[j + 1].v === combined[j].v) j++;
		const avgRank = (i + j) / 2 + 1;
		for (let k = i; k <= j; k++) ranks[k] = avgRank;
		i = j + 1;
	}
	let R1 = 0;
	for (let k = 0; k < N; k++) if (combined[k].g === 0) R1 += ranks[k];
	const R2 = (N * (N + 1)) / 2 - R1;
	const H = Math.max(0, (12 / (N * (N + 1))) * (R1 * R1 / n1 + R2 * R2 / n2) - 3 * (N + 1));
	const eps = Math.min(1, H / (N - 1));
	return { eps, H, pRaw: erfcApprox(Math.sqrt(H / 2)) };
}

export function deterministicJitter(
	pointIndex: number,
	groupIndex: number,
	offset = 0,
	spread = 0.15,
	densityScale = 1,
): number {
	const seed = ((pointIndex * 2654435761 + groupIndex * 1597334677) >>> 0) % 10000;
	return offset + (seed / 10000 - 0.5) * spread * densityScale;
}

export function buildDensityScales(values: number[]): number[] {
	if (values.length < 3) return values.map(() => 1);
	const sorted = [...values].sort((a, b) => a - b);
	const min = sorted[0];
	const max = sorted[sorted.length - 1];
	const range = max - min;
	if (range === 0) return values.map(() => 1);
	const nBins = Math.max(10, Math.min(30, Math.round(values.length / 5)));
	const binWidth = range / nBins;
	const bins = new Array(nBins).fill(0);
	for (const v of values) bins[Math.min(Math.floor((v - min) / binWidth), nBins - 1)]++;
	const smooth = bins.map((_, i) => {
		const lo = Math.max(0, i - 1);
		const hi = Math.min(nBins - 1, i + 1);
		let sum = 0;
		let cnt = 0;
		for (let j = lo; j <= hi; j++) {
			sum += bins[j];
			cnt++;
		}
		return sum / cnt;
	});
	const maxBin = Math.max(...smooth);
	return values.map((v) => {
		const b = Math.min(Math.floor((v - min) / binWidth), nBins - 1);
		return Math.max(0.15, smooth[b] / maxBin);
	});
}

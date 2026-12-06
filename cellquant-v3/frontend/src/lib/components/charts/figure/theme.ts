/**
 * The one figure theme every CellQuant chart draws with (Results, video, heatmap scale bars).
 *
 * Prism-like clarity: left and bottom axis lines only, ticks outside, no grid, ink-coloured
 * text at a readable size, no chart title (the panel header names the figure). Two inks:
 * "dark" for the app surface, "light" for a white page (the export default). Colour values
 * were validated with the dataviz skill's validate_palette.js (figures-report.md).
 */

export type FigureMode = 'dark' | 'light';

export interface FigureColors {
	surface: string;
	ink: string;
	/** Secondary text: n under the labels, caption. */
	muted: string;
	/** Axis lines and ticks: the ink itself, Prism-style. */
	axis: string;
	/** A barely-there grid for the one chart that asks for it. */
	grid: string;
	/** The reference/control condition. */
	reference: string;
	/** Treatments, in fixed slot order (never cycled). */
	series: readonly string[];
	/** Conditions past the eighth slot. */
	overflow: string;
	/** One-hue sequential ramp (low to high) for magnitude: heatmaps, colour-by-value. */
	sequential: readonly string[];
}

// Treatments: blue, vermilion, teal, ochre, magenta, green, violet, red. The light steps clear
// 3:1 on white; the dark steps sit in the dark band and clear 3:1 on #26272B and #191919.
const SERIES_LIGHT = ['#2166C4', '#D4570F', '#00897B', '#B8860B', '#C2378A', '#2E8B2E', '#6A4CE2', '#C8312F'] as const;
const SERIES_DARK = ['#4A8FE8', '#E8762E', '#1FAE9A', '#C29022', '#E060A8', '#4CAF50', '#9887EF', '#EC5F5C'] as const;

// Sequential blue (dataviz reference ramp). On white, low starts at step 250 so the faintest
// cells still show (2:1); on the dark surface, low is step 600, high the lightest step.
const BLUE_LIGHT = ['#84b9f3', '#519ced', '#338ced', '#2370cd', '#1b64be', '#1757ac', '#0e3d7e'] as const;
const BLUE_DARK = ['#1757ac', '#1b64be', '#2370cd', '#338ced', '#6aabf1', '#9dc8f7', '#cce3fd'] as const;

const COLORS: Record<FigureMode, FigureColors> = {
	light: {
		surface: '#FFFFFF',
		ink: '#1A1A1A',
		muted: '#555555',
		axis: '#1A1A1A',
		grid: '#E7E7E7',
		reference: '#5F6368',
		series: SERIES_LIGHT,
		overflow: '#8A8D91',
		sequential: BLUE_LIGHT
	},
	dark: {
		surface: '#26272B',
		ink: '#E8E8EA',
		muted: '#A6A8AE',
		axis: '#C9CACE',
		grid: '#34353B',
		reference: '#A6A8AE',
		series: SERIES_DARK,
		overflow: '#7C7E85',
		// On a dark surface "more" reads as brighter.
		sequential: BLUE_DARK
	}
};

export function figureColors(mode: FigureMode): FigureColors {
	return COLORS[mode];
}

/** A Plotly colorscale from a ramp. */
export function colorscale(ramp: readonly string[]): [number, string][] {
	return ramp.map((c, i) => [i / (ramp.length - 1), c]);
}

/** `#RRGGBB` at `alpha` as rgba(), for fills and low-opacity points. */
export function withAlpha(hex: string, alpha: number): string {
	const h = hex.replace('#', '');
	const n = parseInt(h.length === 3 ? h.replace(/(.)/g, '$1$1') : h.slice(0, 6), 16);
	return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
}

// ── Sizes ──────────────────────────────────────────────

/**
 * Everything that scales with the output: type sizes, line widths, marker sizes. On screen the
 * unit is the CSS px; in an export it is the point (1/72 in), so "7" is 7 pt type at print size.
 */
export interface FigureMetrics {
	font: string;
	tick: number;
	title: number;
	label: number;
	small: number;
	axisWidth: number;
	tickLen: number;
	line: number;
	point: number;
	fieldMarker: number;
	meanWidth: number;
	errorWidth: number;
	capWidth: number;
	bracketWidth: number;
	margin: { l: number; r: number; t: number; b: number };
}

/**
 * Figures use the journal faces on screen and in exports alike (present on every reader's
 * machine, editable in Illustrator), so the interactive charts match the Prism figures; the
 * app's own face is only a fallback.
 */
export const SCREEN_FONT = "Arial, Helvetica, 'Source Sans 3 Variable', sans-serif";
export const PRINT_FONT = 'Arial, Helvetica, sans-serif';

export const SCREEN_METRICS: FigureMetrics = {
	font: SCREEN_FONT,
	tick: 12,
	title: 12.5,
	label: 12.5,
	small: 11,
	axisWidth: 1,
	tickLen: 5,
	line: 1.25,
	point: 4,
	fieldMarker: 10,
	meanWidth: 2.5,
	errorWidth: 1.5,
	capWidth: 7,
	bracketWidth: 1,
	margin: { l: 56, r: 12, t: 30, b: 50 }
};

export interface ExportSize {
	id: 'single' | 'onehalf' | 'double';
	label: string;
	widthMm: number;
	heightMm: number;
}

/** Journal column widths (Cell Press / Nature: 85, 114, 174-180 mm). */
export const EXPORT_SIZES: readonly ExportSize[] = [
	{ id: 'single', label: 'Single column, 85 mm', widthMm: 85, heightMm: 70 },
	{ id: 'onehalf', label: '1.5 column, 114 mm', widthMm: 114, heightMm: 80 },
	{ id: 'double', label: 'Double column, 180 mm', widthMm: 180, heightMm: 100 }
];

export const MM_PER_PT = 25.4 / 72;

/** Size in points (the layout unit of an export). */
export function sizePt(size: ExportSize): { width: number; height: number } {
	return { width: Math.round(size.widthMm / MM_PER_PT), height: Math.round(size.heightMm / MM_PER_PT) };
}

/**
 * Print metrics: 7 pt ticks, 8 pt titles at every size (journals ask for 5 to 8 pt at final
 * size, and the size presets are final sizes), 0.75 pt axes. Marks stay the same physical size.
 */
export function printMetrics(size: ExportSize): FigureMetrics {
	const wide = size.widthMm >= 150;
	return {
		font: PRINT_FONT,
		tick: 7,
		title: 8,
		label: 7.5,
		small: 6.5,
		axisWidth: 0.75,
		tickLen: 3,
		line: 0.75,
		point: 2.4,
		fieldMarker: 5.5,
		meanWidth: 1.5,
		errorWidth: 0.9,
		capWidth: 4,
		bracketWidth: 0.6,
		margin: { l: 38, r: 6, t: 20, b: wide ? 30 : 32 }
	};
}

// ── Layout pieces ──────────────────────────────────────

export interface AxisOpts {
	ticks?: { values: number[]; labels: string[] };
	range?: [number, number];
	type?: 'linear' | 'log';
	grid?: boolean;
	minorLog?: boolean;
}

/** A Prism-style axis: a line, outside ticks, ink text, no grid, no zero line. */
export function figureAxis(c: FigureColors, m: FigureMetrics, o: AxisOpts = {}): Record<string, unknown> {
	return {
		type: o.type ?? 'linear',
		showline: true,
		linecolor: c.axis,
		linewidth: m.axisWidth,
		mirror: false,
		ticks: 'outside',
		ticklen: m.tickLen,
		tickwidth: m.axisWidth,
		tickcolor: c.axis,
		tickfont: { family: m.font, size: m.tick, color: c.ink },
		showgrid: !!o.grid,
		gridcolor: c.grid,
		gridwidth: m.axisWidth * 0.75,
		zeroline: false,
		automargin: false,
		fixedrange: true,
		...(o.ticks ? { tickmode: 'array', tickvals: o.ticks.values, ticktext: o.ticks.labels } : {}),
		...(o.range ? { range: o.range, autorange: false } : {}),
		...(o.minorLog ? { minor: { ticks: 'outside', ticklen: m.tickLen * 0.6, tickwidth: m.axisWidth * 0.75, tickcolor: c.axis, dtick: 'D1', showgrid: false } } : {})
	};
}

/**
 * A y-axis title that reads horizontally, set above the axis and flush with the figure's
 * left edge (the way Nature-style panels label an axis), instead of a rotated title.
 */
export function yTitleAnnotation(text: string, c: FigureColors, m: FigureMetrics): Record<string, unknown> {
	return {
		xref: 'paper', yref: 'paper', x: 0, y: 1,
		xanchor: 'left', yanchor: 'bottom',
		xshift: -m.margin.l + 2, yshift: m.title * 0.55,
		text, showarrow: false, align: 'left',
		font: { family: m.font, size: m.title, color: c.ink }
	};
}

/** The base every figure layout starts from. */
export function figureLayout(c: FigureColors, m: FigureMetrics, transparent: boolean): Record<string, unknown> {
	const bg = transparent ? 'rgba(0,0,0,0)' : c.surface;
	return {
		font: { family: m.font, size: m.tick, color: c.ink },
		paper_bgcolor: bg,
		plot_bgcolor: bg,
		margin: { ...m.margin, pad: 0 },
		showlegend: false,
		hovermode: 'closest',
		hoverlabel: {
			bgcolor: '#0F1012',
			bordercolor: '#38393F',
			font: { family: SCREEN_FONT, size: 12, color: '#E8E8EA' },
			align: 'left'
		},
		dragmode: false
	};
}

export const SCREEN_CONFIG = { responsive: true, displayModeBar: false, displaylogo: false, scrollZoom: false };

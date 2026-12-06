/**
 * The figure style, remembered per login: graph type and its options, significance display,
 * palette, journal size and page. The screen shows the figure at the chosen size on the chosen
 * page, so what is on screen is what Export writes.
 */
import { persisted } from '$lib/shell/persist';
import type { ErrorKind, GraphKind, SigMode, WhiskerKind } from './column';
import { PALETTES, type FigureMode, type PaletteChoice } from './palettes';
import { SIZES, type SizeId } from './style';
import type { StatsLevel, TestFamily } from './engine-stats';

export type FigureGraph = GraphKind | 'histogram' | 'density';

export interface FigureStyle {
	graph: FigureGraph;
	error: ErrorKind;
	whiskers: WhiskerKind;
	fill: 'solid' | 'outline';
	/** Points over bar, box and violin, per graph. */
	points: { bar: boolean; box: boolean; violin: boolean };
	significance: SigMode;
	showN: boolean;
	varySymbols: boolean;
	palette: PaletteChoice;
	size: SizeId;
	page: FigureMode;
}

export const DEFAULT_STYLE: FigureStyle = {
	graph: 'scatter',
	error: 'sem',
	whiskers: 'tukey',
	fill: 'solid',
	points: { bar: true, box: false, violin: false },
	significance: 'stars',
	showN: false,
	varySymbols: false,
	palette: 'auto',
	size: 'single',
	page: 'light'
};

const GRAPHS: FigureGraph[] = ['scatter', 'bar', 'box', 'violin', 'superplot', 'histogram', 'density'];

export function isStyle(v: unknown): v is FigureStyle {
	if (typeof v !== 'object' || v === null) return false;
	const s = v as FigureStyle;
	return (
		GRAPHS.includes(s.graph) &&
		['sem', 'sd', 'ci95', 'median-iqr'].includes(s.error) &&
		['tukey', 'minmax', 'p5-95'].includes(s.whiskers) &&
		['solid', 'outline'].includes(s.fill) &&
		typeof s.points === 'object' && s.points !== null &&
		['stars', 'exact', 'off'].includes(s.significance) &&
		typeof s.showN === 'boolean' &&
		typeof s.varySymbols === 'boolean' &&
		(s.palette === 'auto' || PALETTES.some((p) => p.id === s.palette)) &&
		SIZES.some((z) => z.id === s.size) &&
		['light', 'dark'].includes(s.page)
	);
}

export const figureStyle = persisted<FigureStyle>('figure.style', DEFAULT_STYLE, { validate: isStyle });

export const GRAPH_OPTIONS: { value: FigureGraph; label: string }[] = [
	{ value: 'scatter', label: 'Scatter dot plot' },
	{ value: 'bar', label: 'Bar with points' },
	{ value: 'box', label: 'Box and whiskers' },
	{ value: 'violin', label: 'Violin' },
	{ value: 'superplot', label: 'SuperPlot' },
	{ value: 'histogram', label: 'Histogram' },
	{ value: 'density', label: 'Density' }
];

export const ERROR_OPTIONS: { value: ErrorKind; label: string }[] = [
	{ value: 'sem', label: 'Mean ± SEM' },
	{ value: 'sd', label: 'Mean ± SD' },
	{ value: 'ci95', label: 'Mean, 95% CI' },
	{ value: 'median-iqr', label: 'Median, IQR' }
];

export const WHISKER_OPTIONS: { value: WhiskerKind; label: string }[] = [
	{ value: 'tukey', label: 'Tukey' },
	{ value: 'minmax', label: 'Min to max' },
	{ value: 'p5-95', label: '5–95 percentile' }
];

export const SIG_OPTIONS: { value: SigMode; label: string }[] = [
	{ value: 'stars', label: 'Stars' },
	{ value: 'exact', label: 'Exact P' },
	{ value: 'off', label: 'Off' }
];

// ── Statistics: which level the brackets use and which tests, per login ──

export interface StatsPrefs {
	/** The brackets' level: for most graphs, and for those that draw fields (SuperPlot, per-field). */
	level: { cells: StatsLevel; fields: StatsLevel };
	/** Test family at each level. Cells: rank tests (what the figure always used); fields: t tests and ANOVA. */
	cellTests: TestFamily;
	fieldTests: TestFamily;
	/** One value per field of view: the median of its cells (default) or their mean. */
	fieldValue: 'median' | 'mean';
	/** Multiplicity adjustment for Dunn's test. */
	adjust: 'bonferroni' | 'holm';
}

export const DEFAULT_STATS: StatsPrefs = {
	level: { cells: 'cells', fields: 'fields' },
	cellTests: 'nonparametric',
	fieldTests: 'parametric',
	fieldValue: 'median',
	adjust: 'bonferroni'
};

const LEVELS = ['cells', 'fields'];
const FAMILIES = ['nonparametric', 'parametric'];

export function isStatsPrefs(v: unknown): v is StatsPrefs {
	if (typeof v !== 'object' || v === null) return false;
	const s = v as StatsPrefs;
	return (
		typeof s.level === 'object' && s.level !== null &&
		LEVELS.includes(s.level.cells) && LEVELS.includes(s.level.fields) &&
		FAMILIES.includes(s.cellTests) && FAMILIES.includes(s.fieldTests) &&
		['median', 'mean'].includes(s.fieldValue) &&
		['bonferroni', 'holm'].includes(s.adjust)
	);
}

export const statsPrefs = persisted<StatsPrefs>('figure.stats', DEFAULT_STATS, { validate: isStatsPrefs });

/** Which preference a graph's bracket level lives under: graphs that draw fields default to fields. */
export function levelKey(graph: FigureGraph, perField: boolean): 'cells' | 'fields' {
	return graph === 'superplot' || perField ? 'fields' : 'cells';
}

export const FAMILY_OPTIONS: { value: TestFamily; label: string; title: string }[] = [
	{ value: 'nonparametric', label: 'Nonparametric', title: 'Mann-Whitney; Kruskal-Wallis with Dunn’s test' },
	{ value: 'parametric', label: 'Parametric', title: 'Welch’s t test; Welch’s ANOVA with Holm-adjusted Welch’s t tests' }
];

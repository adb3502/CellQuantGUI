/**
 * The figure's physical style in points, per journal size: Prism's proportions (solid 1 pt axes,
 * short outside ticks, Arial with bold axis titles, compact columns at a fixed pitch) at the
 * type sizes journals ask for (7 to 9 pt at final size).
 */
import type { SymbolShape } from './scene';

export type SizeId = 'single' | 'onehalf' | 'double';

export interface FigureSize {
	id: SizeId;
	label: string;
	/** The widest the figure may be (the column width). */
	maxWidthMm: number;
	/** Height of the plot area (the y axis). */
	plotHeight: number;
	/** Distance between column centres. */
	pitch: number;
	/** Plot width of an x-y figure (histogram, density). */
	plotWidth: number;
}

export const SIZES: readonly FigureSize[] = [
	{ id: 'single', label: 'Single column, up to 85 mm', maxWidthMm: 85, plotHeight: 118, pitch: 34, plotWidth: 150 },
	{ id: 'onehalf', label: '1.5 column, up to 114 mm', maxWidthMm: 114, plotHeight: 140, pitch: 40, plotWidth: 200 },
	{ id: 'double', label: 'Double column, up to 180 mm', maxWidthMm: 180, plotHeight: 160, pitch: 46, plotWidth: 280 }
];

export const MM_PER_PT = 25.4 / 72;
export const ptToMm = (pt: number) => pt * MM_PER_PT;
export const mmToPt = (mm: number) => mm / MM_PER_PT;

export function sizeById(id: string): FigureSize {
	return SIZES.find((s) => s.id === id) ?? SIZES[0];
}

export interface Metrics {
	tick: number;
	title: number;
	label: number;
	small: number;
	star: number;
	axis: number;
	tickLen: number;
	minorLen: number;
	pad: number;
	symbol: number;
	symbolMin: number;
	symbolGap: number;
	meanLine: number;
	errorLine: number;
	outline: number;
	bracket: number;
	bracketLeg: number;
}

/** Type and line weights at final print size (the same at every size; only the plot grows). */
export const METRICS: Metrics = {
	tick: 8,
	title: 8.5,
	label: 8,
	small: 7,
	star: 10,
	axis: 1,
	tickLen: 3.5,
	minorLen: 2,
	pad: 2.5,
	symbol: 3.6,
	symbolMin: 1.6,
	symbolGap: 0.35,
	meanLine: 1.25,
	errorLine: 1,
	outline: 1,
	bracket: 0.85,
	bracketLeg: 3
};

/** Prism's symbol order when symbols vary by group. */
export const SYMBOLS: readonly SymbolShape[] = ['circle', 'square', 'triangle', 'diamond', 'triangle-down', 'hexagon'];

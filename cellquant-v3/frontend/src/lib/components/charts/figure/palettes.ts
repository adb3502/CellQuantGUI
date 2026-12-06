/**
 * Publication palettes for the figures and the summary table: confident, solid colours that
 * print well, chosen per login. Each palette has a reference (control) colour and a fixed order
 * of treatment slots; treatments take slots by name, never cycled (a ninth treatment takes the
 * neutral overflow grey). Viridis is the exception: it is for ordered conditions (a dose or time
 * series), so it colours by position along the series, reference included.
 *
 * Light values are the export (white page). Dark values are the same hues raised in OKLab
 * lightness so they hold on the dark page; they are derived, never picked separately, so the
 * dark figure is recognisably the same figure. Validation: figures-2-report.md.
 */
export type PaletteId = 'classic' | 'okabe-ito' | 'darjeeling' | 'zissou' | 'budapest' | 'journal' | 'greyscale' | 'viridis';
export type PaletteChoice = PaletteId | 'auto';
export type FigureMode = 'light' | 'dark';

export interface PaletteDef {
	id: PaletteId;
	label: string;
	/** The control. */
	reference: string;
	/** Treatments in slot order. */
	series: readonly string[];
	/** Ordered (sequential) palette: colours by position, sampled across the conditions. */
	ordered?: boolean;
	/** Symbols always get a black outline (greyscale, where white and light greys are fills). */
	outlined?: boolean;
}

export const PALETTES: readonly PaletteDef[] = [
	{
		id: 'classic',
		label: 'Classic',
		reference: '#1A1A1A',
		series: ['#D7261E', '#1F5FBF', '#16963C', '#7E3FA6', '#E66B00', '#0097A7', '#9A7B00', '#C2187C']
	},
	{
		id: 'okabe-ito',
		label: 'Colourblind safe (Okabe-Ito)',
		reference: '#000000',
		series: ['#D55E00', '#0072B2', '#009E73', '#E69F00', '#56B4E9', '#CC79A7']
	},
	{
		id: 'darjeeling',
		label: 'Darjeeling',
		reference: '#2B2B2B',
		series: ['#E8291C', '#00A08A', '#F98400', '#046C9A', '#D99A00', '#2FA7CC']
	},
	{
		id: 'zissou',
		label: 'Zissou',
		reference: '#2E3440',
		series: ['#F21A00', '#2D93BA', '#E1AF00', '#16568F', '#EB7A2A']
	},
	{
		id: 'budapest',
		label: 'Grand Budapest',
		reference: '#5B1A18',
		series: ['#E8505B', '#7294D4', '#D67236', '#B05A9A', '#E6A23C', '#00909A']
	},
	{
		id: 'journal',
		label: 'Journal (muted)',
		reference: '#3C5488',
		series: ['#E64B35', '#4DBBD5', '#F39B7F', '#6A7CC4', '#00A087', '#DC0000']
	},
	{
		id: 'greyscale',
		label: 'Greyscale',
		reference: '#000000',
		series: ['#FFFFFF', '#8C8C8C', '#4A4A4A', '#C8C8C8', '#262626', '#E4E4E4'],
		outlined: true
	},
	{
		id: 'viridis',
		label: 'Viridis (ordered series)',
		reference: '#440154',
		// viridis 0 to 0.88: the last yellow steps vanish on white.
		series: ['#440154', '#482173', '#433E85', '#38598C', '#2D708E', '#25858E', '#1E9B8A', '#2BB07F', '#51C56A', '#85D54A', '#C2DF23'],
		ordered: true
	}
];

export const OVERFLOW = { light: '#9A9A9A', dark: '#7C7E85' } as const;

export function paletteDef(id: PaletteId): PaletteDef {
	return PALETTES.find((p) => p.id === id) ?? PALETTES[0];
}

// ── OKLab ──────────────────────────────────────────────

function hexToRgb(hex: string): [number, number, number] {
	const h = hex.replace('#', '');
	const n = parseInt(h.length === 3 ? h.replace(/(.)/g, '$1$1') : h.slice(0, 6), 16);
	return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}
const toLin = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const fromLin = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);

export function hexToOklab(hex: string): [number, number, number] {
	const [r, g, b] = hexToRgb(hex).map(toLin);
	const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
	const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
	const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
	return [
		0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
		1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
		0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s
	];
}

export function oklabToHex([L, a, b]: [number, number, number]): string {
	const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
	const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
	const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
	const rgb = [
		4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
		-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
		-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s
	];
	return '#' + rgb.map((c) => Math.round(Math.min(1, Math.max(0, fromLin(c))) * 255).toString(16).padStart(2, '0')).join('').toUpperCase();
}

/** The same hue at a different OKLab lightness (chroma scaled down if it would leave sRGB). */
export function withLightness(hex: string, L: number): string {
	const [, a, b] = hexToOklab(hex);
	return oklabToHex([L, a, b]);
}

/** Darker by dL in OKLab lightness: outlines of light symbols. */
export function shade(hex: string, dL = 0.18): string {
	const [L, a, b] = hexToOklab(hex);
	return oklabToHex([Math.max(0, L - dL), a, b]);
}

/**
 * The colour on the dark page. Hues keep their angle and are lifted into OKLCH L 0.6 to 0.7 (the
 * validated dark band against #26272B); neutrals invert to grey; the reference condition, the
 * "black" column of a Prism figure, becomes a near-white ink with a trace of its hue.
 */
export function forDark(hex: string, reference = false): string {
	const [L, a, b] = hexToOklab(hex);
	const chroma = Math.hypot(a, b);
	if (reference && L < 0.5) return oklabToHex([0.88, a * 0.2, b * 0.2]);
	if (chroma < 0.02) return oklabToHex([Math.max(0.2, 1.08 - L * 0.85), 0, 0]);
	return oklabToHex([Math.min(0.69, Math.max(0.6, L + 0.12)), a, b]);
}

// ── Assigning colours ──────────────────────────────────

/** Conditions that form a dose or time series: every name has a number and they share a unit word. */
export function isOrderedSeries(names: string[]): boolean {
	if (names.length < 3) return false;
	const parsed = names.map((n) => n.trim().match(/^(.*?)(-?\d+(?:\.\d+)?)\s*([a-zµ%/]*[a-z%]?)\s*(.*)$/i));
	if (parsed.some((m) => !m)) return false;
	const units = new Set(parsed.map((m) => `${m![1].trim().toLowerCase()}|${m![3].toLowerCase()}|${m![4].trim().toLowerCase()}`));
	const values = new Set(parsed.map((m) => Number(m![2])));
	return units.size === 1 && values.size === names.length;
}

/** The palette in effect for a choice ('auto': viridis for a series, otherwise Classic). */
export function resolvePalette(choice: PaletteChoice, names: string[]): PaletteId {
	if (choice !== 'auto') return choice;
	return isOrderedSeries(names) ? 'viridis' : 'classic';
}

/** Evenly spaced steps of an ordered ramp. */
export function sampleRamp(ramp: readonly string[], n: number): string[] {
	if (n <= 1) return [ramp[Math.floor((ramp.length - 1) * 0.35)]];
	return Array.from({ length: n }, (_, i) => ramp[Math.round((i * (ramp.length - 1)) / (n - 1))]);
}

export interface Colouring {
	fill: Map<string, string>;
	/** Symbol outline per condition (a darker shade; black for greyscale). */
	stroke: Map<string, string>;
}

/**
 * Colours for conditions.
 * - Categorical palettes: the reference takes the reference colour; each treatment takes the
 *   slot of its rank in `slotOrder` (natural name order, so reordering never repaints).
 * - Ordered palettes: position in `displayOrder` along the ramp.
 */
export function colourConditions(
	displayOrder: string[],
	slotOrder: string[],
	reference: string | null,
	paletteId: PaletteId,
	mode: FigureMode
): Colouring {
	const p = paletteDef(paletteId);
	const fill = new Map<string, string>();
	if (p.ordered) {
		sampleRamp(p.series, displayOrder.length).forEach((c, i) => fill.set(displayOrder[i], c));
	} else {
		if (reference !== null && displayOrder.includes(reference)) fill.set(reference, p.reference);
		slotOrder.filter((n) => n !== reference).forEach((n, i) => fill.set(n, p.series[i] ?? OVERFLOW.light));
	}
	const stroke = new Map<string, string>();
	for (const [n, c] of fill) {
		const f = mode === 'dark' ? forDark(c, n === reference && !p.ordered) : c;
		fill.set(n, f);
		stroke.set(n, p.outlined ? (mode === 'dark' ? '#E8E8EA' : '#000000') : shade(f, mode === 'dark' ? 0.22 : 0.16));
	}
	return { fill, stroke };
}

/** Colours for replicate (field) k in a SuperPlot: the palette's treatment slots, then the reference. */
export function replicateColour(k: number, paletteId: PaletteId, mode: FigureMode): string {
	const p = paletteDef(paletteId);
	const c = p.ordered ? sampleRamp(p.series, Math.max(3, k + 1))[k] : (p.series[k] ?? OVERFLOW.light);
	return mode === 'dark' ? forDark(c) : c;
}

/** Ink colours of the page. */
export interface Inks {
	page: string;
	ink: string;
	muted: string;
}

export function inks(mode: FigureMode): Inks {
	return mode === 'dark' ? { page: '#26272B', ink: '#E8E8EA', muted: '#A6A8AE' } : { page: '#FFFFFF', ink: '#000000', muted: '#4D4D4D' };
}

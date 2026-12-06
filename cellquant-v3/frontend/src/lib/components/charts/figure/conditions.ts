/**
 * Condition order and colour, shared by every chart and the summary table.
 *
 * - The reference (control) condition comes first. It is detected from its name (DMSO,
 *   vehicle, control, untreated, mock, WT, NT, scrambled...) unless the person picked one.
 * - The rest follow in natural order ("Dose 2" before "Dose 10"), or the order the person
 *   dragged them into.
 * - The reference takes the palette's reference colour; treatments take its slots in a fixed
 *   order assigned by name, so dragging never repaints a condition (palettes.ts).
 * - Both choices persist per login, keyed by the set of condition names (lib/shell/persist).
 */
import { derived, type Readable } from 'svelte/store';
import { persisted } from '$lib/shell/persist';
import { colourConditions, type FigureMode, type PaletteId } from './palettes';

const REFERENCE_PATTERNS: RegExp[] = [
	/^(dmso|vehicle|veh|ctrl|ctl|control|untreated|untr|mock|wt|wild[\s_-]?type|nt|non[\s_-]?targeting|scrambled?|scr|basal|baseline|pbs|naive|sham|empty[\s_-]?vector|ev|0)$/i,
	/\b(dmso|vehicle|control|ctrl|untreated|mock|wild[\s_-]?type|non[\s_-]?targeting|scrambled?|sham)\b/i,
	/(^|[\s_-])(si|sh|sg)[\s_-]?(ctrl|control|nt|scr|scrambled?)\b/i,
	/(^|[\s_-])(wt|nt)([\s_-]|$)/i,
	/^0\s*(nm|µm|um|mm|m|%|ng\/ml|µg\/ml|ug\/ml)$/i
];

/** How strongly a name says "control": lower is stronger, Infinity is not a control. */
function referenceScore(name: string): number {
	const n = name.trim();
	const i = REFERENCE_PATTERNS.findIndex((re) => re.test(n));
	return i < 0 ? Infinity : i;
}

/** The condition that reads as the control, or null when no name says so. */
export function detectReference(names: string[]): string | null {
	let best: string | null = null;
	let bestScore = Infinity;
	for (const n of names) {
		const s = referenceScore(n);
		if (s < bestScore) [best, bestScore] = [n, s];
	}
	return best;
}

const collator = new Intl.Collator('en', { numeric: true, sensitivity: 'base' });
export const naturalCompare = (a: string, b: string) => collator.compare(a, b);

export interface ConditionPrefs {
	/** The person's order; names not in it go after, in natural order. */
	order: string[];
	/** The person's reference: a name, '' for "no reference", or undefined to detect. */
	reference?: string;
}

/** The reference in effect: the person's pick if it still exists, else the detected one. */
export function resolveReference(names: string[], prefs?: ConditionPrefs): string | null {
	if (prefs?.reference === '') return null;
	if (prefs?.reference && names.includes(prefs.reference)) return prefs.reference;
	return detectReference(names);
}

/**
 * Display order. With no dragged order: the reference first, the rest naturally. Once the
 * person has dragged, their order stands as given (the reference included, wherever they put
 * it); names they have not placed yet follow naturally.
 */
export function orderConditions(names: string[], prefs?: ConditionPrefs): string[] {
	const unique = [...new Set(names)];
	const ref = resolveReference(unique, prefs);
	const userOrder = (prefs?.order ?? []).filter((n) => unique.includes(n));
	const rest = unique.filter((n) => !userOrder.includes(n)).sort(naturalCompare);
	if (ref && !userOrder.includes(ref)) return [ref, ...userOrder, ...rest.filter((n) => n !== ref)];
	return [...userOrder, ...rest];
}

/**
 * A colour per condition: the reference in the palette's reference colour, each treatment in the
 * slot of its rank in natural name order (stable under drag, under filtering, across charts);
 * an ordered palette (viridis) colours by position in `order` instead. Past the palette's slots
 * a condition takes the neutral overflow grey; its label carries it.
 */
export function conditionColors(names: string[], reference: string | null, mode: FigureMode, palette: PaletteId = 'classic', order?: string[]): Map<string, string> {
	const unique = [...new Set(names)];
	return colourConditions(order ?? orderConditions(unique, { order: [], reference: reference ?? '' }), [...unique].sort(naturalCompare), reference, palette, mode).fill;
}

/** The key one experiment's preferences live under: its condition names, sorted. */
export function conditionSetKey(names: string[]): string {
	return [...new Set(names)].sort(naturalCompare).join('\u0001');
}

type PrefsByKey = Record<string, ConditionPrefs>;
const isPrefs = (v: unknown): v is PrefsByKey => typeof v === 'object' && v !== null && !Array.isArray(v);

/** Per-login store of condition preferences, keyed by conditionSetKey. */
export const conditionPrefs = persisted<PrefsByKey>('figure.conditions', {}, { validate: isPrefs });

export function setConditionPrefs(names: string[], update: (p: ConditionPrefs) => ConditionPrefs): void {
	const key = conditionSetKey(names);
	conditionPrefs.update((all) => ({ ...all, [key]: update(all[key] ?? { order: [] }) }));
}

/** Move `name` to just before `before` (or to the end when `before` is null). */
export function moveCondition(order: string[], name: string, before: string | null): string[] {
	const rest = order.filter((n) => n !== name);
	const i = before === null ? rest.length : rest.indexOf(before);
	rest.splice(i < 0 ? rest.length : i, 0, name);
	return rest;
}

export interface ConditionView {
	order: string[];
	reference: string | null;
	colors: Map<string, string>;
}

/** Order, reference and colours of `names` for one display mode, live with the stored prefs. */
export function conditionView(names: Readable<string[]>, mode: FigureMode, palette: PaletteId = 'classic'): Readable<ConditionView> {
	return derived([names, conditionPrefs], ([$names, $prefs]) => viewOf($names, $prefs[conditionSetKey($names)], mode, palette));
}

export function viewOf(names: string[], prefs: ConditionPrefs | undefined, mode: FigureMode, palette: PaletteId = 'classic'): ConditionView {
	const reference = resolveReference(names, prefs);
	const order = orderConditions(names, prefs);
	return { order, reference, colors: conditionColors(names, reference, mode, palette, order) };
}

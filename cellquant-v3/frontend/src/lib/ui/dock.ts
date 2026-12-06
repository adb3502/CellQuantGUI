/** Dock layout maths (spec §8.5): pure functions, used by dock-group.svelte.ts. */

/** The fill column (the canvas, the table) never gets less than this. */
export const FILL_MIN = 200;
/** A collapsed column or stacked panel keeps its 24 px header. */
export const COLLAPSED_SIZE = 24;

export interface ColumnSpec {
	id: string;
	/** Default size in CSS px, or 'fill' for the one item that takes the rest. */
	size: number | 'fill';
	min: number;
	max?: number;
	collapsible?: boolean;
}

/** What is remembered per item: its size and whether it is collapsed. */
export interface ItemLayout {
	size?: number;
	collapsed?: boolean;
}
export type Layout = Record<string, ItemLayout>;

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

/**
 * The sizes of the fixed (non-fill) items that are not collapsed.
 *
 * - A saved size is used when it is a finite number, else the default; either is clamped to
 *   [min, max].
 * - If that leaves the fill item under FILL_MIN, the defaults are tried; if they do not fit
 *   either, every fixed item gets its minimum, so the canvas gets all the room there is
 *   (Review Focus 4: sizes saved on a big monitor, reopened at 1024 × 600 or over Remote Desktop).
 * - Collapsed items take COLLAPSED_SIZE each out of `available`.
 */
export function clampSizes(
	specs: ColumnSpec[],
	saved: Record<string, number>,
	available: number,
	collapsed: ReadonlySet<string> = new Set()
): Record<string, number> {
	const fixed = specs.filter((s) => s.size !== 'fill' && !collapsed.has(s.id));
	const hasFill = specs.some((s) => s.size === 'fill');
	const room = available - COLLAPSED_SIZE * specs.filter((s) => s.size !== 'fill' && collapsed.has(s.id)).length;
	const sized = (pick: (s: ColumnSpec) => number) => {
		const out: Record<string, number> = {};
		for (const s of fixed) out[s.id] = Math.round(clamp(pick(s), s.min, s.max ?? Infinity));
		return out;
	};
	const fits = (out: Record<string, number>) =>
		!hasFill || room - Object.values(out).reduce((a, b) => a + b, 0) >= FILL_MIN;

	const fromSaved = sized((s) => (finite(saved[s.id]) ? saved[s.id] : (s.size as number)));
	if (fits(fromSaved)) return fromSaved;
	const defaults = sized((s) => s.size as number);
	if (fits(defaults)) return defaults;
	return sized((s) => s.min);
}

/** A stored layout with anything malformed dropped: never throws, never trusts the shape. */
export function sanitizeLayout(raw: unknown): Layout {
	if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return {};
	// No prototype: a stored "__proto__" key is an ordinary entry, never the object's prototype.
	const out: Layout = Object.create(null);
	for (const [id, v] of Object.entries(raw as Record<string, unknown>)) {
		if (typeof v !== 'object' || v === null || Array.isArray(v)) continue;
		const item: ItemLayout = {};
		const { size, collapsed } = v as Record<string, unknown>;
		if (finite(size)) item.size = size;
		if (typeof collapsed === 'boolean') item.collapsed = collapsed;
		out[id] = item;
	}
	return out;
}

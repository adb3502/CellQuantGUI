/** Parsing and stepping for NumberField (and anything else that takes a typed number). */

export interface NumberRange {
	min?: number;
	max?: number;
	allowEmpty?: boolean;
}

export type ParsedNumber = { ok: true; value: number | null } | { ok: false; message: string };

// An optional sign, digits with an optional dot fraction (".5" and "5." included), an optional
// exponent. No grouping separators, hex, Infinity or NaN.
const NUMBER = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
// A decimal comma: one comma between digits, no dot, no exponent.
const DECIMAL_COMMA = /^([+-]?\d+),(\d+)$/;

/**
 * A dot is the decimal separator and grouping separators are never accepted (review I-7: "0,500"
 * must never become 500). A single comma counts as a decimal comma only when there is no dot and
 * the part after it is not exactly three digits, which could be a thousands group; anything else
 * containing a comma is refused with "Use a dot for decimals".
 */
export function parseNumber(text: string, o: NumberRange): ParsedNumber {
	let t = text.trim();
	if (t === '') return o.allowEmpty ? { ok: true, value: null } : { ok: false, message: 'Enter a number' };
	if (t.includes(',')) {
		const m = DECIMAL_COMMA.exec(t);
		if (!m || m[2].length === 3) return { ok: false, message: 'Use a dot for decimals' };
		t = `${m[1]}.${m[2]}`;
	}
	if (!NUMBER.test(t)) return { ok: false, message: 'Enter a number' };
	const value = Number(t);
	if (!Number.isFinite(value)) return { ok: false, message: 'Enter a number' };
	if (o.min !== undefined && value < o.min) return { ok: false, message: `Must be at least ${o.min}` };
	if (o.max !== undefined && value > o.max) return { ok: false, message: `Must be at most ${o.max}` };
	return { ok: true, value };
}

function decimalsOf(n: number): number {
	const s = String(n);
	const e = /e-(\d+)$/.exec(s);
	if (e) return Number(e[1]);
	const dot = s.indexOf('.');
	return dot < 0 ? 0 : s.length - dot - 1;
}

/** One step up or down (`big`: ten steps), clamped to the range, without floating-point noise. */
export function stepValue(v: number, dir: 1 | -1, step: number, big: boolean, o: NumberRange): number {
	const places = Math.max(decimalsOf(v), decimalsOf(step));
	let next = Number((v + dir * step * (big ? 10 : 1)).toFixed(Math.min(places, 20)));
	if (o.min !== undefined) next = Math.max(o.min, next);
	if (o.max !== undefined) next = Math.min(o.max, next);
	return next;
}

/** The text a NumberField shows for a value. */
export function formatNumber(v: number | null, decimals: number | undefined): string {
	if (v === null || !Number.isFinite(v)) return '';
	return decimals === undefined ? String(v) : v.toFixed(decimals);
}

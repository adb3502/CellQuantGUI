/** Parsing and stepping for NumberField (and anything else that takes a typed number). */

export interface NumberRange {
	min?: number;
	max?: number;
	allowEmpty?: boolean;
}

export type ParsedNumber = { ok: true; value: number | null } | { ok: false; message: string };

// An optional sign, then digits with or without correct thousands commas, an optional fraction
// and an optional exponent. Hex, Infinity and stray commas are not numbers here.
const NUMBER = /^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?(?:[eE][+-]?\d+)?$/;

export function parseNumber(text: string, o: NumberRange): ParsedNumber {
	const t = text.trim();
	if (t === '') return o.allowEmpty ? { ok: true, value: null } : { ok: false, message: 'Enter a number' };
	if (!NUMBER.test(t) || !/\d/.test(t)) return { ok: false, message: 'Enter a number' };
	const value = Number(t.replace(/,/g, ''));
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

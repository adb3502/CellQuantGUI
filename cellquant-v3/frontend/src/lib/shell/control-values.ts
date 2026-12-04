/**
 * The checks a page's registered setter runs on a value from the assistant before it changes
 * anything: the same rules the person's control enforces (a number field's range and empty
 * rule, a select's options, a switch's on/off). A value the control would not accept throws,
 * and the apply flow reports "The screen did not accept the change" with nothing changed.
 */

export class ControlValueError extends Error {}

export interface NumberRule {
	min?: number;
	max?: number;
	/** The field may be left empty (null). */
	allowEmpty?: boolean;
	integer?: boolean;
}

export function numberValue(v: unknown, rule: NumberRule = {}): number | null {
	if (v === null || v === undefined || v === '') {
		if (rule.allowEmpty) return null;
		throw new ControlValueError('This field cannot be empty.');
	}
	if (typeof v !== 'number' || !Number.isFinite(v)) throw new ControlValueError('Not a number.');
	if (rule.integer && !Number.isInteger(v)) throw new ControlValueError('Not a whole number.');
	if (rule.min !== undefined && v < rule.min) throw new ControlValueError(`Below ${rule.min}.`);
	if (rule.max !== undefined && v > rule.max) throw new ControlValueError(`Above ${rule.max}.`);
	return v;
}

/** A number the field requires (never empty). */
export function requiredNumber(v: unknown, rule: Omit<NumberRule, 'allowEmpty'> = {}): number {
	return numberValue(v, { ...rule, allowEmpty: false }) as number;
}

export function boolValue(v: unknown): boolean {
	if (typeof v !== 'boolean') throw new ControlValueError('Not on or off.');
	return v;
}

export function choiceValue<T extends string>(v: unknown, allowed: readonly T[]): T {
	if (typeof v !== 'string' || !(allowed as readonly string[]).includes(v)) {
		throw new ControlValueError('Not one of the choices.');
	}
	return v as T;
}

export function textValue(v: unknown): string {
	if (typeof v !== 'string') throw new ControlValueError('Not text.');
	return v;
}

import { describe, it, expect } from 'vitest';
import { parseNumber, stepValue, formatNumber } from './number';

describe('parseNumber', () => {
	it('parseNumber accepts "1,204" and "1.5e3" and rejects "abc" with "Enter a number"', () => {
		expect(parseNumber('1,204', {})).toEqual({ ok: true, value: 1204 });
		expect(parseNumber('1.5e3', {})).toEqual({ ok: true, value: 1500 });
		expect(parseNumber(' -0.25 ', {})).toEqual({ ok: true, value: -0.25 });
		expect(parseNumber('1,234,567.5', {})).toEqual({ ok: true, value: 1234567.5 });
		expect(parseNumber('abc', {})).toEqual({ ok: false, message: 'Enter a number' });
		expect(parseNumber('1,2', {})).toEqual({ ok: false, message: 'Enter a number' });
		expect(parseNumber('Infinity', {})).toEqual({ ok: false, message: 'Enter a number' });
		expect(parseNumber('0x10', {})).toEqual({ ok: false, message: 'Enter a number' });
	});

	it('checks the range with the spec messages', () => {
		expect(parseNumber('4', { min: 5 })).toEqual({ ok: false, message: 'Must be at least 5' });
		expect(parseNumber('11', { max: 10 })).toEqual({ ok: false, message: 'Must be at most 10' });
		expect(parseNumber('10', { min: 5, max: 10 })).toEqual({ ok: true, value: 10 });
	});

	it('an empty field is null only when allowed', () => {
		expect(parseNumber('  ', { allowEmpty: true })).toEqual({ ok: true, value: null });
		expect(parseNumber('', {})).toEqual({ ok: false, message: 'Enter a number' });
	});
});

describe('stepValue', () => {
	it('steps by one step, or ten with big, and clamps', () => {
		expect(stepValue(5, 1, 1, false, {})).toBe(6);
		expect(stepValue(5, -1, 1, true, {})).toBe(-5);
		expect(stepValue(5, 1, 1, true, { max: 8 })).toBe(8);
		expect(stepValue(1, -1, 1, false, { min: 1 })).toBe(1);
	});

	it('has no floating-point noise', () => {
		expect(stepValue(0.1, 1, 0.2, false, {})).toBe(0.3);
		expect(stepValue(0.4, 1, 0.1, true, {})).toBe(1.4);
	});
});

describe('formatNumber', () => {
	it('uses the fixed decimals when given, else the shortest form', () => {
		expect(formatNumber(0.4, 2)).toBe('0.40');
		expect(formatNumber(15, undefined)).toBe('15');
		expect(formatNumber(null, 2)).toBe('');
	});
});

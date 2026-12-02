import { describe, it, expect } from 'vitest';
import { parseNumber, stepValue, formatNumber } from './number';

describe('parseNumber', () => {
	// The rule (review I-7; these values feed analysis settings): a dot is the decimal separator.
	// Grouping separators are never accepted. A single comma is read as a decimal comma only when
	// there is no dot and the part after it is not exactly three digits (which could be a thousands
	// group); anything else with a comma is refused with "Use a dot for decimals".
	const DOT = { ok: false, message: 'Use a dot for decimals' };
	const NAN = { ok: false, message: 'Enter a number' };
	it.each([
		['1.5e3', 1500],
		['1.5E-3', 0.0015],
		['2e+2', 200],
		[' -0.25 ', -0.25],
		['+3', 3],
		['.5', 0.5],
		['5.', 5],
		['-.5', -0.5],
		['0', 0],
		['007', 7],
		['1,5', 1.5],
		['0,25', 0.25],
		['-1,5', -1.5],
		['12,3456', 12.3456]
	])('accepts %j as %d', (text, value) => {
		expect(parseNumber(text, {})).toEqual({ ok: true, value });
	});

	it.each([
		['0,500', DOT],
		['00,500', DOT],
		['1,500', DOT],
		['1,204', DOT],
		['1,234,567', DOT],
		['1,234.5', DOT],
		['1,2,3', DOT],
		['1,5e3', DOT],
		[',5', DOT],
		['5,', DOT],
		['abc', NAN],
		['1 000', NAN],
		['1. 5', NAN],
		['- 1', NAN],
		['.', NAN],
		['-', NAN],
		['e5', NAN],
		['1e', NAN],
		['NaN', NAN],
		['Infinity', NAN],
		['-Infinity', NAN],
		['0x10', NAN],
		['1e400', NAN],
		['--1', NAN]
	])('rejects %j', (text, result) => {
		expect(parseNumber(text, {})).toEqual(result);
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

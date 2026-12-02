import { describe, expect, it } from 'vitest';
import { actionFor, isTypingTarget, KEYMAP } from './keys';

const key = (init: KeyboardEventInit, target?: EventTarget) => {
	const e = new KeyboardEvent('keydown', { bubbles: true, ...init });
	if (target) Object.defineProperty(e, 'target', { value: target });
	return e;
};
const ctx = { tool: 'select' as const, typing: false };

describe('keys', () => {
	it('F, 1, H, O, Esc and Alt+3 map to their actions; none fire while typing', () => {
		const cases: [KeyboardEventInit, string][] = [
			[{ key: 'f', code: 'KeyF' }, 'fit'],
			[{ key: 'F', code: 'KeyF', shiftKey: true }, 'fit'],
			[{ key: '1', code: 'Digit1' }, 'one-to-one'],
			[{ key: 'h', code: 'KeyH' }, 'toggle-masks'],
			[{ key: 'o', code: 'KeyO' }, 'cycle-mask-mode'],
			[{ key: 'Escape', code: 'Escape' }, 'clear-selection'],
			// Alt+digit: the code, since some layouts turn Alt+3 into another character.
			[{ key: '£', code: 'Digit3', altKey: true }, 'toggle-channel-3']
		];
		for (const [init, action] of cases) {
			expect(actionFor(key(init), ctx), JSON.stringify(init)).toBe(action);
			expect(actionFor(key(init), { ...ctx, typing: true }), JSON.stringify(init)).toBeNull();
		}

		for (const tag of ['input', 'textarea', 'select']) {
			const el = document.createElement(tag);
			expect(actionFor(key({ key: 'f', code: 'KeyF' }, el), ctx), tag).toBeNull();
		}
		const editable = document.createElement('div');
		editable.setAttribute('contenteditable', 'true');
		const inner = document.createElement('span');
		editable.append(inner);
		document.body.append(editable);
		expect(isTypingTarget(inner)).toBe(true);
		expect(isTypingTarget(editable)).toBe(true);
		expect(actionFor(key({ key: 'h', code: 'KeyH' }, editable), ctx)).toBeNull();
		editable.remove();
	});

	it('modifiers that are not bound do not match', () => {
		expect(actionFor(key({ key: 'f', code: 'KeyF', ctrlKey: true }), ctx)).toBeNull();
		expect(actionFor(key({ key: '1', code: 'Digit1', altKey: true }), ctx)).toBe('toggle-channel-1');
		expect(actionFor(key({ key: 'x', code: 'KeyX' }), ctx)).toBeNull();
	});

	it('every Alt+1…9 is bound once, with a label', () => {
		for (let n = 1; n <= 9; n++) {
			expect(KEYMAP.filter((b) => b.keys === `Alt+${n}`)).toHaveLength(1);
		}
		expect(KEYMAP.every((b) => b.label.length > 0)).toBe(true);
	});
});

import { describe, expect, it } from 'vitest';
import { actionFor, chordMatches, isKey, isTypingTarget, KEYMAP, parseChord, releases } from './keys';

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
			[{ key: 'F', code: 'KeyF' }, 'fit'], // caps lock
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

	it('Del deletes, M merges, Ctrl+Z undoes, Ctrl+Y redoes', () => {
		const cases: [KeyboardEventInit, string | null][] = [
			[{ key: 'Delete', code: 'Delete' }, 'delete'],
			[{ key: 'Backspace', code: 'Backspace' }, 'delete'],
			[{ key: 'm', code: 'KeyM' }, 'merge'],
			[{ key: 'M', code: 'KeyM' }, 'merge'], // caps lock
			[{ key: 'z', code: 'KeyZ', ctrlKey: true }, 'undo'],
			[{ key: 'y', code: 'KeyY', ctrlKey: true }, 'redo'],
			[{ key: 'Z', code: 'KeyZ', ctrlKey: true, shiftKey: true }, 'redo'],
			[{ key: 'z', code: 'KeyZ' }, null],
			[{ key: 'm', code: 'KeyM', ctrlKey: true }, null],
			[{ key: 'Delete', code: 'Delete', shiftKey: true }, null]
		];
		for (const [init, action] of cases) expect(actionFor(key(init), ctx), JSON.stringify(init)).toBe(action);
	});

	it('Ctrl+S saves; S alone and Ctrl+Shift+S do not', () => {
		expect(actionFor(key({ key: 's', code: 'KeyS', ctrlKey: true }), ctx)).toBe('save');
		expect(actionFor(key({ key: 'S', code: 'KeyS', ctrlKey: true }), ctx)).toBe('save'); // caps lock
		expect(actionFor(key({ key: 's', code: 'KeyS', ctrlKey: true }), { ...ctx, typing: true })).toBeNull();
		expect(actionFor(key({ key: 'S', code: 'KeyS', ctrlKey: true, shiftKey: true }), ctx)).toBeNull();
		expect(KEYMAP.find((b) => b.action === 'save')?.keys).toBe('Ctrl+S');
	});

	it('no action while typing in an input', () => {
		const input = document.createElement('input');
		for (const init of [
			{ key: 'Delete', code: 'Delete' },
			{ key: 'Backspace', code: 'Backspace' },
			{ key: 'm', code: 'KeyM' },
			{ key: 'z', code: 'KeyZ', ctrlKey: true },
			{ key: 'y', code: 'KeyY', ctrlKey: true }
		]) {
			expect(actionFor(key(init, input), ctx), JSON.stringify(init)).toBeNull();
			expect(actionFor(key(init), { ...ctx, typing: true }), JSON.stringify(init)).toBeNull();
		}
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

	it('Space is in the table, as the held pan key', () => {
		expect(KEYMAP.find((b) => b.action === 'pan-hold')?.keys).toBe('Space');
		expect(actionFor(key({ key: ' ', code: 'Space' }), ctx)).toBe('pan-hold');
		expect(actionFor(key({ key: ' ', code: 'Space' }), { ...ctx, typing: true })).toBeNull();
		// Its release is heard whatever the modifiers.
		expect(releases(key({ key: ' ', code: 'Space', shiftKey: true }), 'pan-hold')).toBe(true);
		expect(releases(key({ key: 'f', code: 'KeyF' }), 'pan-hold')).toBe(false);
	});
});

describe('chord grammar', () => {
	const ev = (init: KeyboardEventInit) => new KeyboardEvent('keydown', init);

	it('parses + and - as keys, alone and after modifiers', () => {
		expect(parseChord('+')).toMatchObject({ ctrl: false, alt: false, shift: false, kind: 'char', key: '+' });
		expect(parseChord('-')).toMatchObject({ kind: 'char', key: '-' });
		expect(parseChord('Ctrl++')).toMatchObject({ ctrl: true, kind: 'char', key: '+' });
		expect(parseChord('Ctrl+Shift+Z')).toMatchObject({ ctrl: true, shift: true, alt: false, kind: 'letter', key: 'Z' });
		expect(parseChord('Space')).toMatchObject({ kind: 'named', key: ' ' });
		expect(parseChord('PgDn')).toMatchObject({ kind: 'named', key: 'PageDown' });
		for (const bad of ['', 'Ctrl+', 'Ctrl+Ctrl+Z', 'f', 'Foo', 'Cmd+Z']) expect(() => parseChord(bad), bad).toThrow();
	});

	it('every KEYMAP chord parses', () => {
		for (const b of KEYMAP) expect(() => parseChord(b.keys), b.keys).not.toThrow();
	});

	it('modifiers match exactly: Ctrl+Z is not Ctrl+Shift+Z', () => {
		const undo = parseChord('Ctrl+Z');
		const redo = parseChord('Ctrl+Shift+Z');
		const plain = ev({ key: 'z', code: 'KeyZ', ctrlKey: true });
		const shifted = ev({ key: 'Z', code: 'KeyZ', ctrlKey: true, shiftKey: true });
		expect(chordMatches(plain, undo)).toBe(true);
		expect(chordMatches(shifted, undo)).toBe(false);
		expect(chordMatches(shifted, redo)).toBe(true);
		expect(chordMatches(plain, redo)).toBe(false);
		expect(chordMatches(ev({ key: 'z', code: 'KeyZ' }), undo)).toBe(false);
		expect(chordMatches(ev({ key: 'z', code: 'KeyZ', ctrlKey: true, altKey: true }), undo)).toBe(false);
		expect(chordMatches(ev({ key: 'z', code: 'KeyZ', ctrlKey: true, metaKey: true }), undo)).toBe(false);
	});

	it('+ and - match whether or not the layout needed Shift for them', () => {
		const plus = parseChord('+');
		expect(chordMatches(ev({ key: '+', code: 'Equal', shiftKey: true }), plus)).toBe(true); // US
		expect(chordMatches(ev({ key: '+', code: 'NumpadAdd' }), plus)).toBe(true);
		expect(chordMatches(ev({ key: '=', code: 'Equal' }), plus)).toBe(false);
		expect(chordMatches(ev({ key: '+', code: 'Equal', ctrlKey: true, shiftKey: true }), plus)).toBe(false);
		expect(chordMatches(ev({ key: '+', code: 'Equal', ctrlKey: true, shiftKey: true }), parseChord('Ctrl++'))).toBe(true);
		expect(chordMatches(ev({ key: '-', code: 'Minus' }), parseChord('-'))).toBe(true);
	});

	it('digits match by physical key and exact Shift', () => {
		expect(chordMatches(ev({ key: '!', code: 'Digit1', shiftKey: true }), parseChord('1'))).toBe(false);
		expect(chordMatches(ev({ key: '1', code: 'Numpad1' }), parseChord('1'))).toBe(false);
		expect(chordMatches(ev({ key: '1', code: 'Digit1' }), parseChord('1'))).toBe(true);
	});
});

describe('tool keys in KEYMAP', () => {
	it('Enter and Esc of the draw and split tools are listed, read by the tool, and not dispatched as actions', async () => {
		const { KEYMAP, POINTER_NOTES, actionFor, isKey } = await import('./keys');
		expect(KEYMAP.find((b) => b.action === 'close-shape')).toMatchObject({ keys: 'Enter', byTool: true });
		expect(KEYMAP.find((b) => b.action === 'cancel-shape')).toMatchObject({ keys: 'Esc', byTool: true });
		expect(isKey(new KeyboardEvent('keydown', { key: 'Enter' }), 'close-shape')).toBe(true);
		expect(isKey(new KeyboardEvent('keydown', { key: 'Escape' }), 'cancel-shape')).toBe(true);
		expect(isKey(new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true }), 'close-shape')).toBe(false);
		// Esc with no shape in progress still clears the selection.
		expect(actionFor(new KeyboardEvent('keydown', { key: 'Escape' }), { tool: 'draw', typing: false })).toBe('clear-selection');
		expect(actionFor(new KeyboardEvent('keydown', { key: 'Enter' }), { tool: 'draw', typing: false })).toBeNull();
		expect(POINTER_NOTES.map((n) => n.gesture)).toEqual(expect.arrayContaining(['Alt + drag', 'Double-click']));
	});
});

describe('one KEYMAP after merging the tool keys (Task 7 fixes) and navigation (Task 9)', () => {
	it('no two rows bind the same chord in the same tool state and mode (nothing is shadowed)', () => {
		const seen = new Map<string, string>();
		for (const b of KEYMAP) {
			const states = b.when === 'brush' ? ['brush'] : b.when === 'not-brush' ? ['other'] : ['brush', 'other'];
			for (const s of states) {
				const slot = `${JSON.stringify(parseChord(b.keys))}|${s}|${b.mode ?? '*'}|${b.byTool ? 'tool' : 'page'}`;
				expect(seen.has(slot), `${b.keys} (${s}, ${b.mode ?? 'any mode'}): ${seen.get(slot)} and ${b.action}`).toBe(false);
				seen.set(slot, b.action);
			}
		}
	});

	it('Esc: an open menu closes (menu mode), the tool cancels a shape (byTool), then cell stepping ends, then the selection clears', () => {
		const esc = KEYMAP.filter((b) => b.keys === 'Esc').map((b) => b.action);
		expect(esc).toEqual(['close-menu', 'cancel-shape', 'leave-cell-stepping', 'clear-selection']);
		expect(KEYMAP.find((b) => b.action === 'close-menu')).toMatchObject({ keys: 'Esc', mode: 'menu' });
		expect(isKey(new KeyboardEvent('keydown', { key: 'Escape' }), 'close-menu')).toBe(true);
		expect(isKey(new KeyboardEvent('keydown', { key: 'Escape', ctrlKey: true }), 'close-menu')).toBe(false);
		const e = new KeyboardEvent('keydown', { key: 'Escape' });
		expect(actionFor(e, { tool: 'draw', typing: false, mode: 'cell-stepping' })).toBe('leave-cell-stepping');
		expect(actionFor(e, { tool: 'draw', typing: false })).toBe('clear-selection');
	});

	it('[ and ] follow the tool: brush size while brushing or erasing, images otherwise', () => {
		const at = (k: string, tool: 'brush' | 'erase' | 'select' | 'draw') =>
			actionFor(new KeyboardEvent('keydown', { key: k }), { tool, typing: false });
		expect([at(']', 'brush'), at('[', 'erase')]).toEqual(['brush-larger', 'brush-smaller']);
		expect([at(']', 'select'), at('[', 'draw')]).toEqual(['next-image', 'prev-image']);
		expect(at('PageDown', 'brush')).toBe('next-image');
		expect(at('PageDown', 'select')).toBeNull();
	});

	it('Tab steps cells only in cell-stepping mode; the arrows only in the cell list', () => {
		const tab = new KeyboardEvent('keydown', { key: 'Tab' });
		expect(actionFor(tab, ctx)).toBeNull();
		expect(actionFor(tab, { ...ctx, mode: 'cell-stepping' })).toBe('next-cell');
		expect(actionFor(new KeyboardEvent('keydown', { key: 'ArrowDown' }), { ...ctx, mode: 'cell-list' })).toBe('next-cell');
		expect(actionFor(new KeyboardEvent('keydown', { key: 'ArrowDown' }), { ...ctx, mode: 'cell-stepping' })).toBeNull();
	});
});

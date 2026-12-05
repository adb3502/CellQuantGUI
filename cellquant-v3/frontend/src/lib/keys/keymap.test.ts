import { describe, expect, it } from 'vitest';
import { KEYMAP } from '$lib/editor/keys';
import { ALL_BINDINGS, chordParts, chordsOverlap, keysFor, parseAnyChord } from './keymap';
import { APP_BINDINGS } from './app-keys';
import { appActionFor, installAppKeys } from './dispatch';

function key(
	k: string,
	o: { shift?: boolean; ctrl?: boolean; alt?: boolean; target?: EventTarget; code?: string } = {}
): KeyboardEvent {
	const code = o.code ?? (/^[0-9]$/.test(k) ? `Digit${k}` : /^[a-z]$/i.test(k) ? `Key${k.toUpperCase()}` : k);
	const e = new KeyboardEvent('keydown', {
		key: k,
		code,
		shiftKey: !!o.shift,
		ctrlKey: !!o.ctrl,
		altKey: !!o.alt,
		bubbles: true,
		cancelable: true
	});
	if (o.target) Object.defineProperty(e, 'target', { value: o.target });
	return e;
}

describe('ALL_BINDINGS', () => {
	it('every editor KEYMAP entry appears exactly once in ALL_BINDINGS with scope editor', () => {
		const editor = ALL_BINDINGS.filter((b) => b.scope === 'editor');
		expect(editor).toHaveLength(KEYMAP.length);
		for (const k of KEYMAP) {
			const hits = editor.filter((b) => b.keys === k.keys && b.action === k.action && b.when === k.when);
			expect(hits, `${k.keys} → ${k.action}`).toHaveLength(1);
			expect(hits[0].label).toBe(k.label);
		}
	});

	it('every app binding appears once, with scope app, before the editor ones', () => {
		const app = ALL_BINDINGS.filter((b) => b.scope === 'app');
		expect(app.map((b) => b.keys)).toEqual(APP_BINDINGS.map((b) => b.keys));
		expect(ALL_BINDINGS.slice(0, APP_BINDINGS.length).every((b) => b.scope === 'app')).toBe(true);
	});

	it('every binding has a group and a label', () => {
		for (const b of ALL_BINDINGS) {
			expect(b.group).toBeTruthy();
			expect(b.label).toBeTruthy();
		}
	});

	it('no app chord can match the same key event as an editor chord', () => {
		const app = ALL_BINDINGS.filter((b) => b.scope === 'app');
		const editor = ALL_BINDINGS.filter((b) => b.scope === 'editor');
		for (const a of app)
			for (const e of editor)
				expect(chordsOverlap(parseAnyChord(a.keys), parseAnyChord(e.keys)), `${a.keys} vs ${e.keys}`).toBe(false);
	});

	it('the overlap check itself sees a shifted digit and its character as one key', () => {
		expect(chordsOverlap(parseAnyChord('Shift+1'), parseAnyChord('!'))).toBe(true);
		expect(chordsOverlap(parseAnyChord('Ctrl+Z'), parseAnyChord('Ctrl+Z'))).toBe(true);
		expect(chordsOverlap(parseAnyChord('Ctrl+Z'), parseAnyChord('Ctrl+Shift+Z'))).toBe(false);
		expect(chordsOverlap(parseAnyChord('1'), parseAnyChord('Shift+1'))).toBe(false);
	});

	it('no chord is bound twice within the app table', () => {
		const keys = APP_BINDINGS.map((b) => b.keys);
		expect(new Set(keys).size).toBe(keys.length);
	});
});

describe('keysFor and chordParts', () => {
	it('reads app and editor keys from the one table', () => {
		expect(keysFor('palette.open')).toEqual(['Ctrl+K']);
		expect(keysFor('workspace.edit', 'app')).toEqual(['Shift+3']);
		expect(keysFor('delete', 'editor')).toEqual(['Del', 'Backspace']);
		expect(keysFor('delete', 'app')).toEqual([]);
		expect(keysFor('nothing')).toEqual([]);
	});

	it('chordParts splits modifiers and keeps a literal plus', () => {
		expect(chordParts('Ctrl+Shift+Z')).toEqual(['Ctrl', 'Shift', 'Z']);
		expect(chordParts('Ctrl++')).toEqual(['Ctrl', '+']);
		expect(chordParts('+')).toEqual(['+']);
		expect(chordParts('Shift+F6')).toEqual(['Shift', 'F6']);
	});

	it('parses F-keys itself and delegates every other chord', () => {
		expect(parseAnyChord('F6')).toMatchObject({ kind: 'named', key: 'F6', shift: false });
		expect(parseAnyChord('Shift+F6')).toMatchObject({ kind: 'named', key: 'F6', shift: true });
		expect(parseAnyChord('Ctrl+K')).toMatchObject({ kind: 'letter', key: 'K', ctrl: true });
		expect(() => parseAnyChord('F13')).toThrow();
	});
});

describe('appActionFor', () => {
	const input = document.createElement('input');
	const textarea = document.createElement('textarea');

	it('Shift+1 maps to workspace.setup; 1 and Alt+1 do not', () => {
		expect(appActionFor(key('!', { shift: true, code: 'Digit1' }))).toBe('workspace.setup');
		expect(appActionFor(key('%', { shift: true, code: 'Digit5' }))).toBe('workspace.results');
		expect(appActionFor(key('1'))).toBeNull();
		expect(appActionFor(key('1', { alt: true }))).toBeNull();
	});

	it('app keys never fire while typing unless Ctrl, Alt or an F-key is held', () => {
		expect(appActionFor(key('!', { shift: true, code: 'Digit1', target: input }))).toBeNull();
		expect(appActionFor(key('?', { shift: true, target: textarea }))).toBeNull();
		expect(appActionFor(key('k', { ctrl: true, target: input }))).toBe('palette.open');
		expect(appActionFor(key('r', { ctrl: true, target: input }))).toBe('run.main');
		expect(appActionFor(key('F6', { target: input }))).toBe('region.next');
		expect(appActionFor(key('F6', { shift: true, target: input }))).toBe('region.prev');
	});

	it('maps the rest of the table', () => {
		expect(appActionFor(key('?', { shift: true }))).toBe('shortcuts.open');
		expect(appActionFor(key('o', { ctrl: true }))).toBe('file.open-folder');
		expect(appActionFor(key('E', { ctrl: true, shift: true }))).toBe('file.export-csv');
		expect(appActionFor(key('e', { ctrl: true }))).toBeNull();
	});

	it('installAppKeys prevents the default and runs the action; the returned function removes it', () => {
		const ran: string[] = [];
		const off = installAppKeys((a) => ran.push(a));
		const e = key('k', { ctrl: true });
		window.dispatchEvent(e);
		expect(ran).toEqual(['palette.open']);
		expect(e.defaultPrevented).toBe(true);
		const plain = key('x');
		window.dispatchEvent(plain);
		expect(plain.defaultPrevented).toBe(false);
		off();
		window.dispatchEvent(key('k', { ctrl: true }));
		expect(ran).toEqual(['palette.open']);
	});

	it('a default prevented earlier (the native guard) still runs the action', () => {
		const ran: string[] = [];
		const off = installAppKeys((a) => ran.push(a));
		const e = key('r', { ctrl: true });
		e.preventDefault();
		window.dispatchEvent(e);
		expect(ran).toEqual(['run.main']);
		off();
	});
});

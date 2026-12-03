/**
 * The one binding table. Editor bindings are defined in `lib/editor/keys.ts` (`KEYMAP`, read
 * here by import and never copied); app bindings in `./app-keys.ts`. Every reader — the
 * shortcut sheet, menus, palette hints and tooltips — reads {@link ALL_BINDINGS}.
 */
import { KEYMAP, parseChord, type Chord, type KeyBinding } from '$lib/editor/keys';
import { APP_BINDINGS } from './app-keys';

export type Scope = 'app' | 'editor';
export type BindingGroup =
	| 'Workspaces'
	| 'General'
	| 'View'
	| 'Selection'
	| 'Editing'
	| 'Navigation'
	| 'Channels'
	| 'Tools';

export interface Binding {
	keys: string;
	action: string;
	scope: Scope;
	when?: KeyBinding['when'];
	label: string;
	group: BindingGroup;
}

/** The sheet group of an editor action; an action added later falls back to Editing. */
export function editorGroup(action: string): BindingGroup {
	if (/^toggle-channel-\d+$/.test(action)) return 'Channels';
	if (/^tool-|^brush-|-shape$/.test(action)) return 'Tools';
	if (/(next|prev)-(image|condition|cell)$/.test(action)) return 'Navigation';
	if (['pan-hold', 'fit', 'one-to-one', 'toggle-masks', 'cycle-mask-mode'].includes(action)) return 'View';
	if (action === 'clear-selection') return 'Selection';
	return 'Editing';
}

export const ALL_BINDINGS: readonly Binding[] = [
	...APP_BINDINGS.map((b) => ({ keys: b.keys, action: b.action, scope: 'app' as const, label: b.label, group: b.group })),
	...KEYMAP.map((b) => {
		const out: Binding = { keys: b.keys, action: b.action, scope: 'editor', label: b.label, group: editorGroup(b.action) };
		if (b.when) out.when = b.when;
		return out;
	})
];

/** Every chord bound to an action in that scope, in table order. */
export function keysFor(action: string, scope: Scope = 'app'): string[] {
	return ALL_BINDINGS.filter((b) => b.scope === scope && b.action === action).map((b) => b.keys);
}

const CHORD_RE = /^((?:(?:Ctrl|Alt|Shift)\+)*)(.+)$/;

/** 'Ctrl+Shift+Z' -> ['Ctrl', 'Shift', 'Z']; 'Ctrl++' -> ['Ctrl', '+']; '+' -> ['+']. */
export function chordParts(keys: string): string[] {
	const m = CHORD_RE.exec(keys);
	if (!m) return [keys];
	return [...m[1].split('+').filter(Boolean), m[2]];
}

/**
 * The editor grammar plus F1–F12, which `lib/editor/keys.ts` does not know (and is not
 * modified for): an F-key becomes a `named` chord matched on `e.key`, Shift exact.
 */
export function parseAnyChord(keys: string): Chord {
	const m = CHORD_RE.exec(keys);
	if (m && /^F([1-9]|1[0-2])$/.test(m[2])) {
		const mods = m[1].split('+').filter(Boolean);
		return { ctrl: mods.includes('Ctrl'), alt: mods.includes('Alt'), shift: mods.includes('Shift'), kind: 'named', key: m[2] };
	}
	return parseChord(keys);
}

/** The character Shift+digit types on a US layout (what a `char` chord would see). */
const SHIFTED_DIGIT: Record<string, string> = {
	'1': '!', '2': '@', '3': '#', '4': '$', '5': '%', '6': '^', '7': '&', '8': '*', '9': '(', '0': ')'
};

/**
 * Whether one key event could match both chords. A `char` chord ignores Shift (the layout
 * decides), and a shifted digit types a character, so those pairs are compared by what they type.
 */
export function chordsOverlap(a: Chord, b: Chord): boolean {
	if (a.ctrl !== b.ctrl || a.alt !== b.alt) return false;
	if (a.kind === b.kind) {
		if (a.kind === 'char') return a.key === b.key;
		return a.key === b.key && a.shift === b.shift;
	}
	const [d, c] = a.kind === 'digit' ? [a, b] : b.kind === 'digit' ? [b, a] : [null, null];
	if (d && c && c.kind === 'char') return d.shift ? SHIFTED_DIGIT[d.key] === c.key : d.key === c.key;
	return false;
}

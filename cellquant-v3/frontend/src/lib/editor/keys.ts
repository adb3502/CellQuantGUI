/**
 * Every editor shortcut, in one table. Later tasks append to {@link KEYMAP};
 * the shortcut sheet reads it. Shortcuts never fire while focus is in a text
 * field.
 *
 * Chord grammar (`KeyBinding.keys`): zero or more of `Ctrl+`, `Alt+`,
 * `Shift+`, then one key:
 * - a letter `A`–`Z` (matched case-insensitively, so caps lock does not matter);
 * - a digit `0`–`9` (matched by its physical key, `e.code` `DigitN`, because
 *   some layouts turn Alt+3 into another character);
 * - a name: `Esc`, `Space`, `Tab`, `Enter`, `Del`, `Backspace`, `PgUp`, `PgDn`;
 * - any other single character, such as `+`, `-`, `=`, `[`, `]`, `?`
 *   (`Ctrl++` is Ctrl with `+`).
 *
 * Ctrl and Alt must match exactly, and so must Shift for letters, digits and
 * names: `Ctrl+Z` does not fire on Ctrl+Shift+Z. For a single character other
 * than a letter or digit Shift is ignored, because the layout decides whether
 * typing it needs Shift (`+` does on a US keyboard). Meta never matches.
 */
import type { Tool } from './tools';

export type EditorAction =
	| 'pan-hold'
	| 'fit'
	| 'one-to-one'
	| 'toggle-masks'
	| 'cycle-mask-mode'
	| 'clear-selection'
	| 'delete'
	| 'merge'
	| 'undo'
	| 'redo'
	| 'save'
	| 'tool-brush'
	| 'tool-erase'
	| 'tool-draw'
	| 'tool-split'
	| 'tool-wand'
	| 'grow'
	| 'shrink'
	| 'brush-smaller'
	| 'brush-larger'
	| 'next-image'
	| 'prev-image'
	| 'close-shape'
	| 'cancel-shape'
	| `toggle-channel-${number}`;

/** Actions that change the mask (refused on a view-only mask). */
export const EDIT_ACTIONS: ReadonlySet<EditorAction> = new Set(['delete', 'merge', 'undo', 'redo', 'grow', 'shrink']);

/** The tool each tool action picks. */
export const TOOL_ACTIONS: Readonly<Partial<Record<EditorAction, Tool>>> = {
	'tool-brush': 'brush',
	'tool-erase': 'erase',
	'tool-draw': 'draw',
	'tool-split': 'split',
	'tool-wand': 'wand'
};

export interface KeyBinding {
	/** A chord in the grammar above, such as `"F"`, `"Esc"`, `"Alt+3"`, `"Ctrl+Shift+Z"`, `"+"`. */
	keys: string;
	action: EditorAction;
	/** Only while the brush or the eraser is (or is not) the active tool; `shape`: the draw or split tool. */
	when?: 'brush' | 'not-brush' | 'shape';
	/** The active tool takes this key itself, and only while it has a shape in progress ({@link isKey}). */
	byTool?: boolean;
	label: string;
}

/** Pointer gestures and modifiers, for the shortcut sheet beside {@link KEYMAP}. */
export const POINTER_NOTES: readonly { gesture: string; label: string }[] = [
	{ gesture: 'Alt + drag', label: 'Brush: paint over other cells (read from each pointer event)' },
	{ gesture: 'Double-click', label: 'Draw: close the cell' },
	{ gesture: 'Shift + click', label: 'Select: add to or remove from the selection' },
	{ gesture: 'Middle drag, or Space + drag', label: 'Pan' }
];

const channelKeys: KeyBinding[] = Array.from({ length: 9 }, (_, i) => ({
	keys: `Alt+${i + 1}`,
	action: `toggle-channel-${i + 1}` as EditorAction,
	label: `Show or hide channel ${i + 1}`
}));

export const KEYMAP: readonly KeyBinding[] = [
	{ keys: 'Enter', action: 'close-shape', when: 'shape', byTool: true, label: 'Draw: close the cell being drawn' },
	{ keys: 'Esc', action: 'cancel-shape', when: 'shape', byTool: true, label: 'Draw or split: cancel the shape in progress' },
	{ keys: 'Space', action: 'pan-hold', label: 'Hold and drag to pan' },
	{ keys: 'F', action: 'fit', label: 'Fit the image to the window' },
	{ keys: '1', action: 'one-to-one', label: 'Zoom to 1:1' },
	{ keys: 'H', action: 'toggle-masks', label: 'Show or hide masks' },
	{ keys: 'O', action: 'cycle-mask-mode', label: 'Cycle fill, outline, both' },
	{ keys: 'Esc', action: 'clear-selection', label: 'Clear the selection' },
	{ keys: 'Del', action: 'delete', label: 'Delete the selected cells' },
	{ keys: 'Backspace', action: 'delete', label: 'Delete the selected cells' },
	{ keys: 'M', action: 'merge', label: 'Merge the selected cells' },
	{ keys: 'Ctrl+Z', action: 'undo', label: 'Undo' },
	{ keys: 'Ctrl+Y', action: 'redo', label: 'Redo' },
	{ keys: 'Ctrl+Shift+Z', action: 'redo', label: 'Redo' },
	{ keys: 'Ctrl+S', action: 'save', label: 'Save now' },
	{ keys: 'B', action: 'tool-brush', label: 'Brush (Alt: paint over other cells)' },
	{ keys: 'E', action: 'tool-erase', label: 'Eraser' },
	{ keys: 'D', action: 'tool-draw', label: 'Draw a cell (click points or drag; Enter or double-click closes)' },
	{ keys: 'S', action: 'tool-split', label: 'Split cells along a line' },
	{ keys: 'W', action: 'tool-wand', label: 'Wand: add the region under a click' },
	{ keys: '+', action: 'grow', label: 'Grow the selected cells by one pixel' },
	{ keys: '=', action: 'grow', label: 'Grow the selected cells by one pixel' },
	{ keys: '-', action: 'shrink', label: 'Shrink the selected cells by one pixel' },
	{ keys: '[', action: 'brush-smaller', when: 'brush', label: 'Smaller brush' },
	{ keys: ']', action: 'brush-larger', when: 'brush', label: 'Larger brush' },
	{ keys: 'PgDn', action: 'next-image', when: 'brush', label: 'Next image (while brushing)' },
	{ keys: 'PgUp', action: 'prev-image', when: 'brush', label: 'Previous image (while brushing)' },
	...channelKeys
];

/** Focus is somewhere keys are text: an input, textarea, select or contenteditable element. */
export function isTypingTarget(target: EventTarget | null): boolean {
	if (!(target instanceof Element)) return false;
	if (target.closest('input, textarea, select')) return true;
	// The nearest element that says, by its attribute (jsdom has no isContentEditable).
	const editable = target.closest('[contenteditable]');
	return editable !== null && editable.getAttribute('contenteditable')?.toLowerCase() !== 'false';
}

export interface Chord {
	ctrl: boolean;
	alt: boolean;
	shift: boolean;
	/** How the key is matched. */
	kind: 'letter' | 'digit' | 'named' | 'char';
	/** The `KeyboardEvent.key` it matches (upper case for a letter, the digit for a digit). */
	key: string;
}

const NAMED: Record<string, string> = {
	Esc: 'Escape',
	Space: ' ',
	Tab: 'Tab',
	Enter: 'Enter',
	Del: 'Delete',
	Backspace: 'Backspace',
	PgUp: 'PageUp',
	PgDn: 'PageDown'
};

/** Parse a chord; throws on one the grammar does not allow (a typo in the table). */
export function parseChord(keys: string): Chord {
	const m = /^((?:(?:Ctrl|Alt|Shift)\+)*)(.+)$/.exec(keys);
	if (!m) throw new Error(`bad key chord ${JSON.stringify(keys)}`);
	const mods = m[1].split('+').filter(Boolean);
	if (new Set(mods).size !== mods.length) throw new Error(`repeated modifier in ${JSON.stringify(keys)}`);
	const name = m[2];
	const base = { ctrl: mods.includes('Ctrl'), alt: mods.includes('Alt'), shift: mods.includes('Shift') };
	if (/^[A-Z]$/.test(name)) return { ...base, kind: 'letter', key: name };
	if (/^[0-9]$/.test(name)) return { ...base, kind: 'digit', key: name };
	if (name in NAMED) return { ...base, kind: 'named', key: NAMED[name] };
	if ([...name].length === 1 && !/^[a-z]$/.test(name)) return { ...base, kind: 'char', key: name };
	throw new Error(`bad key ${JSON.stringify(name)} in ${JSON.stringify(keys)}`);
}

export function chordMatches(e: KeyboardEvent, c: Chord): boolean {
	if (e.ctrlKey !== c.ctrl || e.altKey !== c.alt || e.metaKey) return false;
	switch (c.kind) {
		case 'letter':
			return e.shiftKey === c.shift && e.key.length === 1 && e.key.toUpperCase() === c.key;
		case 'digit':
			return e.shiftKey === c.shift && e.code === `Digit${c.key}`;
		case 'named':
			return e.shiftKey === c.shift && e.key === c.key;
		case 'char':
			return e.key === c.key;
	}
}

const PARSED = new Map<string, Chord>();

function chord(keys: string): Chord {
	let c = PARSED.get(keys);
	if (!c) PARSED.set(keys, (c = parseChord(keys)));
	return c;
}

export function actionFor(e: KeyboardEvent, ctx: { tool: Tool; typing: boolean }): EditorAction | null {
	if (ctx.typing || isTypingTarget(e.target)) return null;
	const brushing = ctx.tool === 'brush' || ctx.tool === 'erase';
	for (const b of KEYMAP) {
		if (b.byTool) continue; // the tool takes it first, through isKey
		if (b.when === 'brush' && !brushing) continue;
		if (b.when === 'not-brush' && brushing) continue;
		if (chordMatches(e, chord(b.keys))) return b.action;
	}
	return null;
}

/**
 * Whether `e` is (the release of) the key of a held action such as
 * `pan-hold`, whatever the modifiers: a key-up can come with any of them.
 */
export function releases(e: KeyboardEvent, action: EditorAction): boolean {
	return KEYMAP.some((b) => {
		if (b.action !== action) return false;
		const c = chord(b.keys);
		return c.kind === 'digit' ? e.code === `Digit${c.key}` : e.key.toUpperCase() === c.key.toUpperCase();
	});
}

/** Whether `e` is a key KEYMAP binds to `action` (how a tool reads its own keys). */
export function isKey(e: KeyboardEvent, action: EditorAction): boolean {
	return KEYMAP.some((b) => b.action === action && chordMatches(e, chord(b.keys)));
}

/** The channel index (0-based) of a `toggle-channel-N` action, else null. */
export function channelOf(action: EditorAction): number | null {
	const m = /^toggle-channel-(\d+)$/.exec(action);
	return m ? Number(m[1]) - 1 : null;
}

/**
 * Every editor shortcut, in one table. Later tasks append to {@link KEYMAP};
 * the shortcut sheet reads it. Shortcuts never fire while focus is in a text
 * field.
 */
import type { Tool } from './state';

export type EditorAction =
	| 'fit'
	| 'one-to-one'
	| 'toggle-masks'
	| 'cycle-mask-mode'
	| 'clear-selection'
	| `toggle-channel-${number}`;

export interface KeyBinding {
	/** `"F"`, `"Esc"`, `"Alt+3"`: modifiers joined by `+`, then the key. */
	keys: string;
	action: EditorAction;
	/** Only while the brush is (or is not) the active tool. */
	when?: 'brush' | 'not-brush';
	label: string;
}

const channelKeys: KeyBinding[] = Array.from({ length: 9 }, (_, i) => ({
	keys: `Alt+${i + 1}`,
	action: `toggle-channel-${i + 1}` as EditorAction,
	label: `Show or hide channel ${i + 1}`
}));

export const KEYMAP: readonly KeyBinding[] = [
	{ keys: 'F', action: 'fit', label: 'Fit the image to the window' },
	{ keys: '1', action: 'one-to-one', label: 'Zoom to 1:1' },
	{ keys: 'H', action: 'toggle-masks', label: 'Show or hide masks' },
	{ keys: 'O', action: 'cycle-mask-mode', label: 'Cycle fill, outline, both' },
	{ keys: 'Esc', action: 'clear-selection', label: 'Clear the selection' },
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

interface Chord {
	ctrl: boolean;
	alt: boolean;
	shift: boolean;
	key: string;
}

function parse(keys: string): Chord {
	const parts = keys.split('+');
	const key = parts.pop()!;
	return { ctrl: parts.includes('Ctrl'), alt: parts.includes('Alt'), shift: parts.includes('Shift'), key };
}

function matches(e: KeyboardEvent, chord: Chord): boolean {
	if (e.ctrlKey !== chord.ctrl || e.altKey !== chord.alt || e.metaKey) return false;
	if (chord.key === 'Esc') return e.key === 'Escape' && e.shiftKey === chord.shift;
	if (/^[0-9]$/.test(chord.key)) {
		// The code, not the key: some layouts turn Alt+3 into another character.
		return e.code === `Digit${chord.key}` && e.shiftKey === chord.shift;
	}
	if (/^[A-Z]$/.test(chord.key)) {
		// A letter matches with or without Shift (caps lock), unless the binding names Shift.
		return e.key.toUpperCase() === chord.key && (!chord.shift || e.shiftKey);
	}
	return e.key === chord.key && e.shiftKey === chord.shift;
}

const PARSED = new Map<string, Chord>();

export function actionFor(e: KeyboardEvent, ctx: { tool: Tool; typing: boolean }): EditorAction | null {
	if (ctx.typing || isTypingTarget(e.target)) return null;
	for (const b of KEYMAP) {
		if (b.when === 'brush' && ctx.tool !== 'brush') continue;
		if (b.when === 'not-brush' && ctx.tool === 'brush') continue;
		let chord = PARSED.get(b.keys);
		if (!chord) PARSED.set(b.keys, (chord = parse(b.keys)));
		if (matches(e, chord)) return b.action;
	}
	return null;
}

/** The channel index (0-based) of a `toggle-channel-N` action, else null. */
export function channelOf(action: EditorAction): number | null {
	const m = /^toggle-channel-(\d+)$/.exec(action);
	return m ? Number(m[1]) - 1 : null;
}

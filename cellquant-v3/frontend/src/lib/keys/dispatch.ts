/**
 * App shortcut dispatch. While typing in a field only a chord with Ctrl or Alt, or an F-key,
 * can fire (Ctrl+K, Ctrl+R, F6); Shift+1 types "!" and `?` types "?".
 */
import { chordMatches, isTypingTarget, type Chord } from '$lib/editor/keys';
import { APP_BINDINGS, type AppAction } from './app-keys';
import { parseAnyChord } from './keymap';

const PARSED: { chord: Chord; action: AppAction }[] = APP_BINDINGS.map((b) => ({
	chord: parseAnyChord(b.keys),
	action: b.action
}));

function firesWhileTyping(c: Chord): boolean {
	return c.ctrl || c.alt || (c.kind === 'named' && /^F\d+$/.test(c.key));
}

export function appActionFor(e: KeyboardEvent): AppAction | null {
	const typing = isTypingTarget(e.target);
	for (const { chord, action } of PARSED) {
		if (typing && !firesWhileTyping(chord)) continue;
		if (chordMatches(e, chord)) return action;
	}
	return null;
}

/**
 * Listen on `window` keydown; on a match prevent the default and run the action. A default
 * already prevented does not stop it: the native guard prevents Ctrl+R's reload, and Ctrl+R
 * must still run the workspace's main job. Returns the remover.
 */
export function installAppKeys(run: (a: AppAction, e: KeyboardEvent) => void, win: Window = window): () => void {
	const onKey = (e: KeyboardEvent) => {
		if (e.repeat) return;
		const a = appActionFor(e);
		if (!a) return;
		e.preventDefault();
		run(a, e);
	};
	win.addEventListener('keydown', onKey);
	return () => win.removeEventListener('keydown', onKey);
}

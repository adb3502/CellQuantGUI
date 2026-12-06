/**
 * Make the webview behave like a desktop window rather than a browser page: no browser
 * context menu outside text fields, no dragging images and links out, no mouse back/forward,
 * and no reload, print, find or view-source keys. Only `preventDefault` is called, so the
 * app's own listeners (Ctrl+R runs the workspace's main job) still see every event.
 */

export const BLOCKED_CHORDS = [
	'F5',
	'Ctrl+R',
	'Ctrl+Shift+R',
	'Ctrl+P',
	'Ctrl+F',
	'Ctrl+G',
	'Ctrl+U',
	'F3',
	'F7',
	'Alt+ArrowLeft',
	'Alt+ArrowRight',
	'BrowserBack',
	'BrowserForward'
] as const;

interface Blocked {
	ctrl: boolean;
	alt: boolean;
	shift: boolean;
	key: string;
}

const BLOCKED: Blocked[] = BLOCKED_CHORDS.map((c) => {
	const parts = c.split('+');
	const key = parts.pop()!;
	return { ctrl: parts.includes('Ctrl'), alt: parts.includes('Alt'), shift: parts.includes('Shift'), key };
});

export function isBlockedKey(e: KeyboardEvent): boolean {
	const key = e.key.length === 1 ? e.key.toUpperCase() : e.key;
	return BLOCKED.some(
		(b) => b.key === key && b.ctrl === e.ctrlKey && b.alt === e.altKey && b.shift === e.shiftKey && !e.metaKey
	);
}

/** Where the browser's own context menu stays (copy and paste in text fields). */
const NATIVE_MENU = 'input, textarea, [contenteditable]:not([contenteditable="false"]), [data-native-menu]';

export function installNativeGuard(win: Window = window): () => void {
	const onContextMenu = (e: MouseEvent) => {
		const t = e.target;
		if (t instanceof Element && t.closest(NATIVE_MENU)) return;
		e.preventDefault();
	};
	const onDragStart = (e: DragEvent) => {
		const t = e.target;
		if (!(t instanceof Element)) return;
		const el = t.closest('img, a');
		if (el && el.getAttribute('draggable') !== 'true') e.preventDefault();
	};
	// Buttons 3 and 4 are the mouse's back and forward buttons.
	const onMouseNav = (e: MouseEvent) => {
		if (e.button === 3 || e.button === 4) e.preventDefault();
	};
	const onKey = (e: KeyboardEvent) => {
		if (isBlockedKey(e)) e.preventDefault();
	};
	const opts = { capture: true };
	win.addEventListener('contextmenu', onContextMenu, opts);
	win.addEventListener('dragstart', onDragStart, opts);
	win.addEventListener('auxclick', onMouseNav, opts);
	win.addEventListener('mouseup', onMouseNav, opts);
	win.addEventListener('keydown', onKey, opts);
	return () => {
		win.removeEventListener('contextmenu', onContextMenu, opts);
		win.removeEventListener('dragstart', onDragStart, opts);
		win.removeEventListener('auxclick', onMouseNav, opts);
		win.removeEventListener('mouseup', onMouseNav, opts);
		win.removeEventListener('keydown', onKey, opts);
	};
}

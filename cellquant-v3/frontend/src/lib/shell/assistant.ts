/**
 * The assistant's place in the shell (spec §16): its status, whether its right-hand panel is
 * open and how wide (remembered per login), the toggle (title bar, Ctrl+Shift+A, Window menu,
 * palette), the last parameter control the person used (for "Explain this control"), and the
 * Explain requests from controls whose notes the knowledge base does not have.
 *
 * Status is asked only once signed in (a 401 before sign-in hid the toggle in the live smoke),
 * again for every new login and whenever the panel closes (an administrator may just have
 * turned the assistant on). The toggle shows for an administrator always and for everyone
 * else only when the assistant is usable.
 */
import { derived, get, writable, type Readable } from 'svelte/store';
import { authToken, isAdmin } from '$stores/auth';
import { getAiStatus } from '$lib/ai/client';
import { askAssistant, assistantOpen, lastControl, pendingAsk } from '$lib/ai/assistant';
import type { AiStatus } from '$lib/ai/types';
import { assistantAvailable, explainRequests, type ExplainTarget } from './explain';
import { persisted } from './persist';
import { narrowWindow } from './dock-narrow';

export { assistantOpen, lastControl };

export const ASSISTANT_WIDTH = { initial: 360, min: 300, max: 560 } as const;

const isWidth = (v: unknown): v is number =>
	typeof v === 'number' && Number.isFinite(v) && v >= ASSISTANT_WIDTH.min && v <= ASSISTANT_WIDTH.max;
export const assistantWidth = persisted<number>('assistant.width', ASSISTANT_WIDTH.initial, { scope: 'login', validate: isWidth });

const status = writable<AiStatus | null>(null);
export const assistantStatus: Readable<AiStatus | null> = { subscribe: status.subscribe };

/** Whether the toggle (and so the panel) is offered to this login. */
export const assistantOffered: Readable<boolean> = derived(
	[isAdmin, status],
	([$admin, $s]) => !!$admin || !!$s?.available
);

let load: () => Promise<AiStatus> = getAiStatus;
let seq = 0;

/** Asks the engine for the assistant's status (signed in only); the newest answer wins. */
export async function refreshAssistant(): Promise<void> {
	const n = ++seq;
	if (!get(authToken)) {
		status.set(null);
		assistantAvailable.set(false);
		return;
	}
	try {
		const s = await load();
		if (n !== seq) return;
		status.set(s);
		assistantAvailable.set(!!s.available);
	} catch {
		if (n !== seq) return;
		status.set(null);
		assistantAvailable.set(false);
	}
}

function onFocusIn(e: FocusEvent) {
	const el = e.target as Element | null;
	if (!el?.closest) return;
	if (el.closest('.cq-assistant-slot, .cq-palette, [role=dialog]')) return;
	const anchor = el.closest<HTMLElement>('[data-cq-control]');
	if (anchor?.dataset.cqControl) lastControl.set(anchor.dataset.cqControl);
}

/** An Explain request for something the knowledge base has no notes on goes to the assistant. */
export function explainMessage(t: ExplainTarget): string {
	const what =
		t.kind === 'column' ? 'the results column' : t.kind === 'flag' ? 'the flag' : t.kind === 'command' ? 'the command' : 'the setting';
	return `Explain ${what} "${t.label}" and whether I should change it for my experiment.`;
}

/**
 * Starts following sign-in, panel close and Explain requests. Returns the remover.
 * `loader` replaces GET /ai/status (tests).
 */
export function watchAssistant(loader: () => Promise<AiStatus> = getAiStatus): () => void {
	load = loader;
	let lastToken: string | null | undefined;
	const offToken = authToken.subscribe((t) => {
		if (t === lastToken) return;
		lastToken = t;
		void refreshAssistant();
	});
	let wasOpen = get(assistantOpen);
	const offOpen = assistantOpen.subscribe((o) => {
		if (wasOpen && !o) void refreshAssistant();
		wasOpen = o;
	});
	const offExplain = explainRequests.subscribe((t) => {
		if (t) askAssistant(explainMessage(t), 'explain');
	});
	// A question asked from elsewhere (Explain, the palette, the Setup helper) shows the
	// panel even in a narrow window.
	const offAsk = pendingAsk.subscribe((q) => {
		if (q) openedWhileNarrow.set(true);
	});
	let wasNarrow = get(narrowWindow);
	const offNarrow = narrowWindow.subscribe((n) => {
		if (n !== wasNarrow) openedWhileNarrow.set(false);
		wasNarrow = n;
	});
	if (typeof document !== 'undefined') document.addEventListener('focusin', onFocusIn);
	return () => {
		offToken();
		offOpen();
		offExplain();
		offAsk();
		offNarrow();
		if (typeof document !== 'undefined') document.removeEventListener('focusin', onFocusIn);
		load = getAiStatus;
	};
}

/**
 * The element focus goes back to when the panel closes: where the person was before they
 * moved into the panel (never the panel itself).
 */
let returnFocus: HTMLElement | null = null;

/** Where focus was before an explicit open, so closing can put it back. */
export function noteReturnFocus(): void {
	const a = typeof document !== 'undefined' ? (document.activeElement as HTMLElement | null) : null;
	returnFocus = a && !a.closest('.cq-assistant-slot') && a !== document.body ? a : null;
}

export function takeReturnFocus(): HTMLElement | null {
	const r = returnFocus;
	returnFocus = null;
	return r && r.isConnected ? r : null;
}

/**
 * Below 1100 px the panel collapses with the side docks (spec §8.1) unless the person opened
 * it since the window became narrow.
 */
const openedWhileNarrow = writable(false);

/** Whether the panel is on screen now. */
export const assistantShown: Readable<boolean> = derived(
	[assistantOpen, assistantOffered, narrowWindow, openedWhileNarrow],
	([$open, $offered, $narrow, $opened]) => $offered && $open && (!$narrow || $opened)
);

/** The toggle: hides a shown panel, otherwise shows it (also in a narrow window). */
export function toggleAssistant(explicit = true): void {
	if (get(assistantShown)) {
		setAssistantOpen(false);
	} else {
		openedWhileNarrow.set(get(narrowWindow));
		setAssistantOpen(true, explicit);
	}
}

/** A request from the person to focus the panel's input once it is shown (explicit opens only). */
export const focusAssistantInput = writable(0);

/**
 * Open or close the panel. `explicit` (the toggle, Ctrl+Shift+A, the palette) moves focus
 * into the panel; anything else (a restored layout, Explain) never takes focus.
 */
export function setAssistantOpen(open: boolean, explicit = false): void {
	if (!get(assistantOffered)) return;
	if (open) {
		if (explicit) {
			noteReturnFocus();
			focusAssistantInput.update((n) => n + 1);
		}
		assistantOpen.set(true);
	} else {
		assistantOpen.set(false);
	}
}

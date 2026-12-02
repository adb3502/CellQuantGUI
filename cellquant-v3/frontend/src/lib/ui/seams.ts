/**
 * Integration seam: what the lib/ui components consume from plan Tasks 2 and 5, which were built
 * in parallel. Components import these names from here and nowhere else.
 *
 * AT INTEGRATION, replace this whole file with:
 *
 *   export { keysFor, chordParts, type Scope } from '$lib/keys/keymap';
 *   export { type ExplainTarget, assistantAvailable, explainRequests, requestExplain } from '$lib/shell/explain';
 *   export { persisted } from '$lib/shell/persist';
 *
 * The stand-ins below follow the plan's signatures for those modules (plan Tasks 2 and 5) and do
 * just enough for the components and their tests:
 * - keysFor reads the editor KEYMAP for scope 'editor'; app bindings (Task 2) are not known yet.
 * - persisted keeps a value in localStorage under 'cq.v1.{key}' (no per-login scope, no debounce).
 */
import { derived, get, writable, type Readable, type Writable } from 'svelte/store';
import { KEYMAP } from '$lib/editor/keys';

// ── Task 2: lib/keys/keymap.ts ─────────────────────────────────────

export type Scope = 'app' | 'editor';

/** Every chord bound to an action, in table order. */
export function keysFor(action: string, scope: Scope = 'app'): string[] {
	if (scope !== 'editor') return [];
	return KEYMAP.filter((b) => b.action === action).map((b) => b.keys);
}

/** 'Ctrl+Shift+Z' -> ['Ctrl', 'Shift', 'Z']; 'Ctrl++' -> ['Ctrl', '+']; '+' -> ['+']. */
export function chordParts(keys: string): string[] {
	const m = /^((?:(?:Ctrl|Alt|Shift)\+)*)(.+)$/.exec(keys);
	if (!m) return [keys];
	return [...m[1].split('+').filter(Boolean), m[2]];
}

// ── Task 2: lib/shell/explain.ts ───────────────────────────────────

export interface ExplainTarget {
	kind: 'parameter' | 'column' | 'flag' | 'result' | 'error' | 'command';
	id: string;
	label: string;
	value?: unknown;
	context?: Record<string, unknown>;
}

/** False until Phase 5 ships the assistant. */
export const assistantAvailable: Writable<boolean> = writable(false);

const requests = writable<ExplainTarget | null>(null);
export const explainRequests: Readable<ExplainTarget | null> = derived(requests, (r) => r);

/** Delivers to the assistant slot when it is available; a no-op otherwise. */
export function requestExplain(t: ExplainTarget): void {
	if (get(assistantAvailable)) requests.set(t);
}

// ── Task 5: lib/shell/persist.ts ───────────────────────────────────

export function persisted<T>(
	key: string,
	initial: T,
	opts?: { scope?: 'login' | 'user'; validate?: (v: unknown) => v is T }
): Writable<T> & { reset(): void } {
	const storageKey = `cq.v1.${key}`;
	let start = initial;
	try {
		const raw = localStorage.getItem(storageKey);
		if (raw !== null) {
			const v: unknown = JSON.parse(raw);
			if (!opts?.validate || opts.validate(v)) start = v as T;
		}
	} catch {
		// unreadable storage or malformed JSON: start from the initial value
	}
	const store = writable<T>(start);
	const save = (v: T) => {
		try {
			localStorage.setItem(storageKey, JSON.stringify(v));
		} catch {
			// full or blocked storage: the value lives in memory only
		}
	};
	return {
		subscribe: store.subscribe,
		set: (v) => {
			store.set(v);
			save(v);
		},
		update: (fn) => {
			store.update((v) => {
				const next = fn(v);
				save(next);
				return next;
			});
		},
		reset: () => {
			store.set(initial);
			try {
				localStorage.removeItem(storageKey);
			} catch {
				// ignore
			}
		}
	};
}

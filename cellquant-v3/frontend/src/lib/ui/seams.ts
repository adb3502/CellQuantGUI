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
 * `persisted` already comes from the real lib/shell/persist.ts. The other names are stand-ins
 * following the plan's Task 2 signatures, doing just enough for the components and their tests:
 * keysFor reads the editor KEYMAP for scope 'editor'; app bindings (Task 2) are not known yet.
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

// ── Task 5: lib/shell/persist.ts (built) ───────────────────────────

export { persisted } from '$lib/shell/persist';

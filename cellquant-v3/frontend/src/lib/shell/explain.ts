/**
 * The Explain contract (spec §16), reserved for the Phase 5 assistant. Nothing shows and
 * nothing happens until `assistantAvailable` becomes true.
 */
import { derived, get, writable, type Readable, type Writable } from 'svelte/store';

export interface ExplainTarget {
	kind: 'parameter' | 'column' | 'flag' | 'result' | 'error' | 'command';
	/** Parameters: `{workspace}.{param}` (e.g. `segment.flow_threshold`); columns: the column name. */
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

/** Opens the Explain popover of the control with this id ("Explain this control"). */
export const explainOpenFor: Writable<string | null> = writable(null);

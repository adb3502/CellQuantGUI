/**
 * What the lib/ui components consume from the shell (plan Tasks 2 and 5). Components import
 * these names from here so the primitives stay decoupled from where the shell keeps them.
 */
export { keysFor, chordParts, type Scope } from '$lib/keys/keymap';
export { type ExplainTarget, assistantAvailable, explainRequests, requestExplain } from '$lib/shell/explain';
export { persisted } from '$lib/shell/persist';

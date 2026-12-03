/**
 * State restore after sign-in (spec §10): reopen the last experiment and return to the last
 * workspace, per login. Panel sizes restore by themselves (persisted per login).
 */
import { get, type Writable } from 'svelte/store';
import { persisted } from './persist';
import { recents } from './recents';
import { WORKSPACES, type WorkspaceId } from './workspaces';

const isWorkspace = (v: unknown): v is WorkspaceId | null => v === null || WORKSPACES.some((w) => w.id === v);
const isBool = (v: unknown): v is boolean => typeof v === 'boolean';
const isPath = (v: unknown): v is string | null => v === null || typeof v === 'string';

export const lastWorkspace: Writable<WorkspaceId | null> = persisted<WorkspaceId | null>('lastWorkspace', null, { scope: 'login', validate: isWorkspace });
export const reopenLast: Writable<boolean> = persisted<boolean>('reopenLast', true, { scope: 'login', validate: isBool });
export const fijiPath: Writable<string | null> = persisted<string | null>('fijiPath', null, { scope: 'login', validate: isPath });

/** The Phase 2 editor's key. */
export const LEGACY_FIJI_KEY = 'cq.fijiPath';

/**
 * The Phase 2 EditorToolbar still reads localStorage['cq.fijiPath'] (the editor is not
 * changed in this branch), so the old key is copied, not removed, until it reads fijiPath.
 * INTEGRATION (editor merge): switch EditorToolbar to `fijiPath` and set this to true.
 */
export const REMOVE_LEGACY_FIJI_KEY = false;

/** Once: copies localStorage['cq.fijiPath'] into this login's fijiPath (and removes it once the editor reads fijiPath). */
export function migrateFijiPath(removeLegacy: boolean = REMOVE_LEGACY_FIJI_KEY): void {
	let old: string | null = null;
	try {
		old = localStorage.getItem(LEGACY_FIJI_KEY);
	} catch {
		return;
	}
	if (old === null) return;
	if (get(fijiPath) === null && old.trim()) fijiPath.set(old);
	if (!removeLegacy) return;
	try {
		localStorage.removeItem(LEGACY_FIJI_KEY);
	} catch {
		/* storage refused: the next sign-in tries again */
	}
}

export type ScanOutcome = 'ok' | 'missing' | 'failed';

export interface RestoreDeps {
	scan(path: string): Promise<ScanOutcome>;
	goto(href: string): Promise<unknown> | unknown;
	isAdmin: boolean;
	notify(message: string): void;
}

/** Remember the workspace on every navigation (only real workspaces). */
export function noteWorkspace(id: WorkspaceId | null): void {
	if (id) lastWorkspace.set(id);
}

export async function restoreAfterSignIn(deps: RestoreDeps): Promise<'reopened' | 'setup'> {
	const last = get(recents)[0];
	if (!get(reopenLast) || !last) {
		await deps.goto('/experiment');
		return 'setup';
	}
	const outcome = await deps.scan(last.path);
	if (outcome === 'missing') {
		deps.notify(`${last.name} was moved or deleted`);
		await deps.goto('/experiment');
		return 'setup';
	}
	if (outcome === 'failed') {
		await deps.goto('/experiment'); // the scan already showed its error there
		return 'setup';
	}
	const ws = WORKSPACES.find((w) => w.id === get(lastWorkspace));
	const href = ws && (!ws.adminOnly || deps.isAdmin) ? ws.href : '/experiment';
	await deps.goto(href);
	return 'reopened';
}

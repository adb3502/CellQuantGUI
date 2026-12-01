/**
 * Leaving the current person's session: Switch user, Sign out, and closing
 * the app all release the open experiment's lock the same way.
 */

import { get } from 'svelte/store';
import { apiErrorMessage, closeExperiment, logout } from '$api/client';
import { clearAuth, forgetSavedLogin, CredentialClearError } from '$stores/auth';
import { sessionId } from '$stores/session';

/** Release the open experiment's lock, if any. Errors propagate (409: tasks still running). */
export async function releaseCurrentExperiment(): Promise<void> {
	const id = get(sessionId);
	if (id) await closeExperiment(id);
}

export type SignOutResult = { ok: true } | { ok: false; message: string };

/**
 * Release the experiment, forget any remembered login (confirmed), then sign out.
 * Refuses (with the server's message) while the experiment still has tasks
 * running: signing out must not strand a running analysis. An engine that
 * cannot be reached does not stop the person from signing out.
 */
export async function signOut(): Promise<SignOutResult> {
	try {
		await releaseCurrentExperiment();
	} catch (e) {
		if ((e as { status?: number } | null)?.status === 409) {
			return { ok: false, message: apiErrorMessage(e, 'Tasks are still running.') };
		}
	}
	// Only go on once the saved login is confirmed gone: otherwise the reload
	// would sign the previous person straight back in. Stay put and say so.
	try {
		await forgetSavedLogin();
	} catch (e) {
		if (e instanceof CredentialClearError) return { ok: false, message: e.message };
		throw e;
	}
	try {
		await logout();
	} catch {
		// the token dies with this run (or its expiry) either way
	}
	sessionId.set(null);
	await clearAuth().catch(() => {}); // the credential was just confirmed gone
	return { ok: true };
}

/**
 * Show the sign-in page with everything the previous person had open wiped
 * from memory (stores, caches). A full page load is the reliable way; it keeps
 * the app and the engine running.
 */
export function reloadAtLogin(): void {
	window.location.assign('/login');
}

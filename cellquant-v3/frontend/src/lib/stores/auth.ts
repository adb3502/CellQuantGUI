/**
 * Who is signed in.
 *
 * Several people share one Windows account, and the webview's storage belongs
 * to that account, so the token is kept in memory only. The one exception is
 * "Stay signed in": then it is also saved in the Windows Credential Manager
 * (through the desktop shell), which survives closing the app.
 */

import { invoke } from '@tauri-apps/api/core';
import { writable, derived } from 'svelte/store';
import { isDesktop } from '$api/base';

export interface AuthUser {
	id: number;
	username: string;
	email: string;
	role: string;
	is_active: boolean;
}

/** Older builds kept the token here; it must never be trusted or left behind. */
export const LEGACY_TOKEN_KEY = 'cellquant_token';

// Individual stores — use as $authToken, $authUser
export const authToken = writable<string | null>(null);

export const authUser = writable<AuthUser | null>(null);

export const isAdmin = derived(authUser, ($u) => $u?.role === 'admin');
export const isLoggedIn = derived(authToken, ($t) => $t !== null);

/**
 * Sign in with `t`. With `remember` the token is also saved for this Windows
 * account; resolves to whether that happened (never in browser dev, where there
 * is no credential store). A failed save still leaves the person signed in for
 * this run.
 */
export async function setToken(
	t: string,
	opts: { remember?: boolean; username?: string } = {}
): Promise<boolean> {
	authToken.set(t);
	if (!opts.remember || !isDesktop()) return false;
	try {
		await invoke('cred_save', { token: t, username: opts.username ?? '' });
		return true;
	} catch {
		return false;
	}
}

/** Sign out and forget any remembered login, whether or not there was one. */
export async function clearAuth(): Promise<void> {
	authToken.set(null);
	authUser.set(null);
	if (!isDesktop()) return;
	try {
		await invoke('cred_clear');
	} catch {
		// Signed out in memory regardless; a store that cannot be cleared
		// holds nothing the next person can use without the engine accepting it.
	}
}

type Remembered = { token: string; username: string } | null;

/**
 * Startup, once the engine is Ready. Drops any token left in `localStorage` by
 * older builds, then signs in from the remembered login if there is one and
 * `validate` (a call that needs a valid token) accepts it. A login the engine
 * rejects is forgotten; one that could not be checked (engine trouble) is kept
 * for next time but not used.
 */
export async function restoreSession(validate: () => Promise<AuthUser>): Promise<void> {
	try {
		localStorage.removeItem(LEGACY_TOKEN_KEY);
	} catch {
		// storage blocked: nothing to remove
	}
	if (!isDesktop()) return;

	let saved: Remembered = null;
	try {
		saved = await invoke<Remembered>('cred_load');
	} catch {
		return;
	}
	if (!saved?.token) return;

	authToken.set(saved.token);
	try {
		authUser.set(await validate());
	} catch (e) {
		const status = (e as { status?: number } | null)?.status;
		if (status === 401) {
			await clearAuth();
		} else {
			authToken.set(null);
		}
	}
}

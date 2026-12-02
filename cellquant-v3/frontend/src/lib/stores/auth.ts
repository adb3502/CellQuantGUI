/**
 * Who is signed in.
 *
 * Several people share one Windows account, and the webview's storage belongs
 * to that account, so the token is kept in memory only. The one exception is
 * "Stay signed in": then it is also saved in the Windows Credential Manager
 * (through the desktop shell), which survives closing the app.
 *
 * Browser (web) mode has no shared Windows account: the token is also kept in
 * `sessionStorage` so a page reload does not sign the person out. It is per
 * tab and gone when the tab closes.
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

/** Browser mode only: this tab's token, so a reload keeps the person signed in. */
export const BROWSER_TOKEN_KEY = 'cellquant_session_token';

function browserTokenStore(t: string | null): void {
	try {
		if (t) sessionStorage.setItem(BROWSER_TOKEN_KEY, t);
		else sessionStorage.removeItem(BROWSER_TOKEN_KEY);
	} catch {
		// storage blocked: the token stays in memory for this page load
	}
}

// Individual stores — use as $authToken, $authUser
export const authToken = writable<string | null>(null);

export const authUser = writable<AuthUser | null>(null);

export const isAdmin = derived(authUser, ($u) => $u?.role === 'admin');
export const isLoggedIn = derived(authToken, ($t) => $t !== null);

/** Shown when the saved sign-in could not be removed from the Windows account. */
export class CredentialClearError extends Error {
	constructor() {
		super('Could not remove the saved sign-in from this Windows account. Try again.');
		this.name = 'CredentialClearError';
	}
}

/**
 * Set for the rest of this window's life when a saved login could not be
 * removed, so the reload that follows Switch user does not sign the previous
 * person straight back in. Not a secret; web storage is fine for it.
 */
export const SIGNED_OUT_MARKER = 'cellquant_signed_out';

function setMarker(on: boolean): void {
	try {
		if (on) sessionStorage.setItem(SIGNED_OUT_MARKER, '1');
		else sessionStorage.removeItem(SIGNED_OUT_MARKER);
	} catch {
		// storage blocked: the failure is still reported to the caller
	}
}

type Remembered = { token: string; username: string } | null;

/**
 * Remove the saved login. Throws {@link CredentialClearError} only when a read
 * positively finds a login still stored (a delete that errors is fine if the
 * read then finds nothing). A store that cannot be read at all does not throw:
 * it cannot sign anyone in, so it must not lock people out. Browser dev has no
 * store: nothing to do.
 */
export async function forgetSavedLogin(): Promise<void> {
	if (!isDesktop()) return;
	try {
		await invoke('cred_clear');
	} catch {
		// judged by the read below
	}
	let left: Remembered = null;
	try {
		left = await invoke<Remembered>('cred_load');
	} catch {
		// Unreadable store: nothing can be auto-signed-in from it, so do not
		// block the person; keep the marker so a store that comes back is not used.
		setMarker(true);
		return;
	}
	if (left?.token) {
		setMarker(true);
		throw new CredentialClearError();
	}
	setMarker(false);
}

/**
 * Sign in with `t`, superseding whatever login is stored for this Windows
 * account. With `remember` the token replaces it; without, it is removed (and
 * verified gone), so a leftover login cannot sign the earlier person in at the
 * next launch. Resolves to whether the token was remembered (never in browser
 * dev). Rejects with {@link CredentialClearError}, leaving the person signed
 * out, if an old login could not be removed.
 */
export async function setToken(
	t: string,
	opts: { remember?: boolean; username?: string } = {}
): Promise<boolean> {
	if (!isDesktop()) {
		authToken.set(t);
		browserTokenStore(t);
		return false;
	}
	let saved = false;
	if (opts.remember) {
		try {
			await invoke('cred_save', { token: t, username: opts.username ?? '' });
			saved = true;
			setMarker(false);
		} catch {
			// fall through: an unsaved request must not leave the old login behind
		}
	}
	if (!saved) await forgetSavedLogin();
	authToken.set(t);
	return saved;
}

/** Sign out in memory, then forget any saved login (see {@link forgetSavedLogin}). */
export async function clearAuth(): Promise<void> {
	authToken.set(null);
	authUser.set(null);
	browserTokenStore(null);
	await forgetSavedLogin();
}


/**
 * Startup, once the engine is Ready. Drops any token left in `localStorage` by
 * older builds, then signs in from the remembered login (desktop) or this tab's token (browser) if there is one and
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
	if (!isDesktop()) {
		let t: string | null = null;
		try {
			t = sessionStorage.getItem(BROWSER_TOKEN_KEY);
		} catch {
			// treated as signed out
		}
		if (!t) return;
		authToken.set(t);
		try {
			authUser.set(await validate());
		} catch (e) {
			authToken.set(null);
			if ((e as { status?: number } | null)?.status === 401) browserTokenStore(null);
		}
		return;
	}

	// A sign-out earlier in this window could not remove the saved login: do
	// not use it, and try again to remove it.
	let markerSet = false;
	try {
		markerSet = sessionStorage.getItem(SIGNED_OUT_MARKER) !== null;
	} catch {
		// treated as not set
	}
	if (markerSet) {
		await forgetSavedLogin().catch(() => {});
		return;
	}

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
			await clearAuth().catch(() => {});
		} else {
			authToken.set(null);
		}
	}
}

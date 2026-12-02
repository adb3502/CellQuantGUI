import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: invokeMock }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));

import {
	authToken,
	authUser,
	clearAuth,
	forgetSavedLogin,
	restoreSession,
	setToken,
	CredentialClearError,
	LEGACY_TOKEN_KEY,
	BROWSER_TOKEN_KEY,
	SIGNED_OUT_MARKER
} from './auth';

const profile = { id: 1, username: 'ana', email: 'a@b.c', role: 'user', is_active: true };

function inDesktop(on: boolean) {
	const w = window as unknown as Record<string, unknown>;
	if (on) w.__TAURI_INTERNALS__ = {};
	else delete w.__TAURI_INTERNALS__;
}

/** A fake credential store behind the Tauri commands; `failClear` makes cred_clear reject and leave it. */
function fakeStore(initial: { token: string; username: string } | null, opts: { failClear?: boolean; failLoad?: boolean } = {}) {
	const state = { saved: initial };
	invokeMock.mockImplementation(async (cmd: string, args?: { token: string; username: string }) => {
		if (cmd === 'cred_save') state.saved = { token: args!.token, username: args!.username };
		else if (cmd === 'cred_clear') {
			if (opts.failClear) throw 'locked';
			state.saved = null;
		} else if (cmd === 'cred_load') {
			if (opts.failLoad) throw 'unreadable';
			return state.saved;
		}
		return undefined;
	});
	return state;
}

beforeEach(() => {
	invokeMock.mockReset();
	invokeMock.mockResolvedValue(undefined);
	localStorage.clear();
	sessionStorage.clear();
	authToken.set(null);
	authUser.set(null);
	inDesktop(true);
});

afterEach(() => inDesktop(false));

describe('setToken', () => {
	it('keeps the token in memory only, unless asked to remember', async () => {
		await setToken('t', { remember: false, username: 'a' });
		expect(get(authToken)).toBe('t');
		expect(localStorage.length).toBe(0);
		expect(sessionStorage.length).toBe(0);
		expect(invokeMock).not.toHaveBeenCalledWith('cred_save', expect.anything());
	});

	it('remember saves to the credential store, and still not to web storage', async () => {
		await expect(setToken('t', { remember: true, username: 'ana' })).resolves.toBe(true);
		expect(invokeMock).toHaveBeenCalledWith('cred_save', { token: 't', username: 'ana' });
		expect(localStorage.length).toBe(0);
		expect(sessionStorage.length).toBe(0);
	});

	it('stays signed in for this run when the credential store refuses', async () => {
		invokeMock.mockRejectedValueOnce('store unavailable');
		await expect(setToken('t', { remember: true, username: 'ana' })).resolves.toBe(false);
		expect(get(authToken)).toBe('t');
	});

	it('has no credential store in browser dev', async () => {
		inDesktop(false);
		await expect(setToken('t', { remember: true, username: 'ana' })).resolves.toBe(false);
		expect(get(authToken)).toBe('t');
		expect(invokeMock).not.toHaveBeenCalled();
	});
});

describe('a sign-in supersedes whatever is stored', () => {
	it('without remember, removes an existing credential and verifies it is gone', async () => {
		const store = fakeStore({ token: 'A-old', username: 'a' });
		await setToken('B', { remember: false, username: 'b' });
		expect(store.saved).toBeNull();
		expect(invokeMock).toHaveBeenCalledWith('cred_clear');
		expect(invokeMock).toHaveBeenCalledWith('cred_load');
		expect(invokeMock).not.toHaveBeenCalledWith('cred_save', expect.anything());
	});

	it('with remember, overwrites the stored credential', async () => {
		const store = fakeStore({ token: 'A-old', username: 'a' });
		await expect(setToken('B', { remember: true, username: 'b' })).resolves.toBe(true);
		expect(store.saved).toEqual({ token: 'B', username: 'b' });
	});

	it('without remember, fails the sign-in when the old credential cannot be removed', async () => {
		fakeStore({ token: 'A-old', username: 'a' }, { failClear: true });
		await expect(setToken('B', { remember: false, username: 'b' })).rejects.toBeInstanceOf(CredentialClearError);
	});

	it('is fine when the delete errors but the credential is in fact gone', async () => {
		fakeStore(null, { failClear: true });
		await expect(setToken('B', { remember: false, username: 'b' })).resolves.toBe(false);
	});

	it('remember that cannot be saved removes the old credential rather than leaving it', async () => {
		const store = fakeStore({ token: 'A-old', username: 'a' });
		const base = invokeMock.getMockImplementation()!;
		invokeMock.mockImplementation(async (cmd: string, a?: never) => {
			if (cmd === 'cred_save') throw 'full';
			return base(cmd, a);
		});
		await expect(setToken('B', { remember: true, username: 'b' })).resolves.toBe(false);
		expect(store.saved).toBeNull();
	});
});

describe('credential store unavailable', () => {
	it('a non-remembered sign-in still succeeds, memory-only', async () => {
		fakeStore(null, { failClear: true, failLoad: true });
		await expect(setToken('B', { remember: false, username: 'b' })).resolves.toBe(false);
		expect(get(authToken)).toBe('B');
	});

	it('a remembered sign-in succeeds for this run and reports it was not remembered', async () => {
		invokeMock.mockRejectedValue('no store');
		await expect(setToken('B', { remember: true, username: 'b' })).resolves.toBe(false);
		expect(get(authToken)).toBe('B');
	});

	it('startup shows the sign-in form quietly', async () => {
		invokeMock.mockRejectedValue('no store');
		const validate = vi.fn();
		await expect(restoreSession(validate)).resolves.toBeUndefined();
		expect(validate).not.toHaveBeenCalled();
		expect(get(authToken)).toBeNull();
	});

	it('clearAuth signs out in memory without error', async () => {
		authToken.set('t');
		fakeStore(null, { failClear: true, failLoad: true });
		await expect(clearAuth()).resolves.toBeUndefined();
		expect(get(authToken)).toBeNull();
	});
});

describe('forgetSavedLogin', () => {
	it('throws and leaves a signed-out marker when the credential is still there', async () => {
		fakeStore({ token: 'A', username: 'a' }, { failClear: true });
		await expect(forgetSavedLogin()).rejects.toBeInstanceOf(CredentialClearError);
		expect(sessionStorage.getItem(SIGNED_OUT_MARKER)).toBe('1');
	});

	it('does not throw when the store cannot be read at all, but keeps the marker', async () => {
		fakeStore(null, { failClear: true, failLoad: true });
		await expect(forgetSavedLogin()).resolves.toBeUndefined();
		expect(sessionStorage.getItem(SIGNED_OUT_MARKER)).toBe('1');
	});

	it('succeeds quietly once the credential is gone, and drops the marker', async () => {
		sessionStorage.setItem(SIGNED_OUT_MARKER, '1');
		fakeStore({ token: 'A', username: 'a' });
		await forgetSavedLogin();
		expect(sessionStorage.getItem(SIGNED_OUT_MARKER)).toBeNull();
	});
});

describe('clearAuth', () => {
	it('always clears the credential, even if nothing was remembered', async () => {
		await setToken('t', { remember: false, username: 'a' });
		await clearAuth();
		expect(invokeMock).toHaveBeenCalledWith('cred_clear');
		expect(get(authToken)).toBeNull();
		expect(get(authUser)).toBeNull();
	});

	it('signs out in memory even when the credential store fails, and reports it', async () => {
		authToken.set('t');
		fakeStore({ token: 't', username: 'a' }, { failClear: true });
		await expect(clearAuth()).rejects.toBeInstanceOf(CredentialClearError);
		expect(get(authToken)).toBeNull();
	});
});

describe('restoreSession', () => {
	it('removes a legacy localStorage token and does not trust it', async () => {
		localStorage.setItem(LEGACY_TOKEN_KEY, 'old');
		invokeMock.mockResolvedValue(null);
		await restoreSession(vi.fn());
		expect(localStorage.getItem(LEGACY_TOKEN_KEY)).toBeNull();
		expect(get(authToken)).toBeNull();
	});

	it('signs in from a remembered credential the engine accepts', async () => {
		invokeMock.mockResolvedValue({ token: 'saved', username: 'ana' });
		const validate = vi.fn().mockImplementation(async () => {
			expect(get(authToken)).toBe('saved'); // the check is made with the stored token
			return profile;
		});
		await restoreSession(validate);
		expect(get(authToken)).toBe('saved');
		expect(get(authUser)).toEqual(profile);
	});

	it('clears a credential the engine rejects and stays signed out', async () => {
		invokeMock.mockImplementation(async (cmd: string) =>
			cmd === 'cred_load' ? { token: 'stale', username: 'ana' } : undefined
		);
		await restoreSession(vi.fn().mockRejectedValue({ status: 401 }));
		expect(invokeMock).toHaveBeenCalledWith('cred_clear');
		expect(get(authToken)).toBeNull();
		expect(get(authUser)).toBeNull();
	});

	it('keeps the credential when the engine could not be asked (not a rejection)', async () => {
		invokeMock.mockImplementation(async (cmd: string) =>
			cmd === 'cred_load' ? { token: 'saved', username: 'ana' } : undefined
		);
		await restoreSession(vi.fn().mockRejectedValue({ status: 503 }));
		expect(invokeMock).not.toHaveBeenCalledWith('cred_clear');
		expect(get(authToken)).toBeNull();
	});

	it('skips auto sign-in after a failed sign-out, even though the credential is still stored', async () => {
		sessionStorage.setItem(SIGNED_OUT_MARKER, '1');
		fakeStore({ token: 'A', username: 'a' }, { failClear: true });
		const validate = vi.fn();
		await restoreSession(validate);
		expect(validate).not.toHaveBeenCalled();
		expect(get(authToken)).toBeNull();
	});

	it('a rejected credential that also cannot be cleared still leaves the person signed out', async () => {
		fakeStore({ token: 'stale', username: 'a' }, { failClear: true });
		await restoreSession(vi.fn().mockRejectedValue({ status: 401 }));
		expect(get(authToken)).toBeNull();
	});

	it('browser mode: a reload restores this tab token and validates it', async () => {
		inDesktop(false);
		await setToken('tab-token');
		expect(sessionStorage.getItem(BROWSER_TOKEN_KEY)).toBe('tab-token');
		authToken.set(null); // a reload empties memory only
		const validate = vi.fn().mockResolvedValue(profile);
		await restoreSession(validate);
		expect(get(authToken)).toBe('tab-token');
		expect(get(authUser)).toEqual(profile);
		expect(localStorage.length).toBe(0);
		expect(invokeMock).not.toHaveBeenCalled();
	});

	it('browser mode: a rejected tab token is dropped', async () => {
		inDesktop(false);
		sessionStorage.setItem(BROWSER_TOKEN_KEY, 'stale');
		await restoreSession(vi.fn().mockRejectedValue({ status: 401 }));
		expect(get(authToken)).toBeNull();
		expect(sessionStorage.getItem(BROWSER_TOKEN_KEY)).toBeNull();
	});

	it('browser mode: sign-out forgets the tab token', async () => {
		inDesktop(false);
		await setToken('tab-token');
		await clearAuth();
		expect(sessionStorage.getItem(BROWSER_TOKEN_KEY)).toBeNull();
	});

	it('desktop never writes the token to web storage', async () => {
		await setToken('t', { remember: true, username: 'a' });
		expect(sessionStorage.getItem(BROWSER_TOKEN_KEY)).toBeNull();
	});

	it('does nothing in browser dev beyond removing the legacy token', async () => {
		inDesktop(false);
		localStorage.setItem(LEGACY_TOKEN_KEY, 'old');
		await restoreSession(vi.fn());
		expect(localStorage.getItem(LEGACY_TOKEN_KEY)).toBeNull();
		expect(invokeMock).not.toHaveBeenCalled();
		expect(get(authToken)).toBeNull();
	});
});

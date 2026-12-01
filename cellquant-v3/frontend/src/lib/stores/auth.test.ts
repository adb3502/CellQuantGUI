import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: invokeMock }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));

import { authToken, authUser, clearAuth, restoreSession, setToken, LEGACY_TOKEN_KEY } from './auth';

const profile = { id: 1, username: 'ana', email: 'a@b.c', role: 'user', is_active: true };

function inDesktop(on: boolean) {
	const w = window as unknown as Record<string, unknown>;
	if (on) w.__TAURI_INTERNALS__ = {};
	else delete w.__TAURI_INTERNALS__;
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

describe('clearAuth', () => {
	it('always clears the credential, even if nothing was remembered', async () => {
		await setToken('t', { remember: false, username: 'a' });
		await clearAuth();
		expect(invokeMock).toHaveBeenCalledWith('cred_clear');
		expect(get(authToken)).toBeNull();
		expect(get(authUser)).toBeNull();
	});

	it('signs out in memory even when the credential store fails', async () => {
		authToken.set('t');
		invokeMock.mockRejectedValueOnce('boom');
		await clearAuth();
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

	it('does nothing in browser dev beyond removing the legacy token', async () => {
		inDesktop(false);
		localStorage.setItem(LEGACY_TOKEN_KEY, 'old');
		await restoreSession(vi.fn());
		expect(localStorage.getItem(LEGACY_TOKEN_KEY)).toBeNull();
		expect(invokeMock).not.toHaveBeenCalled();
		expect(get(authToken)).toBeNull();
	});
});

import { beforeEach, describe, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';

const { client } = vi.hoisted(() => ({
	client: { closeExperiment: vi.fn(), logout: vi.fn() }
}));
vi.mock('$api/client', async () => {
	const real = await vi.importActual<typeof import('$api/client')>('$api/client');
	return { ...real, closeExperiment: client.closeExperiment, logout: client.logout };
});
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn().mockResolvedValue(undefined) }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));

import { ApiError } from '$api/client';
import { authToken, authUser } from '$stores/auth';
import { sessionId } from '$stores/session';
import { signOut } from './signout';

beforeEach(() => {
	client.closeExperiment.mockReset().mockResolvedValue(undefined);
	client.logout.mockReset().mockResolvedValue(undefined);
	authToken.set('jwt');
	authUser.set({ id: 1, username: 'ana', email: '', role: 'user', is_active: true });
	sessionId.set('sess 1');
});

describe('signOut', () => {
	it('closes the experiment, then signs out', async () => {
		expect(await signOut()).toEqual({ ok: true });
		expect(client.closeExperiment).toHaveBeenCalledWith('sess 1');
		expect(client.logout).toHaveBeenCalled();
		expect(get(authToken)).toBeNull();
		expect(get(sessionId)).toBeNull();
	});

	it('does not call close when no experiment is open', async () => {
		sessionId.set(null);
		expect((await signOut()).ok).toBe(true);
		expect(client.closeExperiment).not.toHaveBeenCalled();
	});

	it('refuses with the server message while tasks are running, staying signed in', async () => {
		client.closeExperiment.mockRejectedValue(
			new ApiError(409, JSON.stringify({ detail: 'Tasks are still running for this project.' }))
		);
		expect(await signOut()).toEqual({ ok: false, message: 'Tasks are still running for this project.' });
		expect(get(authToken)).toBe('jwt');
		expect(get(sessionId)).toBe('sess 1');
		expect(client.logout).not.toHaveBeenCalled();
	});

	it('signs out even when the engine cannot be reached', async () => {
		client.closeExperiment.mockRejectedValue(new ApiError(503, 'down'));
		client.logout.mockRejectedValue(new ApiError(503, 'down'));
		expect(await signOut()).toEqual({ ok: true });
		expect(get(authToken)).toBeNull();
	});
});

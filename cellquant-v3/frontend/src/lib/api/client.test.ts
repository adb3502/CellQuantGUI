import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: invokeMock }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));

import { setEngineForTest, type EngineInfo } from './base';
import { getMe } from './client';

const engineAt = (port: number, token = 'abc'): EngineInfo => ({
	state: 'Ready',
	base_url: `http://127.0.0.1:${port}`,
	token,
	error: null,
	log_path: ''
});

const json = (status: number, body: unknown) =>
	new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

describe('request', () => {
	const fetchMock = vi.fn();

	beforeEach(() => {
		fetchMock.mockReset();
		invokeMock.mockReset();
		vi.stubGlobal('fetch', fetchMock);
		// jsdom has no Tauri; refreshEngine only runs when the shell is present.
		(window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ = {};
		setEngineForTest(engineAt(5123));
	});

	afterEach(() => {
		delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
		vi.unstubAllGlobals();
	});

	it('sends the launch header to the current engine, with no token in the URL', async () => {
		fetchMock.mockResolvedValueOnce(json(200, { username: 'a' }));
		await getMe();
		const [url, init] = fetchMock.mock.calls[0];
		expect(url).toBe('http://127.0.0.1:5123/api/v1/auth/me');
		expect(init.headers['X-CellQuant-Launch']).toBe('abc');
	});

	it('refreshes engine info and retries once on a launch-token 401', async () => {
		fetchMock
			.mockResolvedValueOnce(json(401, { detail: 'launch token required' }))
			.mockResolvedValueOnce(json(200, { username: 'a' }));
		invokeMock.mockResolvedValueOnce(engineAt(6000, 'def'));
		await expect(getMe()).resolves.toEqual({ username: 'a' });
		expect(invokeMock).toHaveBeenCalledWith('engine_info');
		const [url, init] = fetchMock.mock.calls[1];
		expect(url).toBe('http://127.0.0.1:6000/api/v1/auth/me');
		expect(init.headers['X-CellQuant-Launch']).toBe('def');
	});

	it('does not retry a second time', async () => {
		fetchMock.mockImplementation(async () => json(401, { detail: 'launch token required' }));
		invokeMock.mockResolvedValue(engineAt(6000, 'def'));
		await expect(getMe()).rejects.toMatchObject({ status: 401 });
		expect(fetchMock).toHaveBeenCalledTimes(2);
	});

	it('leaves an ordinary 401 alone', async () => {
		fetchMock.mockResolvedValueOnce(json(401, { detail: 'Invalid token' }));
		await expect(getMe()).rejects.toMatchObject({ status: 401 });
		expect(fetchMock).toHaveBeenCalledTimes(1);
		expect(invokeMock).not.toHaveBeenCalled();
	});
});

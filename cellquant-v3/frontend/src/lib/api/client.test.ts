import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: invokeMock }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));

import { setEngineForTest, type EngineInfo } from './base';
import { authToken } from '$stores/auth';
import { get } from 'svelte/store';
import { projectAccess, setProjectAccess } from '$stores/experiment';
import { toasts } from '$stores/toast';
import {
	apiErrorMessage, ApiError, cancelTask, closeExperiment, getMe, importDb, login,
	registerUser, scanExperiment, setOutputPath, runSegmentation, EditedMasksError
} from './client';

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

describe('auth calls', () => {
	const fetchMock = vi.fn();

	beforeEach(() => {
		fetchMock.mockReset();
		vi.stubGlobal('fetch', fetchMock);
		setEngineForTest(engineAt(5123));
		authToken.set(null);
	});

	afterEach(() => {
		authToken.set(null);
		vi.unstubAllGlobals();
	});

	it('sends the bearer token from the in-memory store, never from localStorage', async () => {
		localStorage.setItem('cellquant_token', 'legacy');
		authToken.set('jwt');
		fetchMock.mockResolvedValueOnce(json(200, {}));
		await getMe();
		expect(fetchMock.mock.calls[0][1].headers.Authorization).toBe('Bearer jwt');
		localStorage.clear();
	});

	it('sends no bearer header when signed out', async () => {
		localStorage.setItem('cellquant_token', 'legacy');
		fetchMock.mockResolvedValueOnce(json(200, {}));
		await getMe();
		expect(fetchMock.mock.calls[0][1].headers.Authorization).toBeUndefined();
		localStorage.clear();
	});

	it('login passes remember through', async () => {
		fetchMock.mockImplementation(async () => json(200, { access_token: 't' }));
		await login('a', 'pw', true);
		expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ username: 'a', password: 'pw', remember: true });
		await login('a', 'pw');
		expect(JSON.parse(fetchMock.mock.calls[1][1].body).remember).toBe(false);
	});

	it('importDb posts the path and returns the counts', async () => {
		fetchMock.mockResolvedValueOnce(json(200, { users: 2, projects: 3, activity: 9 }));
		await expect(importDb('C:\old data\cellquant.db')).resolves.toMatchObject({ users: 2, projects: 3 });
		const [url, init] = fetchMock.mock.calls[0];
		expect(url).toBe('http://127.0.0.1:5123/api/v1/auth/import-db');
		expect(JSON.parse(init.body)).toEqual({ path: 'C:\old data\cellquant.db' });
	});

	it('closeExperiment posts to the session close route', async () => {
		fetchMock.mockResolvedValueOnce(json(200, {}));
		await closeExperiment('abc 1');
		const [url, init] = fetchMock.mock.calls[0];
		expect(url).toBe('http://127.0.0.1:5123/api/v1/experiments/abc%201/close');
		expect(init.method).toBe('POST');
	});

	it('apiErrorMessage shows the server detail as is', () => {
		const err = new ApiError(400, JSON.stringify({ detail: 'That file is not a CellQuant database.' }));
		expect(apiErrorMessage(err)).toBe('That file is not a CellQuant database.');
	});

	it('apiErrorMessage joins validation messages and falls back to plain text', () => {
		const v = new ApiError(422, JSON.stringify({ detail: [{ loc: ['body'], msg: 'too short' }, { msg: 'bad' }] }));
		expect(apiErrorMessage(v)).toBe('too short. bad');
		expect(apiErrorMessage(new Error('plain'))).toBe('plain');
		expect(apiErrorMessage('x', 'fallback')).toBe('fallback');
	});
});

describe('read-only and busy projects', () => {
	const fetchMock = vi.fn();

	beforeEach(() => {
		fetchMock.mockReset();
		vi.stubGlobal('fetch', fetchMock);
		setEngineForTest(engineAt(5123));
		authToken.set(null);
		toasts.set([]);
		setProjectAccess({});
	});

	afterEach(() => {
		toasts.set([]);
		vi.unstubAllGlobals();
	});

	it('turns a 423 into an ApiError carrying the server detail', async () => {
		const detail = 'Project is open read-only — in use by alice';
		fetchMock.mockResolvedValueOnce(json(423, { detail }));
		await expect(setOutputPath('s1', 'C:\out')).rejects.toMatchObject({
			name: 'ApiError',
			status: 423,
			message: detail
		});
	});

	it('turns a 409 into an ApiError carrying the server detail', async () => {
		const detail = 'Wait for running tasks to finish before changing the output folder';
		fetchMock.mockResolvedValueOnce(json(409, { detail }));
		const err = await setOutputPath('s1', 'C:\out').catch((e) => e);
		expect(err).toBeInstanceOf(ApiError);
		expect(err.status).toBe(409);
		expect(err.message).toBe(detail);
		expect(apiErrorMessage(err)).toBe(detail);
	});

	it('a segmentation refused over hand-edited masks rejects as ApiError(409) with the count, no notice', async () => {
		const edited = [{ condition: 'c1', base_name: 'A1' }];
		fetchMock.mockResolvedValueOnce(json(409, { detail: 'edited_masks', edited_count: 1, edited }));
		const err = await runSegmentation('s1', { model_type: 'cpsam' } as never).catch((e) => e);
		expect(err).toBeInstanceOf(ApiError);
		expect(err).toBeInstanceOf(EditedMasksError);
		expect(err.status).toBe(409);
		expect(err.edited_count).toBe(1);
		expect(err.edited).toEqual(edited);
		expect(get(toasts)).toEqual([]);
		fetchMock.mockResolvedValueOnce(json(200, { task_id: 't1' }));
		await expect(runSegmentation('s1', { model_type: 'cpsam', edited: 'skip' } as never)).resolves.toEqual({ task_id: 't1' });
		expect(JSON.parse(fetchMock.mock.calls[1][1].body).edited).toBe('skip');
	});

	it('shows the refusal once as a notice', async () => {
		const detail = 'That output folder is not writable';
		fetchMock.mockImplementation(async () => json(423, { detail }));
		await setOutputPath('s1', 'x').catch(() => {});
		await setOutputPath('s1', 'x').catch(() => {});
		expect(get(toasts).map((t) => t.message)).toEqual([detail]);
	});

	it('a caller that shows the error itself can opt out of the notice', async () => {
		const detail = 'That output folder is in use by alice';
		fetchMock.mockResolvedValueOnce(json(423, { detail }));
		await expect(setOutputPath('s1', 'x', { quiet: true })).rejects.toMatchObject({ status: 423, message: detail });
		expect(get(toasts)).toEqual([]);
	});

	it('sign-out, scan and admin create-user failures are not also toasted', async () => {
		fetchMock.mockResolvedValueOnce(json(409, { detail: 'Wait for running tasks to finish' }));
		await closeExperiment('s1').catch(() => {});
		fetchMock.mockResolvedValueOnce(json(409, { detail: 'Username already exists' }));
		await registerUser('a', 'a@b.c', 'pw').catch(() => {});
		fetchMock.mockResolvedValueOnce(json(423, { detail: 'Project is open read-only — in use by alice' }));
		await scanExperiment('C:\\x').catch(() => {});
		expect(get(toasts)).toEqual([]);
	});

	it('uses the body as the message when a 423 is not JSON', async () => {
		fetchMock.mockResolvedValueOnce(new Response('locked', { status: 423 }));
		await expect(setOutputPath('s1', 'x')).rejects.toMatchObject({ status: 423, message: 'locked' });
	});

	it('leaves other errors as they were: raw body, no notice', async () => {
		fetchMock.mockResolvedValueOnce(json(500, { detail: 'boom' }));
		const err = await getMe().catch((e) => e);
		expect(err.status).toBe(500);
		expect(JSON.parse(err.message)).toEqual({ detail: 'boom' });
		expect(get(toasts)).toEqual([]);
	});

	it('projectAccess follows the scan response', async () => {
		expect(get(projectAccess)).toEqual({ readOnly: false, lockedBy: null });
		fetchMock.mockResolvedValueOnce(
			json(200, { session_id: 's1', conditions: [], read_only: true, locked_by: 'alice' })
		);
		await scanExperiment('C:\data');
		expect(get(projectAccess)).toEqual({ readOnly: true, lockedBy: 'alice' });

		fetchMock.mockResolvedValueOnce(json(200, { session_id: 's1', conditions: [], read_only: true, locked_by: null }));
		await scanExperiment('C:\data');
		expect(get(projectAccess)).toEqual({ readOnly: true, lockedBy: null });

		fetchMock.mockResolvedValueOnce(json(200, { session_id: 's2', conditions: [], read_only: false, locked_by: null }));
		await scanExperiment('C:\data');
		expect(get(projectAccess)).toEqual({ readOnly: false, lockedBy: null });
	});

	it('cancelTask posts to the cancel route and reports whether it cancelled', async () => {
		fetchMock.mockResolvedValueOnce(json(200, { cancelled: true }));
		await expect(cancelTask('t1')).resolves.toBe(true);
		const [url, init] = fetchMock.mock.calls[0];
		expect(url).toBe('http://127.0.0.1:5123/api/v1/segmentation/cancel/t1');
		expect(init.method).toBe('POST');
		fetchMock.mockResolvedValueOnce(json(200, { cancelled: false }));
		await expect(cancelTask('t1')).resolves.toBe(false);
	});
});

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, tick, unmount } from 'svelte';

const { api, gotoMock, pickFileMock, invokeMock } = vi.hoisted(() => ({
	api: { login: vi.fn(), getMe: vi.fn(), getSetupStatus: vi.fn(), setupAdmin: vi.fn(), importDb: vi.fn() },
	gotoMock: vi.fn(),
	pickFileMock: vi.fn(),
	invokeMock: vi.fn()
}));
vi.mock('$api/client', async () => ({ ...(await vi.importActual<object>('$api/client')), ...api }));
vi.mock('$app/navigation', () => ({ goto: gotoMock }));
vi.mock('$lib/desktop', () => ({ pickFile: pickFileMock }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: invokeMock }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));

import { setEngineForTest, type EngineInfo } from '$api/base';
import { authToken } from '$stores/auth';
import Page from './+page.svelte';

const engine = (state: EngineInfo['state']): EngineInfo => ({ state, base_url: '', token: '', error: null, log_path: '' });
const settle = async () => {
	for (let i = 0; i < 5; i++) await tick();
	flushSync();
};

describe('login page', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;
	const find = <T extends Element>(sel: string) => target.querySelector<T>(sel)!;
	const type = (sel: string, value: string) => {
		const el = find<HTMLInputElement>(sel);
		el.value = value;
		el.dispatchEvent(new Event('input', { bubbles: true }));
	};
	const submit = () => find('form').dispatchEvent(new Event('submit', { cancelable: true }));
	const render = async (state: EngineInfo['state'] = 'Ready') => {
		setEngineForTest(engine(state));
		app = mount(Page, { target });
		await settle();
	};

	beforeEach(() => {
		Object.values(api).forEach((m) => m.mockReset());
		gotoMock.mockReset();
		pickFileMock.mockReset();
		invokeMock.mockReset().mockResolvedValue(undefined);
		authToken.set(null);
		(window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ = {};
		target = document.createElement('div');
		document.body.append(target);
	});

	afterEach(() => {
		unmount(app);
		target.remove();
		delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
	});

	it('shows the sign-in form with the button disabled while the engine starts', async () => {
		await render('Starting');
		expect(find('#username')).not.toBeNull();
		expect(find<HTMLButtonElement>('.login-btn').disabled).toBe(true);
		expect(api.getSetupStatus).not.toHaveBeenCalled();
	});

	it('login has no theme toggle and keeps its form ids and button labels', async () => {
		api.getSetupStatus.mockResolvedValue({ needs_setup: false });
		await render();
		expect(target.querySelector('[aria-label="Toggle theme"]')).toBeNull();
		expect(find('h2.form-title').textContent?.trim()).toBe('Sign in');
		for (const id of ['#username', '#password', '#remember']) expect(find(id)).not.toBeNull();
		expect(find('button.login-btn[type=submit]').textContent?.trim()).toBe('Sign in');
		unmount(app);
		api.getSetupStatus.mockResolvedValue({ needs_setup: true });
		await render();
		expect(find('h2.form-title').textContent?.trim()).toBe('Create the administrator account');
		for (const id of ['#username', '#email', '#password', '#confirm']) expect(find(id)).not.toBeNull();
		expect(find('button.login-btn[type=submit]').textContent?.trim()).toBe('Create account');
	});

	it('while the engine starts, the form is inert and says Starting the analysis engine…', async () => {
		await render('Starting');
		expect(find('form').getAttribute('aria-busy')).toBe('true');
		expect(target.textContent).toContain('Starting the analysis engine…');
	});

	it('the form becomes usable on Ready and marks login-usable', async () => {
		localStorage.setItem('cq.perf', '1');
		type PerfRec = { marks: { name: string }[]; frames: number[] };
		const w = window as unknown as { __cqPerf?: PerfRec };
		const marks = (): string[] => ((w.__cqPerf as PerfRec | undefined)?.marks ?? []).map((m) => m.name);
		delete w.__cqPerf;
		try {
			api.getSetupStatus.mockResolvedValue({ needs_setup: false });
			await render('Starting');
			expect(marks()).toEqual([]);
			setEngineForTest(engine('Ready'));
			await settle();
			await new Promise((r) => setTimeout(r, 30)); // the mark closes on the next frame
			expect(find<HTMLButtonElement>('.login-btn').disabled).toBe(false);
			expect(marks()).toContain('login-usable');
			expect(target.textContent).not.toContain('Starting the analysis engine…');
		} finally {
			localStorage.removeItem('cq.perf');
			delete w.__cqPerf;
		}
	});

	it('offers "Stay signed in", unchecked, with its helper text', async () => {
		api.getSetupStatus.mockResolvedValue({ needs_setup: false });
		await render();
		expect(find<HTMLInputElement>('#remember').checked).toBe(false);
		expect(target.textContent).toContain('Stay signed in on this Windows account');
		expect(target.textContent).toContain('Leave off if other people use this Windows account.');
	});

	it('hides "Stay signed in" in browser dev (no credential store)', async () => {
		delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
		api.getSetupStatus.mockResolvedValue({ needs_setup: false });
		await render();
		expect(target.querySelector('#remember')).toBeNull();
	});

	it('remembers only when ticked', async () => {
		api.getSetupStatus.mockResolvedValue({ needs_setup: false });
		api.login.mockResolvedValue({ access_token: 'tok', username: 'ana' });
		api.getMe.mockResolvedValue({ id: 1, username: 'ana', email: '', role: 'user', is_active: true });
		await render();
		type('#username', 'ana');
		type('#password', 'secret-pw');
		find<HTMLInputElement>('#remember').click();
		submit();
		await settle();
		expect(api.login).toHaveBeenCalledWith('ana', 'secret-pw', true);
		expect(invokeMock).toHaveBeenCalledWith('cred_save', { token: 'tok', username: 'ana' });
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
	});

	it('does not remember by default', async () => {
		api.getSetupStatus.mockResolvedValue({ needs_setup: false });
		api.login.mockResolvedValue({ access_token: 'tok', username: 'ana' });
		api.getMe.mockResolvedValue({ id: 1, username: 'ana', email: '', role: 'user', is_active: true });
		await render();
		type('#username', 'ana');
		type('#password', 'secret-pw');
		submit();
		await settle();
		expect(api.login).toHaveBeenCalledWith('ana', 'secret-pw', false);
		expect(invokeMock).not.toHaveBeenCalledWith('cred_save', expect.anything());
	});

	it('first run: asks for the administrator account and checks the passwords client-side', async () => {
		api.getSetupStatus.mockResolvedValue({ needs_setup: true });
		await render();
		expect(target.textContent).toContain('Create the administrator account');
		type('#username', 'admin');
		type('#email', 'a@b.org');
		type('#password', 'short');
		type('#confirm', 'short');
		submit();
		await settle();
		expect(find('[role="alert"]').textContent).toContain('at least 8');
		type('#password', 'long-enough');
		type('#confirm', 'different!!');
		submit();
		await settle();
		expect(find('[role="alert"]').textContent).toContain('do not match');
		expect(api.setupAdmin).not.toHaveBeenCalled();
	});

	it('first run: creates the account and signs in without remembering', async () => {
		api.getSetupStatus.mockResolvedValue({ needs_setup: true });
		api.setupAdmin.mockResolvedValue({ access_token: 'tok', username: 'admin' });
		api.getMe.mockResolvedValue({ id: 1, username: 'admin', email: '', role: 'admin', is_active: true });
		await render();
		type('#username', 'admin');
		type('#email', 'a@b.org');
		type('#password', 'long-enough');
		type('#confirm', 'long-enough');
		submit();
		await settle();
		expect(api.setupAdmin).toHaveBeenCalledWith('admin', 'a@b.org', 'long-enough');
		expect(invokeMock).not.toHaveBeenCalledWith('cred_save', expect.anything());
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
	});

	it('import: picks a .db file, reports the counts and returns to sign-in', async () => {
		api.getSetupStatus.mockResolvedValueOnce({ needs_setup: true }).mockResolvedValueOnce({ needs_setup: false });
		pickFileMock.mockResolvedValue('C:\\old lab\\cellquant.db');
		api.importDb.mockResolvedValue({ users: 3, projects: 1, activity: 40 });
		await render();
		find<HTMLButtonElement>('.link-btn').click();
		await settle();
		expect(pickFileMock).toHaveBeenCalledWith(
			expect.objectContaining({ filters: [{ name: 'CellQuant database', extensions: ['db'] }] })
		);
		expect(api.importDb).toHaveBeenCalledWith('C:\\old lab\\cellquant.db');
		expect(find('[role="status"]').textContent).toBe('Imported 3 users, 1 project');
		expect(target.textContent).not.toContain('Create the administrator account');
	});

	it('import: shows the server message as is', async () => {
		api.getSetupStatus.mockResolvedValue({ needs_setup: true });
		pickFileMock.mockResolvedValue('C:\\x.db');
		const { ApiError } = await vi.importActual<typeof import('$api/client')>('$api/client');
		api.importDb.mockRejectedValue(
			new ApiError(400, JSON.stringify({ detail: 'That file is not a CellQuant database.' }))
		);
		await render();
		find<HTMLButtonElement>('.link-btn').click();
		await settle();
		expect(find('[role="alert"]').textContent).toBe('That file is not a CellQuant database.');
	});

	it('tells the person when "Stay signed in" could not be saved, before continuing', async () => {
		api.getSetupStatus.mockResolvedValue({ needs_setup: false });
		api.login.mockResolvedValue({ access_token: 'tok', username: 'ana' });
		api.getMe.mockResolvedValue({ id: 1, username: 'ana', email: '', role: 'user', is_active: true });
		invokeMock.mockImplementation(async (cmd: string) => {
			if (cmd === 'cred_save') throw 'store full';
			return null;
		});
		await render();
		type('#username', 'ana');
		type('#password', 'secret-pw');
		find<HTMLInputElement>('#remember').click();
		submit();
		await settle();
		expect(gotoMock).not.toHaveBeenCalled();
		expect(find('[role="alert"]').textContent).toContain('could not be remembered');
		find<HTMLButtonElement>('.login-btn').click();
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
	});

	it('refuses the sign-in when an earlier saved login cannot be removed', async () => {
		api.getSetupStatus.mockResolvedValue({ needs_setup: false });
		api.login.mockResolvedValue({ access_token: 'tok', username: 'ana' });
		invokeMock.mockImplementation(async (cmd: string) => {
			if (cmd === 'cred_clear') throw 'locked';
			if (cmd === 'cred_load') return { token: 'A-old', username: 'a' };
			return undefined;
		});
		await render();
		type('#username', 'ana');
		type('#password', 'secret-pw');
		submit();
		await settle();
		expect(gotoMock).not.toHaveBeenCalled();
		expect(find('[role="alert"]').textContent).toContain('Could not remove the saved sign-in');
		expect(find<HTMLButtonElement>('.login-btn')).not.toBeNull();
	});

	it('keeps Sign in disabled and offers a retry when the setup check fails', async () => {
		api.getSetupStatus.mockRejectedValueOnce(new Error('down')).mockResolvedValueOnce({ needs_setup: false });
		await render();
		expect(find<HTMLButtonElement>('.login-btn').disabled).toBe(true);
		expect(find('[role="alert"]').textContent).toContain('Could not check');
		find<HTMLButtonElement>('.login-error .link-btn').click();
		await settle();
		expect(find<HTMLButtonElement>('.login-btn').disabled).toBe(false);
	});

	it('first-run setup succeeds when the credential store is unavailable', async () => {
		api.getSetupStatus.mockResolvedValue({ needs_setup: true });
		api.setupAdmin.mockResolvedValue({ access_token: 'tok', username: 'admin' });
		api.getMe.mockResolvedValue({ id: 1, username: 'admin', email: '', role: 'admin', is_active: true });
		invokeMock.mockRejectedValue('no store');
		await render();
		type('#username', 'admin');
		type('#email', 'a@b.org');
		type('#password', 'long-enough');
		type('#confirm', 'long-enough');
		submit();
		await settle();
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
	});

	it('shows the original error when getMe fails and the credential cleanup also fails', async () => {
		api.getSetupStatus.mockResolvedValue({ needs_setup: false });
		api.login.mockResolvedValue({ access_token: 'tok', username: 'ana' });
		api.getMe.mockRejectedValue(new Error('engine hiccup'));
		let loads = 0;
		invokeMock.mockImplementation(async (cmd: string) => {
			if (cmd === 'cred_clear' && loads > 0) throw 'locked';
			if (cmd === 'cred_load') return loads++ === 0 ? null : { token: 'A-old', username: 'a' };
			return null;
		});
		await render();
		type('#username', 'ana');
		type('#password', 'secret-pw');
		submit();
		await settle();
		await new Promise((r) => setTimeout(r, 20));
		await settle();
		expect(gotoMock).not.toHaveBeenCalled();
		expect(find('[role="alert"]').textContent).toContain('engine hiccup');
	});
});

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import { authUser, type AuthUser } from '$stores/auth';
import { _resetPersistedForTests, clearPersisted, flushPersisted, persisted, storageKey } from './persist';
import { addRecent, recents, removeRecent } from './recents';
import { fijiPath, lastWorkspace, LEGACY_FIJI_KEY, migrateFijiPath, reopenLast, restoreAfterSignIn } from './restore';

const user = (username: string): AuthUser => ({ id: 1, username, email: `${username}@lab`, role: 'user', is_active: true });

function deps(outcome: 'ok' | 'missing' | 'failed', isAdmin = false) {
	return { scan: vi.fn(async () => outcome), goto: vi.fn(async () => {}), isAdmin, notify: vi.fn() };
}

beforeEach(() => {
	authUser.set(user('priya'));
	for (const r of get(recents)) removeRecent(r.path);
	reopenLast.set(true);
	lastWorkspace.set(null);
});
afterEach(() => {
	for (const r of get(recents)) removeRecent(r.path);
	authUser.set(null);
});

describe('restore after sign-in', () => {
	it('reopens the last experiment and returns to the last workspace', async () => {
		addRecent('D:\\Imaging\\2026-11-28_HeLa');
		lastWorkspace.set('results');
		const d = deps('ok');
		expect(await restoreAfterSignIn(d)).toBe('reopened');
		expect(d.scan).toHaveBeenCalledWith('D:\\Imaging\\2026-11-28_HeLa');
		expect(d.goto).toHaveBeenLastCalledWith('/results');
	});

	it('a moved folder shows the toast and stays in Setup with the recents list', async () => {
		addRecent('D:\\Imaging\\gone');
		lastWorkspace.set('results');
		const d = deps('missing');
		expect(await restoreAfterSignIn(d)).toBe('setup');
		expect(d.notify).toHaveBeenCalledWith('gone was moved or deleted');
		expect(d.goto).toHaveBeenLastCalledWith('/experiment');
		expect(get(recents)).toHaveLength(1); // still offered in Setup
	});

	it('an admin-only last workspace is not restored for a non-admin', async () => {
		addRecent('D:\\Imaging\\a');
		lastWorkspace.set('admin');
		const d = deps('ok', false);
		await restoreAfterSignIn(d);
		expect(d.goto).toHaveBeenLastCalledWith('/experiment');
		const admin = deps('ok', true);
		await restoreAfterSignIn(admin);
		expect(admin.goto).toHaveBeenLastCalledWith('/admin');
	});

	it('reopenLast off goes to Setup without scanning', async () => {
		addRecent('D:\\Imaging\\a');
		reopenLast.set(false);
		const d = deps('ok');
		expect(await restoreAfterSignIn(d)).toBe('setup');
		expect(d.scan).not.toHaveBeenCalled();
		expect(d.goto).toHaveBeenCalledWith('/experiment');
	});

	it('the Fiji path migrates once from the Phase 2 key and is per login', () => {
		vi.useFakeTimers();
		try {
			fijiPath.set(null);
			localStorage.setItem(LEGACY_FIJI_KEY, 'C:\\Fiji.app\\ImageJ-win64.exe');
			migrateFijiPath();
			expect(get(fijiPath)).toBe('C:\\Fiji.app\\ImageJ-win64.exe');
			// The editor still reads the old key in this branch: it stays until the editor switches.
			expect(localStorage.getItem(LEGACY_FIJI_KEY)).not.toBeNull();
			migrateFijiPath(true);
			expect(localStorage.getItem(LEGACY_FIJI_KEY)).toBeNull();
			flushPersisted();
			expect(localStorage.getItem(storageKey('fijiPath', 'login', 'priya'))).toContain('Fiji.app');
			authUser.set(user('alice'));
			expect(get(fijiPath)).toBeNull(); // another login has its own
		} finally {
			vi.useRealTimers();
		}
	});

	it("Reset layout clears only that workspace's layout keys", () => {
		vi.useFakeTimers();
		try {
			_resetPersistedForTests();
			localStorage.clear();
			authUser.set(user('priya'));
			const a = persisted('layout.setup.files', 1);
			const b = persisted('layout.results.right', 2);
			const stopA = a.subscribe(() => {});
			const stopB = b.subscribe(() => {});
			a.set(250);
			b.set(380);
			flushPersisted();
			clearPersisted('layout.setup');
			expect(localStorage.getItem(storageKey('layout.setup.files', 'login', 'priya'))).toBeNull();
			expect(localStorage.getItem(storageKey('layout.results.right', 'login', 'priya'))).toBe('380');
			expect(get(a)).toBe(1); // back to its default
			stopA();
			stopB();
		} finally {
			vi.useRealTimers();
		}
	});
});

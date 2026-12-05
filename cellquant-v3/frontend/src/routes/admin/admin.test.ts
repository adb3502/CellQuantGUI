import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';

const { gotoMock, fetchMock } = vi.hoisted(() => ({ gotoMock: vi.fn(), fetchMock: vi.fn() }));
vi.mock('$app/navigation', () => ({ goto: gotoMock }));

import { setEngineForTest } from '$api/base';
import { authUser } from '$stores/auth';
import { runCommand } from '$lib/shell/commands';
import { buttonByText, legacyIn, mountRoute, settle, type Mounted } from '$lib/components/workspace/route-test';
import { getControl, focusControl } from '$lib/shell/controls';
import { kbControlIds, roundTrip } from '$lib/ai/roundtrip-test';
import Page from './+page.svelte';

const USERS = [
	{ id: 1, username: 'boss', email: 'b@x', role: 'admin', is_active: true, created_at: '2026-01-01T00:00:00Z', last_login: null },
	{ id: 2, username: 'priya', email: 'p@x', role: 'user', is_active: true, created_at: '2026-01-02T00:00:00Z', last_login: null }
];

function respond(url: string, init?: RequestInit): Response {
	if (url.includes('/admin/users') && (!init?.method || init.method === 'GET')) return new Response(JSON.stringify(USERS));
	if (url.includes('/admin/activity')) return new Response(JSON.stringify({ total: 1, page: 1, per_page: 50, data: [{ id: 9, user_id: 1, username: 'boss', action: 'login', resource: '', detail_json: '{}', ip_address: '', timestamp: '2026-01-01T00:00:00Z' }] }));
	return new Response('{}');
}

describe('Admin workspace', () => {
	let m: Mounted;

	beforeEach(() => {
		gotoMock.mockReset();
		fetchMock.mockReset();
		fetchMock.mockImplementation(async (u: string, init?: RequestInit) => respond(String(u), init));
		vi.stubGlobal('fetch', fetchMock);
		setEngineForTest({ state: 'Ready', base_url: 'http://127.0.0.1:5123', token: 't', error: null, log_path: '' });
		authUser.set({ id: 1, username: 'boss', email: 'b@x', role: 'admin' } as never);
	});

	afterEach(() => {
		m?.destroy();
		authUser.set(null);
		vi.unstubAllGlobals();
		document.body.innerHTML = '';
	});

	async function open() {
		m = mountRoute(Page);
		await settle();
		flushSync();
	}

	function selectUser(name: string) {
		const row = [...m.page.querySelectorAll('[data-testid="admin-users-table"] .cq-vt-body .cq-vt-row')].find((r) => r.textContent?.includes(name)) as HTMLElement;
		row.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
		row.click();
		flushSync();
	}

	it('renders inside <Workspace id="admin"> with Users / Activity tabs and no legacy classes', async () => {
		await open();
		expect(m.page.querySelector('.cq-workspace[data-workspace="admin"]')).not.toBeNull();
		expect([...m.page.querySelectorAll('[role=tab]')].map((t) => t.textContent?.trim())).toEqual(['Users', 'Activity']);
		expect(m.page.querySelector('[data-testid="admin-users-table"]')).not.toBeNull();
		expect(legacyIn(m.page)).toEqual([]);
	});

	it('a non-admin is sent away and nothing is loaded', async () => {
		authUser.set({ id: 2, username: 'priya', email: 'p@x', role: 'user' } as never);
		await open();
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
		expect(fetchMock).not.toHaveBeenCalled();
	});

	it('deleting a user asks in an alertdialog with Cancel focused; Cancel deletes nothing', async () => {
		await open();
		selectUser('priya');
		buttonByText(m.page, 'Delete user…')!.click();
		flushSync();
		await settle();
		const dialog = document.querySelector('[role=alertdialog]') as HTMLElement;
		expect(dialog.textContent).toContain('Delete user "priya"? This cannot be undone.');
		expect(document.activeElement?.textContent?.trim()).toBe('Cancel');
		buttonByText(dialog, 'Cancel')!.click();
		flushSync();
		expect(fetchMock.mock.calls.some(([, i]) => (i as RequestInit | undefined)?.method === 'DELETE')).toBe(false);
	});

	it('confirming the dialog deletes the user', async () => {
		await open();
		selectUser('priya');
		buttonByText(m.page, 'Delete user…')!.click();
		flushSync();
		await settle();
		buttonByText(document.querySelector('[role=alertdialog]')!, 'Delete user')!.click();
		await settle();
		const del = fetchMock.mock.calls.find(([, i]) => (i as RequestInit | undefined)?.method === 'DELETE');
		expect(String(del![0])).toContain('/admin/users/2');
	});

	it('the signed-in admin cannot delete their own account from here', async () => {
		await open();
		selectUser('boss');
		expect((m.page.querySelector('[data-testid="admin-delete-user"]') as HTMLButtonElement).disabled).toBe(true);
	});

	it('admin.new-user opens the new user form', async () => {
		await open();
		expect(await runCommand('admin.new-user')).toBe(true);
		flushSync();
		expect(m.page.querySelector('#nu-username')).not.toBeNull();
	});

	it('the Activity tab pages through the existing endpoint', async () => {
		await open();
		(m.page.querySelector('#admin-tab-activity') as HTMLElement).click();
		flushSync();
		await new Promise((r) => setTimeout(r, 120));
		flushSync();
		const call = fetchMock.mock.calls.find(([u]) => String(u).includes('/admin/activity'));
		expect(String(call![0])).toMatch(/page=1&per_page=50/);
		expect(m.page.querySelector('[data-testid="admin-activity-table"]')!.textContent).toContain('login');
	});

	it('leaves a marked slot for the AI assistant admin section', async () => {
		await open();
		expect(m.page.querySelector('[data-slot="admin-ai"]')).not.toBeNull();
	});

	it('registers the assistant settings section (admin.ai) and Take me there reaches it', async () => {
		m = mountRoute(Page);
		await settle();
		for (const id of kbControlIds('admin')) expect(getControl(id), id).toBeDefined();
		const slot = m.page.querySelector('[data-slot="admin-ai"]') as HTMLElement;
		expect(slot.hidden).toBe(false);
		expect(slot.querySelector('section[aria-labelledby="ai-admin-title"]')).not.toBeNull();
		expect(focusControl('admin.ai')).toBe(true);
	});

});

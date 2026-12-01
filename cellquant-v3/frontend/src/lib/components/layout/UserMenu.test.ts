import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, tick, unmount } from 'svelte';

const { signOutMock, reloadMock } = vi.hoisted(() => ({ signOutMock: vi.fn(), reloadMock: vi.fn() }));
vi.mock('$lib/signout', () => ({ signOut: signOutMock, reloadAtLogin: reloadMock }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));

import { authUser } from '$stores/auth';
import UserMenu from './UserMenu.svelte';

const settle = async () => {
	await tick();
	flushSync();
};

describe('UserMenu', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;
	const chip = () => target.querySelector<HTMLButtonElement>('.user-chip')!;
	const items = () => Array.from(target.querySelectorAll<HTMLButtonElement>('[role="menuitem"]'));

	beforeEach(() => {
		signOutMock.mockReset();
		reloadMock.mockReset();
		authUser.set({ id: 1, username: 'ana', email: '', role: 'user', is_active: true });
		target = document.createElement('div');
		document.body.append(target);
		app = mount(UserMenu, { target });
		flushSync();
	});

	afterEach(() => {
		unmount(app);
		target.remove();
	});

	it('shows the initial and the username, with the menu closed', () => {
		expect(chip().textContent).toContain('A');
		expect(chip().textContent).toContain('ana');
		expect(chip().getAttribute('aria-expanded')).toBe('false');
		expect(items()).toHaveLength(0);
	});

	it('opens with the keyboard-activated button, focuses the first item, lists both actions', async () => {
		chip().click(); // Enter and Space both click a <button>
		await settle();
		expect(chip().getAttribute('aria-expanded')).toBe('true');
		expect(items().map((i) => i.textContent?.trim())).toEqual(['Switch user', 'Sign out']);
		expect(document.activeElement).toBe(items()[0]);
	});

	it('Escape closes the menu and returns focus to the chip', async () => {
		chip().click();
		await settle();
		items()[0].dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
		await settle();
		expect(items()).toHaveLength(0);
		expect(document.activeElement).toBe(chip());
	});

	it('arrow keys move between items', async () => {
		chip().click();
		await settle();
		items()[0].dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
		expect(document.activeElement).toBe(items()[1]);
		items()[1].dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
		expect(document.activeElement).toBe(items()[0]);
	});

	it('Switch user signs out and shows the sign-in page', async () => {
		signOutMock.mockResolvedValue({ ok: true });
		chip().click();
		await settle();
		items()[0].click();
		await settle();
		expect(signOutMock).toHaveBeenCalledTimes(1);
		expect(reloadMock).toHaveBeenCalledTimes(1);
	});

	it('Sign out does the same', async () => {
		signOutMock.mockResolvedValue({ ok: true });
		chip().click();
		await settle();
		items()[1].click();
		await settle();
		expect(reloadMock).toHaveBeenCalledTimes(1);
	});

	it('stays put and shows the reason when tasks are still running', async () => {
		signOutMock.mockResolvedValue({ ok: false, message: 'Tasks are still running.' });
		chip().click();
		await settle();
		items()[1].click();
		await settle();
		expect(reloadMock).not.toHaveBeenCalled();
		expect(target.querySelector('[role="alert"]')?.textContent).toContain('Tasks are still running.');
	});
});

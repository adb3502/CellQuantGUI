import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { get } from 'svelte/store';
import { authUser, type AuthUser } from '$stores/auth';
import { _resetPersistedForTests, flushPersisted, storageKey } from '$lib/shell/persist';
import { getCommand } from '$lib/shell/commands';

vi.mock('$app/navigation', () => ({ goto: vi.fn() }));

import { TOUR, closeTour, offerTourOnce, registerTourCommands, tourOpen, tourSeen } from './tour';
import Tour from './Tour.svelte';

const user = (username: string): AuthUser => ({ id: 1, username, email: `${username}@lab`, role: 'user', is_active: true });

beforeEach(() => {
	localStorage.clear();
	_resetPersistedForTests();
	tourOpen.set(false);
	authUser.set(user('priya'));
});
afterEach(() => {
	tourOpen.set(false);
	authUser.set(null);
});

describe('first-run tour', () => {
	it('opens once per login and remembers that it was seen', () => {
		const stop = tourSeen.subscribe(() => {});
		expect(offerTourOnce()).toBe(true);
		expect(get(tourOpen)).toBe(true);
		closeTour();
		flushPersisted();
		expect(localStorage.getItem(storageKey('tour.seen', 'login', 'priya'))).toBe('true');
		expect(offerTourOnce()).toBe(false);

		// Another login has not seen it.
		authUser.set(user('ravi'));
		expect(offerTourOnce()).toBe(true);
		stop();
	});

	it('Help > Take the tour opens it again', async () => {
		const off = registerTourCommands();
		tourSeen.set(true);
		const cmd = getCommand('help.tour');
		expect(cmd?.title).toBe('Take the tour');
		await cmd!.run();
		expect(get(tourOpen)).toBe(true);
		off();
	});

	it('covers set up, segment, edit ROIs, quantify and results, in that order', () => {
		expect(TOUR.map((s) => s.id)).toEqual(['setup', 'segment', 'edit', 'quantify', 'results']);
	});
});

describe('Tour dialog', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;
	let opener: HTMLButtonElement;

	beforeEach(() => {
		target = document.createElement('div');
		opener = document.createElement('button');
		opener.textContent = 'Help';
		document.body.append(opener, target);
		app = mount(Tour, { target });
	});
	afterEach(() => {
		unmount(app);
		target.remove();
		opener.remove();
	});

	const open = async () => {
		opener.focus();
		tourOpen.set(true);
		flushSync();
		await Promise.resolve();
	};
	const dialog = () => target.querySelector<HTMLElement>('[role=dialog]');
	const key = (k: string) => {
		dialog()!.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true }));
		flushSync();
	};

	it('is a labelled modal dialog that steps with the arrow keys', async () => {
		await open();
		const d = dialog()!;
		expect(d.getAttribute('aria-modal')).toBe('true');
		expect(d.querySelector('#tour-title')!.textContent).toBe(TOUR[0].title);
		key('ArrowRight');
		expect(d.querySelector('#tour-title')!.textContent).toBe(TOUR[1].title);
		key('ArrowLeft');
		key('ArrowLeft');
		expect(d.querySelector('#tour-title')!.textContent).toBe(TOUR[0].title);
		expect(d.querySelector('[aria-current=step]')!.textContent).toBe('Set up');
	});

	it('Esc closes it, marks it seen and gives focus back', async () => {
		await open();
		key('Escape');
		await Promise.resolve();
		expect(dialog()).toBeNull();
		expect(get(tourSeen)).toBe(true);
		expect(document.activeElement).toBe(opener);
	});

	it('the last step offers Start working', async () => {
		await open();
		for (let i = 0; i < TOUR.length; i++) key('ArrowRight');
		const labels = [...dialog()!.querySelectorAll('.nav button')].map((b) => b.textContent?.trim());
		expect(labels[0]).toContain('Start working');
		expect(labels.some((l) => l?.startsWith('Close'))).toBe(true);
	});
});

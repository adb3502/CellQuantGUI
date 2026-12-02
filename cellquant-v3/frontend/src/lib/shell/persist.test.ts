import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import { authUser, type AuthUser } from '$stores/auth';
import { _resetPersistedForTests, clearPersisted, flushPersisted, persisted, storageKey } from './persist';

const user = (username: string): AuthUser => ({ id: 1, username, email: `${username}@lab`, role: 'user', is_active: true });
const raw = (k: string) => localStorage.getItem(k);

beforeEach(() => {
	vi.useFakeTimers();
	localStorage.clear();
	_resetPersistedForTests();
	authUser.set(null);
});
afterEach(() => {
	vi.restoreAllMocks();
	vi.useRealTimers();
	authUser.set(null);
});

/** Keep a store live (subscribed) for the test, as a mounted component would. */
function live<T>(store: { subscribe: (fn: (v: T) => void) => () => void }) {
	const seen: T[] = [];
	const stop = store.subscribe((v) => seen.push(v));
	return { seen, stop, last: () => seen[seen.length - 1] };
}

describe('storageKey', () => {
	it('storage keys are namespaced per login and fall back to user scope before sign-in', () => {
		expect(storageKey('layout.edit.left', 'login', 'alice')).toBe('cq.v1.u:alice.layout.edit.left');
		expect(storageKey('layout.edit.left', 'login', null)).toBe('cq.v1.layout.edit.left');
		expect(storageKey('fijiPath', 'user', 'alice')).toBe('cq.v1.fijiPath');
	});

	it('encodes the login, so no login can name another login\'s keys', () => {
		expect(storageKey('layout.edit', 'login', 'a.layout')).toBe('cq.v1.u:a%2Elayout.layout.edit');
		expect(storageKey('x', 'login', 'Saini Lab/µ')).toBe('cq.v1.u:Saini%20Lab%2F%C2%B5.x');
	});
});

describe('persisted', () => {
	it('reads on create and writes once, 200 ms after the last change', () => {
		localStorage.setItem('cq.v1.u:alice.layout.edit', JSON.stringify({ left: { size: 250 } }));
		authUser.set(user('alice'));
		const s = persisted('layout.edit', {} as Record<string, unknown>);
		const l = live(s);
		expect(l.last()).toEqual({ left: { size: 250 } });
		const setItem = vi.spyOn(Storage.prototype, 'setItem');
		s.set({ left: { size: 260 } });
		s.set({ left: { size: 270 } });
		vi.advanceTimersByTime(199);
		expect(setItem).not.toHaveBeenCalled();
		s.set({ left: { size: 280 } });
		vi.advanceTimersByTime(199);
		expect(setItem).not.toHaveBeenCalled();
		vi.advanceTimersByTime(1);
		expect(setItem).toHaveBeenCalledTimes(1);
		expect(JSON.parse(raw('cq.v1.u:alice.layout.edit')!)).toEqual({ left: { size: 280 } });
		l.stop();
	});

	it('re-reads when the login changes, and never writes one person\'s value under another\'s key', () => {
		localStorage.setItem('cq.v1.u:bob.layout.edit', JSON.stringify({ right: { size: 400 } }));
		authUser.set(user('alice'));
		const s = persisted('layout.edit', {} as Record<string, unknown>);
		const l = live(s);
		s.set({ left: { size: 300 } }); // pending (debounced) when the login changes
		authUser.set(user('bob'));
		expect(l.last()).toEqual({ right: { size: 400 } });
		expect(JSON.parse(raw('cq.v1.u:alice.layout.edit')!)).toEqual({ left: { size: 300 } }); // flushed to alice's key
		vi.advanceTimersByTime(1000);
		expect(JSON.parse(raw('cq.v1.u:bob.layout.edit')!)).toEqual({ right: { size: 400 } }); // bob's untouched
		s.update((v) => ({ ...v, left: { size: 222 } }));
		flushPersisted();
		expect(JSON.parse(raw('cq.v1.u:bob.layout.edit')!)).toEqual({ right: { size: 400 }, left: { size: 222 } });
		authUser.set(null);
		expect(l.last()).toEqual({}); // signed out: the pre-sign-in scope
		l.stop();
	});

	it('a throwing or full localStorage leaves the store working in memory', () => {
		// Review Focus 4.
		vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
			throw new Error('SecurityError');
		});
		vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
			throw new DOMException('full', 'QuotaExceededError');
		});
		const s = persisted('recents', [] as string[]);
		const l = live(s);
		s.set(['D:\\A']);
		expect(() => flushPersisted()).not.toThrow();
		expect(get(s)).toEqual(['D:\\A']);
		// Another store for the same key (a remounted panel) sees the value kept in memory.
		expect(get(persisted('recents', [] as string[]))).toEqual(['D:\\A']);
		l.stop();
	});

	it('malformed JSON and values failing validate are ignored', () => {
		// Review Focus 4.
		localStorage.setItem('cq.v1.reopenLast', '{not json');
		expect(get(persisted('reopenLast', true))).toBe(true);
		localStorage.setItem('cq.v1.reopenLast', JSON.stringify('yes'));
		expect(get(persisted('reopenLast', true, { validate: (v): v is boolean => typeof v === 'boolean' }))).toBe(true);
		localStorage.setItem('cq.v1.reopenLast', JSON.stringify(false));
		expect(get(persisted('reopenLast', true, { validate: (v): v is boolean => typeof v === 'boolean' }))).toBe(false);
	});

	it('a pagehide writes pending values at once', () => {
		const s = persisted('recents', [] as string[]);
		const l = live(s);
		s.set(['D:\\B']);
		expect(raw('cq.v1.recents')).toBeNull();
		window.dispatchEvent(new Event('pagehide'));
		expect(raw('cq.v1.recents')).toBe('["D:\\\\B"]');
		l.stop();
	});

	it('reset() returns to the initial value and removes the key', () => {
		const s = persisted('palette.recentCommands', [] as string[]);
		const l = live(s);
		s.set(['a']);
		flushPersisted();
		expect(raw('cq.v1.palette.recentCommands')).toBe('["a"]');
		s.reset();
		expect(l.last()).toEqual([]);
		flushPersisted();
		expect(raw('cq.v1.palette.recentCommands')).toBeNull();
		l.stop();
	});
});

describe('clearPersisted', () => {
	it('removes one workspace\'s keys for the current login, resets live stores and cancels pending writes', () => {
		authUser.set(user('alice'));
		const keep = {
			'cq.v1.u:alice.layout.editor': '1', // another workspace that only shares a prefix
			'cq.v1.u:alice.layout.results': '2',
			'cq.v1.u:bob.layout.edit': '3', // another person
			'cq.v1.u:alice.recents': '4'
		};
		for (const [k, v] of Object.entries(keep)) localStorage.setItem(k, v);
		localStorage.setItem('cq.v1.u:alice.layout.edit', '{"left":{"size":300}}');
		localStorage.setItem('cq.v1.u:alice.layout.edit.left', '{}');
		localStorage.setItem('cq.v1.u:alice.layout.edit.panel.cells', 'true');

		const s = persisted('layout.edit', {} as Record<string, unknown>);
		const l = live(s);
		expect(l.last()).toEqual({ left: { size: 300 } });
		s.set({ left: { size: 310 } }); // pending
		clearPersisted('layout.edit');
		expect(l.last()).toEqual({});
		vi.advanceTimersByTime(1000); // the cancelled write never lands
		expect(raw('cq.v1.u:alice.layout.edit')).toBeNull();
		expect(raw('cq.v1.u:alice.layout.edit.left')).toBeNull();
		expect(raw('cq.v1.u:alice.layout.edit.panel.cells')).toBeNull();
		for (const [k, v] of Object.entries(keep)) expect(raw(k), k).toBe(v);

		// Login "a" clearing its layouts must not touch login "a.layout" (re-review Minor).
		authUser.set(user('a'));
		localStorage.setItem(storageKey('layout.edit', 'login', 'a.layout'), '9');
		localStorage.setItem(storageKey('layout.edit', 'login', 'a'), '8');
		clearPersisted('layout.');
		expect(raw(storageKey('layout.edit', 'login', 'a'))).toBeNull();
		expect(raw(storageKey('layout.edit', 'login', 'a.layout'))).toBe('9');
		authUser.set(user('alice'));

		clearPersisted('layout.'); // every workspace
		expect(raw('cq.v1.u:alice.layout.editor')).toBeNull();
		expect(raw('cq.v1.u:alice.layout.results')).toBeNull();
		expect(raw('cq.v1.u:bob.layout.edit')).toBe('3');
		expect(raw('cq.v1.u:alice.recents')).toBe('4');
		l.stop();
	});
});

/**
 * Small settings remembered per Windows user and, inside that, per login (spec §10): layout sizes,
 * column widths, recents. WebView2's localStorage lives in the Windows user's profile; keys are
 * `cq.v1.u:{login}.{key}` for login-scoped values (`cq.v1.{key}` before sign-in) and `cq.v1.{key}`
 * for user-scoped ones.
 *
 * - A store reads its value when it is first subscribed and again whenever the login changes.
 * - Writes are debounced 200 ms. A pending write is bound to the key it was made under: a login
 *   change flushes it to that key first, so one person's value never lands under another's.
 * - Every storage call is in try/catch. If storage throws (blocked, full), values are kept in
 *   memory for the rest of the session and the app carries on (Review Focus 4).
 * - Malformed JSON, or a value that fails `validate`, reads as the initial value.
 */
import { get, writable, type Writable } from 'svelte/store';
import { authUser } from '$stores/auth';

const PREFIX = 'cq.v1.';
const DEBOUNCE_MS = 200;

export type PersistScope = 'login' | 'user';

/** A login as it appears in a key: percent-encoded, dots included, so it can never contain the
 * "." that separates it from the key (login "a" must not be a prefix of login "a.layout"). */
const encodeLogin = (login: string) => encodeURIComponent(login).replace(/\./g, '%2E');

export function storageKey(key: string, scope: PersistScope, login: string | null): string {
	return scope === 'login' && login ? `${PREFIX}u:${encodeLogin(login)}.${key}` : `${PREFIX}${key}`;
}

// Values whose write failed; read before storage so the session keeps them.
const memory = new Map<string, string>();

function readRaw(k: string): string | null {
	if (memory.has(k)) return memory.get(k)!;
	try {
		return localStorage.getItem(k);
	} catch {
		return null;
	}
}

function writeRaw(k: string, v: string | null) {
	try {
		if (v === null) localStorage.removeItem(k);
		else localStorage.setItem(k, v);
		memory.delete(k);
	} catch {
		if (v === null) memory.delete(k);
		else memory.set(k, v);
	}
}

function storedKeys(): string[] {
	const out = new Set(memory.keys());
	try {
		for (let i = 0; i < localStorage.length; i++) {
			const k = localStorage.key(i);
			if (k !== null) out.add(k);
		}
	} catch {
		// unreadable storage: only the memory copies are known
	}
	return [...out];
}

interface Live {
	scope: PersistScope;
	currentKey(): string;
	rescope(login: string | null): void;
	cleared(): void;
	flush(): void;
}
const live = new Set<Live>();
let login: string | null = null;

const currentLogin = () => get(authUser)?.username ?? null;

let watching = false;
function watchLogin() {
	if (watching) return;
	watching = true;
	authUser.subscribe((u) => {
		const next = u?.username ?? null;
		if (next === login) return;
		login = next;
		for (const entry of [...live]) if (entry.scope === 'login') entry.rescope(next);
	});
	if (typeof window !== 'undefined') window.addEventListener('pagehide', flushPersisted);
}

export function persisted<T>(
	key: string,
	initial: T,
	opts: { scope?: PersistScope; validate?: (v: unknown) => v is T } = {}
): Writable<T> & { reset(): void } {
	watchLogin();
	const scope = opts.scope ?? 'login';
	let k = storageKey(key, scope, currentLogin());
	let pending: { k: string; v: T } | null = null;
	let timer: ReturnType<typeof setTimeout> | null = null;

	const read = (from: string): T => {
		const r = readRaw(from);
		if (r === null) return initial;
		try {
			const v: unknown = JSON.parse(r);
			return !opts.validate || opts.validate(v) ? (v as T) : initial;
		} catch {
			return initial;
		}
	};

	const flush = () => {
		if (timer !== null) clearTimeout(timer);
		timer = null;
		if (pending) writeRaw(pending.k, JSON.stringify(pending.v));
		pending = null;
	};

	const cancel = () => {
		if (timer !== null) clearTimeout(timer);
		timer = null;
		pending = null;
	};

	const entry: Live = {
		scope,
		currentKey: () => k,
		rescope(name) {
			flush(); // to the key the value was made under
			k = storageKey(key, scope, name);
			inner.set(read(k));
		},
		cleared() {
			cancel();
			inner.set(initial);
		},
		flush
	};

	const inner = writable<T>(read(k), () => {
		// First subscriber: catch up with anything that changed while nobody was listening.
		const nowKey = storageKey(key, scope, currentLogin());
		if (nowKey !== k) {
			flush();
			k = nowKey;
		}
		if (!pending) inner.set(read(k));
		live.add(entry);
		return () => {
			flush();
			live.delete(entry);
		};
	});

	const schedule = (v: T) => {
		if (!live.has(entry)) {
			// Not mounted: make sure the key follows the current login.
			const nowKey = storageKey(key, scope, currentLogin());
			if (nowKey !== k) {
				flush();
				k = nowKey;
			}
		}
		pending = { k, v };
		if (timer !== null) clearTimeout(timer);
		timer = setTimeout(flush, DEBOUNCE_MS);
		live.add(entry); // so flushPersisted() reaches it
	};

	return {
		subscribe: inner.subscribe,
		set(v) {
			inner.set(v);
			schedule(v);
		},
		update(fn) {
			const v = fn(get(inner));
			inner.set(v);
			schedule(v);
		},
		reset() {
			cancel();
			writeRaw(k, null);
			inner.set(initial);
		}
	};
}

/** Write every pending value now (on pagehide, before exit, and in tests). */
export function flushPersisted(): void {
	for (const entry of [...live]) entry.flush();
}

/**
 * Remove every key under `prefix` for the current login (`layout.edit` takes `layout.edit` and
 * `layout.edit.*`, not `layout.editor`; `layout.` takes every layout), and put live stores for
 * them back to their initial values.
 */
export function clearPersisted(prefix: string): void {
	const base = storageKey(prefix, 'login', currentLogin());
	const under = (k: string) => k === base || k.startsWith(base.endsWith('.') ? base : `${base}.`);
	for (const entry of [...live]) if (under(entry.currentKey())) entry.cleared();
	for (const k of storedKeys()) if (under(k)) writeRaw(k, null);
}

/** Tests only: forget values kept in memory after a storage failure, and every live store. */
export function _resetPersistedForTests(): void {
	memory.clear();
	live.clear();
}

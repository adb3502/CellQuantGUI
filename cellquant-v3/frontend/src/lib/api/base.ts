/**
 * Where the engine lives, and how to reach it.
 *
 * In the desktop app the Rust side starts a local engine on a random port and
 * hands the webview its address and a per-launch token. In plain browser dev
 * (`npm run dev` + Vite proxy) there is no token and the base is relative.
 *
 * This is the only module that knows the API prefix or the engine origin, and
 * the only one that touches the token. The token lives in memory only: never
 * in web storage, the console or the page URL.
 */

import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { get, writable, type Readable } from 'svelte/store';

export type EngineState = 'Starting' | 'Ready' | 'Failed';

export type EngineInfo = {
	state: EngineState;
	base_url: string;
	token: string;
	error: string | null;
	log_path: string;
};

const PREFIX = '/api/v1';

/** Thrown while the engine is Failed. Shaped like client.ts's ApiError. */
export class EngineUnavailableError extends Error {
	status = 503;
	constructor() {
		super('The analysis engine is not running.');
		this.name = 'ApiError';
	}
}

export function isDesktop(): boolean {
	return typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window;
}

// Desktop starts as "Starting" so the Failed panel can never flash before the
// first answer from Rust arrives; browser dev has nothing to wait for.
const store = writable<EngineInfo>({
	state: isDesktop() ? 'Starting' : 'Ready',
	base_url: '',
	token: '',
	error: null,
	log_path: ''
});

export const engine: Readable<EngineInfo> = { subscribe: store.subscribe };

/** Replace the engine info. Tests only. */
export function setEngineForTest(info: EngineInfo): void {
	store.set(info);
}

// Bumped on every event so an older `engine_info` answer can never overwrite a
// newer event.
let seq = 0;

function setFromEvent(info: EngineInfo): void {
	seq++;
	store.set(info);
}

async function initDesktop(): Promise<void> {
	let listening = true;
	try {
		// Listen before asking, so a change in between is not lost; an event is
		// newer than the answer to `engine_info`, so it wins.
		await listen<EngineInfo>('engine://state', (e) => setFromEvent(e.payload));
	} catch {
		listening = false;
	}
	const before = seq;
	try {
		const info = await invoke<EngineInfo>('engine_info');
		if (seq === before) store.set(info);
	} catch (e) {
		if (seq === before) {
			store.set({
				state: 'Failed',
				base_url: '',
				token: '',
				error: `Could not reach the desktop shell: ${e instanceof Error ? e.message : String(e)}`,
				log_path: ''
			});
		}
	}
	// Without events, poll so a later restart or failure is still noticed.
	if (!listening) setInterval(() => void refreshEngine().catch(() => {}), 2000);
}

if (isDesktop()) void initDesktop();

/** Ask Rust for the current engine info (e.g. after a stale-token 401). */
export async function refreshEngine(): Promise<void> {
	if (!isDesktop()) return;
	const before = seq;
	const info = await invoke<EngineInfo>('engine_info');
	if (seq === before) store.set(info);
}

/**
 * Resolves once the engine is Ready. Waits through Starting; rejects while it
 * is Failed (and when a pending wait sees it turn Failed), so callers show an
 * error instead of hanging. A later restart makes new calls work again.
 */
export function whenReady(): Promise<void> {
	return new Promise((resolve, reject) => {
		let settled = false;
		const unsub = store.subscribe((e) => {
			if (settled || e.state === 'Starting') return;
			settled = true;
			// `unsub` is not assigned yet if subscribe fires synchronously.
			queueMicrotask(() => unsub());
			if (e.state === 'Ready') resolve();
			else reject(new EngineUnavailableError());
		});
	});
}

function withToken(url: string, token: string): string {
	if (!token) return url;
	return `${url}${url.includes('?') ? '&' : '?'}lt=${encodeURIComponent(token)}`;
}

/** URL for `fetch`, which carries the token as a header instead. */
export function apiRequestUrl(path: string): string {
	return `${get(store).base_url}${PREFIX}${path}`;
}

/** URL for `<img src>`, downloads, tiles and iframes: carries `lt=<token>`. */
export function apiUrl(path: string): string {
	const e = get(store);
	return withToken(`${e.base_url}${PREFIX}${path}`, e.token);
}

/** WebSocket URL; the token rides in the query string. */
export function wsUrl(path: string): string {
	const e = get(store);
	let origin: string;
	if (e.base_url) {
		origin = e.base_url.replace(/^http/, 'ws');
	} else {
		const scheme = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
		origin = `${scheme}//${window.location.host}`;
	}
	return withToken(`${origin}${PREFIX}${path}`, e.token);
}

/** The unauthenticated liveness probe, which lives outside the versioned API. */
export function healthUrl(): string {
	return `${get(store).base_url}/api/health`;
}

export function launchHeaders(): Record<string, string> {
	const { token } = get(store);
	return token ? { 'X-CellQuant-Launch': token } : {};
}

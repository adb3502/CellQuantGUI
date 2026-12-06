/**
 * The knowledge base as the webview needs it: parameter notes for Explain
 * (works with the assistant off: `/ai/kb/*` need no provider, consent or
 * budget), and screen ids for the `app_state` of a chat turn. Fetched once
 * per page load; a failed fetch is retried on the next call.
 */

import { writable, type Readable } from 'svelte/store';
import { getKbParameters, getKbScreens } from './client';
import type { KbControl, KbParam, KbScreen } from './types';

const loaded = writable<KbParam[] | null>(null);
/** The parameter notes once fetched (null before): what Explain buttons read synchronously. */
export const kbParamsLoaded: Readable<KbParam[] | null> = { subscribe: loaded.subscribe };

let params: Promise<KbParam[]> | null = null;
let screens: Promise<{ screens: KbScreen[]; controls: KbControl[] }> | null = null;

export function kbParams(): Promise<KbParam[]> {
	params ??= getKbParameters().then(
		(r) => {
			loaded.set(r.params);
			return r.params;
		},
		(e) => {
			params = null;
			throw e;
		}
	);
	return params;
}

export function kbScreens(): Promise<{ screens: KbScreen[]; controls: KbControl[] }> {
	screens ??= getKbScreens().then(
		(r) => ({ screens: r.screens, controls: r.controls }),
		(e) => {
			screens = null;
			throw e;
		}
	);
	return screens;
}

/** Tests only. */
export function resetKbCacheForTest(): void {
	params = null;
	screens = null;
	loaded.set(null);
}

/** Tests only: as if the parameter notes had been fetched. */
export function setKbParamsForTest(all: KbParam[]): void {
	params = Promise.resolve(all);
	loaded.set(all);
}

/** The parameter a control shows, if any. */
export async function paramForControl(controlId: string): Promise<KbParam | null> {
	return (await kbParams()).find((p) => p.control === controlId) ?? null;
}

/** The knowledge-base screen id of a route (`/segmentation` → `segmentation`). */
export async function screenForRoute(pathname: string): Promise<string | null> {
	const { screens: all } = await kbScreens();
	return all.find((s) => s.route === pathname)?.id ?? null;
}

/**
 * Typed client for every one of the engine's `ai` endpoints.
 *
 * Calls go through `engineFetch` (launch token, engine readiness) with the
 * login's Bearer header, like every other engine call. A failed call throws
 * `AiHttpError` carrying the engine's own `detail` sentence (written for
 * people) and, for a stale proposal, the stale parameter ids.
 *
 * The API key is only ever sent (`setApiKey`); no call returns it.
 */

import { get } from 'svelte/store';
import { engineFetch } from '$api/client';
import { authToken } from '$stores/auth';
import { NdjsonParser } from './ndjson';
import type {
	AdminAiSettings,
	AdminAiState,
	AiStatus,
	ApplyRequest,
	ChatEvent,
	ChatRequest,
	KbControl,
	KbParam,
	KbScreen,
	ProposalOutcome,
	UsageRow
} from './types';

export class AiHttpError extends Error {
	constructor(
		public status: number,
		public detail: string,
		public stale: string[] | null = null
	) {
		super(detail);
		this.name = 'AiHttpError';
	}
}

const FALLBACK = 'Something went wrong in the assistant. Everything else in CellQuant still works.';

async function errorOf(res: Response): Promise<AiHttpError> {
	let detail = FALLBACK;
	let stale: string[] | null = null;
	try {
		const body = await res.json();
		if (typeof body?.detail === 'string' && body.detail) detail = body.detail;
		else if (Array.isArray(body?.detail)) {
			const msgs = body.detail.map((d: { msg?: unknown }) => d?.msg).filter((m: unknown) => typeof m === 'string');
			if (msgs.length) detail = msgs.join('. ');
		}
		if (Array.isArray(body?.stale)) stale = body.stale.filter((s: unknown) => typeof s === 'string');
	} catch {
		// not JSON: keep the fallback sentence
	}
	return new AiHttpError(res.status, detail, stale);
}

function headers(json = true): Record<string, string> {
	const token = get(authToken);
	return {
		...(json ? { 'Content-Type': 'application/json' } : {}),
		...(token ? { Authorization: `Bearer ${token}` } : {})
	};
}

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
	const res = await engineFetch(`/ai${path}`, { ...init, headers: { ...headers(), ...(init.headers ?? {}) } });
	if (!res.ok) throw await errorOf(res);
	if (res.status === 204) return undefined as T;
	return (await res.json()) as T;
}

const json = (method: string, body: unknown): RequestInit => ({ method, body: JSON.stringify(body) });

// ── Status, consent, knowledge base ───────────────────────────────

export const getAiStatus = () => call<AiStatus>('/status');
export const postConsent = (notice_version: number) => call<void>('/consent', json('POST', { notice_version }));
export const getKbParameters = () => call<{ version: string; params: KbParam[] }>('/kb/parameters');
export const getKbScreens = () =>
	call<{ version: string; screens: KbScreen[]; controls: KbControl[] }>('/kb/screens');

// ── Chat ───────────────────────────────────────────────────────────

export interface StreamResult {
	/** `done`: the engine ended the turn; `disconnected`: the stream ended without `done`. */
	ended: 'done' | 'disconnected';
	malformed: number;
}

/**
 * Send one message and stream the turn's events to `onEvent` as they arrive.
 * Refusals before the stream starts (404 restarted, 409/429 busy, 422) throw
 * `AiHttpError`. Aborting `signal` ends the read (`disconnected`); to stop a
 * turn properly use `cancelChat`, which lets the engine finish with `done`.
 */
export async function streamChat(
	body: ChatRequest,
	onEvent: (e: ChatEvent) => void,
	signal?: AbortSignal
): Promise<StreamResult> {
	const res = await engineFetch('/ai/chat', { ...json('POST', body), headers: headers(), signal });
	if (!res.ok) throw await errorOf(res);
	const parser = new NdjsonParser();
	let done = false;
	const deliver = (events: ChatEvent[]) => {
		for (const e of events) {
			if (e.type === 'done') done = true;
			onEvent(e);
		}
	};
	const reader = res.body?.getReader();
	if (!reader) {
		deliver(parser.push(await res.text()));
		deliver(parser.end());
		return { ended: done ? 'done' : 'disconnected', malformed: parser.malformed };
	}
	try {
		for (;;) {
			const { value, done: finished } = await reader.read();
			if (finished) break;
			if (value) deliver(parser.push(value));
		}
		deliver(parser.end());
	} catch {
		// the connection broke or the read was aborted: whatever arrived was delivered
	}
	return { ended: done ? 'done' : 'disconnected', malformed: parser.malformed };
}

export const cancelChat = (conversationId: string) =>
	call<void>(`/chat/${encodeURIComponent(conversationId)}/cancel`, { method: 'POST' });
export const deleteChat = (conversationId: string) =>
	call<void>(`/chat/${encodeURIComponent(conversationId)}`, { method: 'DELETE' });

// ── Proposals ──────────────────────────────────────────────────────

export const applyProposal = (proposalId: string, body: ApplyRequest) =>
	call<Record<string, unknown>>(`/proposals/${encodeURIComponent(proposalId)}/apply`, json('POST', body));
export const reportOutcome = (proposalId: string, outcome: ProposalOutcome) =>
	call<void>(`/proposals/${encodeURIComponent(proposalId)}/outcome`, json('POST', { outcome }));

// ── Administration ─────────────────────────────────────────────────

export const getAdminSettings = () => call<AdminAiState>('/admin/settings');
export const putAdminSettings = (s: AdminAiSettings) => call<AdminAiState>('/admin/settings', json('PUT', s));
export const setApiKey = (apiKey: string) => call<void>('/admin/key', json('PUT', { api_key: apiKey }));
export const removeApiKey = () => call<void>('/admin/key', { method: 'DELETE' });
export const getAdminUsage = (day?: string) =>
	call<UsageRow[]>(`/admin/usage${day ? `?day=${encodeURIComponent(day)}` : ''}`);

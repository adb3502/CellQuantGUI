/**
 * The chat store: one conversation with the assistant, as the panel shows it.
 *
 * States: `idle` → `sending` (request out, nothing back yet) → `streaming`
 * (events arriving) → `idle` again on `done`; `cancelling` after Stop until
 * the engine ends the turn. Events are applied to the current assistant
 * message: `text` appends, `retract` clears the text streamed so far (a
 * refusal or a re-issued step), `status` sets the status line, `proposal`
 * adds a card, `usage` updates the budget line, `error` records the engine's
 * own code and sentence (shown as is). A stream that ends without `done`
 * means the engine went away: the conversation is forgotten and the
 * "engine restarted" sentence shown.
 *
 * Stop is reconnect-free: it asks the engine to cancel (`/chat/{id}/cancel`)
 * and keeps reading until the engine's `done`; only when no conversation id
 * has arrived yet, or the engine does not answer within `CANCEL_GRACE_MS`, is
 * the request aborted.
 */

import { get, writable, type Readable } from 'svelte/store';
import { AiHttpError } from './client';
import type { AppState, ChatEvent, ChatRequest, Feature, Proposal, UiSnapshot } from './types';
import type { StreamResult } from './client';

export const MSG_RESTARTED = "CellQuant's engine restarted, so this conversation was cleared.";
export const MSG_OFFLINE =
	"Can't reach the assistant right now. Check the internet connection. Everything else in CellQuant still works.";
export const CANCEL_GRACE_MS = 10_000;

export interface ChatError {
	code: string;
	message: string;
}

export interface ChatMessage {
	id: number;
	role: 'user' | 'assistant';
	text: string;
	statuses: string[];
	proposals: Proposal[];
	error: ChatError | null;
	stop: string | null;
}

export type ChatPhase = 'idle' | 'sending' | 'streaming' | 'cancelling';

export interface ChatState {
	conversationId: string | null;
	messages: ChatMessage[];
	phase: ChatPhase;
	status: string | null;
	usage: { used: number; budget: number } | null;
	/** The engine asked for the notice to be accepted first. */
	consentRequired: boolean;
}

export interface ChatDeps {
	stream: (body: ChatRequest, onEvent: (e: ChatEvent) => void, signal: AbortSignal) => Promise<StreamResult>;
	cancel: (conversationId: string) => Promise<unknown>;
	remove: (conversationId: string) => Promise<unknown>;
}

export interface SendContext {
	sessionId: string | null;
	appState: AppState;
	ui: UiSnapshot;
}

export interface ChatStore extends Readable<ChatState> {
	send(message: string, feature: Feature, ctx: SendContext): Promise<void>;
	cancel(): Promise<void>;
	reset(): Promise<void>;
}

const initial = (): ChatState => ({
	conversationId: null,
	messages: [],
	phase: 'idle',
	status: null,
	usage: null,
	consentRequired: false
});

export function createChatStore(deps: ChatDeps): ChatStore {
	const store = writable<ChatState>(initial());
	let seq = 0;
	let controller: AbortController | null = null;
	let cancelTimer: ReturnType<typeof setTimeout> | null = null;

	const updateLast = (fn: (m: ChatMessage) => void) =>
		store.update((s) => {
			const last = s.messages[s.messages.length - 1];
			if (last && last.role === 'assistant') fn(last);
			return { ...s, messages: [...s.messages] };
		});

	function onEvent(e: ChatEvent) {
		store.update((s) => (s.phase === 'sending' ? { ...s, phase: 'streaming' } : s));
		switch (e.type) {
			case 'start':
				store.update((s) => ({ ...s, conversationId: e.conversation_id }));
				break;
			case 'status':
				updateLast((m) => m.statuses.push(e.text));
				store.update((s) => ({ ...s, status: e.text }));
				break;
			case 'text':
				updateLast((m) => (m.text += e.delta));
				break;
			case 'retract':
				updateLast((m) => (m.text = ''));
				break;
			case 'proposal':
				updateLast((m) => m.proposals.push(e.proposal));
				break;
			case 'usage':
				store.update((s) => ({ ...s, usage: { used: e.used_today, budget: e.daily_budget } }));
				break;
			case 'error':
				updateLast((m) => (m.error = { code: e.code, message: e.message }));
				if (e.code === 'consent_required') store.update((s) => ({ ...s, consentRequired: true }));
				break;
			case 'done':
				updateLast((m) => (m.stop = e.stop));
				break;
		}
	}

	function finish() {
		if (cancelTimer) clearTimeout(cancelTimer);
		cancelTimer = null;
		controller = null;
		store.update((s) => ({ ...s, phase: 'idle', status: null }));
	}

	async function send(message: string, feature: Feature, ctx: SendContext) {
		const text = message.trim();
		if (!text || get(store).phase !== 'idle') return;
		const s = get(store);
		store.set({
			...s,
			phase: 'sending',
			status: null,
			consentRequired: false,
			messages: [
				...s.messages,
				{ id: ++seq, role: 'user', text, statuses: [], proposals: [], error: null, stop: null },
				{ id: ++seq, role: 'assistant', text: '', statuses: [], proposals: [], error: null, stop: null }
			]
		});
		controller = new AbortController();
		const body: ChatRequest = {
			conversation_id: s.conversationId,
			session_id: ctx.sessionId,
			feature,
			message: text,
			app_state: ctx.appState,
			ui: ctx.ui
		};
		try {
			const result = await deps.stream(body, onEvent, controller.signal);
			// The engine ends a failed turn with an `error` event and no `done`:
			// that error is the answer, and the conversation is still there.
			const failed = get(store).messages.at(-1)?.error != null;
			if (failed) {
				// nothing to add
			} else if (result.ended === 'disconnected' && get(store).phase !== 'cancelling') {
				updateLast((m) => (m.error = { code: 'restarted', message: MSG_RESTARTED }));
				store.update((st) => ({ ...st, conversationId: null }));
			} else if (result.ended === 'disconnected') {
				updateLast((m) => (m.stop = 'cancelled'));
			}
		} catch (err) {
			if (err instanceof AiHttpError) {
				updateLast((m) => (m.error = { code: `http_${err.status}`, message: err.detail }));
				// 404: the engine no longer knows this conversation (restarted or cleared).
				if (err.status === 404) store.update((st) => ({ ...st, conversationId: null }));
			} else {
				updateLast((m) => (m.error = { code: 'offline', message: MSG_OFFLINE }));
			}
		} finally {
			finish();
		}
	}

	async function cancel() {
		const s = get(store);
		if (s.phase === 'idle' || s.phase === 'cancelling') return;
		store.update((st) => ({ ...st, phase: 'cancelling' }));
		const id = s.conversationId;
		const abort = () => controller?.abort();
		if (!id) {
			abort(); // nothing on the engine's side to cancel yet
			return;
		}
		cancelTimer = setTimeout(abort, CANCEL_GRACE_MS);
		try {
			await deps.cancel(id);
		} catch {
			abort();
		}
	}

	async function reset() {
		const id = get(store).conversationId;
		if (get(store).phase !== 'idle') await cancel();
		controller?.abort();
		store.set(initial());
		if (id) {
			try {
				await deps.remove(id);
			} catch {
				// already gone (engine restarted, or the stream is still closing)
			}
		}
	}

	return { subscribe: store.subscribe, send, cancel, reset };
}

/** "42k of 300k": the budget line's numbers. */
export function fmtUnits(n: number): string {
	return n >= 1000 ? `${Math.floor(n / 1000)}k` : String(n);
}

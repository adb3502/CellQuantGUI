import { describe, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import { AiHttpError, type StreamResult } from './client';
import { createChatStore, fmtUnits, MSG_OFFLINE, MSG_RESTARTED, type ChatDeps } from './chat';
import type { ChatEvent, ChatRequest, Proposal } from './types';

const CTX = { sessionId: 's1', appState: { route: '/segmentation', screen: 'segmentation', focused_control: null }, ui: {} };

const PROPOSAL = { id: 'p1', kind: 'navigate', title: 'Go to Results', reason: 'r', session_id: null,
	navigate: { screen: 'results', control: null, route: '/results' }, changes: null, channel_roles: null, run: null,
	export: null } as Proposal;

/** A fake engine: emits the scripted events, then ends as told. */
function deps(events: ChatEvent[], ended: StreamResult['ended'] = 'done', extra: Partial<ChatDeps> = {}) {
	const requests: ChatRequest[] = [];
	const d: ChatDeps = {
		stream: vi.fn(async (body, onEvent) => {
			requests.push(body);
			for (const e of events) onEvent(e);
			return { ended, malformed: 0 };
		}),
		cancel: vi.fn(async () => {}),
		remove: vi.fn(async () => {}),
		...extra
	};
	return { d, requests };
}

describe('chat store', () => {
	it('streams text, statuses, proposals and usage into the assistant message', async () => {
		const { d, requests } = deps([
			{ type: 'start', conversation_id: 'c1' },
			{ type: 'status', text: 'Reading the experiment…' },
			{ type: 'text', delta: 'Hel' },
			{ type: 'text', delta: 'lo' },
			{ type: 'proposal', proposal: PROPOSAL },
			{ type: 'usage', used_today: 4200, daily_budget: 300000 },
			{ type: 'done', stop: 'end_turn' }
		]);
		const chat = createChatStore(d);
		await chat.send('  hi  ', 'setup', CTX);
		const s = get(chat);
		expect(requests[0]).toMatchObject({ conversation_id: null, session_id: 's1', feature: 'setup', message: 'hi' });
		expect(s.phase).toBe('idle');
		expect(s.conversationId).toBe('c1');
		expect(s.usage).toEqual({ used: 4200, budget: 300000 });
		const [user, bot] = s.messages;
		expect(user).toMatchObject({ role: 'user', text: 'hi' });
		expect(bot).toMatchObject({ role: 'assistant', text: 'Hello', statuses: ['Reading the experiment…'],
			stop: 'end_turn', error: null });
		expect(bot.proposals.map((p) => p.id)).toEqual(['p1']);
	});

	it('the next turn continues the same conversation', async () => {
		const { d, requests } = deps([{ type: 'start', conversation_id: 'c1' }, { type: 'done', stop: 'end_turn' }]);
		const chat = createChatStore(d);
		await chat.send('one', 'chat', CTX);
		await chat.send('two', 'chat', CTX);
		expect(requests[1].conversation_id).toBe('c1');
	});

	it('retract clears the text streamed so far; the error is the engine sentence', async () => {
		const { d } = deps([
			{ type: 'text', delta: 'partial answer' },
			{ type: 'retract' },
			{ type: 'error', code: 'refusal', message: 'Claude declined to answer this.' },
			{ type: 'done', stop: 'refusal' }
		]);
		const chat = createChatStore(d);
		await chat.send('q', 'chat', CTX);
		const bot = get(chat).messages[1];
		expect(bot.text).toBe('');
		expect(bot.error).toEqual({ code: 'refusal', message: 'Claude declined to answer this.' });
	});

	it('consent_required from the engine flags the notice', async () => {
		const { d } = deps([{ type: 'error', code: 'consent_required', message: 'notice' }]);
		const chat = createChatStore(d);
		await chat.send('q', 'chat', CTX);
		expect(get(chat).consentRequired).toBe(true);
	});

	it('a stream that ends without done means the engine went away: the conversation is forgotten', async () => {
		const { d } = deps([{ type: 'start', conversation_id: 'c1' }, { type: 'text', delta: 'a' }], 'disconnected');
		const chat = createChatStore(d);
		await chat.send('q', 'chat', CTX);
		expect(get(chat).conversationId).toBeNull();
		expect(get(chat).messages[1].error).toEqual({ code: 'restarted', message: MSG_RESTARTED });
	});

	it('a turn the engine ends with an error keeps that error and the conversation', async () => {
		const failure = { type: 'error' as const, code: 'bad_request', message: 'The assistant could not handle this request.' };
		const { d } = deps([{ type: 'start', conversation_id: 'c1' }, failure], 'disconnected');
		const chat = createChatStore(d);
		await chat.send('q', 'chat', CTX);
		expect(get(chat).messages[1].error).toEqual({ code: 'bad_request', message: failure.message });
		expect(get(chat).conversationId).toBe('c1');
		expect(get(chat).phase).toBe('idle');
	});

	it('HTTP refusals and an unreachable engine become messages, and the store returns to idle', async () => {
		const busy = createChatStore(deps([], 'done', {
			stream: vi.fn(async () => {
				throw new AiHttpError(429, 'The assistant is already answering one of your questions.');
			})
		}).d);
		await busy.send('q', 'chat', CTX);
		expect(get(busy).messages[1].error?.message).toBe('The assistant is already answering one of your questions.');
		expect(get(busy).phase).toBe('idle');

		const off = createChatStore(deps([], 'done', { stream: vi.fn(async () => { throw new TypeError('fetch failed'); }) }).d);
		await off.send('q', 'chat', CTX);
		expect(get(off).messages[1].error).toEqual({ code: 'offline', message: MSG_OFFLINE });
	});

	it('a 404 forgets the conversation (the engine restarted)', async () => {
		const { d } = deps([{ type: 'start', conversation_id: 'c1' }, { type: 'done', stop: 'end_turn' }]);
		const chat = createChatStore(d);
		await chat.send('one', 'chat', CTX);
		d.stream = vi.fn(async () => {
			throw new AiHttpError(404, MSG_RESTARTED);
		});
		await chat.send('two', 'chat', CTX);
		expect(get(chat).conversationId).toBeNull();
	});

	it('ignores empty messages and a second send while busy', async () => {
		let release: () => void = () => {};
		const stream = vi.fn(
			(_b: ChatRequest, onEvent: (e: ChatEvent) => void) =>
				new Promise<StreamResult>((resolve) => {
					onEvent({ type: 'start', conversation_id: 'c1' });
					release = () => resolve({ ended: 'done', malformed: 0 });
				})
		);
		const chat = createChatStore(deps([], 'done', { stream }).d);
		await chat.send('   ', 'chat', CTX);
		expect(stream).not.toHaveBeenCalled();
		const first = chat.send('a', 'chat', CTX);
		await chat.send('b', 'chat', CTX);
		expect(stream).toHaveBeenCalledTimes(1);
		expect(get(chat).phase).toBe('streaming');
		release();
		await first;
		expect(get(chat).phase).toBe('idle');
	});

	it('Stop asks the engine to cancel and keeps reading until its done (no reconnect, no abort)', async () => {
		let emit: (e: ChatEvent) => void = () => {};
		let finish: () => void = () => {};
		let signal: AbortSignal | null = null;
		const stream = vi.fn(
			(_b: ChatRequest, onEvent: (e: ChatEvent) => void, s: AbortSignal) =>
				new Promise<StreamResult>((resolve) => {
					emit = onEvent;
					signal = s;
					onEvent({ type: 'start', conversation_id: 'c9' });
					finish = () => resolve({ ended: 'done', malformed: 0 });
				})
		);
		const cancel = vi.fn(async () => {
			emit({ type: 'done', stop: 'cancelled' });
			finish();
		});
		const chat = createChatStore(deps([], 'done', { stream, cancel }).d);
		const turn = chat.send('long question', 'chat', CTX);
		await chat.cancel();
		await turn;
		expect(cancel).toHaveBeenCalledWith('c9');
		expect(signal!.aborted).toBe(false);
		expect(stream).toHaveBeenCalledTimes(1);
		expect(get(chat).messages[1].stop).toBe('cancelled');
		expect(get(chat).phase).toBe('idle');
	});

	it('Stop before the engine named the conversation aborts the request', async () => {
		let signal: AbortSignal | null = null;
		const stream = vi.fn(
			(_b: ChatRequest, _e: (e: ChatEvent) => void, s: AbortSignal) =>
				new Promise<StreamResult>((resolve) => {
					signal = s;
					s.addEventListener('abort', () => resolve({ ended: 'disconnected', malformed: 0 }));
				})
		);
		const { d } = deps([], 'done', { stream });
		const chat = createChatStore(d);
		const turn = chat.send('q', 'chat', CTX);
		await chat.cancel();
		await turn;
		expect(signal!.aborted).toBe(true);
		expect(d.cancel).not.toHaveBeenCalled();
		expect(get(chat).messages[1].stop).toBe('cancelled');
		expect(get(chat).messages[1].error).toBeNull();
	});

	it('New conversation drops it on the engine and clears the panel', async () => {
		const { d } = deps([{ type: 'start', conversation_id: 'c1' }, { type: 'done', stop: 'end_turn' }]);
		const chat = createChatStore(d);
		await chat.send('q', 'chat', CTX);
		await chat.reset();
		expect(d.remove).toHaveBeenCalledWith('c1');
		expect(get(chat).messages).toEqual([]);
		expect(get(chat).conversationId).toBeNull();
	});

	it('formats the budget line', () => {
		expect([fmtUnits(999), fmtUnits(42_300), fmtUnits(300_000)]).toEqual(['999', '42k', '300k']);
	});
});

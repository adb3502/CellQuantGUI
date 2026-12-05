import { beforeEach, describe, expect, it, vi } from 'vitest';

const { engineFetch } = vi.hoisted(() => ({ engineFetch: vi.fn() }));
vi.mock('$api/client', () => ({ engineFetch }));

import { authToken } from '$stores/auth';
import { AiHttpError, applyProposal, setApiKey, streamChat } from './client';
import { NdjsonParser } from './ndjson';
import type { ChatEvent, ChatRequest } from './types';

const enc = new TextEncoder();

function streamOf(chunks: (string | Uint8Array)[], failAfter?: number): ReadableStream<Uint8Array> {
	let i = 0;
	return new ReadableStream({
		pull(controller) {
			if (failAfter !== undefined && i === failAfter) {
				controller.error(new TypeError('network error'));
				return;
			}
			if (i >= chunks.length) {
				controller.close();
				return;
			}
			const c = chunks[i++];
			controller.enqueue(typeof c === 'string' ? enc.encode(c) : c);
		}
	});
}

const REQ: ChatRequest = {
	conversation_id: null,
	session_id: null,
	feature: 'chat',
	message: 'hi',
	app_state: { route: '/x', screen: null, focused_control: null },
	ui: {}
};

describe('NdjsonParser', () => {
	it('joins lines split across chunks, including a split multi-byte character', () => {
		const p = new NdjsonParser();
		const line = JSON.stringify({ type: 'text', delta: 'µm and ‹tags›' }) + '\n';
		const bytes = enc.encode(line);
		const out: ChatEvent[] = [];
		for (let i = 0; i < bytes.length; i += 3) out.push(...p.push(bytes.slice(i, i + 3)));
		out.push(...p.end());
		expect(out).toEqual([{ type: 'text', delta: 'µm and ‹tags›' }]);
	});

	it('returns several events from one chunk and keeps the unfinished tail', () => {
		const p = new NdjsonParser();
		const out = p.push('{"type":"start","conversation_id":"c1"}\n{"type":"status","text":"Reading…"}\n{"type":"te');
		expect(out.map((e) => e.type)).toEqual(['start', 'status']);
		expect(p.push('xt","delta":"ok"}\n')).toEqual([{ type: 'text', delta: 'ok' }]);
	});

	it('skips and counts malformed lines and unknown or ill-typed events, never throws', () => {
		const p = new NdjsonParser();
		const out = p.push(
			'not json\n{"type":"exec","cmd":"x"}\n[1,2]\n{"type":"text","delta":5}\n{"type":"done","stop":"end_turn"}\n'
		);
		expect(out).toEqual([{ type: 'done', stop: 'end_turn' }]);
		expect(p.malformed).toBe(4);
	});

	it('parses a last line without a newline at the end of the stream', () => {
		const p = new NdjsonParser();
		expect(p.push('{"type":"done","stop":"end_turn"}')).toEqual([]);
		expect(p.end()).toEqual([{ type: 'done', stop: 'end_turn' }]);
	});
});

describe('streamChat', () => {
	beforeEach(() => {
		engineFetch.mockReset();
		authToken.set('tok');
	});

	it('streams events in order and reports a done turn', async () => {
		engineFetch.mockResolvedValue(
			new Response(streamOf(['{"type":"start","conversation_id":"c1"}\n{"type":"te', 'xt","delta":"Hel"}\n',
				'{"type":"text","delta":"lo"}\n{"type":"done","stop":"end_turn"}\n']), { status: 200 })
		);
		const seen: ChatEvent[] = [];
		const r = await streamChat(REQ, (e) => seen.push(e));
		expect(r).toEqual({ ended: 'done', malformed: 0 });
		expect(seen.map((e) => e.type)).toEqual(['start', 'text', 'text', 'done']);
		const [path, init] = engineFetch.mock.calls[0];
		expect(path).toBe('/ai/chat');
		expect(init.headers.Authorization).toBe('Bearer tok');
		expect(JSON.parse(init.body)).toEqual(REQ);
	});

	it('a connection that breaks mid-stream delivers what arrived and reports disconnected', async () => {
		engineFetch.mockResolvedValue(
			new Response(streamOf(['{"type":"start","conversation_id":"c1"}\n{"type":"text","delta":"Half"}\n', 'x'], 1), {
				status: 200
			})
		);
		const seen: ChatEvent[] = [];
		const r = await streamChat(REQ, (e) => seen.push(e));
		expect(r.ended).toBe('disconnected');
		expect(seen.map((e) => e.type)).toEqual(['start', 'text']);
	});

	it('a stream that just ends without done is disconnected too', async () => {
		engineFetch.mockResolvedValue(new Response(streamOf(['{"type":"text","delta":"a"}\n']), { status: 200 }));
		expect((await streamChat(REQ, () => {})).ended).toBe('disconnected');
	});

	it('refusals before the stream throw the engine sentence', async () => {
		engineFetch.mockResolvedValue(
			new Response(JSON.stringify({ detail: 'The assistant is still answering in this conversation.' }), {
				status: 409
			})
		);
		await expect(streamChat(REQ, () => {})).rejects.toMatchObject({
			status: 409,
			detail: 'The assistant is still answering in this conversation.'
		});
	});
});

describe('other calls', () => {
	beforeEach(() => engineFetch.mockReset());

	it('a stale apply carries the stale ids', async () => {
		engineFetch.mockResolvedValue(
			new Response(JSON.stringify({ detail: 'These settings changed after the suggestion. Apply anyway?',
				stale: ['segmentation.flow_threshold'] }), { status: 409 })
		);
		const err = await applyProposal('p1', { session_id: 's', current: [], force: false }).catch((e) => e);
		expect(err).toBeInstanceOf(AiHttpError);
		expect(err.stale).toEqual(['segmentation.flow_threshold']);
	});

	it('the key is sent once, in the body, and a 204 returns nothing', async () => {
		engineFetch.mockResolvedValue(new Response(null, { status: 204 }));
		await expect(setApiKey('sk-ant-0123456789abcdefghijXYZ1')).resolves.toBeUndefined();
		const [path, init] = engineFetch.mock.calls[0];
		expect(path).toBe('/ai/admin/key');
		expect(init.method).toBe('PUT');
		expect(JSON.parse(init.body)).toEqual({ api_key: 'sk-ant-0123456789abcdefghijXYZ1' });
	});

	it('a non-JSON error body falls back to a fixed sentence', async () => {
		engineFetch.mockResolvedValue(new Response('<html>oops</html>', { status: 500 }));
		const err = await applyProposal('p1', { session_id: null, current: [], force: false }).catch((e) => e);
		expect(err.detail).toContain('Something went wrong in the assistant');
	});
});

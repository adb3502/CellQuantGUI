/**
 * Incremental NDJSON parsing of the chat stream.
 *
 * Bytes arrive in arbitrary chunks: a line (or a multi-byte character) may be
 * split across chunks, and a chunk may hold several lines. `NdjsonParser`
 * keeps the unfinished tail, decodes UTF-8 in streaming mode, and returns the
 * complete events. A line that is not a JSON object with a known `type` is
 * skipped and counted (`malformed`), never thrown: one bad line must not end
 * a turn the engine is still answering.
 */

import type { ChatEvent } from './types';

const TYPES = new Set(['start', 'status', 'text', 'retract', 'proposal', 'usage', 'done', 'error']);

/** Validate one parsed line; `null` when it is not a chat event this client knows. */
export function toEvent(value: unknown): ChatEvent | null {
	if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
	const v = value as Record<string, unknown>;
	if (typeof v.type !== 'string' || !TYPES.has(v.type)) return null;
	switch (v.type) {
		case 'start':
			return typeof v.conversation_id === 'string' ? (v as ChatEvent) : null;
		case 'status':
			return typeof v.text === 'string' ? (v as ChatEvent) : null;
		case 'text':
			return typeof v.delta === 'string' ? (v as ChatEvent) : null;
		case 'proposal':
			return v.proposal && typeof v.proposal === 'object' && typeof (v.proposal as { id?: unknown }).id === 'string'
				? (v as ChatEvent)
				: null;
		case 'usage':
			return typeof v.used_today === 'number' && typeof v.daily_budget === 'number' ? (v as ChatEvent) : null;
		case 'done':
			return typeof v.stop === 'string' ? (v as ChatEvent) : null;
		case 'error':
			return typeof v.code === 'string' && typeof v.message === 'string' ? (v as ChatEvent) : null;
		default:
			return v as ChatEvent; // retract
	}
}

export class NdjsonParser {
	private tail = '';
	private decoder = new TextDecoder('utf-8');
	malformed = 0;

	/** The complete events in this chunk (plus any line it finished). */
	push(chunk: Uint8Array | string): ChatEvent[] {
		this.tail += typeof chunk === 'string' ? chunk : this.decoder.decode(chunk, { stream: true });
		const lines = this.tail.split('\n');
		this.tail = lines.pop() ?? '';
		return this.parse(lines);
	}

	/** End of the stream: whatever is left (a last line without a newline). */
	end(): ChatEvent[] {
		this.tail += this.decoder.decode();
		const rest = this.tail;
		this.tail = '';
		return this.parse([rest]);
	}

	private parse(lines: string[]): ChatEvent[] {
		const out: ChatEvent[] = [];
		for (const raw of lines) {
			const line = raw.trim();
			if (!line) continue;
			let value: unknown;
			try {
				value = JSON.parse(line);
			} catch {
				this.malformed++;
				continue;
			}
			const event = toEvent(value);
			if (event) out.push(event);
			else this.malformed++;
		}
		return out;
	}
}

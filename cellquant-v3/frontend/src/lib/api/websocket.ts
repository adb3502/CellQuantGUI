/**
 * WebSocket client for real-time progress updates.
 *
 * Connects to the engine's session socket (see base.ts for the address). The
 * socket follows the engine: while it is not Ready nothing is retried and no
 * retry budget is spent; when it is Ready again (possibly on a new port) the
 * socket reconnects at once with a freshly computed URL. The retry budget only
 * counts consecutive failures while the engine is Ready.
 */

import { get } from 'svelte/store';
import { engine, wsUrl, type EngineInfo } from './base';
import type { ProgressMessage } from './types';

type MessageHandler = (msg: ProgressMessage) => void;
type ExhaustedHandler = () => void;

export class ProgressSocket {
	private ws: WebSocket | null = null;
	private handlers = new Set<MessageHandler>();
	private exhaustedHandlers = new Set<ExhaustedHandler>();
	private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
	private unsubscribe: (() => void) | null = null;
	private sessionId: string;
	private maxRetries = 5;
	private retryCount = 0;
	private openedFor = '';

	constructor(sessionId: string) {
		this.sessionId = sessionId;
	}

	/** Start (idempotent) and keep the socket in step with the engine. */
	connect(): void {
		if (this.unsubscribe) return;
		this.unsubscribe = engine.subscribe((e) => this.onEngine(e));
	}

	private onEngine(e: EngineInfo): void {
		if (e.state !== 'Ready') {
			// Wait without spending retries; the old socket is dead or about to be.
			this.clearTimer();
			this.dropSocket();
			return;
		}
		const key = `${e.base_url}|${e.token}`;
		if (this.ws && key === this.openedFor) return;
		this.clearTimer();
		this.dropSocket();
		this.retryCount = 0;
		this.open(key);
	}

	private open(key: string): void {
		this.openedFor = key;
		const ws = new WebSocket(wsUrl(`/ws/${this.sessionId}`));
		this.ws = ws;

		ws.onopen = () => {
			this.retryCount = 0;
		};

		ws.onmessage = (event) => {
			try {
				const msg: ProgressMessage = JSON.parse(event.data);
				if (msg.type === 'heartbeat') return;
				this.handlers.forEach((h) => h(msg));
			} catch {
				// Ignore malformed messages
			}
		};

		ws.onclose = () => {
			if (this.ws !== ws) return; // superseded or disconnected on purpose
			this.ws = null;
			this.scheduleRetry();
		};

		ws.onerror = () => ws.close();
	}

	private scheduleRetry(): void {
		if (!this.unsubscribe) return;
		if (this.retryCount >= this.maxRetries) {
			this.exhaustedHandlers.forEach((h) => h());
			return;
		}
		const delay = Math.min(1000 * Math.pow(2, this.retryCount), 10000);
		this.reconnectTimer = setTimeout(() => {
			this.reconnectTimer = null;
			this.retryCount++;
			// Recompute against the engine as it is now, not as it was.
			const e = get(engine);
			if (e.state === 'Ready') this.open(`${e.base_url}|${e.token}`);
		}, delay);
	}

	private clearTimer(): void {
		if (this.reconnectTimer) {
			clearTimeout(this.reconnectTimer);
			this.reconnectTimer = null;
		}
	}

	private dropSocket(): void {
		const ws = this.ws;
		this.ws = null;
		ws?.close();
	}

	onExhausted(handler: ExhaustedHandler): void {
		this.exhaustedHandlers.add(handler);
	}

	onMessage(handler: MessageHandler): () => void {
		this.handlers.add(handler);
		return () => this.handlers.delete(handler);
	}

	disconnect(): void {
		this.unsubscribe?.();
		this.unsubscribe = null;
		this.clearTimer();
		this.dropSocket();
		this.handlers.clear();
	}
}

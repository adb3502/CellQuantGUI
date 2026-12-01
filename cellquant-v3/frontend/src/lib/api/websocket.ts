/**
 * WebSocket client for real-time progress updates.
 * Connects to the engine's session WebSocket (see base.ts for the address).
 */

import { wsUrl } from './base';
import type { ProgressMessage } from './types';

type MessageHandler = (msg: ProgressMessage) => void;
type ExhaustedHandler = () => void;

export class ProgressSocket {
	private ws: WebSocket | null = null;
	private handlers = new Set<MessageHandler>();
	private exhaustedHandlers = new Set<ExhaustedHandler>();
	private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
	private sessionId: string;
	private maxRetries = 5;
	private retryCount = 0;

	constructor(sessionId: string) {
		this.sessionId = sessionId;
	}

	connect(): void {
		if (this.ws?.readyState === WebSocket.OPEN) return;

		const url = wsUrl(`/ws/${this.sessionId}`);

		this.ws = new WebSocket(url);

		this.ws.onopen = () => {
			this.retryCount = 0;
		};

		this.ws.onmessage = (event) => {
			try {
				const msg: ProgressMessage = JSON.parse(event.data);
				if (msg.type === 'heartbeat') return;
				this.handlers.forEach((h) => h(msg));
			} catch {
				// Ignore malformed messages
			}
		};

		this.ws.onclose = () => {
			if (this.retryCount < this.maxRetries) {
				const delay = Math.min(1000 * Math.pow(2, this.retryCount), 10000);
				this.reconnectTimer = setTimeout(() => {
					this.retryCount++;
					this.connect();
				}, delay);
			} else {
				this.exhaustedHandlers.forEach((h) => h());
			}
		};

		this.ws.onerror = () => {
			this.ws?.close();
		};
	}

	onExhausted(handler: ExhaustedHandler): void {
		this.exhaustedHandlers.add(handler);
	}

	onMessage(handler: MessageHandler): () => void {
		this.handlers.add(handler);
		return () => this.handlers.delete(handler);
	}

	disconnect(): void {
		if (this.reconnectTimer) {
			clearTimeout(this.reconnectTimer);
			this.reconnectTimer = null;
		}
		this.ws?.close();
		this.ws = null;
		this.handlers.clear();
	}
}

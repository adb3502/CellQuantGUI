import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));

import { setEngineForTest, type EngineInfo } from './base';
import { ProgressSocket } from './websocket';

class FakeWS {
	static OPEN = 1;
	static instances: FakeWS[] = [];
	readyState = 0;
	onopen: (() => void) | null = null;
	onclose: (() => void) | null = null;
	onerror: (() => void) | null = null;
	onmessage: ((e: { data: string }) => void) | null = null;
	closed = false;
	constructor(public url: string) {
		FakeWS.instances.push(this);
	}
	close() {
		if (this.closed) return;
		this.closed = true;
		this.onclose?.();
	}
	open() {
		this.readyState = 1;
		this.onopen?.();
	}
}

const engineAt = (port: number, state: EngineInfo['state'] = 'Ready'): EngineInfo => ({
	state,
	base_url: state === 'Ready' ? `http://127.0.0.1:${port}` : '',
	token: 'abc',
	error: null,
	log_path: ''
});

const last = () => FakeWS.instances[FakeWS.instances.length - 1];

describe('ProgressSocket follows the engine', () => {
	let sock: ProgressSocket;

	beforeEach(() => {
		vi.useFakeTimers();
		FakeWS.instances = [];
		vi.stubGlobal('WebSocket', FakeWS);
		setEngineForTest(engineAt(5000));
		sock = new ProgressSocket('s1');
	});

	afterEach(() => {
		sock.disconnect();
		vi.useRealTimers();
		vi.unstubAllGlobals();
	});

	it('connects with the token in the URL', () => {
		sock.connect();
		expect(last().url).toBe('ws://127.0.0.1:5000/api/v1/ws/s1?lt=abc');
	});

	it('reconnects at once to the new port after an engine restart', () => {
		sock.connect();
		last().open();
		setEngineForTest(engineAt(0, 'Starting'));
		expect(FakeWS.instances[0].closed).toBe(true);
		expect(FakeWS.instances).toHaveLength(1); // nothing opened while Starting
		setEngineForTest(engineAt(6000));
		expect(FakeWS.instances).toHaveLength(2);
		expect(last().url).toBe('ws://127.0.0.1:6000/api/v1/ws/s1?lt=abc');
	});

	it('a long Starting/Failed period spends no retries', () => {
		const exhausted = vi.fn();
		sock.onExhausted(exhausted);
		sock.connect();
		last().open();
		setEngineForTest(engineAt(0, 'Failed'));
		vi.advanceTimersByTime(10 * 60 * 1000);
		expect(exhausted).not.toHaveBeenCalled();
		expect(FakeWS.instances).toHaveLength(1);
		setEngineForTest(engineAt(7000));
		expect(last().url).toContain(':7000/');
		// the budget is intact: five failures are needed before giving up
		for (let i = 0; i < 5; i++) {
			last().close();
			vi.advanceTimersByTime(10_000);
		}
		last().close();
		expect(exhausted).toHaveBeenCalledTimes(1);
	});

	it('counts only consecutive failures while Ready and resets on open', () => {
		const exhausted = vi.fn();
		sock.onExhausted(exhausted);
		sock.connect();
		for (let i = 0; i < 4; i++) {
			last().close();
			vi.advanceTimersByTime(10_000);
		}
		last().open(); // success resets the budget
		for (let i = 0; i < 5; i++) {
			last().close();
			vi.advanceTimersByTime(10_000);
		}
		expect(exhausted).not.toHaveBeenCalled();
	});

	it('does not reconnect after disconnect()', () => {
		sock.connect();
		sock.disconnect();
		vi.advanceTimersByTime(60_000);
		setEngineForTest(engineAt(9000));
		expect(FakeWS.instances).toHaveLength(1);
	});
});

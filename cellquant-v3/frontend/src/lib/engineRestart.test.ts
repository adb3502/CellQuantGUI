import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';

const { gotoMock } = vi.hoisted(() => ({ gotoMock: vi.fn() }));
vi.mock('$app/navigation', () => ({ goto: gotoMock }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));

import { setEngineForTest, type EngineInfo } from '$api/base';
import { sessionId } from '$stores/session';
import { conditions } from '$stores/experiment';
import { toasts } from '$stores/toast';
import { segRunning, segTaskId, nellieRunning as segNellieRunning } from '$stores/segmentation';
import { nellieRunning, nellieTaskId } from '$stores/nellie';
import { quantRunning, quantTaskId } from '$stores/quantification';
import { trackTaskId } from '$stores/tracking';
import { videoTaskId } from '$stores/video';
import { sabetagalTaskId } from '$stores/sabetagal';
import { activeTaskId } from '$stores/progress';
import { ENGINE_RESTARTED_NOTICE, watchEngineRestart } from './engineRestart';

const info = (state: EngineInfo['state'], base_url = ''): EngineInfo => ({
	state,
	base_url,
	token: 't',
	error: null,
	log_path: ''
});

describe('watchEngineRestart', () => {
	let stop: () => void;
	beforeEach(() => {
		gotoMock.mockReset();
		toasts.set([]);
		sessionId.set(null);
		conditions.set([]);
		setEngineForTest(info('Starting'));
		stop = watchEngineRestart();
	});
	afterEach(() => stop());

	it('does nothing on the first Ready at startup', () => {
		sessionId.set('abc');
		setEngineForTest(info('Ready', 'http://127.0.0.1:5000'));
		expect(get(sessionId)).toBe('abc');
		expect(gotoMock).not.toHaveBeenCalled();
	});

	it('clears the session and sends the person to Experiment after a restart on a new address', () => {
		setEngineForTest(info('Ready', 'http://127.0.0.1:5000'));
		sessionId.set('abc');
		conditions.set([{ name: 'ctrl' } as never]);
		segRunning.set(true);
		segTaskId.set('s1');
		segNellieRunning.set(true);
		nellieRunning.set(true);
		nellieTaskId.set('n1');
		quantRunning.set(true);
		quantTaskId.set('q1');
		trackTaskId.set('t1');
		videoTaskId.set('v1');
		sabetagalTaskId.set('b1');
		activeTaskId.set('a1');
		setEngineForTest(info('Starting'));
		setEngineForTest(info('Ready', 'http://127.0.0.1:5001'));
		expect([get(segRunning), get(segNellieRunning), get(nellieRunning), get(quantRunning)]).toEqual([false, false, false, false]);
		for (const s of [segTaskId, nellieTaskId, quantTaskId, trackTaskId, videoTaskId, sabetagalTaskId, activeTaskId]) {
			expect(get(s)).toBeNull();
		}
		expect(get(sessionId)).toBeNull();
		expect(get(conditions)).toEqual([]);
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
		expect(get(toasts).map((t) => t.message)).toEqual([ENGINE_RESTARTED_NOTICE]);
	});

	it('leaves the session alone when Ready comes back on the same address', () => {
		setEngineForTest(info('Ready', 'http://127.0.0.1:5000'));
		sessionId.set('abc');
		setEngineForTest(info('Starting'));
		setEngineForTest(info('Ready', 'http://127.0.0.1:5000'));
		expect(get(sessionId)).toBe('abc');
		expect(gotoMock).not.toHaveBeenCalled();
	});

	it('stays quiet after a restart when no folder was open', () => {
		setEngineForTest(info('Ready', 'http://127.0.0.1:5000'));
		setEngineForTest(info('Ready', 'http://127.0.0.1:5001'));
		expect(gotoMock).not.toHaveBeenCalled();
		expect(get(toasts)).toEqual([]);
	});
});

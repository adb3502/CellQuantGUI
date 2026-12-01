import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { get } from 'svelte/store';

vi.mock('$api/websocket', () => ({
	ProgressSocket: class {
		onMessage() {
			return () => {};
		}
		onExhausted() {}
		connect() {}
		disconnect() {}
	}
}));

const { runMock } = vi.hoisted(() => ({ runMock: vi.fn() }));

import { setEngineForTest } from '$api/base';
import { sessionId } from '$stores/session';
import { toasts } from '$stores/toast';
import { quantTaskId } from '$stores/quantification';
import Page from './+page.svelte';

const tick = () => new Promise((r) => setTimeout(r, 20));

describe('quantification page', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;

	beforeEach(() => {
		runMock.mockReset();
		vi.stubGlobal('fetch', runMock);
		setEngineForTest({ state: 'Ready', base_url: 'http://127.0.0.1:5123', token: 't', error: null, log_path: '' });
		sessionId.set('s1');
		quantTaskId.set(null);
		toasts.set([]);
		target = document.createElement('div');
		document.body.append(target);
	});

	afterEach(() => {
		unmount(app);
		target.remove();
		sessionId.set(null);
		toasts.set([]);
		vi.unstubAllGlobals();
	});

	it('a refused first-run start is shown as a notice (no task exists to show it in)', async () => {
		const detail = 'Wait for running tasks to finish before changing the output folder';
		runMock.mockImplementation(async (url: string) =>
			String(url).includes('/quantification/run')
				? new Response(JSON.stringify({ detail }), { status: 409 })
				: new Response('{}', { status: 200 })
		);
		app = mount(Page, { target });
		flushSync();
		const run = [...target.querySelectorAll('button')].find((b) => b.textContent?.includes('Run Quantification'))!;
		run.click();
		await tick();
		flushSync();
		expect(get(quantTaskId)).toBeNull();
		expect(get(toasts).map((t) => t.message)).toEqual([detail]);
	});
});

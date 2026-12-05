import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createRawSnippet, flushSync, mount, unmount } from 'svelte';

const { invokeMock } = vi.hoisted(() => ({ invokeMock: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: invokeMock }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));

import { setEngineForTest, type EngineInfo } from '$api/base';
import EngineGate from './EngineGate.svelte';

const info = (state: EngineInfo['state'], error: string | null = null): EngineInfo => ({
	state,
	base_url: '',
	token: '',
	error,
	log_path: ''
});

describe('EngineGate', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;

	const render = () => {
		app = mount(EngineGate, {
			target,
			props: { children: createRawSnippet(() => ({ render: () => '<p id="child">app</p>' })) }
		});
		flushSync();
	};

	beforeEach(() => {
		invokeMock.mockReset();
		invokeMock.mockResolvedValue(undefined);
		target = document.createElement('div');
		document.body.append(target);
	});

	afterEach(() => {
		unmount(app);
		target.remove();
	});

	it('Starting: slim bar, app still rendered, no failed panel', () => {
		setEngineForTest(info('Starting'));
		render();
		expect(target.textContent).toContain('Starting analysis engine…');
		expect(target.querySelector('#child')).not.toBeNull();
		expect(target.querySelector('.engine-failed')).toBeNull();
	});

	it('Ready: just the app', () => {
		setEngineForTest(info('Ready'));
		render();
		expect(target.querySelector('#child')).not.toBeNull();
		expect(target.querySelector('.engine-bar')).toBeNull();
		expect(target.querySelector('.engine-failed')).toBeNull();
	});

	it('Failed: error text, Retry and Show log call the shell', () => {
		setEngineForTest(info('Failed', 'engine exited with code 1'));
		render();
		const panel = target.querySelector('.engine-failed')!;
		expect(panel.textContent).toContain('engine exited with code 1');
		const [retry, log] = Array.from(panel.querySelectorAll('button'));
		expect(retry.textContent?.trim()).toBe('Retry');
		retry.click();
		expect(invokeMock).toHaveBeenCalledWith('engine_restart');
		log.click();
		expect(invokeMock).toHaveBeenCalledWith('open_engine_log');
	});

	it('Failed before it was ever Ready: says it did not start, over the launch plate', () => {
		setEngineForTest(info('Failed', 'port in use'));
		render();
		expect(target.querySelector('[data-testid=engine-down]')).not.toBeNull();
		expect(target.textContent).toContain('The analysis engine did not start');
	});

	it('Starting again after Ready: a reconnect note, the app stays on screen', () => {
		setEngineForTest(info('Ready'));
		render();
		expect(target.querySelector('[data-testid=engine-reconnecting]')).toBeNull();
		setEngineForTest(info('Starting'));
		flushSync();
		expect(target.querySelector('#child')).not.toBeNull();
		expect(target.querySelector('[data-testid=engine-reconnecting]')!.textContent).toContain(
			'Reconnecting to the analysis engine'
		);
		setEngineForTest(info('Failed', 'exited'));
		flushSync();
		expect(target.textContent).toContain('The analysis engine stopped');
	});
});

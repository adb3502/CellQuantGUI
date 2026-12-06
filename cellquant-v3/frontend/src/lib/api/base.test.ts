import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));

import {
	apiUrl,
	apiRequestUrl,
	healthUrl,
	wsUrl,
	launchHeaders,
	whenReady,
	setEngineForTest,
	type EngineInfo
} from './base';

const READY: EngineInfo = {
	state: 'Ready',
	base_url: 'http://127.0.0.1:5123',
	token: 'abc',
	error: null,
	log_path: ''
};

const NONE: EngineInfo = { state: 'Ready', base_url: '', token: '', error: null, log_path: '' };

beforeEach(() => setEngineForTest(NONE));

describe('base urls', () => {
	it('apiUrl is relative with no engine', () => expect(apiUrl('/auth/me')).toBe('/api/v1/auth/me'));

	it('apiUrl adds base and token', () => {
		setEngineForTest(READY);
		expect(apiUrl('/images/x.png')).toBe('http://127.0.0.1:5123/api/v1/images/x.png?lt=abc');
	});

	it('apiUrl keeps existing query', () => {
		setEngineForTest(READY);
		expect(apiUrl('/r?ch=w1')).toBe('http://127.0.0.1:5123/api/v1/r?ch=w1&lt=abc');
	});

	it('apiUrl keeps template braces readable and escapes the token', () => {
		setEngineForTest({ ...READY, token: 'a b&c' });
		expect(apiUrl('/t/{z}/{x}_{y}.png')).toBe(
			'http://127.0.0.1:5123/api/v1/t/{z}/{x}_{y}.png?lt=a%20b%26c'
		);
	});

	it('apiUrl follows a changed base_url (engine restarted on a new port)', () => {
		setEngineForTest(READY);
		setEngineForTest({ ...READY, base_url: 'http://127.0.0.1:6000' });
		expect(apiUrl('/x')).toBe('http://127.0.0.1:6000/api/v1/x?lt=abc');
	});

	it('apiRequestUrl never carries the token', () => {
		setEngineForTest(READY);
		expect(apiRequestUrl('/auth/me')).toBe('http://127.0.0.1:5123/api/v1/auth/me');
	});

	it('healthUrl is outside /api/v1 and tokenless', () => {
		setEngineForTest(READY);
		expect(healthUrl()).toBe('http://127.0.0.1:5123/api/health');
	});

	it('wsUrl switches scheme', () => {
		setEngineForTest(READY);
		expect(wsUrl('/ws/s1')).toBe('ws://127.0.0.1:5123/api/v1/ws/s1?lt=abc');
	});

	it('wsUrl derives from window.location without an engine', () => {
		expect(wsUrl('/ws/s1')).toBe(`ws://${window.location.host}/api/v1/ws/s1`);
	});

	it('launchHeaders carries the token', () => {
		setEngineForTest(READY);
		expect(launchHeaders()).toEqual({ 'X-CellQuant-Launch': 'abc' });
	});

	it('launchHeaders is empty without a token', () => expect(launchHeaders()).toEqual({}));
});

describe('whenReady', () => {
	it('resolves immediately when Ready', async () => {
		await expect(whenReady()).resolves.toBeUndefined();
	});

	it('waits through Starting until Ready', async () => {
		setEngineForTest({ ...READY, state: 'Starting', token: '' });
		let done = false;
		const p = whenReady().then(() => (done = true));
		await Promise.resolve();
		expect(done).toBe(false);
		setEngineForTest(READY);
		await p;
		expect(done).toBe(true);
	});
});

describe('whenReady with a failed engine', () => {
	const FAILED: EngineInfo = { ...READY, state: 'Failed', base_url: '', error: 'boom' };

	it('rejects while Failed, ApiError-shaped', async () => {
		setEngineForTest(FAILED);
		await expect(whenReady()).rejects.toMatchObject({
			message: 'The analysis engine is not running.',
			name: 'ApiError',
			status: 503
		});
	});

	it('a pending wait rejects when the engine turns Failed', async () => {
		setEngineForTest({ ...READY, state: 'Starting' });
		const p = whenReady();
		setEngineForTest(FAILED);
		await expect(p).rejects.toThrow('not running');
	});

	it('works again after Failed then Ready', async () => {
		setEngineForTest(FAILED);
		await expect(whenReady()).rejects.toThrow();
		setEngineForTest(READY);
		await expect(whenReady()).resolves.toBeUndefined();
	});
});

describe('hygiene', () => {
	// Every source file as text, relative to the frontend root.
	const sources = import.meta.glob<string>('/src/**/*.{ts,svelte}', {
		query: '?raw',
		import: 'default',
		eager: true
	});

	it('no stray API literals', () => {
		const files = Object.entries(sources).filter(
			([path]) => !path.endsWith('.test.ts') && path !== '/src/lib/api/base.ts'
		);
		expect(files.length).toBeGreaterThan(20);
		const bad = /['"`]\/api\/|window\.location\.(host|hostname)|:8003/;
		expect(files.filter(([, text]) => bad.test(text)).map(([path]) => path)).toEqual([]);
	});

	it('the ImageJ.JS viewer (which had to stay clear of the token) is gone', () => {
		// It was removed with the old editor paths (ROI editor plan Task 13); the desktop editor
		// replaces it, so no third-party viewer page sees an engine URL.
		expect(sources['/src/lib/components/viewer/ImageJViewer.svelte']).toBeUndefined();
	});

	it('no legacy viewer code', () => {
		const legacy = /imjoy|from ['"]ol[/'"]|import\(['"]ol\/|ImageJViewer|MaskOverlay|ChannelControls|MaskEditor\b|launchNapari/;
		const own = '/src/lib/api/base.test.ts';
		const hits = Object.entries(sources).filter(([path, text]) => path !== own && legacy.test(text));
		expect(hits.map(([path]) => path)).toEqual([]);
	});

	it('app.html sends no Referer', async () => {
		const html = (await import('../../app.html?raw')).default as string;
		expect(html).toContain('<meta name="referrer" content="no-referrer" />');
	});

	it('the token is never persisted or logged', () => {
		const src = sources['/src/lib/api/base.ts'];
		expect(src).toBeTruthy();
		expect(src).not.toMatch(/localStorage|sessionStorage|console\./);
	});
});

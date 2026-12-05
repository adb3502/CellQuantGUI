import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';

const { gotoMock, fetchMock } = vi.hoisted(() => ({ gotoMock: vi.fn(), fetchMock: vi.fn() }));
vi.mock('$app/navigation', () => ({ goto: gotoMock }));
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
vi.mock('plotly.js-dist-min', () => ({ react: vi.fn(async () => {}), relayout: vi.fn(), purge: vi.fn() }));

import { setEngineForTest } from '$api/base';
import { sessionId } from '$stores/session';
import { conditions } from '$stores/experiment';
import { videoSummary } from '$stores/video';
import { runCommand } from '$lib/shell/commands';
import { buttonByText, legacyIn, mountRoute, settle, type Mounted } from '$lib/components/workspace/route-test';
import { getControl, focusControl } from '$lib/shell/controls';
import { kbControlIds, roundTrip } from '$lib/ai/roundtrip-test';
import Page from './+page.svelte';

const CONDS = [{ name: 'Ctrl', n_image_sets: 1, image_sets: [{ base_name: 'rec01', channels: {} }] }];

function respond(url: string): Response {
	if (url.includes('/video/info')) return new Response(JSON.stringify({ n_frames: 5, has_rois: false, n_cells: 0 }));
	if (url.includes('/video/run')) return new Response(JSON.stringify({ task_id: 'v1' }));
	if (url.includes('/frame')) return new Response(new Blob(['x']));
	return new Response('{}', { status: 404 });
}

describe('Video workspace', () => {
	let m: Mounted;

	beforeEach(() => {
		gotoMock.mockReset();
		fetchMock.mockReset();
		fetchMock.mockImplementation(async (u: string) => respond(String(u)));
		vi.stubGlobal('fetch', fetchMock);
		globalThis.URL.createObjectURL = vi.fn(() => 'blob:x');
		globalThis.URL.revokeObjectURL = vi.fn();
		setEngineForTest({ state: 'Ready', base_url: 'http://127.0.0.1:5123', token: 't', error: null, log_path: '' });
		sessionId.set('s1');
		conditions.set(CONDS as never);
		videoSummary.set([]);
	});

	afterEach(() => {
		m?.destroy();
		sessionId.set(null);
		conditions.set([]);
		vi.unstubAllGlobals();
	});

	async function open() {
		m = mountRoute(Page);
		await settle();
		flushSync();
		await settle();
		flushSync();
	}

	function frameLabel() {
		return m.page.querySelector('[data-testid="video-preview"] .scrubber .frame-label')!.textContent!.trim();
	}

	it('renders inside <Workspace id="video"> with its panels and no legacy classes', async () => {
		await open();
		expect(m.page.querySelector('.cq-workspace[data-workspace="video"]')).not.toBeNull();
		const titles = [...m.page.querySelectorAll('.cq-panel-head .title')].map((t) => t.textContent);
		expect(titles).toEqual(['Parameters', 'Preview', 'Traces', 'Response stats', 'Per-cell results']);
		expect(legacyIn(m.page)).toEqual([]);
	});

	it('without a project the empty state links to Setup', () => {
		conditions.set([]);
		m = mountRoute(Page);
		buttonByText(m.page, 'Go to Setup')!.click();
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
	});

	it('← / → step frames when focus is not in a field, and not while typing', async () => {
		await open();
		expect(frameLabel()).toMatch(/^1\/5/);
		document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
		flushSync();
		expect(frameLabel()).toMatch(/^2\/5/);
		const field = m.page.querySelector('#v-diam') as HTMLInputElement;
		field.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }));
		flushSync();
		expect(frameLabel()).toMatch(/^2\/5/);
		document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }));
		flushSync();
		expect(frameLabel()).toMatch(/^1\/5/);
	});

	it('asks for stale video ROIs at the top of the centre column; no Edit ROIs outside the desktop app', async () => {
		await open();
		// The StaleBanner renders nothing until the engine reports an edited video; it asks once.
		expect(fetchMock.mock.calls.some(([u]) => String(u).includes('/editor/') && String(u).includes('/stale'))).toBe(true);
		const centre = m.page.querySelector('[data-dock-item="centre"]')!;
		expect(centre.querySelector('[data-testid="video-preview"]')).not.toBeNull();
		expect(m.ctx.querySelector('[data-testid="edit-rois"]')).toBeNull(); // the browser has no editor
	});

	it('run.main starts video analysis with the parameters', async () => {
		await open();
		expect(await runCommand('run.main')).toBe(true);
		await settle();
		const call = fetchMock.mock.calls.find(([u]) => String(u).includes('/video/run'));
		expect(call).toBeDefined();
		expect(JSON.parse((call![1] as RequestInit).body as string)).toMatchObject({ projection: 'max', diameter: 30, baseline_mode: 'fraction', event_threshold_sigma: 3 });
	});

	it('registers every Video control of the knowledge base; a proposal applies through the page’s own field', async () => {
		m = mountRoute(Page);
		await settle();
		for (const id of kbControlIds('video')) expect(getControl(id), id).toBeDefined();
		const r = await roundTrip('video.diameter', 45);
		expect(r).toMatchObject({ result: { state: 'applied' }, from: 30, after: 45 });
		flushSync();
		expect(Number((m.page.querySelector('#v-diam') as HTMLInputElement).value)).toBe(45);
		expect((await roundTrip('video.diameter', 1000)).after).toBe(45); // above the field's 300 px
		expect((await roundTrip('video.baseline_mode', 'nope')).result.state).toBe('failed');
		const stale = await roundTrip('video.event_threshold_sigma', 4, { refuse: { status: 409, stale: ['video.event_threshold_sigma'] } });
		expect(stale.result.state).toBe('stale');
		expect(stale.after).toBe(stale.from);
	});

});

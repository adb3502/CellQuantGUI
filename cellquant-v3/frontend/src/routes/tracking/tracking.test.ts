import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { get } from 'svelte/store';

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

import { setEngineForTest } from '$api/base';
import { sessionId } from '$stores/session';
import { conditions, selectedCondition } from '$stores/experiment';
import { trackingSummary, totalFrames, currentFrame } from '$stores/tracking';
import { runCommand } from '$lib/shell/commands';
import { buttonByText, legacyIn, mountRoute, settle, type Mounted } from '$lib/components/workspace/route-test';
import { getControl, focusControl } from '$lib/shell/controls';
import { kbControlIds, roundTrip } from '$lib/ai/roundtrip-test';
import Page from './+page.svelte';

describe('Tracking workspace', () => {
	let m: Mounted;

	beforeEach(() => {
		gotoMock.mockReset();
		fetchMock.mockReset();
		fetchMock.mockImplementation(async () => new Response(JSON.stringify({ task_id: 't1' })));
		vi.stubGlobal('fetch', fetchMock);
		setEngineForTest({ state: 'Ready', base_url: 'http://127.0.0.1:5123', token: 't', error: null, log_path: '' });
		sessionId.set('s1');
		conditions.set([{ name: 'Timelapse', n_image_sets: 3, image_sets: [] }] as never);
		selectedCondition.set(null);
		trackingSummary.set(null);
		totalFrames.set(0);
		currentFrame.set(0);
	});

	afterEach(() => {
		m?.destroy();
		sessionId.set(null);
		conditions.set([]);
		vi.unstubAllGlobals();
	});

	it('renders inside <Workspace id="tracking"> with its panels and no legacy classes', () => {
		m = mountRoute(Page);
		expect(m.page.querySelector('.cq-workspace[data-workspace="tracking"]')).not.toBeNull();
		const titles = [...m.page.querySelectorAll('.cq-panel-head .title')].map((t) => t.textContent);
		expect(titles).toEqual(['Trackastra', 'Results', 'Timelapse viewer', 'Frames']);
		expect(legacyIn(m.page)).toEqual([]);
	});

	it('without a project the empty state links to Setup', () => {
		sessionId.set(null);
		m = mountRoute(Page);
		buttonByText(m.page, 'Go to Setup')!.click();
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
	});

	it('playback controls live in the context bar and step frames', () => {
		trackingSummary.set({ condition: 'Timelapse', n_frames: 3, n_tracks: 5, frame_names: ['f0', 'f1', 'f2'] });
		totalFrames.set(3);
		m = mountRoute(Page);
		const playback = m.ctx.querySelector('[data-testid="tracking-playback"]')!;
		expect(playback.querySelector('[aria-label="Play"]')).not.toBeNull();
		(playback.querySelector('[aria-label="Next frame"]') as HTMLButtonElement).click();
		flushSync();
		expect(get(currentFrame)).toBe(1);
		expect(m.page.querySelector('[data-testid="tracking-viewer"]')!.textContent).toContain('Frame: f1');
		expect(m.page.querySelector('[data-testid="tracking-frames"] [aria-selected="true"]')!.textContent).toContain('f1');
	});

	it('run.main runs tracking for the chosen condition with the chosen mode', async () => {
		m = mountRoute(Page);
		expect(await runCommand('run.main')).toBe(false); // no condition yet
		const sel = m.ctx.querySelector('[data-testid="tracking-condition"]') as HTMLSelectElement;
		sel.value = 'Timelapse';
		sel.dispatchEvent(new Event('change', { bubbles: true }));
		flushSync();
		(m.page.querySelector('input[type=radio][value="ilp"]') as HTMLInputElement).click();
		flushSync();
		expect(await runCommand('run.main')).toBe(true);
		await settle();
		const call = fetchMock.mock.calls.find(([u]) => String(u).includes('tracking'));
		expect(JSON.parse((call![1] as RequestInit).body as string)).toMatchObject({ condition: 'Timelapse', mode: 'ilp' });
	});

	it('keeps a marked slot for the View masks button', () => {
		m = mountRoute(Page);
		expect(m.ctx.querySelector('[data-slot="tracking-view-masks"]')).not.toBeNull();
	});

	it('registers every Tracking control of the knowledge base; a proposal applies through the page', async () => {
		m = mountRoute(Page);
		await settle();
		for (const id of kbControlIds('tracking')) expect(getControl(id), id).toBeDefined();
		const r = await roundTrip('tracking.mode', 'greedy_nodiv');
		expect(r).toMatchObject({ result: { state: 'applied' }, after: 'greedy_nodiv' });
		expect(r.sent.current[0].value).toBe(r.from);
		flushSync();
		expect((m.page.querySelector('[data-cq-control="tracking.mode"] input:checked') as HTMLInputElement).value).toBe('greedy_nodiv');
		expect((await roundTrip('tracking.mode', 'magic')).result.state).toBe('failed');
		expect((await roundTrip('tracking.model', 'other')).result.state).toBe('failed');
		expect(focusControl('tracking.mode')).toBe(true);
		expect(document.activeElement).toBe(m.page.querySelector('[data-cq-control="tracking.mode"] input:checked'));
		await roundTrip('tracking.mode', 'greedy');
	});

});

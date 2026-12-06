import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { get } from 'svelte/store';

const { gotoMock, fetchMock } = vi.hoisted(() => ({ gotoMock: vi.fn(), fetchMock: vi.fn() }));
vi.mock('$app/navigation', () => ({ goto: gotoMock }));

import { setEngineForTest } from '$api/base';
import { sessionId } from '$stores/session';
import { conditions } from '$stores/experiment';
import { runCommand, commands } from '$lib/shell/commands';
import { buttonByText, legacyIn, mountRoute, settle, type Mounted } from '$lib/components/workspace/route-test';
import Page from './+page.svelte';

const CONDS = [
	{
		name: 'Ctrl',
		image_sets: [
			{ base_name: 'Ctrl_s01', channels: { C1: 'a', C2: 'b' } },
			{ base_name: 'Ctrl_s02', channels: { C1: 'a', C2: 'b' } }
		]
	}
];

describe('Heatmaps workspace', () => {
	let m: Mounted;

	beforeEach(() => {
		gotoMock.mockReset();
		fetchMock.mockReset();
		fetchMock.mockImplementation(async (u: string) =>
			String(u).includes('cell-data')
				? new Response(JSON.stringify({ cells: { '7': { C1_CTCF: 12.5, C1_MeanIntensity: 3, is_dim: true } } }))
				: new Response('', { status: 200, headers: { 'X-Vmin': '1', 'X-Vmax': '9' } })
		);
		vi.stubGlobal('fetch', fetchMock);
		setEngineForTest({ state: 'Ready', base_url: 'http://127.0.0.1:5123', token: 't', error: null, log_path: '' });
		sessionId.set('s1');
		conditions.set(CONDS as never);
	});

	afterEach(() => {
		m?.destroy();
		sessionId.set(null);
		conditions.set([]);
		vi.unstubAllGlobals();
	});

	it('renders inside <Workspace id="heatmaps"> with one panel per heatmap and no legacy classes', async () => {
		m = mountRoute(Page);
		await settle();
		flushSync();
		expect(m.page.querySelector('.cq-workspace[data-workspace="heatmaps"]')).not.toBeNull();
		const titles = [...m.page.querySelectorAll('.cq-panel-head .title')].map((t) => t.textContent);
		expect(titles).toEqual(['Mean intensity', 'CTCF', 'Background regions', 'Cell inspector']);
		expect(m.page.querySelectorAll('[data-testid="heatmap-grid"] button').length).toBeGreaterThanOrEqual(3);
		expect([...m.page.querySelectorAll('button')].filter((b) => b.textContent?.includes('Save PNG…'))).toHaveLength(3);
		expect(legacyIn(m.page)).toEqual([]);
	});

	it('asks for heatmaps only of a channel the results measured (no 404 for the segmentation channel)', async () => {
		fetchMock.mockImplementation(async (u: string) =>
			String(u).includes('cell-data')
				? new Response(JSON.stringify({ cells: { '7': { C2_CTCF: 4, C2_MeanIntensity: 2, C2_Background: 1 } } }))
				: new Response('', { status: 200, headers: { 'X-Vmin': '1', 'X-Vmax': '9' } })
		);
		m = mountRoute(Page);
		for (let i = 0; i < 4; i++) { await settle(); flushSync(); }
		const asked = fetchMock.mock.calls.map((c) => String(c[0])).filter((u) => /heatmap-image|background-regions/.test(u));
		expect(asked.length).toBeGreaterThan(0);
		expect(asked.every((u) => u.includes('channel=C2'))).toBe(true);
		const srcs = [...m.page.querySelectorAll('img.heatmap-img')].map((i) => i.getAttribute('src') ?? '');
		expect(srcs.length).toBe(3);
		expect(srcs.every((s) => s.includes('channel=C2'))).toBe(true);
	});

	it('without a project the empty state links to Setup', () => {
		sessionId.set(null);
		m = mountRoute(Page);
		buttonByText(m.page, 'Go to Setup')!.click();
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
	});

	it('the selectors live in the context bar and image.next / image.prev step the image set', async () => {
		m = mountRoute(Page);
		await settle();
		flushSync();
		const set = m.ctx.querySelector('[data-testid="heatmap-imageset"]') as HTMLSelectElement;
		expect(set.value).toBe('Ctrl_s01');
		expect(get(commands).has('image.next')).toBe(true);
		expect(await runCommand('image.next')).toBe(true);
		flushSync();
		expect(set.value).toBe('Ctrl_s02');
		expect(await runCommand('image.next')).toBe(false); // last one: disabled
		expect(await runCommand('image.prev')).toBe(true);
		flushSync();
		expect(set.value).toBe('Ctrl_s01');
	});

	it('the cell inspector invites a click until a cell is selected', async () => {
		m = mountRoute(Page);
		await settle();
		flushSync();
		expect(m.page.querySelector('[data-testid="heatmap-inspector"]')!.textContent).toContain('Click a cell in any heatmap');
	});
});

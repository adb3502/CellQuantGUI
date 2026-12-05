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

import { setEngineForTest } from '$api/base';
import { sessionId } from '$stores/session';
import { resetNellieState } from '$stores/nellie';
import { runCommand } from '$lib/shell/commands';
import { buttonByText, legacyIn, mountRoute, settle, type Mounted } from '$lib/components/workspace/route-test';
import { getControl, focusControl } from '$lib/shell/controls';
import { kbControlIds, roundTrip } from '$lib/ai/roundtrip-test';
import Page from './+page.svelte';

const TOTAL = 1234;
function page(p: number, perPage: number) {
	const start = p * perPage;
	const n = Math.max(0, Math.min(perPage, TOTAL - start));
	return {
		page: p,
		per_page: perPage,
		total_rows: TOTAL,
		total_pages: Math.ceil(TOTAL / perPage),
		columns: ['cell_id', 'nellie_org_area_mean'],
		data: Array.from({ length: n }, (_, i) => ({ cell_id: start + i, nellie_org_area_mean: (start + i) / 10 }))
	};
}

function respond(url: string): Response {
	const m = url.match(/\/nellie\/results\/[^/]+\/page\/(\d+)\?per_page=(\d+)/);
	if (m) return new Response(JSON.stringify(page(Number(m[1]), Number(m[2]))));
	if (url.includes('/nellie/summary')) return new Response(JSON.stringify({ total_cells: TOTAL, per_condition: [{ condition: 'A', n_cells: TOTAL, mean_n_organelles: 4.2 }] }));
	if (url.includes('/nellie/run')) return new Response(JSON.stringify({ task_id: 'n1' }));
	return new Response('{}');
}

describe('Nellie workspace', () => {
	let m: Mounted;

	beforeEach(() => {
		gotoMock.mockReset();
		fetchMock.mockReset();
		fetchMock.mockImplementation(async (u: string) => respond(String(u)));
		vi.stubGlobal('fetch', fetchMock);
		setEngineForTest({ state: 'Ready', base_url: 'http://127.0.0.1:5123', token: 't', error: null, log_path: '' });
		sessionId.set('s1');
		resetNellieState();
	});

	afterEach(() => {
		m?.destroy();
		sessionId.set(null);
		vi.unstubAllGlobals();
	});

	it('renders inside <Workspace id="nellie"> with its panels and no legacy classes', () => {
		m = mountRoute(Page);
		expect(m.page.querySelector('.cq-workspace[data-workspace="nellie"]')).not.toBeNull();
		const titles = [...m.page.querySelectorAll('.cq-panel-head .title')].map((t) => t.textContent);
		expect(titles).toEqual(['Parameters', 'Status', 'Per-cell features', 'Per-condition summary']);
		expect(legacyIn(m.page)).toEqual([]);
	});

	it('without a project the empty state links to Setup', () => {
		sessionId.set(null);
		m = mountRoute(Page);
		buttonByText(m.page, 'Go to Setup')!.click();
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
	});

	it('per-cell features cover all rows through pagedSource, not the first 500', async () => {
		m = mountRoute(Page);
		buttonByText(m.ctx, 'Load previous')!.click();
		await settle();
		flushSync();
		await new Promise((r) => setTimeout(r, 100));
		flushSync();
		const table = m.page.querySelector('[data-testid="nellie-features-table"]')!;
		expect(table.getAttribute('aria-rowcount')).toBe(String(TOTAL + 1));
		expect(m.page.querySelector('[data-testid="nellie-features"]')!.textContent).toContain('1,234 rows');
	});

	it('run.main sends the parameters, pixel sizes as numbers', async () => {
		m = mountRoute(Page);
		const pxy = m.page.querySelector('#pxy') as HTMLInputElement;
		pxy.value = '0.108';
		pxy.dispatchEvent(new Event('input', { bubbles: true }));
		pxy.dispatchEvent(new FocusEvent('blur'));
		flushSync();
		expect(await runCommand('run.main')).toBe(true);
		await settle();
		const call = fetchMock.mock.calls.find(([u]) => String(u).includes('/nellie/run'));
		const body = JSON.parse((call![1] as RequestInit).body as string).nellie_params;
		expect(body).toMatchObject({
			device: 'auto',
			pixel_size_xy: 0.108,
			pixel_size_z: null,
			include_levels: ['organelle', 'branch']
		});
	});

	it('parameters carry their knowledge-base anchors', () => {
		m = mountRoute(Page);
		const ids = [...m.page.querySelectorAll('[data-cq-control]')].map((e) => e.getAttribute('data-cq-control'));
		expect(ids).toEqual(
			expect.arrayContaining(['nellie.channel_suffix', 'nellie.device', 'nellie.include_levels', 'nellie.remove_edges', 'nellie.otsu_thresh_intensity', 'nellie.low_memory', 'nellie.pixel_size_xy', 'nellie.pixel_size_z', 'nellie.time_interval'])
		);
	});

	it('registers every Nellie control of the knowledge base; a proposal applies through the page', async () => {
		m = mountRoute(Page);
		await settle();
		for (const id of kbControlIds('nellie')) expect(getControl(id), id).toBeDefined();
		const r = await roundTrip('nellie.pixel_size_xy', 0.108);
		expect(r).toMatchObject({ result: { state: 'applied' }, from: null, after: 0.108 });
		flushSync();
		expect((m.page.querySelector('#pxy') as HTMLInputElement).value).toBe('0.108');
		expect((await roundTrip('nellie.pixel_size_xy', -1)).after).toBe(0.108);
		const levels = await roundTrip('nellie.include_levels', ['organelle']);
		expect(levels).toMatchObject({ from: ['organelle', 'branch'], after: ['organelle'] });
		expect((await roundTrip('nellie.device', 'tpu')).result.state).toBe('failed');
	});

});

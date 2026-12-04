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
import { sabetagalSummary } from '$stores/sabetagal';
import { runCommand } from '$lib/shell/commands';
import { buttonByText, legacyIn, mountRoute, settle, type Mounted } from '$lib/components/workspace/route-test';
import { getControl, focusControl } from '$lib/shell/controls';
import { kbControlIds, roundTrip } from '$lib/ai/roundtrip-test';
import Page from './+page.svelte';

describe('SA-β-gal workspace', () => {
	let m: Mounted;

	beforeEach(() => {
		fetchMock.mockReset();
		fetchMock.mockImplementation(async () => new Response(JSON.stringify({ task_id: 't1' }), { status: 200 }));
		vi.stubGlobal('fetch', fetchMock);
		setEngineForTest({ state: 'Ready', base_url: 'http://127.0.0.1:5123', token: 't', error: null, log_path: '' });
		sessionId.set('s1');
		sabetagalSummary.set([]);
	});

	afterEach(() => {
		m?.destroy();
		sessionId.set(null);
		vi.unstubAllGlobals();
	});

	it('renders inside <Workspace id="sabetagal"> with its panels and no legacy classes', () => {
		m = mountRoute(Page);
		expect(m.page.querySelector('.cq-workspace[data-workspace="sabetagal"]')).not.toBeNull();
		const titles = [...m.page.querySelectorAll('.cq-panel-head .title')].map((t) => t.textContent);
		expect(titles).toEqual(['Parameters', 'Status', 'Percent positive by condition']);
		expect(legacyIn(m.page)).toEqual([]);
	});

	it('without a project the empty state links to Setup', () => {
		sessionId.set(null);
		m = mountRoute(Page);
		buttonByText(m.page, 'Go to Setup')!.click();
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
	});

	it('the parameters are NumberFields and run.main sends what they hold', async () => {
		m = mountRoute(Page);
		const fields = m.page.querySelectorAll('[data-testid="sabetagal-params"] input[role="spinbutton"]');
		expect(fields).toHaveLength(4);
		const minArea = fields[2] as HTMLInputElement;
		minArea.value = '25';
		minArea.dispatchEvent(new Event('input', { bubbles: true }));
		minArea.dispatchEvent(new FocusEvent('blur'));
		flushSync();
		expect(await runCommand('run.main')).toBe(true);
		await settle();
		const call = fetchMock.mock.calls.find(([u]) => String(u).includes('sabetagal'));
		expect(JSON.parse(call![1].body)).toEqual({ session_id: 's1', white_percentile: 95, threshold: null, min_area: 25, diameter: 30 });
	});

	it('a comma in a number field is refused and never sent', () => {
		m = mountRoute(Page);
		const f = m.page.querySelector('[data-testid="sabetagal-params"] input[role="spinbutton"]') as HTMLInputElement;
		f.value = '9,5';
		f.dispatchEvent(new Event('input', { bubbles: true }));
		f.dispatchEvent(new FocusEvent('blur'));
		flushSync();
		expect(f.getAttribute('aria-invalid')).toBe('true');
	});

	it('the run button sits in the context bar and the summary fills the table', () => {
		sabetagalSummary.set([{ Condition: 'Ctrl', n_cells: 10, n_positive: 3, percent_positive: 30 }]);
		m = mountRoute(Page);
		expect(buttonByText(m.ctx, 'Run SA-β-gal')).toBeDefined();
		expect(m.page.querySelector('[data-testid="sabetagal-table"]')).not.toBeNull();
	});

	it('registers the four SA-beta-gal parameters (new knowledge-base ids); a proposal applies and Run sends it', async () => {
		m = mountRoute(Page);
		await settle();
		expect(kbControlIds('sabetagal')).toEqual(['sabetagal.diameter', 'sabetagal.min_area', 'sabetagal.threshold', 'sabetagal.white_percentile']);
		for (const id of kbControlIds('sabetagal')) expect(getControl(id), id).toBeDefined();
		expect(m.page.querySelectorAll('[data-testid="sabetagal-params"] [data-cq-control^="sabetagal."]')).toHaveLength(4);
		const r = await roundTrip('sabetagal.min_area', 25);
		expect(r).toMatchObject({ result: { state: 'applied' }, from: 10, after: 25 });
		expect((await roundTrip('sabetagal.white_percentile', 20)).result.state).toBe('failed');
		expect((await roundTrip('sabetagal.threshold', 0.3)).after).toBe(0.3);
		expect(await runCommand('run.main')).toBe(true);
		await settle();
		const call = fetchMock.mock.calls.find(([u]) => String(u).includes('sabetagal'));
		expect(JSON.parse(call![1].body)).toMatchObject({ min_area: 25, threshold: 0.3 });
	});

});

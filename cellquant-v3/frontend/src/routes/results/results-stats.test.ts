import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import contract from '$lib/components/charts/figure/stats-contract.json';

const { chartMock, statsMock } = vi.hoisted(() => ({ chartMock: vi.fn(), statsMock: vi.fn() }));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
vi.mock('$api/client', async (orig) => ({
	...(await orig<typeof import('$api/client')>()),
	getResultsPage: vi.fn().mockResolvedValue({ page: 0, per_page: 500, total_rows: 0, total_pages: 1, unfiltered_rows: 0, columns: [], data: [], row_ids: [], version: 'v1' }),
	getChartData: chartMock,
	getStatistics: statsMock,
	getResultsSummary: vi.fn().mockRejectedValue(new Error('none')),
	getQCSummary: vi.fn().mockRejectedValue(new Error('none')),
	getVideoPerVideo: vi.fn().mockRejectedValue(new Error('none')),
	getVideoPerCondition: vi.fn().mockRejectedValue(new Error('none'))
}));

import { sessionId } from '$stores/session';
import Page from './+page.svelte';
import WithContextBar from '$lib/components/studio/__fixtures__/WithContextBar.svelte';

const tick = (ms = 20) => new Promise((r) => setTimeout(r, ms));
const rows = (contract.rows as unknown as Record<string, Record<string, unknown>[]>).four;
const result = (contract.cases[0] as unknown as { result: unknown }).result;

function deferred<T>() {
	let resolve!: (v: T) => void;
	let reject!: (e: unknown) => void;
	const promise = new Promise<T>((a, b) => ((resolve = a), (reject = b)));
	return { promise, resolve, reject };
}

describe('results figure export and the statistics', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;
	beforeEach(() => {
		vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} });
		chartMock.mockReset();
		statsMock.mockReset();
		chartMock.mockResolvedValue({ columns: Object.keys(rows[0]), data: rows, total_rows: rows.length });
		sessionId.set('s1');
		target = document.createElement('div');
		document.body.append(target);
	});
	afterEach(() => {
		unmount(app);
		target.remove();
		sessionId.set(null);
		vi.unstubAllGlobals();
	});

	const saveSvg = () => {
		if (!document.querySelector('[data-testid=figure-save-svg]')) {
			const el = target.querySelector('[data-testid=figure-export]') as HTMLElement;
			(el.tagName === 'BUTTON' ? el : (el.querySelector('button') as HTMLElement)).click();
			flushSync();
		}
		return document.querySelector('[data-testid=figure-save-svg]') as HTMLButtonElement;
	};
	async function settle() {
		await tick(60);
		flushSync();
	}

	it('export waits for the statistics, waits again after Refresh, and goes ahead with a note when they fail', async () => {
		const first = deferred<unknown>();
		statsMock.mockReturnValueOnce(first.promise);
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		await settle();
		expect(statsMock).toHaveBeenCalled();
		expect(saveSvg().disabled).toBe(true);

		first.resolve(result);
		await settle();
		expect(saveSvg().disabled).toBe(false);

		// Refresh reloads the same data: the old answer must not be drawn or exported on it.
		const second = deferred<unknown>();
		statsMock.mockReturnValue(second.promise);
		(target.querySelector('[aria-label="Refresh results"]') as HTMLButtonElement).click();
		await settle();
		expect(saveSvg().disabled).toBe(true);

		second.reject(new Error('The engine refused the request'));
		await settle();
		expect(saveSvg().disabled).toBe(false);
	});
});

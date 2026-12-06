import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';

const { pageMock, csvMock, gotoMock } = vi.hoisted(() => ({ pageMock: vi.fn(), csvMock: vi.fn(), gotoMock: vi.fn() }));
vi.mock('$app/navigation', () => ({ goto: gotoMock }));
vi.mock('$api/client', async (orig) => ({
	...(await orig<typeof import('$api/client')>()),
	getResultsPage: pageMock,
	getChartData: vi.fn().mockRejectedValue(new Error('none')),
	getResultsSummary: vi.fn().mockRejectedValue(new Error('none')),
	getQCSummary: vi.fn().mockRejectedValue(new Error('none')),
	getVideoPerVideo: vi.fn().mockRejectedValue(new Error('none')),
	getVideoPerCondition: vi.fn().mockRejectedValue(new Error('none')),
	exportCsv: csvMock,
	exportExcel: vi.fn()
}));

import { resultsQueryString } from '$api/client';
import { sessionId } from '$stores/session';
import { runCommand } from '$lib/shell/commands';
import { buildColumns, editorLink, isFlagColumn, isFlagged, NO_FILTERS, resultsSource, ROW_KEY, toQuery } from './results-query';
import Page from '../../../routes/results/+page.svelte';
import WithContextBar from '$lib/components/studio/__fixtures__/WithContextBar.svelte';

const tick = (ms = 20) => new Promise((r) => setTimeout(r, ms));
const page = (rows: Record<string, unknown>[], ids: number[], version = 'v1', total = rows.length) => ({
	page: 0, per_page: 500, total_rows: total, total_pages: 1, unfiltered_rows: 9,
	columns: ['Condition', 'ImageSet', 'CellID', 'Area', 'TMRM_CTCF', 'is_outlier_TMRM'], data: rows, row_ids: ids, version
});

describe('results flags', () => {
	it('has_nucleus flags a cell when false (no nucleus found); the other flags when true', () => {
		expect(isFlagColumn('has_nucleus')).toBe(true);
		expect(isFlagged('has_nucleus', false)).toBe(true);
		expect(isFlagged('has_nucleus', true)).toBe(false);
		expect(isFlagged('has_nucleus', null)).toBe(false);
		for (const col of ['is_outlier_GFP', 'is_saturated', 'is_dim', 'low_confidence_background']) {
			expect(isFlagColumn(col)).toBe(true);
			expect(isFlagged(col, true)).toBe(true);
			expect(isFlagged(col, false)).toBe(false);
		}
		expect(isFlagColumn('GFP_Nuc_CTCF')).toBe(false);
	});

	it('colours only the flagging value of a flag column', () => {
		const [nuc, dim] = buildColumns(['has_nucleus', 'is_dim']);
		expect(nuc.tag!(false)).toEqual({ tone: 'bad', text: 'false' });
		expect(nuc.tag!(true)).toEqual({ tone: 'muted', text: 'TRUE' });
		expect(dim.tag!(true)).toEqual({ tone: 'bad', text: 'TRUE' });
		expect(dim.tag!(false)).toEqual({ tone: 'muted', text: 'false' });
		expect(nuc.tag!(null)).toBeNull();
	});
});

describe('results query', () => {
	it('the table fetches pages with the current sort, filters and Show flagged', () => {
		const q = toQuery({ col: 'TMRM_CTCF', desc: true }, false, {
			condition: 'H2O2', min: { Area: 100 }, flags: { is_outlier_TMRM: 'false' }
		});
		const s = decodeURIComponent(resultsQueryString(q, 500));
		expect(s).toContain('per_page=500');
		expect(s).toContain('sort=TMRM_CTCF');
		expect(s).toContain('desc=true');
		expect(s).toContain('hide_flagged=true');
		expect(s).toContain('conditions=H2O2');
		expect(JSON.parse(new URLSearchParams(resultsQueryString(q)).get('filters')!)).toEqual([
			{ col: 'Area', op: 'ge', value: 100 },
			{ col: 'is_outlier_TMRM', op: 'is_false', value: null }
		]);
		// Show flagged on: hide_flagged=false is still sent (the view path gives row ids and a version).
		expect(resultsQueryString(toQuery(null, true, NO_FILTERS))).toBe('?hide_flagged=false');
		expect(resultsQueryString()).toBe(''); // the old request, byte for byte
	});

	it('Include outliers applies to exports only (it is never part of the table query)', () => {
		expect(resultsQueryString(toQuery(null, true, NO_FILTERS))).not.toContain('outlier');
	});

	it('rows carry the engine row id as their key, so a selection survives a re-sort', async () => {
		const fetch = vi.fn().mockResolvedValue(page([{ CellID: 7 }, { CellID: 3 }], [41, 12]));
		const src = resultsSource(fetch, () => toQuery(null, true, NO_FILTERS), () => {});
		src.ensure(0, 2);
		await tick(80);
		expect(src.get(0)?.[ROW_KEY]).toBe(41);
		expect(src.keyOf!(src.get(1)!)).toBe(12);
		expect(fetch.mock.calls[0][3]).toBeInstanceOf(AbortSignal);
	});

	it('flag columns are TRUE / false tags; mito_corrected too; numbers are right-aligned mono', () => {
		const cols = buildColumns(['Condition', 'Area', 'is_dim', 'mito_corrected', 'is_excluded'], { Condition: 'a', Area: 1.5, is_excluded: true });
		const by = Object.fromEntries(cols.map((c) => [c.id, c]));
		expect(by.is_dim.tag!(true)).toEqual({ tone: 'bad', text: 'TRUE' });
		expect(by.mito_corrected.tag!(false)).toEqual({ tone: 'muted', text: 'false' });
		expect(by.is_excluded.tag).toBeUndefined();
		expect(by.Area.align).toBe('right');
		expect(by.Area.mono).toBe(true);
	});

	it('Open in Edit goes to the editor deep link of the row', () => {
		expect(editorLink({ Condition: 'H2O2 100uM', ImageSet: 's04', CellID: 2 })).toBe('/editor?condition=H2O2+100uM&base=s04&kind=cell');
		expect(editorLink({ CellID: 2 })).toBeNull();
	});
});

describe('results page', () => {
	let target: HTMLElement;
	let app: ReturnType<typeof mount>;
	beforeEach(() => {
		pageMock.mockReset();
		csvMock.mockReset();
		sessionId.set('s1');
		target = document.createElement('div');
		document.body.append(target);
	});
	afterEach(() => {
		unmount(app);
		target.remove();
		sessionId.set(null);
	});

	async function render() {
		pageMock.mockResolvedValue(page([{ Condition: 'a', ImageSet: 's1', CellID: 1, Area: 10, TMRM_CTCF: 2.5, is_outlier_TMRM: true }], [0]));
		app = mount(WithContextBar, { target, props: { page: Page } });
		flushSync();
		await tick(120);
		flushSync();
	}

	it('renders the virtual table inside <Workspace id="results">, with every former chart as a choice', async () => {
		await render();
		expect(target.querySelector('.cq-workspace[data-workspace=results] [data-testid=results-table]')).not.toBeNull();
		const kinds = target.querySelector('[data-testid=results-chart-kind]') as HTMLSelectElement;
		expect([...kinds.options].map((o) => o.textContent?.trim())).toEqual([
			'Distribution', 'Scatter', 'Spatial', 'Background', 'QC summary', 'Per-FOV', 'JC-1'
		]);
		for (const legacy of ['.stat-card', '.tab-bar', '.results-table', '.pagination'])
			expect(target.querySelector(legacy), legacy).toBeNull();
		expect(target.querySelector('[data-testid=results-stale-slot]')).not.toBeNull();
	});

	it('Show flagged off asks the engine to hide flagged rows; the count follows the engine', async () => {
		await render();
		expect(pageMock.mock.calls[0][2].hideFlagged).toBe(false);
		const box = [...target.querySelectorAll('.cq-check')].find((l) => l.textContent?.includes('Show flagged'))!.querySelector('input')!;
		pageMock.mockResolvedValue(page([], [], 'v1', 0));
		box.click();
		flushSync();
		await tick(120);
		flushSync();
		expect(pageMock.mock.lastCall![2].hideFlagged).toBe(true);
		expect(target.querySelector('[data-testid=results-count]')!.textContent).toContain('0 of 9 rows');
	});

	it('Export CSV (command and button) exports with Include outliers', async () => {
		await render();
		const include = [...target.querySelectorAll('.cq-check')].find((l) => l.textContent?.includes('Include outliers'))!.querySelector('input')!;
		include.click();
		flushSync();
		expect(await runCommand('file.export-csv')).toBe(true);
		expect(csvMock).toHaveBeenCalledWith('s1', true);
		// The table's own query is untouched by Include outliers.
		expect(pageMock.mock.calls.every((c) => !('includeOutliers' in c[2]))).toBe(true);
	});
});

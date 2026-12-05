/**
 * jsdom has no layout: element heights are 0 and nothing scrolls by itself. The table falls back to
 * a 600 px viewport until it measures one, and these tests drive scrolling by setting scrollTop and
 * dispatching `scroll`, so the window maths, the DOM row count, the ARIA structure and the keyboard
 * model are all checked here. What needs a real browser (checked by Task 27's perf harness, not here):
 * wheel and scrollbar-drag frame times, the sticky header actually sticking, text crispness at
 * 125 % / 150 %, and the real clipboard.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { readable, writable } from 'svelte/store';
import { cleanup, click, html, key, render } from './test-utils';
import { arraySource, pagedSource, type PageResult, type Row, type RowSource } from './sources';
import { reactive } from './test-state.svelte';
import { _resetPersistedForTests, flushPersisted } from '$lib/shell/persist';
import VirtualTable, { type Column } from './VirtualTable.svelte';

const { toastMock } = vi.hoisted(() => ({ toastMock: vi.fn() }));
vi.mock('$stores/toast', () => ({ showToast: toastMock }));

const N = 100_000;
const ROWS: Row[] = Array.from({ length: N }, (_, i) => ({
	CellID: i + 1,
	Condition: i % 2 ? 'H2O2' : 'Control',
	TMRM_CTCF: 1000 + i * 0.5,
	is_dim: i % 7 === 0
}));

const COLUMNS: Column[] = [
	{ id: 'CellID', label: 'Cell', width: 60, align: 'right', mono: true },
	{ id: 'Condition', label: 'Condition', width: 120 },
	{ id: 'TMRM_CTCF', label: 'TMRM_CTCF', width: 100, align: 'right', mono: true, format: (v) => (v as number).toFixed(1) },
	{ id: 'is_dim', label: 'is_dim', width: 70, tag: (v) => (v ? { tone: 'warn', text: 'Dim' } : null) }
];

let clipboard: string | null;
beforeEach(() => {
	clipboard = null;
	toastMock.mockReset();
	localStorage.clear();
	_resetPersistedForTests();
	Object.defineProperty(navigator, 'clipboard', {
		configurable: true,
		value: { writeText: vi.fn(async (t: string) => void (clipboard = t)) }
	});
});
afterEach(cleanup);

function table(props: Partial<Parameters<typeof render>[1]> & { source?: RowSource } = {}) {
	const onselect = vi.fn();
	const onsort = vi.fn();
	const onactivate = vi.fn();
	const m = render(VirtualTable, {
		id: 'results',
		label: 'Results',
		columns: COLUMNS,
		source: arraySource(ROWS),
		onselect,
		onsort,
		onactivate,
		'data-testid': 'results-table',
		...props
	});
	const grid = m.target.querySelector('[role=grid]') as HTMLElement;
	const bodyRows = () => [...grid.querySelectorAll('[role=row][data-row]')] as HTMLElement[];
	const scrollTo = (top: number) => {
		grid.scrollTop = top;
		grid.dispatchEvent(new Event('scroll'));
		flushSync();
	};
	return { ...m, grid, bodyRows, scrollTo, onselect, onsort, onactivate };
}

describe('VirtualTable window', () => {
	it('renders at most 80 row elements for 100 000 rows', () => {
		const t = table();
		expect(t.grid.dataset.testid).toBe('results-table');
		expect(t.bodyRows().length).toBeGreaterThan(20);
		expect(t.bodyRows().length).toBeLessThanOrEqual(80);
		t.scrollTo(1_575_000); // row 75 000
		const rows = t.bodyRows();
		expect(rows.length).toBeLessThanOrEqual(80);
		expect(rows[0].getAttribute('aria-rowindex')).toBe(String(74_990 + 2));
		expect(rows.some((r) => r.getAttribute('aria-rowindex') === String(75_000 + 2))).toBe(true);
		expect(rows[10].textContent).toContain('75001'); // CellID of row 75 000
	});

	it('a mouse click focuses the grid without the keyboard ring; a key brings it back', () => {
		const t = table();
		t.grid.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
		t.bodyRows()[2].dispatchEvent(new MouseEvent('click', { bubbles: true }));
		flushSync();
		expect(document.activeElement).toBe(t.grid);
		expect(t.grid.classList.contains('pointer-focus')).toBe(true);
		key(t.grid, 'ArrowDown');
		flushSync();
		expect(t.grid.classList.contains('pointer-focus')).toBe(false);
	});

	it('rows are positioned by spacer padding, never transform', () => {
		const t = table();
		t.scrollTo(1_575_000);
		const body = t.grid.querySelector('.cq-vt-body') as HTMLElement;
		expect(body.style.paddingTop).toBe(`${74_990 * 21}px`);
		const shown = t.bodyRows().length;
		expect(body.style.paddingBottom).toBe(`${(N - 74_990 - shown) * 21}px`);
		for (const el of t.grid.querySelectorAll<HTMLElement>('*')) expect(el.style.transform).toBe('');
	});

	it('aria-rowcount is count + 1 and rows carry aria-rowindex', () => {
		const t = table();
		expect(t.grid.getAttribute('aria-rowcount')).toBe(String(N + 1));
		expect(t.grid.getAttribute('aria-colcount')).toBe('4');
		expect(t.grid.getAttribute('aria-label')).toBe('Results');
		const header = t.grid.querySelector('[role=row][aria-rowindex="1"]')!;
		expect([...header.querySelectorAll('[role=columnheader]')].map((h) => h.textContent?.trim())).toEqual(['Cell', 'Condition', 'TMRM_CTCF', 'is_dim']);
		const first = t.bodyRows()[0];
		expect(first.getAttribute('aria-rowindex')).toBe('2');
		expect(first.querySelectorAll('[role=gridcell]').length).toBe(4);
	});

	it('formats cells: right-aligned mono numbers, formatted values, flags as tags with their word', () => {
		const t = table();
		const cells = [...t.bodyRows()[0].querySelectorAll('[role=gridcell]')];
		expect(cells[0].classList.contains('right')).toBe(true);
		expect(cells[0].classList.contains('mono')).toBe(true);
		expect(cells[2].textContent).toBe('1000.0');
		expect(cells[3].querySelector('.cq-tag')!.textContent).toBe('Dim');
		expect([...t.bodyRows()[1].querySelectorAll('[role=gridcell]')][3].textContent).toBe('');
	});

	it('unloaded rows render skeleton cells', () => {
		const source: RowSource = {
			count: readable(1000),
			version: readable('v1'),
			loaded: readable(0),
			epoch: readable(0),
			error: readable(null),
			get: (i) => (i < 5 ? ROWS[i] : undefined),
			ensure: vi.fn(),
			invalidate: () => {},
			retry: () => {},
			read: async () => []
		};
		const t = table({ source });
		const rows = t.bodyRows();
		expect(rows[0].querySelector('.cq-skel')).toBeNull();
		expect(rows[5].querySelectorAll('.cq-skel').length).toBe(4);
		expect(rows[5].getAttribute('aria-busy')).toBe('true');
		expect(source.ensure).toHaveBeenCalledWith(0, rows.length);
	});

	it('shows the empty snippet when there are no rows', () => {
		const t = table({ source: arraySource([]), empty: html('<p class="probe">Run quantification to see results.</p>') });
		expect(t.grid.querySelector('.probe')!.textContent).toContain('Run quantification');
	});
});

const tickAll = async () => {
	for (let k = 0; k < 5; k++) await new Promise((r) => setTimeout(r, 0));
	flushSync();
};

/** A paged source over ROWS (optionally re-sorted), with requests counted and failures switchable. */
function pagedRows(rows: Row[] = ROWS, opts: { perPage?: number; maxPages?: number } = {}) {
	const state = { failing: false, calls: 0, version: 'v1' };
	const source = pagedSource(
		async (page: number, perPage: number): Promise<PageResult> => {
			state.calls++;
			if (state.failing) throw new Error('engine is not running');
			return { rows: rows.slice(page * perPage, (page + 1) * perPage), total: rows.length, version: state.version };
		},
		{ settleMs: 0, perPage: opts.perPage ?? 500, maxPages: opts.maxPages ?? 40, retryDelays: [] }
	);
	return { source, state };
}

describe('VirtualTable load errors (review I-1)', () => {
	it('a failed first page shows what failed and a Retry that loads the rows', async () => {
		const { source, state } = pagedRows();
		state.failing = true;
		const onerror = vi.fn();
		const t = table({ source, onerror });
		await tickAll();
		const alert = t.target.querySelector('[role=alert]') as HTMLElement;
		expect(alert).not.toBeNull();
		expect(alert.textContent).toContain('Could not load rows: engine is not running');
		expect(onerror).toHaveBeenCalledWith('Could not load rows: engine is not running');
		expect(t.bodyRows()).toHaveLength(0);

		state.failing = false;
		(alert.querySelector('button') as HTMLButtonElement).click();
		await tickAll();
		expect(t.target.querySelector('[role=alert]')).toBeNull();
		expect(t.bodyRows().length).toBeGreaterThan(20);
		expect(t.bodyRows()[0].textContent).toContain('Control');
	});

	it('a failed page under loaded rows marks its rows as failed, not loading, and offers Retry', async () => {
		const { source, state } = pagedRows();
		const t = table({ source });
		await tickAll();
		state.failing = true;
		t.scrollTo(30_000 * 21);
		await tickAll();
		const alert = t.target.querySelector('[role=alert]') as HTMLElement;
		expect(alert.textContent).toContain('Could not load rows');
		const row = t.bodyRows()[0];
		expect(row.getAttribute('aria-busy')).toBeNull();
		expect(row.querySelector('.cq-skel.failed')).not.toBeNull();
		state.failing = false;
		(alert.querySelector('button') as HTMLButtonElement).click();
		await tickAll();
		expect(t.bodyRows()[0].querySelector('.cq-skel')).toBeNull();
	});
});

describe('VirtualTable selection when the rows change (review I-3)', () => {
	const KEYED = ROWS.slice(0, 200);
	const keyOf = (r: Row) => r.CellID as number;

	it('with a row key, the selection follows its rows through a re-sort', async () => {
		const props = reactive({
			id: 'results',
			label: 'Results',
			columns: COLUMNS,
			source: arraySource(KEYED, { keyOf }),
			sort: null as { col: string; desc: boolean } | null,
			onselect: vi.fn()
		});
		const m = render(VirtualTable, props);
		const grid = m.target.querySelector('[role=grid]') as HTMLElement;
		const rows = () => [...grid.querySelectorAll('[role=row][data-row]')] as HTMLElement[];
		click(rows()[2]); // CellID 3
		click(rows()[5], { ctrlKey: true }); // CellID 6
		expect(props.onselect).toHaveBeenLastCalledWith(new Set([2, 5]), 5);

		props.source = arraySource([...KEYED].reverse(), { keyOf }); // sorted descending
		props.sort = { col: 'CellID', desc: true };
		await tickAll();
		// CellID 3 is now row 197 and CellID 6 row 194: found by key among the loaded rows, even
		// though neither is on screen.
		expect(props.onselect).toHaveBeenLastCalledWith(new Set([197, 194]), 194);
	});

	it('without a row key, a re-sort, a new version or invalidate() clears the selection', async () => {
		const { source, state } = pagedRows(ROWS.slice(0, 2000));
		const t = table({ source });
		await tickAll();
		click(t.bodyRows()[3]);
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([3]), 3);
		source.invalidate();
		await tickAll();
		expect(t.onselect).toHaveBeenLastCalledWith(new Set(), -1);
		expect(t.grid.querySelector('[aria-selected=true]')).toBeNull();

		click(t.bodyRows()[4]);
		state.version = 'v2';
		source.invalidate(); // the refetch comes back as v2 (epoch bumps again)
		await tickAll();
		expect(t.onselect).toHaveBeenLastCalledWith(new Set(), -1);
	});

	it('indices past the end are dropped when the rows shrink', () => {
		const count = writable(50);
		const source: RowSource = { ...arraySource(ROWS), count };
		const t = table({ source });
		click(t.bodyRows()[5]);
		click(t.bodyRows()[30], { ctrlKey: true });
		count.set(10);
		flushSync();
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([5]), 5);
	});
});

describe('VirtualTable selection after a change, re-review N-1 and N-2', () => {
	const keyOf = (r: Row) => r.CellID as number;

	it('a selected row that is gone does not block later copies, and a new selection replaces the old one', async () => {
		const KEYED = ROWS.slice(0, 200);
		const props = reactive({ id: 'results', label: 'Results', columns: COLUMNS, source: arraySource(KEYED, { keyOf }), onselect: vi.fn() });
		const m = render(VirtualTable, props);
		const grid = m.target.querySelector('[role=grid]') as HTMLElement;
		const rows = () => [...grid.querySelectorAll('[role=row][data-row]')] as HTMLElement[];
		click(rows()[3]); // CellID 4
		click(rows()[5], { ctrlKey: true }); // CellID 6
		props.source = arraySource(KEYED.filter((r) => r.CellID !== 4), { keyOf }); // CellID 4 removed
		await tickAll();
		expect(props.onselect).toHaveBeenLastCalledWith(new Set([4]), 4); // CellID 6, one row up
		click(rows()[0]);
		key(grid, 'c', { ctrlKey: true });
		await tickAll();
		expect(clipboard).toBe('Cell\tCondition\tTMRM_CTCF\tis_dim\n1\tControl\t1000\ttrue');
	});

	it('rows from an old selection are never added back to a new one when their pages load', async () => {
		const SORTED = ROWS.slice(0, 3000);
		const { source } = pagedRows(SORTED, { perPage: 100 });
		const keyed = { ...source, keyOf };
		const props = reactive({ id: 'results', label: 'Results', columns: COLUMNS, source: keyed as RowSource, onselect: vi.fn() });
		const m = render(VirtualTable, props);
		await tickAll();
		const grid = m.target.querySelector('[role=grid]') as HTMLElement;
		const rows = () => [...grid.querySelectorAll('[role=row][data-row]')] as HTMLElement[];
		click(rows()[2]); // CellID 3: after the re-sort below it is row 2997, not loaded
		const reversed = pagedRows([...SORTED].reverse(), { perPage: 100 }).source;
		props.source = { ...reversed, keyOf };
		await tickAll();
		click(rows()[0]); // a new selection
		expect(props.onselect).toHaveBeenLastCalledWith(new Set([0]), 0);
		grid.scrollTop = 2990 * 21;
		grid.dispatchEvent(new Event('scroll'));
		await tickAll();
		expect(props.onselect).toHaveBeenLastCalledWith(new Set([0]), 0);
		expect(grid.querySelector('[role=row][data-row="2997"]')!.getAttribute('aria-selected')).toBe('false');
	});

	it('a selection over rows that were not loaded is cleared, and the person is told, rather than shrunk', async () => {
		const { source } = pagedRows(ROWS.slice(0, 3000), { perPage: 100, maxPages: 2 });
		const keyed: RowSource = { ...source, keyOf };
		const t = table({ source: keyed });
		await tickAll();
		click(t.bodyRows()[0]);
		key(t.grid, 'End', { shiftKey: true }); // rows 0 … 2999, most never loaded
		expect((t.onselect.mock.lastCall![0] as Set<number>).size).toBe(3000);
		source.invalidate(); // e.g. a re-sort
		await tickAll();
		expect(t.onselect).toHaveBeenLastCalledWith(new Set(), -1);
		expect(toastMock).toHaveBeenLastCalledWith('Selection cleared because the table changed', 'info');
	});

	it('Ctrl+A then one Ctrl+click is not silently shrunk either', async () => {
		const { source } = pagedRows(ROWS.slice(0, 3000), { perPage: 100, maxPages: 2 });
		const t = table({ source: { ...source, keyOf } });
		await tickAll();
		key(t.grid, 'a', { ctrlKey: true });
		click(t.bodyRows()[1], { ctrlKey: true });
		source.invalidate();
		await tickAll();
		expect(t.onselect).toHaveBeenLastCalledWith(new Set(), -1);
		expect(toastMock).toHaveBeenLastCalledWith('Selection cleared because the table changed', 'info');
	});

	it('Ctrl+A survives a change as "all rows"', async () => {
		const { source } = pagedRows(ROWS.slice(0, 3000), { perPage: 100, maxPages: 2 });
		const t = table({ source: { ...source, keyOf } });
		await tickAll();
		key(t.grid, 'a', { ctrlKey: true });
		source.invalidate();
		await tickAll();
		expect((t.onselect.mock.lastCall![0] as Set<number>).size).toBe(3000);
		expect(toastMock).not.toHaveBeenCalled();
	});
});

describe('VirtualTable: a second change while rows are still being looked for (batch B I-4)', () => {
	const keyOf = (r: Row) => r.CellID as number;
	const SORTED = ROWS.slice(0, 3000);

	function keyedTable(first: Row[]) {
		const props = reactive({
			id: 'results',
			label: 'Results',
			columns: COLUMNS,
			source: { ...pagedRows(first, { perPage: 100, maxPages: 2 }).source, keyOf } as RowSource,
			onselect: vi.fn()
		});
		const m = render(VirtualTable, props);
		const grid = m.target.querySelector('[role=grid]') as HTMLElement;
		const rows = () => [...grid.querySelectorAll('[role=row][data-row]')] as HTMLElement[];
		const swap = (next: Row[]) => (props.source = { ...pagedRows(next, { perPage: 100, maxPages: 2 }).source, keyOf });
		return { props, grid, rows, swap };
	}

	it('one selected row: pending after the first change, a second change clears it with the toast', async () => {
		const t = keyedTable(SORTED);
		await tickAll();
		click(t.rows()[2]); // CellID 3
		t.swap([...SORTED].reverse()); // CellID 3 is now row 2997: not loaded, pending
		await tickAll();
		expect(toastMock).not.toHaveBeenCalled();
		t.swap([...SORTED].reverse().slice(1)); // another change before it loaded
		await tickAll();
		expect(t.props.onselect).toHaveBeenLastCalledWith(new Set(), -1);
		expect(toastMock).toHaveBeenLastCalledWith('Selection cleared because the table changed', 'info');
	});

	it('two selected rows, one found and one pending: the second change clears both, Ctrl+C copies nothing', async () => {
		const t = keyedTable(SORTED);
		await tickAll();
		click(t.rows()[0]); // CellID 1
		click(t.rows()[1], { ctrlKey: true }); // CellID 2
		// CellID 2 first (loaded, found); CellID 1 last (not loaded, pending)
		const second = [SORTED[1], ...SORTED.slice(2).reverse(), SORTED[0]];
		t.swap(second);
		await tickAll();
		expect(t.props.onselect).toHaveBeenLastCalledWith(new Set([0]), expect.any(Number));
		t.swap([...second]); // e.g. a re-sort again
		await tickAll();
		expect(t.props.onselect).toHaveBeenLastCalledWith(new Set(), -1);
		expect(toastMock).toHaveBeenLastCalledWith('Selection cleared because the table changed', 'info');
		key(t.grid, 'c', { ctrlKey: true });
		await tickAll();
		expect(clipboard).toBeNull();
	});
});

describe('VirtualTable copy is safe to paste into a spreadsheet', () => {
	// Any text whose first character after leading whitespace (space, tab, CR, LF, NBSP,
	// zero-width) is = + - @ or " is neutralised with a leading apostrophe, names like +FCCP
	// included (a + or - before a letter can still be a formula: +cmd|' /C calc'!A0). Numbers and
	// numeric strings never are.
	it.each([
		['+FCCP', "'+FCCP"],
		['-Dox', "'-Dox"],
		['--x', "'--x"],
		["+cmd|' /C calc'!A0", "'+cmd|' /C calc'!A0"],
		['@SUM(1)', "'@SUM(1)"],
		[' =1+1', "' =1+1"],
		['\t=1+1', "' =1+1"],
		['\r=1', "' =1"],
		['\n=1', "' =1"],
		['\u00a0=1', "'\u00a0=1"],
		['\u200b=1', "'\u200b=1"],
		['"=x"', "'\"=x\""],
		['-3.25', '-3.25'],
		['+1e3', '+1e3'],
		['-', "'-"],
		['+', "'+"],
		['', ''],
		['H2O2_100uM', 'H2O2_100uM'],
		['\tTabbed', ' Tabbed']
	])('copies the condition name %j as %j', async (name, copied) => {
		const t = table({ source: arraySource([{ CellID: 1, Condition: name, TMRM_CTCF: 1, is_dim: false }]), columns: COLUMNS.map((c) => ({ ...c, format: undefined })) });
		key(t.grid, 'a', { ctrlKey: true });
		key(t.grid, 'c', { ctrlKey: true });
		await tickAll();
		expect(clipboard!.split('\n')[1].split('\t')[1]).toBe(copied);
	});

	it('text that a spreadsheet would run as a formula gets a leading apostrophe; numbers never do', async () => {
		const rows: Row[] = [
			{ CellID: 1, Condition: '=HYPERLINK("http://x","y")', TMRM_CTCF: -12.5, is_dim: false },
			{ CellID: 2, Condition: '+cmd', TMRM_CTCF: '-3.25', is_dim: false },
			{ CellID: 3, Condition: '@SUM(A1)', TMRM_CTCF: 4, is_dim: false },
			{ CellID: 4, Condition: '-x', TMRM_CTCF: 5, is_dim: false },
			{ CellID: 5, Condition: '\tTabbed', TMRM_CTCF: 6, is_dim: false },
			{ CellID: 6, Condition: '"quoted', TMRM_CTCF: 7, is_dim: false },
			{ CellID: 7, Condition: 'Control', TMRM_CTCF: 8, is_dim: false }
		];
		const t = table({ source: arraySource(rows), columns: COLUMNS.map((c) => ({ ...c, format: undefined })) });
		key(t.grid, 'a', { ctrlKey: true });
		key(t.grid, 'c', { ctrlKey: true });
		await tickAll();
		const cells = clipboard!.split('\n').slice(1).map((l) => l.split('\t'));
		expect(cells.map((c) => c[1])).toEqual([
			"'=HYPERLINK(\"http://x\",\"y\")",
			"'+cmd",
			"'@SUM(A1)",
			"'-x",
			' Tabbed',
			"'\"quoted",
			'Control'
		]);
		expect(cells.map((c) => c[2])).toEqual(['-12.5', '-3.25', '4', '5', '6', '7', '8']);
	});
});

describe('VirtualTable copy (review I-4)', () => {
	it('copies every selected row from a paged source, loading the rows that are not cached', async () => {
		const { source } = pagedRows(ROWS.slice(0, 3000), { perPage: 100, maxPages: 2 });
		const t = table({ source });
		await tickAll();
		key(t.grid, 'a', { ctrlKey: true });
		key(t.grid, 'c', { ctrlKey: true });
		await tickAll();
		const lines = clipboard!.split('\n');
		expect(lines).toHaveLength(3001);
		expect(lines[3000].split('\t')[0]).toBe('3000');
		expect(toastMock).not.toHaveBeenCalled();
	});

	it('above 10 000 rows it copies nothing, says how many it can copy and offers Export', async () => {
		const onexport = vi.fn();
		const t = table({ onexport });
		key(t.grid, 'a', { ctrlKey: true });
		key(t.grid, 'c', { ctrlKey: true });
		await tickAll();
		expect(clipboard).toBeNull();
		const [message, kind, opts] = toastMock.mock.lastCall!;
		expect(message).toBe('Copy takes at most 10,000 rows and 100,000 are selected. Export them instead.');
		expect(kind).toBe('info');
		expect(opts.action.label).toBe('Export…');
		opts.action.run();
		expect(onexport).toHaveBeenCalled();
	});

	it('if the rows cannot be loaded it copies nothing and says why, with Retry', async () => {
		const { source, state } = pagedRows(ROWS.slice(0, 3000), { perPage: 100, maxPages: 2 });
		const t = table({ source });
		await tickAll();
		key(t.grid, 'a', { ctrlKey: true });
		state.failing = true;
		key(t.grid, 'c', { ctrlKey: true });
		await tickAll();
		expect(clipboard).toBeNull();
		const [message, kind, opts] = toastMock.mock.lastCall!;
		expect(message).toBe('Could not copy the rows: engine is not running');
		expect(kind).toBe('error');
		state.failing = false;
		opts.action.run();
		await tickAll();
		expect(clipboard!.split('\n')).toHaveLength(3001);
	});
});

describe('VirtualTable keyboard and selection', () => {
	it('↓ moves the active row, Shift+↓ extends, Ctrl+A selects all, Ctrl+C copies TSV with a header', async () => {
		const t = table();
		key(t.grid, 'ArrowDown');
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([0]), 0);
		key(t.grid, 'ArrowDown');
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([1]), 1);
		key(t.grid, 'ArrowDown', { shiftKey: true });
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([1, 2]), 2);
		expect(t.grid.getAttribute('aria-activedescendant')).toBe(t.bodyRows()[2].id);
		expect(t.bodyRows()[1].getAttribute('aria-selected')).toBe('true');

		key(t.grid, 'c', { ctrlKey: true });
		await tickAll();
		expect(clipboard).toBe('Cell\tCondition\tTMRM_CTCF\tis_dim\n2\tH2O2\t1000.5\tfalse\n3\tControl\t1001\tfalse');
		expect(toastMock).not.toHaveBeenCalled();

		key(t.grid, 'a', { ctrlKey: true });
		const [all, active] = t.onselect.mock.lastCall!;
		expect((all as Set<number>).size).toBe(N);
		expect(active).toBe(2);
	});

	it('keyboard-only: Ctrl+Space toggles the active row, Shift+arrow extends from it after Ctrl+A, headers sort from Tab', () => {
		const t = table();
		key(t.grid, 'ArrowDown');
		key(t.grid, 'ArrowDown');
		key(t.grid, ' ', { ctrlKey: true });
		expect(t.onselect).toHaveBeenLastCalledWith(new Set(), 1);
		key(t.grid, ' ', { ctrlKey: true });
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([1]), 1);
		key(t.grid, 'a', { ctrlKey: true });
		key(t.grid, 'ArrowDown', { shiftKey: true });
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([1, 2]), 2);
		const sortButton = t.grid.querySelector('[role=columnheader] button.sort') as HTMLButtonElement;
		expect(sortButton.tabIndex).toBe(0);
	});

	it('PgDn, End and Home move the active row and scroll it into view', () => {
		const t = table();
		key(t.grid, 'Home');
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([0]), 0);
		key(t.grid, 'PageDown');
		// 600 px viewport less the 22 px header: 27 whole rows; a page moves one less.
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([26]), 26);
		key(t.grid, 'End');
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([N - 1]), N - 1);
		expect(t.grid.scrollTop).toBe(N * 21 - (600 - 22));
		expect(t.bodyRows().at(-1)!.getAttribute('aria-rowindex')).toBe(String(N + 1));
		key(t.grid, 'Home');
		expect(t.grid.scrollTop).toBe(0);
		key(t.grid, 'PageUp');
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([0]), 0);
	});

	it('click selects, Shift+click extends, Ctrl+click toggles, Enter and double-click activate', () => {
		const t = table();
		click(t.bodyRows()[3]);
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([3]), 3);
		click(t.bodyRows()[5], { shiftKey: true });
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([3, 4, 5]), 5);
		click(t.bodyRows()[9], { ctrlKey: true });
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([3, 4, 5, 9]), 9);
		click(t.bodyRows()[4], { ctrlKey: true });
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([3, 5, 9]), 4);
		key(t.grid, 'Enter');
		expect(t.onactivate).toHaveBeenLastCalledWith(4);
		t.bodyRows()[7].dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
		expect(t.onactivate).toHaveBeenLastCalledWith(7);
	});

	it('a controlled selection from outside is shown', () => {
		const t = table({ selection: new Set([2]) });
		expect(t.bodyRows()[2].getAttribute('aria-selected')).toBe('true');
		expect(t.bodyRows()[1].getAttribute('aria-selected')).toBe('false');
	});

	it('the active row is clamped when the rows shrink under it', () => {
		const count = writable(50);
		const source: RowSource = { ...arraySource(ROWS), count };
		const t = table({ source });
		key(t.grid, 'End');
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([49]), 49);
		count.set(10); // results replaced by fewer rows
		flushSync();
		expect(t.grid.getAttribute('aria-rowcount')).toBe('11');
		key(t.grid, 'ArrowUp');
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([8]), 8);
	});
});

describe('VirtualTable row menu', () => {
	it('right-click on a row selects it and opens the menu for that row; the header has none', async () => {
		const openInEdit = vi.fn();
		const rowMenu = vi.fn((i: number) => [
			{ kind: 'item' as const, id: 'copy', label: 'Copy', run: () => {} },
			{ kind: 'item' as const, id: 'edit', label: 'Open in Edit', run: () => openInEdit(i) }
		]);
		const t = table({ rowMenu });
		expect(t.grid.closest('[data-native-menu]')).not.toBeNull();
		const rightClick = (el: Element) =>
			el.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 10, clientY: 10, button: 2 }));
		const settle = async () => {
			flushSync();
			await new Promise((r) => setTimeout(r, 0));
			flushSync();
		};

		rightClick(t.bodyRows()[4].querySelector('[role=gridcell]')!);
		await settle();
		expect(t.onselect).toHaveBeenLastCalledWith(new Set([4]), 4);
		expect(rowMenu).toHaveBeenLastCalledWith(4);
		const items = [...document.querySelectorAll('[role=menu] [role=menuitem]')] as HTMLElement[];
		expect(items.map((i) => i.textContent?.trim())).toEqual(['Copy', 'Open in Edit']);
		items[1].click();
		await settle();
		expect(openInEdit).toHaveBeenCalledWith(4);

		rowMenu.mockClear();
		rightClick(t.grid.querySelector('[role=columnheader]')!);
		await settle();
		expect(rowMenu).not.toHaveBeenCalled();
		expect(document.querySelector('[role=menu]')).toBeNull();
	});
});

describe('VirtualTable columns', () => {
	it('header click cycles sort asc → desc → none', () => {
		const t = table({ sort: null });
		const sortButton = () => t.grid.querySelectorAll('[role=columnheader] button.sort')[2] as HTMLButtonElement;
		click(sortButton());
		expect(t.onsort).toHaveBeenLastCalledWith({ col: 'TMRM_CTCF', desc: false });
		cleanup();

		const asc = table({ sort: { col: 'TMRM_CTCF', desc: false } });
		const h = asc.grid.querySelectorAll('[role=columnheader]')[2];
		expect(h.getAttribute('aria-sort')).toBe('ascending');
		expect(asc.grid.querySelectorAll('[role=columnheader]')[0].getAttribute('aria-sort')).toBe('none');
		click(h.querySelector('button.sort')!);
		expect(asc.onsort).toHaveBeenLastCalledWith({ col: 'TMRM_CTCF', desc: true });
		cleanup();

		const desc = table({ sort: { col: 'TMRM_CTCF', desc: true } });
		const hd = desc.grid.querySelectorAll('[role=columnheader]')[2];
		expect(hd.getAttribute('aria-sort')).toBe('descending');
		click(hd.querySelector('button.sort')!);
		expect(desc.onsort).toHaveBeenLastCalledWith(null);
	});

	it('column widths persist under table.{id}.columns', () => {
		const t = table();
		const handle = t.grid.querySelectorAll('[role=separator]')[1] as HTMLElement; // Condition
		expect(handle.getAttribute('aria-label')).toBe('Resize Condition');
		expect(handle.getAttribute('aria-valuenow')).toBe('120');
		key(handle, 'ArrowRight');
		key(handle, 'ArrowRight', { shiftKey: true });
		expect(handle.getAttribute('aria-valuenow')).toBe('180');
		expect((flushPersisted(), JSON.parse(localStorage.getItem('cq.v1.table.results.columns')!))).toEqual({ Condition: 180 });
		expect((t.grid.style.getPropertyValue('--cq-vt-cols'))).toBe('60px 180px 100px 70px');
		key(handle, 'ArrowLeft', { shiftKey: true });
		key(handle, 'ArrowLeft', { shiftKey: true });
		key(handle, 'ArrowLeft', { shiftKey: true });
		expect(handle.getAttribute('aria-valuenow')).toBe('40'); // minWidth default
		cleanup();

		localStorage.setItem('cq.v1.table.results.columns', JSON.stringify({ CellID: 90, bogus: 'x' }));
		const again = table();
		expect(again.grid.style.getPropertyValue('--cq-vt-cols')).toBe('90px 120px 100px 70px');
	});

	it('a cancelled resize drag puts the width back', () => {
		const t = table();
		const handle = t.grid.querySelectorAll('[role=separator]')[0] as HTMLElement;
		handle.setPointerCapture = vi.fn();
		handle.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: 100, pointerId: 1, button: 0 }));
		handle.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, clientX: 160, pointerId: 1 }));
		handle.dispatchEvent(new PointerEvent('pointercancel', { bubbles: true, pointerId: 1 }));
		flushSync();
		expect(t.grid.style.getPropertyValue('--cq-vt-cols')).toBe('60px 120px 100px 70px');
		expect(localStorage.getItem('cq.v1.table.results.columns')).toBeNull();
	});

	it('drag-resizing a column commits once on release', () => {
		const t = table();
		const handle = t.grid.querySelectorAll('[role=separator]')[0] as HTMLElement;
		handle.setPointerCapture = vi.fn();
		handle.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: 100, pointerId: 1, button: 0 }));
		handle.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, clientX: 130, pointerId: 1 }));
		flushSync();
		expect(t.grid.style.getPropertyValue('--cq-vt-cols')).toBe('90px 120px 100px 70px');
		expect(localStorage.getItem('cq.v1.table.results.columns')).toBeNull();
		handle.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, clientX: 130, pointerId: 1 }));
		flushSync();
		expect((flushPersisted(), JSON.parse(localStorage.getItem('cq.v1.table.results.columns')!))).toEqual({ CellID: 90 });
	});
});

import { afterEach, beforeEach, describe, it, expect, vi } from 'vitest';
import { get } from 'svelte/store';
import { arraySource, pagedSource, type PageResult, type Row } from './sources';

/**
 * A fake engine: `total` rows whose `i` column is the row index, under a version that can change.
 * Requests can be held (answered later), failed, and are recorded with their AbortSignal.
 */
function engine(total: number) {
	const state = { version: 'v1', total, hold: false, failing: new Set<number>() };
	const pending: { page: number; signal: AbortSignal; answer: () => void }[] = [];
	const calls: number[] = [];
	const signals = new Map<number, AbortSignal>();
	const fetchPage = vi.fn((page: number, pp: number, signal: AbortSignal): Promise<PageResult> => {
		calls.push(page);
		signals.set(page, signal);
		const version = state.version;
		const t = state.total;
		const rows: Row[] = [];
		for (let i = page * pp; i < Math.min(t, (page + 1) * pp); i++) rows.push({ i, version });
		const fail = state.failing.has(page);
		const settle = (res: (r: PageResult) => void, rej: (e: Error) => void) =>
			fail ? rej(new Error('engine is not running')) : res({ rows, total: t, version });
		if (!state.hold) return new Promise(settle);
		return new Promise((res, rej) => pending.push({ page, signal, answer: () => settle(res, rej) }));
	});
	const inFlight = () => pending.filter((p) => !p.signal.aborted).map((p) => p.page);
	const release = () => pending.splice(0).forEach((p) => p.answer());
	return { state, calls, signals, fetchPage, release, pending, inFlight };
}

const flush = () => vi.advanceTimersByTimeAsync(0);

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

describe('arraySource', () => {
	it('serves rows from an array, reads any rows at once, and carries a row key', async () => {
		const s = arraySource([{ id: 'a' }, { id: 'b' }], { keyOf: (r) => r.id as string });
		expect(get(s.count)).toBe(2);
		expect(s.get(1)).toEqual({ id: 'b' });
		expect(s.get(2)).toBeUndefined();
		expect(await s.read([1, 0])).toEqual([{ id: 'b' }, { id: 'a' }]);
		expect(s.keyOf!({ id: 'b' })).toBe('b');
		expect(get(s.error)).toBeNull();
	});
});

describe('pagedSource', () => {
	it('loads the first page at once, before the total is known, then the rest of the range', async () => {
		const e = engine(100_000);
		const s = pagedSource(e.fetchPage);
		expect(get(s.count)).toBe(0);
		s.ensure(0, 1200);
		expect(e.calls).toEqual([0]); // no settle delay for the first page
		await flush();
		expect(get(s.count)).toBe(100_000);
		expect(get(s.version)).toBe('v1');
		expect(s.get(499)).toEqual({ i: 499, version: 'v1' });
		expect(e.calls).toEqual([0, 1, 2]);
		await flush();
		expect(s.get(1100)).toEqual({ i: 1100, version: 'v1' });
	});

	it('fetches only the pages a range needs, once each, and evicts LRU beyond maxPages', async () => {
		const e = engine(100_000);
		const s = pagedSource(e.fetchPage, { maxPages: 3 });
		s.ensure(0, 1);
		await flush();
		e.calls.length = 0;

		s.ensure(74_990, 75_039); // pages 149 and 150
		s.ensure(74_990, 75_039);
		await vi.advanceTimersByTimeAsync(40);
		expect(e.calls).toEqual([149, 150]);
		expect(s.get(74_999)).toEqual({ i: 74_999, version: 'v1' });

		s.ensure(74_990, 75_039); // cached: nothing new
		await vi.advanceTimersByTimeAsync(100);
		expect(e.calls).toEqual([149, 150]);

		s.ensure(10_000, 10_010); // page 20 evicts page 0
		await vi.advanceTimersByTimeAsync(40);
		expect(s.get(0)).toBeUndefined();
		expect(s.get(10_000)).toEqual({ i: 10_000, version: 'v1' });
		expect(s.get(74_999)).toBeDefined();
	});

	it('a fast scroll asks only for where it settles, at most three at a time, aborting what left the range', async () => {
		// Review I-2: a scrollbar drag across 100 000 rows must not queue ~200 page requests.
		const e = engine(100_000);
		const s = pagedSource(e.fetchPage, { perPage: 100 });
		s.ensure(0, 50);
		await flush();
		e.calls.length = 0;
		e.state.hold = true;

		// A drag: a new range every 8 ms for 400 ms, crossing ~1 000 pages.
		for (let k = 1; k <= 50; k++) {
			s.ensure(k * 2000, k * 2000 + 49);
			await vi.advanceTimersByTimeAsync(8);
		}
		// While moving, it fired at most once per four settle periods, not once per page crossed.
		expect(e.calls.length).toBeLessThanOrEqual(10);
		// What it asked for mid-drag and has since left the range is aborted.
		const midDrag = e.calls[0];
		expect(e.signals.get(midDrag)!.aborted).toBe(true);

		// It settles on rows 99 950 … 100 049 (clamped): pages 999 is all it needs.
		s.ensure(99_950, 100_000);
		await vi.advanceTimersByTimeAsync(40);
		expect(e.inFlight()).toEqual([999]);

		// A wide range: at most three in flight, the top of the range first.
		e.calls.length = 0;
		s.ensure(50_000, 51_000); // pages 500 … 509
		await vi.advanceTimersByTimeAsync(40);
		expect(e.calls).toEqual([500, 501, 502]);
		expect(e.inFlight()).toEqual([500, 501, 502]);
		e.release();
		await flush();
		expect(e.calls).toEqual([500, 501, 502, 503, 504, 505]);
	});

	it('signals each page that lands, so a table re-renders', async () => {
		const e = engine(2000);
		const s = pagedSource(e.fetchPage);
		const seen: number[] = [];
		const stop = s.loaded.subscribe((n) => seen.push(n));
		s.ensure(0, 1200);
		await flush();
		await flush();
		stop();
		expect(seen.length).toBeGreaterThanOrEqual(3);
		expect([...e.calls].sort()).toEqual([0, 1, 2]);
	});

	it('a page with a new version drops cached pages, bumps the epoch and refetches', async () => {
		// Review Focus 3: results replaced under an open, scrolled table.
		const e = engine(100_000);
		const s = pagedSource(e.fetchPage, { settleMs: 0 });
		s.ensure(0, 1);
		await flush();
		s.ensure(74_990, 75_039);
		await flush();
		expect(s.get(75_000)).toEqual({ i: 75_000, version: 'v1' });
		const epoch = get(s.epoch);

		e.state.version = 'v2';
		e.state.total = 80_000;
		e.calls.length = 0;
		s.ensure(75_490, 75_539); // page 150 cached (v1), page 151 comes back v2
		await flush();
		await flush();

		expect(get(s.version)).toBe('v2');
		expect(get(s.count)).toBe(80_000);
		expect(get(s.epoch)).toBe(epoch + 1);
		expect(s.get(75_495)).toEqual({ i: 75_495, version: 'v2' });
		expect(s.get(75_510)).toEqual({ i: 75_510, version: 'v2' });
		expect(s.get(0)).toBeUndefined();
		expect(e.calls).toEqual([151, 150]);
	});

	it('a late answer from before invalidate() is never mixed in', async () => {
		const e = engine(10_000);
		const s = pagedSource(e.fetchPage, { settleMs: 0 });
		s.ensure(0, 1);
		await flush();

		e.state.hold = true;
		s.ensure(5000, 5010); // page 10, requested under v1, held
		const lateV1 = e.pending.splice(0);
		const epoch = get(s.epoch);

		e.state.version = 'v2';
		e.state.hold = false;
		s.invalidate(); // e.g. the sort changed
		expect(get(s.epoch)).toBe(epoch + 1);
		expect(lateV1[0].signal.aborted).toBe(true);
		await flush();
		expect(s.get(5000)).toEqual({ i: 5000, version: 'v2' });

		lateV1.forEach((p) => p.answer());
		await flush();
		expect(s.get(5000)).toEqual({ i: 5000, version: 'v2' });
		expect(get(s.version)).toBe('v2');
	});

	it('a failed first page sets the error and is retried with backoff without any scrolling', async () => {
		// Review I-1: a failed first page used to leave a blank grid for good.
		const e = engine(1000);
		e.state.failing.add(0);
		const s = pagedSource(e.fetchPage);
		s.ensure(0, 40);
		await flush();
		expect(get(s.error)).toBe('Could not load rows: engine is not running');
		expect(get(s.count)).toBe(0);
		expect(e.calls).toEqual([0]);

		await vi.advanceTimersByTimeAsync(499);
		expect(e.calls).toEqual([0]);
		await vi.advanceTimersByTimeAsync(1); // first retry after 0.5 s
		expect(e.calls).toEqual([0, 0]);

		e.state.failing.clear();
		await vi.advanceTimersByTimeAsync(1500); // second retry after 1.5 s
		expect(e.calls).toEqual([0, 0, 0]);
		expect(get(s.error)).toBeNull();
		expect(get(s.count)).toBe(1000);
		expect(s.get(10)).toEqual({ i: 10, version: 'v1' });
	});

	it('after the automatic retries, retry() and invalidate() try again', async () => {
		const e = engine(1000);
		e.state.failing.add(0);
		const s = pagedSource(e.fetchPage, { retryDelays: [100] });
		s.ensure(0, 40);
		await vi.advanceTimersByTimeAsync(100);
		expect(e.calls).toEqual([0, 0]);
		await vi.advanceTimersByTimeAsync(10_000);
		expect(e.calls).toEqual([0, 0]); // given up: waits for the person
		expect(get(s.error)).not.toBeNull();

		s.retry();
		await flush();
		expect(e.calls).toEqual([0, 0, 0]);

		await vi.advanceTimersByTimeAsync(10_000);
		e.state.failing.clear();
		s.invalidate();
		await flush();
		expect(get(s.error)).toBeNull();
		expect(s.get(0)).toBeDefined();
	});

	it('a failure outside the range no longer reports an error', async () => {
		const e = engine(100_000);
		const s = pagedSource(e.fetchPage, { settleMs: 0 });
		s.ensure(0, 1);
		await flush();
		e.state.failing.add(20);
		s.ensure(10_000, 10_010);
		await flush();
		expect(get(s.error)).not.toBeNull();
		s.ensure(0, 10);
		expect(get(s.error)).toBeNull();
	});

	it('read() loads the rows it needs without evicting the cached pages', async () => {
		const e = engine(100_000);
		const s = pagedSource(e.fetchPage, { maxPages: 2, settleMs: 0 });
		s.ensure(0, 1);
		await flush();
		const rows = s.read([0, 1, 20_000, 99_999]);
		await flush();
		await flush();
		expect((await rows).map((r) => r.i)).toEqual([0, 1, 20_000, 99_999]);
		expect(s.get(0)).toBeDefined(); // still cached
		expect(s.get(20_000)).toBeUndefined(); // read, not cached
	});

	it('read() refuses rows from a replaced version', async () => {
		const e = engine(10_000);
		const s = pagedSource(e.fetchPage, { settleMs: 0 });
		s.ensure(0, 1);
		await flush();
		e.state.version = 'v2';
		const rows = s.read([0, 5000]);
		const failed = expect(rows).rejects.toThrow('the rows changed');
		await flush();
		await failed;
	});
});

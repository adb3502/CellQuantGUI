import { describe, it, expect, vi } from 'vitest';
import { get } from 'svelte/store';
import { arraySource, pagedSource, type PageResult, type Row } from './sources';

/** A fake engine: `total` rows whose `i` column is the row index, under a version that can change. */
function engine(total: number, perPage: number) {
	const state = { version: 'v1', total, hold: false };
	const pending: (() => void)[] = [];
	const calls: number[] = [];
	const fetchPage = vi.fn((page: number, pp: number): Promise<PageResult> => {
		expect(pp).toBe(perPage);
		calls.push(page);
		// Capture the version at request time, like a real response would.
		const version = state.version;
		const t = state.total;
		const rows: Row[] = [];
		for (let i = page * pp; i < Math.min(t, (page + 1) * pp); i++) rows.push({ i, version });
		const result = { rows, total: t, version };
		if (!state.hold) return Promise.resolve(result);
		return new Promise((res) => pending.push(() => res(result)));
	});
	return { state, calls, fetchPage, release: () => pending.splice(0).forEach((f) => f()), pending };
}

const settle = () => new Promise((r) => setTimeout(r, 0));

describe('arraySource', () => {
	it('serves rows from an array', () => {
		const s = arraySource([{ a: 1 }, { a: 2 }]);
		expect(get(s.count)).toBe(2);
		expect(s.get(1)).toEqual({ a: 2 });
		expect(s.get(2)).toBeUndefined();
		s.ensure(0, 2); // no-op
	});
});

describe('pagedSource', () => {
	it('loads the first page before the total is known', async () => {
		const e = engine(100_000, 500);
		const s = pagedSource(e.fetchPage);
		expect(get(s.count)).toBe(0);
		s.ensure(0, 0);
		await settle();
		expect(e.calls).toEqual([0]);
		expect(get(s.count)).toBe(100_000);
		expect(get(s.version)).toBe('v1');
		expect(s.get(499)).toEqual({ i: 499, version: 'v1' });
		expect(s.get(500)).toBeUndefined();
	});

	it('pagedSource fetches only the pages a range needs, once each, and evicts LRU beyond maxPages', async () => {
		const e = engine(100_000, 500);
		const s = pagedSource(e.fetchPage, { perPage: 500, maxPages: 3 });
		s.ensure(0, 1);
		await settle();
		e.calls.length = 0;

		e.state.hold = true;
		s.ensure(74_990, 75_039); // page 149 and 150
		s.ensure(74_990, 75_039); // the same range again: nothing new while in flight
		s.ensure(75_000, 75_010); // inside page 150: already in flight
		expect(e.calls).toEqual([149, 150]);
		e.release();
		await settle();
		expect(s.get(74_999)).toEqual({ i: 74_999, version: 'v1' });
		expect(s.get(75_038)).toEqual({ i: 75_038, version: 'v1' });

		// Cached pages are not fetched again.
		e.state.hold = false;
		s.ensure(74_990, 75_039);
		expect(e.calls).toEqual([149, 150]);

		// A fourth page evicts the least recently used one (page 0).
		s.ensure(10_000, 10_010); // page 20
		await settle();
		expect(s.get(0)).toBeUndefined();
		expect(s.get(10_000)).toEqual({ i: 10_000, version: 'v1' });
		expect(s.get(74_999)).toBeDefined();
	});

	it('signals each page that lands, so a table re-renders', async () => {
		const e = engine(2000, 500);
		const s = pagedSource(e.fetchPage);
		const seen: number[] = [];
		const stop = s.loaded.subscribe((n) => seen.push(n));
		s.ensure(0, 1200);
		await settle();
		stop();
		expect(seen.length).toBeGreaterThanOrEqual(2);
		expect(e.calls.sort()).toEqual([0, 1, 2]);
	});

	it('a page with a new version drops cached pages and refetches', async () => {
		// Review Focus 3: results replaced under an open, scrolled table.
		const e = engine(100_000, 500);
		const s = pagedSource(e.fetchPage);
		s.ensure(0, 1);
		await settle();
		s.ensure(74_990, 75_039);
		await settle();
		expect(s.get(75_000)).toEqual({ i: 75_000, version: 'v1' });

		// The results are replaced (an Update): fewer rows, new version.
		e.state.version = 'v2';
		e.state.total = 80_000;
		e.calls.length = 0;
		// The table scrolls a little: page 150 is cached (v1), page 151 is not and comes back as v2.
		s.ensure(75_490, 75_539);
		await settle();
		await settle();

		expect(get(s.version)).toBe('v2');
		expect(get(s.count)).toBe(80_000);
		// No row from v1 is served any more: v1 pages were dropped, and the visible range was refetched.
		expect(s.get(75_495)).toEqual({ i: 75_495, version: 'v2' });
		expect(s.get(75_510)).toEqual({ i: 75_510, version: 'v2' });
		expect(s.get(0)).toBeUndefined();
		expect(e.calls).toEqual([151, 150]);
	});

	it('a late answer from before the change is never mixed in', async () => {
		const e = engine(10_000, 500);
		const s = pagedSource(e.fetchPage);
		s.ensure(0, 1);
		await settle();

		e.state.hold = true;
		s.ensure(5000, 5010); // page 10, requested under v1, held
		const lateV1 = e.pending.splice(0);

		e.state.version = 'v2';
		e.state.hold = false;
		s.invalidate(); // e.g. the sort changed
		s.ensure(5000, 5010);
		await settle();
		expect(s.get(5000)).toEqual({ i: 5000, version: 'v2' });

		lateV1.forEach((f) => f());
		await settle();
		expect(s.get(5000)).toEqual({ i: 5000, version: 'v2' });
		expect(get(s.version)).toBe('v2');
	});

	it('a failed page is retried by the next ensure', async () => {
		let fail = true;
		const fetchPage = vi.fn(async (page: number) => {
			if (fail) throw new Error('engine down');
			return { rows: [{ i: page }], total: 1, version: 'v1' };
		});
		const s = pagedSource(fetchPage);
		s.ensure(0, 1);
		await settle();
		expect(s.get(0)).toBeUndefined();
		fail = false;
		s.ensure(0, 1);
		await settle();
		expect(s.get(0)).toEqual({ i: 0 });
		expect(fetchPage).toHaveBeenCalledTimes(2);
	});
});

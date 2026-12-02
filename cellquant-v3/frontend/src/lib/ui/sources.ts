import { readable, writable, type Readable } from 'svelte/store';

export type Row = Record<string, unknown>;
export type RowKey = string | number;

/** Rows for a VirtualTable: random access by index, loaded on demand. */
export interface RowSource {
	count: Readable<number>;
	/** Changes when the underlying rows are replaced (new results). */
	version: Readable<string>;
	/** Bumps every time rows land, so a table re-renders the rows it shows. */
	loaded: Readable<number>;
	/**
	 * Bumps whenever the row at an index may now be a different row (the rows were replaced or
	 * re-queried). A table drops or remaps index-based state such as the selection.
	 */
	epoch: Readable<number>;
	/** Why rows the table asked for could not be loaded, or null. */
	error: Readable<string | null>;
	/** A stable identity for a row, when the data has one; lets a selection survive a re-sort. */
	keyOf?: (row: Row) => RowKey;
	/** The row, or undefined while it is not loaded. */
	get(i: number): Row | undefined;
	/** Ask for rows [start, end) to be loaded. Cheap to call on every scroll frame. */
	ensure(start: number, end: number): void;
	/** Forget every loaded row (the query changed); the last range is fetched again. */
	invalidate(): void;
	/** Try failed rows again now. */
	retry(): void;
	/** These rows, loading any that are not loaded; rejects if they cannot be, or the rows change meanwhile. */
	read(indices: number[]): Promise<Row[]>;
}

export function arraySource(rows: Row[], opts: { keyOf?: (row: Row) => RowKey } = {}): RowSource {
	return {
		count: readable(rows.length),
		version: readable('array'),
		loaded: readable(0),
		epoch: readable(0),
		error: readable(null),
		keyOf: opts.keyOf,
		get: (i) => rows[i],
		ensure: () => {},
		invalidate: () => {},
		retry: () => {},
		read: async (indices) => indices.map((i) => rows[i])
	};
}

export interface PageResult {
	rows: Row[];
	total: number;
	version: string;
}

export interface PagedOptions {
	/** Rows per page (500). */
	perPage?: number;
	/** Pages kept in the LRU (40). */
	maxPages?: number;
	/** Requests in flight at once (3). */
	maxInflight?: number;
	/** While the asked-for range keeps moving, requests wait this long for it to settle (40 ms). */
	settleMs?: number;
	/** Automatic retries of a failed page, after these delays (0.5 s, 1.5 s, 4 s); then Retry is manual. */
	retryDelays?: number[];
	keyOf?: (row: Row) => RowKey;
}

/**
 * Rows fetched a page at a time from the engine.
 *
 * - Pages live in an LRU of `maxPages`.
 * - Scheduling (review I-2): only the pages of the latest asked-for range are requested, in
 *   order from its top; while the range keeps moving (a scrollbar drag) requests wait for it to
 *   settle; at most `maxInflight` run at once; a request for a page that has left the range is
 *   aborted (its AbortSignal fires) and its answer ignored.
 * - Failures (review I-1): a failed page sets `error` and is retried with backoff while it is
 *   still in range; after the last automatic retry it waits for `retry()`. `invalidate()` clears
 *   failures.
 * - Versions (Review Focus 3): a page whose version differs from the current one means the
 *   results were replaced: every cached page is dropped, the new version and total are adopted,
 *   `epoch` bumps and the range is fetched again, so rows from two versions are never shown
 *   together. Answers to requests made before a version change or `invalidate` are ignored.
 */
export function pagedSource(
	fetchPage: (page: number, perPage: number, signal: AbortSignal) => Promise<PageResult>,
	opts: PagedOptions = {}
): RowSource {
	const perPage = opts.perPage ?? 500;
	const maxPages = Math.max(1, opts.maxPages ?? 40);
	const maxInflight = Math.max(1, opts.maxInflight ?? 3);
	const settleMs = opts.settleMs ?? 40;
	const retryDelays = opts.retryDelays ?? [500, 1500, 4000];

	const count = writable(0);
	const version = writable('');
	const loaded = writable(0);
	const epoch = writable(0);
	const error = writable<string | null>(null);

	let currentVersion: string | null = null; // null until the first page lands
	let total = 0;
	let generation = 0;
	const pages = new Map<number, Row[]>(); // insertion order = least recently used first
	let inflight = new Map<number, AbortController>();
	const failures = new Map<number, { attempts: number; retryAt: number; message: string }>();
	let lastRange: [number, number] = [0, 0];
	let settleTimer: ReturnType<typeof setTimeout> | null = null;
	let settleSince = 0;
	let retryTimer: ReturnType<typeof setTimeout> | null = null;

	const pageOf = (i: number) => Math.max(0, Math.floor(i / perPage));

	function wantedPages(): number[] {
		const [start, end] = lastRange;
		// The total is unknown until a page lands: fetch the page the range starts on.
		if (currentVersion === null) return [pageOf(start)];
		const stop = Math.min(end, total);
		if (stop <= start) return [];
		const out: number[] = [];
		for (let p = pageOf(start); p <= pageOf(stop - 1); p++) out.push(p);
		return out;
	}

	function touch(page: number) {
		const rows = pages.get(page);
		if (rows) {
			pages.delete(page);
			pages.set(page, rows);
		}
	}

	function updateError(wanted: number[]) {
		let message: string | null = null;
		for (const p of wanted) {
			const f = failures.get(p);
			if (f) {
				message = f.message;
				break;
			}
		}
		error.set(message);
	}

	function pump() {
		if (settleTimer !== null) clearTimeout(settleTimer);
		settleTimer = null;
		const now = Date.now();
		const wanted = wantedPages();
		const want = new Set(wanted);
		// Requests for pages that left the range are superseded.
		for (const [p, ctl] of inflight) {
			if (!want.has(p)) {
				ctl.abort();
				inflight.delete(p);
			}
		}
		let nextRetry = Infinity;
		for (const p of wanted) {
			if (pages.has(p)) {
				touch(p);
				continue;
			}
			if (inflight.has(p)) continue;
			const f = failures.get(p);
			if (f) {
				if (f.attempts > retryDelays.length) continue; // waiting for retry()
				if (f.retryAt > now) {
					nextRetry = Math.min(nextRetry, f.retryAt);
					continue;
				}
			}
			if (inflight.size >= maxInflight) break;
			start(p);
		}
		if (retryTimer !== null) clearTimeout(retryTimer);
		retryTimer = nextRetry < Infinity ? setTimeout(() => ((retryTimer = null), pump()), nextRetry - now) : null;
		updateError(wanted);
	}

	function start(page: number) {
		const ctl = new AbortController();
		const gen = generation;
		inflight.set(page, ctl);
		const current = () => inflight.get(page) === ctl && gen === generation;
		fetchPage(page, perPage, ctl.signal).then(
			(res) => {
				if (!current()) return; // aborted, or asked before a change: stale
				inflight.delete(page);
				failures.delete(page);
				if (currentVersion !== null && res.version !== currentVersion) {
					// The results were replaced under us.
					reset();
					epoch.update((n) => n + 1);
				}
				adopt(page, res);
				pump();
			},
			(err: unknown) => {
				if (!current()) return;
				inflight.delete(page);
				const attempts = (failures.get(page)?.attempts ?? 0) + 1;
				const reason = err instanceof Error ? err.message : String(err);
				failures.set(page, {
					attempts,
					retryAt: Date.now() + (retryDelays[attempts - 1] ?? 0),
					message: `Could not load rows: ${reason}`
				});
				pump();
			}
		);
	}

	function adopt(page: number, res: PageResult) {
		currentVersion = res.version;
		total = res.total;
		version.set(res.version);
		count.set(res.total);
		pages.set(page, res.rows);
		while (pages.size > maxPages) pages.delete(pages.keys().next().value as number);
		loaded.update((n) => n + 1);
	}

	function reset() {
		generation++;
		for (const ctl of inflight.values()) ctl.abort();
		inflight = new Map();
		pages.clear();
		failures.clear();
	}

	function ensure(start: number, end: number) {
		lastRange = [start, end];
		const wanted = wantedPages();
		const satisfied = wanted.every((p) => pages.has(p) || inflight.has(p));
		// Nothing new to ask for, or nothing asked yet: act now. Otherwise let the range settle,
		// but never wait more than four settle periods while it keeps moving.
		if (satisfied || currentVersion === null || settleMs <= 0) return pump();
		const now = Date.now();
		if (settleTimer === null) settleSince = now;
		else clearTimeout(settleTimer);
		if (now - settleSince >= settleMs * 4) return pump();
		settleTimer = setTimeout(pump, settleMs);
	}

	return {
		count,
		version,
		loaded,
		epoch,
		error,
		keyOf: opts.keyOf,
		get(i) {
			return pages.get(pageOf(i))?.[i % perPage];
		},
		ensure,
		invalidate() {
			reset();
			epoch.update((n) => n + 1);
			loaded.update((n) => n + 1);
			pump();
		},
		retry() {
			failures.clear();
			pump();
		},
		async read(indices) {
			const gen = generation;
			const changed = () => new Error('the rows changed while they were loading');
			const need = [...new Set(indices.map(pageOf))].filter((p) => !pages.has(p));
			const got = new Map<number, Row[]>();
			const ctl = new AbortController();
			let next = 0;
			// Not added to the LRU: a big copy must not evict the pages on screen.
			const worker = async () => {
				while (next < need.length) {
					const p = need[next++];
					const res = await fetchPage(p, perPage, ctl.signal);
					if (gen !== generation || (currentVersion !== null && res.version !== currentVersion)) throw changed();
					got.set(p, res.rows);
				}
			};
			try {
				await Promise.all(Array.from({ length: Math.min(maxInflight, need.length) }, worker));
			} catch (e) {
				ctl.abort();
				throw e;
			}
			if (gen !== generation) throw changed();
			return indices.map((i) => {
				const row = (pages.get(pageOf(i)) ?? got.get(pageOf(i)))?.[i % perPage];
				if (!row) throw new Error(`row ${i + 1} is not in the results`);
				return row;
			});
		}
	};
}
